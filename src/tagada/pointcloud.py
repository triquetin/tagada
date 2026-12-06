"""The central `PointCloud` object: points, metadata and a metric.

The metric is ``"euclidean"``, ``"cosine"``, any scikit-learn pairwise metric,
``"haversine"`` (points are [lat, lon] in degrees), ``"precomputed"`` (points
is the distance matrix) or a callable ``f(X) -> (n, n)``.
"""

from __future__ import annotations

from typing import Callable, Iterable, Literal

import numpy as np
import pandas as pd

from .filtration import FiltrationSpec, compute_diagrams
from .diagrams import Diagrams

EARTH_RADIUS_KM = 6371.0088

Normalization = Literal[None, "quantile", "median", "mean", "max"]


# above this n, off-diagonal statistics use row chunks (triu indexing costs ~3x)
_OFFDIAG_CHUNKED_MIN_N = 4096
_OFFDIAG_CHUNK_ENTRIES = 1 << 22
_OFFDIAG_SAMPLE = 2_000_000

# above this n, subsample("fps", lazy="auto") uses provider rows, not the dense matrix
LAZY_THRESHOLD = 20_000


def _offdiag_chunks(dm: np.ndarray):
    """Yield strict upper-triangle entries of `dm` by row chunks, in ``triu_indices`` order."""
    n = dm.shape[0]
    step = max(1, _OFFDIAG_CHUNK_ENTRIES // max(n, 1))
    for i0 in range(0, n - 1, step):
        i1 = min(n - 1, i0 + step)
        blk = dm[i0:i1, i0 + 1:]  # entry (r, c) is dm[i0 + r, i0 + 1 + c]
        keep = np.arange(blk.shape[1])[None, :] >= np.arange(i1 - i0)[:, None]
        yield blk[keep]


def _offdiag_order_stats(dm: np.ndarray, k_lo: int, k_hi: int):
    """Return exact off-diagonal order statistics of ranks k_lo..k_hi via sample bracketing."""
    n = dm.shape[0]
    M = n * (n - 1) // 2
    stride = max(1, M // _OFFDIAG_SAMPLE)
    sample, pos = [], 0
    for v in _offdiag_chunks(dm):
        start = (-pos) % stride
        sample.append(v[start::stride].copy())  # no view: frees the chunk
        pos += len(v)
    sample = np.sort(np.concatenate(sample))
    if np.isnan(sample[-1]):
        return [np.nan] * (k_hi - k_lo + 1)
    S = len(sample)
    delta = 6.0 * np.sqrt(0.25 / S) + 2.0 / S
    while True:
        lo_q, hi_q = max(0.0, k_lo / M - delta), min(1.0, k_hi / M + delta)
        lo = sample[int(np.floor(lo_q * (S - 1)))] if lo_q > 0 else -np.inf
        hi = sample[int(np.ceil(hi_q * (S - 1)))] if hi_q < 1 else np.inf
        below, inside, nan = 0, [], False
        for v in _offdiag_chunks(dm):
            if np.isnan(v).any():
                nan = True
                break
            below += int(np.count_nonzero(v < lo))
            inside.append(v[(v >= lo) & (v <= hi)])
        if nan:
            return [np.nan] * (k_hi - k_lo + 1)
        inside = np.concatenate(inside)
        if below <= k_lo and k_hi < below + len(inside):
            ks = np.arange(k_lo, k_hi + 1) - below
            inside.partition(ks)
            return [inside[k] for k in ks]
        delta *= 4.0


def _offdiag_stat(dm: np.ndarray, norm: str):
    """Return the off-diagonal normalization statistic, matching numpy on ``dm[triu]``."""
    n = dm.shape[0]
    if norm not in ("quantile", "median", "mean", "max"):
        raise ValueError(f"unknown norm {norm!r}")
    if n <= _OFFDIAG_CHUNKED_MIN_N:
        off = dm[np.triu_indices_from(dm, k=1)]
        return {"quantile": lambda: np.quantile(off, 0.9),
                "median": lambda: np.median(off),
                "mean": lambda: np.mean(off),
                "max": lambda: np.max(off)}[norm]()
    M = n * (n - 1) // 2
    if norm == "max":
        return np.max(np.array([np.max(v) for v in _offdiag_chunks(dm)],
                               dtype=dm.dtype))
    if norm == "mean":
        tot = sum(float(np.add.reduce(v, dtype=np.float64))
                  for v in _offdiag_chunks(dm))
        return dm.dtype.type(tot / M)
    if norm == "median":
        if M % 2:
            (a,) = _offdiag_order_stats(dm, M // 2, M // 2)
            return np.mean(np.array([a], dtype=dm.dtype))
        a, b = _offdiag_order_stats(dm, M // 2 - 1, M // 2)
        return np.mean(np.array([a, b], dtype=dm.dtype))
    # numpy's default 'linear' quantile (Hyndman & Fan 7), reproduced op by op
    q = 0.9
    vi = M * q + (1 + q * (1 - 1 - 1)) - 1
    if vi >= M - 1:
        return _offdiag_stat(dm, "max")
    k = int(np.floor(vi))
    a, b = _offdiag_order_stats(dm, k, k + 1)
    if np.isnan(a) or np.isnan(b):
        return dm.dtype.type(np.nan)
    a, b = dm.dtype.type(a), dm.dtype.type(b)
    t = float(vi - k)
    diff = b - a
    return b - diff * (1 - t) if t >= 0.5 else a + diff * t


def normalize_matrix(dm: np.ndarray, norm: Normalization) -> np.ndarray:
    """Rescale a distance matrix by a statistic of its off-diagonal entries (RTD-style).

    ``norm`` is "quantile" (0.9), "median", "mean", "max" or None (unchanged)."""
    if norm is None:
        return dm
    s = _offdiag_stat(dm, norm)
    return dm / s if s > 0 else dm


def haversine_matrix(latlon_deg: np.ndarray, radius: float = EARTH_RADIUS_KM) -> np.ndarray:
    """Great-circle distance matrix from [lat, lon] in degrees."""
    from sklearn.metrics.pairwise import haversine_distances

    return haversine_distances(np.radians(latlon_deg)) * radius


_TORCH_WARNED = False


def _warn_no_torch() -> None:
    global _TORCH_WARNED
    if not _TORCH_WARNED:
        import warnings

        warnings.warn("dist_backend='torch' requested but torch/CUDA is "
                      "unavailable; falling back to sklearn (CPU).", stacklevel=3)
        _TORCH_WARNED = True


def _torch_pairwise(points: np.ndarray, metric: str) -> np.ndarray | None:
    """GPU pairwise distances via torch, or None if torch/CUDA unavailable."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    dev = "cuda"
    t = torch.as_tensor(np.ascontiguousarray(points), dtype=torch.float32, device=dev)
    if metric == "cosine":
        t = torch.nn.functional.normalize(t, dim=1)
        dm = t @ t.T
        dm.neg_().add_(1.0)  # == 1 - S, without a second n x n buffer
        dm.clamp_(min=0.0)
    else:  # euclidean
        dm = torch.cdist(t, t)
    dm.fill_diagonal_(0.0)  # float32 cancellation leaves nonzero self-distances
    # float32 result unless the input is float64: upcasting adds memory, not precision
    out = np.float64 if points.dtype == np.float64 else np.float32
    return dm.cpu().numpy().astype(out, copy=False)


class PointCloud:
    """A set of points with an attached metric and optional metadata.

    Parameters
    ----------
    points : (n, d) array, or (n, n) distance matrix if metric="precomputed".
        Floating input is stored as given (float16 and memmaps are not copied;
        distances upcast per block); other dtypes become float64.
    metadata : DataFrame or dict of columns, aligned with points (row i <-> point i).
    metric : metric name, "haversine", "precomputed", or callable.
    name : label used in plots and reports.
    dist_backend : "sklearn", or "torch"/"auto" for GPU distance matrices.
    """

    def __init__(
        self,
        points: np.ndarray,
        metadata: pd.DataFrame | dict | None = None,
        metric: str | Callable = "euclidean",
        name: str | None = None,
        dist_backend: str = "sklearn",
    ):
        pts = np.asarray(points)
        if not np.issubdtype(pts.dtype, np.floating):
            pts = pts.astype(np.float64)
        # float16 is kept: consumers upcast per block (`_compute_points`, providers)
        self.points = pts
        if self.points.ndim != 2:
            raise ValueError("points must be 2D (n, d)")
        if metadata is not None and not isinstance(metadata, pd.DataFrame):
            metadata = pd.DataFrame(metadata)
        if metadata is not None:
            if len(metadata) != len(self.points):
                raise ValueError(
                    f"metadata has {len(metadata)} rows, points has {len(self.points)}"
                )
            metadata = metadata.reset_index(drop=True)
        self.metadata = metadata
        self.metric = metric
        self.name = name
        self.dist_backend = dist_backend
        self._dm_cache: dict = {}
        self._embed_cache: dict = {}

    # --- constructors ---
    @classmethod
    def from_latlon(
        cls,
        lat: Iterable[float],
        lon: Iterable[float],
        metadata: pd.DataFrame | dict | None = None,
        radius: float = EARTH_RADIUS_KM,
        name: str | None = "geo",
    ) -> "PointCloud":
        """Point cloud on the sphere with the great-circle metric."""
        latlon = np.column_stack([np.asarray(lat, float), np.asarray(lon, float)])
        pc = cls(latlon, metadata=metadata, metric="haversine", name=name)
        pc._radius = radius
        return pc

    def geo(self, lat: str = "lat", lon: str = "lon", **kw) -> "PointCloud":
        """Return the geolocation cloud held in this cloud's metadata columns."""
        if self.metadata is None:
            raise ValueError("no metadata attached")
        return PointCloud.from_latlon(
            self.metadata[lat], self.metadata[lon], metadata=self.metadata, **kw
        )

    # --- basics ---
    def __len__(self) -> int:
        return len(self.points)

    @property
    def n(self) -> int:
        return len(self.points)

    @property
    def dim(self) -> int:
        return self.points.shape[1]

    def _compute_points(self) -> np.ndarray:
        """Return the points for arithmetic: float16 as a transient float32 copy, else as is."""
        if self.points.dtype == np.float16:
            return self.points.astype(np.float32)
        return self.points

    def provider(self, exact: bool = False):
        """Return an on-demand distance provider that never materializes n x n.

        `HaversineDist` for "haversine", `MetricDist` for metric names
        (``exact`` selects sklearn's float64 path), `DenseDist` otherwise."""
        from ._dist import DenseDist, HaversineDist, MetricDist

        if self.metric == "haversine":
            return HaversineDist(self.points, getattr(self, "_radius", EARTH_RADIUS_KM))
        if isinstance(self.metric, str) and self.metric != "precomputed":
            return MetricDist(self.points, self.metric, exact=exact)
        return DenseDist(self.distance_matrix(), dtype=None)

    def __repr__(self) -> str:
        nm = f" {self.name!r}" if self.name else ""
        met = self.metric if isinstance(self.metric, str) else "callable"
        cols = list(self.metadata.columns) if self.metadata is not None else []
        return f"<PointCloud{nm} n={self.n} dim={self.dim} metric={met} metadata={cols}>"

    # --- distances ---
    def distance_matrix(self, norm: Normalization = None,
                        backend: str | None = None) -> np.ndarray:
        """Return the (cached) pairwise distance matrix under this cloud's metric.

        `backend`: "sklearn" (CPU) or "torch"/"auto" for GPU distances when
        available (euclidean/cosine only). The cache is shared across backends."""
        key = norm
        if key in self._dm_cache:
            return self._dm_cache[key]
        if None in self._dm_cache:
            dm = self._dm_cache[None]
        elif self.metric == "precomputed":
            if self.points.shape[0] != self.points.shape[1]:
                raise ValueError("precomputed metric requires a square matrix")
            dm = self._compute_points()
        elif self.metric == "haversine":
            dm = haversine_matrix(self.points, getattr(self, "_radius", EARTH_RADIUS_KM))
        elif callable(self.metric):
            dm = np.asarray(self.metric(self._compute_points()), dtype=np.float64)
        else:
            dm = self._pairwise(backend or self.dist_backend)
        self._dm_cache[None] = dm
        if norm is not None:
            dm = normalize_matrix(dm, norm)
            self._dm_cache[norm] = dm
        return dm

    def _pairwise(self, backend: str) -> np.ndarray:
        """Compute vector-metric distances with torch (if requested and available) or sklearn."""
        pts = self._compute_points()  # float16 -> float32 for this call only
        if backend in ("torch", "auto") and self.metric in ("euclidean", "cosine"):
            dm = _torch_pairwise(pts, self.metric)
            if dm is not None:
                return dm
            if backend == "torch":
                _warn_no_torch()
        from sklearn.metrics import pairwise_distances

        return pairwise_distances(pts, metric=self.metric)

    # --- subsampling ---
    def take(self, idx: np.ndarray, name: str | None = None) -> "PointCloud":
        """Return the sub-cloud at `idx` (same idx on two clouds keeps point correspondence)."""
        idx = np.asarray(idx)
        md = self.metadata.iloc[idx].reset_index(drop=True) if self.metadata is not None else None
        pts = self.points[np.ix_(idx, idx)] if self.metric == "precomputed" else self.points[idx]
        pc = PointCloud(pts, metadata=md, metric=self.metric, name=name or self.name,
                        dist_backend=self.dist_backend)
        if hasattr(self, "_radius"):
            pc._radius = self._radius
        return pc

    def subsample(
        self,
        n: int,
        method: Literal["random", "fps"] = "random",
        seed: int | None = 0,
        return_indices: bool = False,
        lazy: bool | str = "auto",
    ):
        """Random or farthest-point (fps) subsampling.

        FPS covers the shape evenly (better before persistent homology); random
        preserves density (better for DTM). For FPS, `lazy="auto"` uses the
        dense matrix when cached or n <= LAZY_THRESHOLD and provider rows
        otherwise; True prefers provider rows, False forces the dense matrix.
        """
        if n >= self.n:
            idx = np.arange(self.n)
        elif method == "random":
            rng = np.random.default_rng(seed)
            idx = rng.choice(self.n, size=n, replace=False)
        elif method == "fps":
            dense = (lazy is False or None in self._dm_cache
                     or self.metric == "precomputed" or callable(self.metric)
                     or (lazy == "auto" and self.n <= LAZY_THRESHOLD))
            if dense:
                dm = self.distance_matrix()
                row = dm.__getitem__
            else:
                row = self.provider().row
            rng = np.random.default_rng(seed)
            idx = np.empty(n, dtype=int)
            idx[0] = rng.integers(self.n)
            dmin = np.array(row(idx[0]), copy=True)
            for i in range(1, n):
                idx[i] = int(np.argmax(dmin))
                np.minimum(dmin, row(idx[i]), out=dmin)
        else:
            raise ValueError(f"unknown subsampling method {method!r}")
        sub = self.take(idx)
        return (sub, idx) if return_indices else sub

    # --- topology ---
    def diagrams(
        self,
        spec: FiltrationSpec | None = None,
        norm: Normalization = None,
        backend: str = "auto",
    ) -> Diagrams:
        """Persistence diagrams of this cloud under the given filtration spec."""
        dg = compute_diagrams(self.distance_matrix(norm), spec, backend=backend)
        dg.name = self.name
        return dg

    def mapper(
        self,
        lens: np.ndarray | str | None = None,
        n_cubes: int = 12,
        perc_overlap: float = 0.35,
        clusterer=None,
        html_path: str | None = None,
        color_values: np.ndarray | None = None,
        color_function_name: str | None = None,
    ):
        """Build a Mapper graph (kepler-mapper), written as HTML to `html_path` if given.

        `lens`: filter values, or "l2norm", "pca", "umap" (None = 2D PCA).
        """
        import kmapper as km

        mapper = km.KeplerMapper(verbose=0)
        X = self._compute_points()
        if lens is None or (isinstance(lens, str) and lens == "pca"):
            from sklearn.decomposition import PCA

            lens_arr = PCA(n_components=2).fit_transform(X)
        elif isinstance(lens, str) and lens == "l2norm":
            lens_arr = np.linalg.norm(X, axis=1, keepdims=True)
        elif isinstance(lens, str) and lens == "umap":
            lens_arr = self.embed(method="umap", n_components=2)
        else:
            lens_arr = np.asarray(lens)
            if lens_arr.ndim == 1:
                lens_arr = lens_arr[:, None]
        if clusterer is None:
            from sklearn.cluster import DBSCAN

            dm = self.distance_matrix()
            eps = np.quantile(dm[np.triu_indices_from(dm, k=1)], 0.05)
            clusterer = DBSCAN(eps=max(eps, 1e-12), min_samples=3)
        graph = mapper.map(
            lens_arr,
            X,
            cover=km.Cover(n_cubes=n_cubes, perc_overlap=perc_overlap),
            clusterer=clusterer,
        )
        if html_path is not None:
            mapper.visualize(
                graph,
                path_html=html_path,
                title=self.name or "mapper",
                color_values=color_values,
                color_function_name=color_function_name,
            )
        return graph

    # --- geometry ---
    def intrinsic_dim(self, method: str = "twonn", mode: str = "global", **kw):
        """Intrinsic dimension estimate (see :func:`tagada.geometry.intrinsic_dim`)."""
        from .geometry import intrinsic_dim

        return intrinsic_dim(self._compute_points(), method=method, mode=mode, **kw)

    # --- embeddings ---
    def embed(
        self,
        method: Literal["umap", "pca", "tsne", "mds", "isomap"] = "umap",
        n_components: int = 2,
        seed: int = 0,
        **kw,
    ) -> np.ndarray:
        """Return a (cached) low-dimensional embedding for visualization.

        Neighbor embeddings (umap/tsne) distort global distances: use them to
        generate hypotheses, not as evidence.
        """
        key = (method, n_components, seed, tuple(sorted(kw.items())))
        if key in self._embed_cache:
            return self._embed_cache[key]
        X = self._compute_points()
        if method == "pca":
            from sklearn.decomposition import PCA

            emb = PCA(n_components=n_components, random_state=seed).fit_transform(X)
        elif method == "umap":
            import umap

            metric = self.metric if isinstance(self.metric, str) else "euclidean"
            if metric == "precomputed":
                emb = umap.UMAP(
                    n_components=n_components, metric="precomputed", random_state=seed, **kw
                ).fit_transform(self.distance_matrix())
            else:
                if metric == "haversine":
                    X = np.radians(X)
                emb = umap.UMAP(
                    n_components=n_components, metric=metric, random_state=seed, **kw
                ).fit_transform(X)
        elif method == "tsne":
            from sklearn.manifold import TSNE

            emb = TSNE(n_components=n_components, random_state=seed, **kw).fit_transform(X)
        elif method == "mds":
            from sklearn.manifold import MDS

            emb = MDS(
                n_components=n_components,
                dissimilarity="precomputed",
                random_state=seed,
                normalized_stress="auto",
                **kw,
            ).fit_transform(self.distance_matrix())
        elif method == "isomap":
            from sklearn.manifold import Isomap

            emb = Isomap(n_components=n_components, **kw).fit_transform(X)
        else:
            raise ValueError(f"unknown embedding method {method!r}")
        self._embed_cache[key] = emb
        return emb

    def plot(self, method: str = "umap", color: str | np.ndarray | None = None, **kw):
        """Interactive embedding scatter with metadata on hover."""
        from . import viz

        return viz.plot_embedding(self, method=method, color=color, **kw)

    def plot_geo(self, lat: str = "lat", lon: str = "lon", **kw):
        """Interactive map of the metadata geolocations."""
        from . import viz

        return viz.plot_geo(self, lat=lat, lon=lon, **kw)
