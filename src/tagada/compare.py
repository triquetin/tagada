"""Compare two point clouds with point correspondence (row i of X <-> row i of Y).

`ComparePointClouds` provides RTD (Barannikov et al., ICML 2022) with min/max
filtrations and any `FiltrationSpec`, CKA, RSA, orthogonal Procrustes,
SVCCA/PWCCA, Gromov-Wasserstein, and the fiber-bundle test of A over B.
Ambient dimensions may differ; only n must match.
"""

from __future__ import annotations

from typing import Iterable, Literal

import numpy as np

from .diagrams import Diagrams
from .filtration import FiltrationSpec, compute_diagrams, dtm_filtration_matrix
from .pointcloud import Normalization, PointCloud, normalize_matrix

Mode = Literal["min", "max"]


# --- RTD ---

def cross_barcode_matrix(r1: np.ndarray, r2: np.ndarray, mode: Mode = "min") -> np.ndarray:
    """Return the 2n x 2n R-Cross-Barcode filtration matrix (official RTD construction).

    `mode="min"`: features of VR(min(r1, r2)) not matched in VR(r1).
    `mode="max"`: dual variant comparing VR(r2) against VR(max(r1, r2)).
    """
    n = r1.shape[0]
    d = np.zeros((2 * n, 2 * n))
    if mode == "min":
        d[n:, :n] = r1
        d[:n, n:] = r1.T
        d[n:, n:] = np.minimum(r1, r2)
    elif mode == "max":
        m = np.maximum(r1, r2)
        d[n:, :n] = m
        d[:n, n:] = m
        d[n:, n:] = r2
    else:
        raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
    return d


def _prep_matrix(dm: np.ndarray, spec: FiltrationSpec) -> np.ndarray:
    """Apply DTM re-weighting to an input distance matrix if requested."""
    if spec.is_dtm:
        m, _ = dtm_filtration_matrix(dm, k=spec.dtm_k, q=spec.dtm_q)
        return m
    return dm


def cross_barcode(
    dm1: np.ndarray,
    dm2: np.ndarray,
    mode: Mode = "min",
    spec: FiltrationSpec | None = None,
    norm: Normalization = "quantile",
    backend: str = "auto",
) -> Diagrams:
    """R-Cross-Barcode of two distance matrices (direction: dm1 vs dm2)."""
    spec = spec or FiltrationSpec(max_dim=1)
    r1 = normalize_matrix(np.asarray(dm1, float), norm)
    r2 = normalize_matrix(np.asarray(dm2, float), norm)
    r1, r2 = _prep_matrix(r1, spec), _prep_matrix(r2, spec)
    d = cross_barcode_matrix(r1, r2, mode=mode)
    # the DTM transform (if any) was already applied to the inputs
    inner = spec.with_(kind="sparse" if spec.is_sparse else "full")
    return compute_diagrams(d, inner, backend=backend)


def rtd_from_barcode(bar: Diagrams, dims: Iterable[int] = (1,)) -> float:
    """Sum of finite bar lengths of the cross-barcode over the given dims."""
    return float(sum(bar.total_persistence(d, p=1.0) for d in dims))


class ComparePointClouds:
    """All pairwise comparison tools for two corresponding point clouds."""

    def __init__(self, a: PointCloud, b: PointCloud):
        if len(a) != len(b):
            raise ValueError(f"clouds must have the same n (got {len(a)} vs {len(b)})")
        self.a = a
        self.b = b

    def __repr__(self) -> str:
        return f"<ComparePointClouds {self.a.name or 'A'} vs {self.b.name or 'B'} n={len(self.a)}>"

    # --- topological ---
    def cross_barcode(
        self,
        direction: Literal["AB", "BA"] = "AB",
        mode: Mode = "min",
        spec: FiltrationSpec | None = None,
        norm: Normalization = "quantile",
        backend: str = "auto",
    ) -> Diagrams:
        """R-Cross-Barcode. Direction "AB" uses r1 = d_A, r2 = d_B."""
        d1, d2 = self.a.distance_matrix(), self.b.distance_matrix()
        if direction == "BA":
            d1, d2 = d2, d1
        bar = cross_barcode(d1, d2, mode=mode, spec=spec, norm=norm, backend=backend)
        bar.name = f"XBarcode[{mode}] {direction}"
        return bar

    def rtd(
        self,
        dims: Iterable[int] = (1,),
        mode: Mode = "min",
        symmetric: bool = True,
        spec: FiltrationSpec | None = None,
        norm: Normalization = "quantile",
        trials: int = 1,
        batch: int | None = None,
        seed: int = 0,
        backend: str = "auto",
        return_details: bool = False,
        n_jobs: int = 1,
    ):
        """Representation Topology Divergence.

        RTD(A, B) = sum of bar lengths of the R-Cross-Barcode in `dims`
        (H1 by default, as in the paper). `symmetric=True` returns
        (RTD(A,B) + RTD(B,A)) / 2. With `batch`, the value is averaged over
        `trials` random common subsamples (recommended above ~1000 points).
        `n_jobs>1` runs the trials in parallel (joblib); results are identical.
        """
        from ._parallel import pmap

        spec = spec or FiltrationSpec(max_dim=max(dims))
        if spec.max_dim < max(dims):
            spec = spec.with_(max_dim=max(dims))
        rng = np.random.default_rng(seed)
        n = len(self.a)
        batch = min(batch, n) if batch else n
        n_trials = trials if batch < n else 1

        # sub-matrices are built up front; only the PH of each trial runs in parallel
        tasks = []
        for _ in range(n_trials):
            idx = rng.choice(n, size=batch, replace=False) if batch < n else np.arange(n)
            tasks.append((self.a.take(idx).distance_matrix(),
                          self.b.take(idx).distance_matrix()))

        def _one(da, db):
            a = rtd_from_barcode(
                cross_barcode(da, db, mode=mode, spec=spec, norm=norm, backend=backend), dims)
            b = (rtd_from_barcode(
                cross_barcode(db, da, mode=mode, spec=spec, norm=norm, backend=backend), dims)
                if symmetric else None)
            return a, b

        out = pmap(n_jobs, _one, tasks)
        ab = [a for a, _ in out]
        ba = [b for _, b in out] if symmetric else []
        rtd_ab = float(np.mean(ab))
        rtd_ba = float(np.mean(ba)) if symmetric else None
        value = 0.5 * (rtd_ab + rtd_ba) if symmetric else rtd_ab
        if return_details:
            return {
                "rtd": value,
                "rtd_ab": rtd_ab,
                "rtd_ba": rtd_ba,
                "per_trial_ab": ab,
                "per_trial_ba": ba if symmetric else None,
                "mode": mode,
                "dims": tuple(dims),
                "batch": batch,
                "trials": n_trials,
            }
        return value

    # --- statistical ---
    def cka(self, kind: Literal["linear", "rbf"] = "linear", debiased: bool = False) -> float:
        return cka(self.a.points, self.b.points, kind=kind, debiased=debiased)

    def rsa(
        self,
        correlation: Literal["spearman", "pearson"] = "spearman",
        norm: Normalization = None,
    ) -> float:
        """Correlation between the two RDMs, each under its own cloud's metric."""
        d1 = self.a.distance_matrix(norm)
        d2 = self.b.distance_matrix(norm)
        iu = np.triu_indices_from(d1, k=1)
        v1, v2 = d1[iu], d2[iu]
        if correlation == "spearman":
            from scipy.stats import spearmanr

            return float(spearmanr(v1, v2).statistic)
        return float(np.corrcoef(v1, v2)[0, 1])

    def procrustes(self) -> dict:
        """Orthogonal Procrustes after centering + unit-scaling (dims padded)."""
        return procrustes(self.a.points, self.b.points)

    def svcca(self, var_threshold: float = 0.99) -> float:
        return svcca(self.a.points, self.b.points, var_threshold=var_threshold)

    def pwcca(self) -> float:
        return pwcca(self.a.points, self.b.points)

    def gromov_wasserstein(self, norm: Normalization = "mean", loss: str = "square_loss") -> float:
        """GW discrepancy between the two metric spaces (correspondence-free)."""
        import ot

        c1 = self.a.distance_matrix(norm)
        c2 = self.b.distance_matrix(norm)
        n = len(self.a)
        p = np.full(n, 1.0 / n)
        return float(ot.gromov.gromov_wasserstein2(c1, c2, p, p, loss))

    def all_scores(self, rtd_kw: dict | None = None) -> dict:
        """Compute several complementary similarity measures in one call."""
        out = {
            "cka_linear": self.cka("linear"),
            "cka_debiased": self.cka("linear", debiased=True),
            "rsa_spearman": self.rsa("spearman"),
            "procrustes_distance": self.procrustes()["distance"],
            "rtd_sym_h1": self.rtd(**(rtd_kw or {})),
        }
        return out

    # --- fiber-bundle detection ---
    def calibrate_fiber_scales(self, k: int = 10, rho_quantiles=(0.05, 0.1, 0.15, 0.2),
                               n_eps: int = 12, eps_quantile: float = 0.2,
                               lazy: bool | str = "auto", sample: int = 4000,
                               seed: int = 0) -> dict:
        """Level-0 scale calibration for :meth:`fiber_bundle_test`.

        Treats ``a`` as the total space A and ``b`` as the base B: estimates the
        base-drift slope (spread in A per unit of base motion) and suggests
        log-spaced ``rho`` (base-cover radius) and ``eps`` (fiber scale) grids.
        (H-scale) wants delta_B = slope*rho well below the fiber scale.
        """
        from . import fiber

        dA, dB = self._fiber_dists(lazy)
        slope = fiber.base_drift(dA, dB, k=k)
        if isinstance(dA, np.ndarray) and isinstance(dB, np.ndarray):
            # small n: exact quantiles over all pairs
            offB = dB[np.triu_indices_from(dB, k=1)]
            offA = dA[np.triu_indices_from(dA, k=1)]
        else:
            # large n: quantiles over the pairs of a seeded `sample` of points
            n = len(self.a)
            idx = np.sort(np.random.default_rng(seed).choice(
                n, min(sample, n), replace=False))
            iu = np.triu_indices(len(idx), k=1)
            offA = np.asarray(dA.block(idx), dtype=float)[iu]
            offB = np.asarray(dB.block(idx), dtype=float)[iu]
        rhos = [float(np.quantile(offB, q)) for q in rho_quantiles]
        lo = max(slope * max(rhos) if np.isfinite(slope) else np.quantile(offA, 0.01),
                 np.quantile(offA, 0.01))
        hi = float(np.quantile(offA, 0.6))
        epss = list(np.geomspace(max(lo, 1e-6), hi, n_eps))
        return {"base_drift_slope": slope, "delta_B_at_rho": {r: slope * r for r in rhos},
                "rho_grid": rhos, "eps_grid": epss,
                "eps_default": float(np.quantile(offA, eps_quantile))}

    def fiber_bundle_test(self, rho: float, eps: float, gain: float | None = None,
                          q_max: int = 1, eps_star: float | None = None,
                          min_patch_size: int = 50, min_overlap: int | None = None,
                          levels=(1, 2, 3),
                          level4_fiber_dim: int | None = None, n_boot: int = 10,
                          l2_backend: str = "dtm-net", l2_max_patch: int = 250,
                          l3_max_patch: int = 1500, l3_budget: int = 150_000,
                          l3_method: str = "flat", l3_max_edges: int | None = None,
                          floor_reuse_base: bool = False,
                          seed: int = 0, n_jobs: int = 1,
                          lazy: bool | str = "auto", knn_backend: str = "auto",
                          l1_weights=None, cover_kind: str = "ball",
                          delta_B: float | None = None,
                          l1_prefer: str = "threads",
                          link_evidence: bool = True):
        """Test whether A -> B is a locally trivial fiber bundle at scales (rho, eps).

        ``a`` is the total space and ``b`` the base. Returns a
        :class:`tagada.fiber.FiberBundleResult` (levels 0-4, scale-indexed
        verdict); include ``4`` in ``levels`` for the linear/orientation tests
        (needs point coordinates on ``a``)."""
        from . import fiber

        pts = None if self.a.metric == "precomputed" else self.a.points
        dA, dB = self._fiber_dists(lazy)
        return fiber.fiber_bundle_test(
            dA, dB, pts, rho, eps,
            gain=gain, q_max=q_max, eps_star=eps_star, min_patch_size=min_patch_size,
            min_overlap=min_overlap, levels=levels, level4_fiber_dim=level4_fiber_dim, n_boot=n_boot,
            l2_backend=l2_backend, l2_max_patch=l2_max_patch,
            l3_max_patch=l3_max_patch, l3_budget=l3_budget, seed=seed, n_jobs=n_jobs,
            l3_method=l3_method, l3_max_edges=l3_max_edges,
            floor_reuse_base=floor_reuse_base,
            knn_backend=knn_backend, l1_weights=l1_weights, cover_kind=cover_kind,
            delta_B=delta_B, link_evidence=link_evidence)

    def _fiber_dists(self, lazy: bool | str = "auto", threshold: int = 20000):
        """Return dense matrices, or on-demand providers if `lazy=True` or n > `threshold`."""
        from ._dist import HaversineDist, MetricDist

        use_lazy = lazy is True or (lazy == "auto" and len(self.a) > threshold)
        if not use_lazy:
            return self.a.distance_matrix(), self.b.distance_matrix()

        def prov(pc):
            if pc.metric == "haversine":
                return HaversineDist(pc.points, getattr(pc, "_radius", 6371.0088))
            if isinstance(pc.metric, str) and pc.metric != "precomputed":
                return MetricDist(pc.points, pc.metric)
            return pc.distance_matrix()  # dense fallback

        return prov(self.a), prov(self.b)

    def fiber_bundle_scan(self, rhos, epss, gain: float | None = None, q_max: int = 1,
                          min_patch_size: int = 50, levels=(1,), seed: int = 0,
                          n_jobs: int = 1, lazy: bool | str = "auto",
                          l1_weights=None, cover_kind: str = "ball",
                          delta_B: float | None = None,
                          l1_prefer: str = "threads"):
        """Scan a (rho, eps) grid for a stability plateau.

        Returns stat arrays s1/s2/s3 and per-cell summaries; view the heatmaps
        with :func:`tagada.viz.plot_fiber_plateau`."""
        from . import fiber

        pts = None if self.a.metric == "precomputed" else self.a.points
        dA, dB = self._fiber_dists(lazy)
        return fiber.fiber_bundle_scan(
            dA, dB, pts, rhos, epss,
            gain=gain, q_max=q_max, min_patch_size=min_patch_size, levels=levels,
            seed=seed, n_jobs=n_jobs, l1_weights=l1_weights, cover_kind=cover_kind,
            delta_B=delta_B, l1_prefer=l1_prefer)

    def fiber_bundle_report(self, rho: float, eps: float, path: str, scan=None, **kw):
        """Run the test and write a navigable HTML fiber-bundle report."""
        from . import viz

        res = self.fiber_bundle_test(rho, eps, **kw)
        viz.fiber_report(res, path, scan=scan)
        return res

    # --- plotting ---
    def plot_cross_barcodes(self, mode: Mode = "min", spec=None, norm="quantile", **kw):
        """Barcode figure of both directions side by side."""
        from . import viz

        return viz.plot_cross_barcodes(self, mode=mode, spec=spec, norm=norm, **kw)


# --- similarity functions ---

def _center_gram(k: np.ndarray) -> np.ndarray:
    n = k.shape[0]
    means = k.mean(axis=0)
    k = k - means[None, :] - means[:, None] + means.mean()
    return k


def cka(x: np.ndarray, y: np.ndarray, kind: str = "linear", debiased: bool = False) -> float:
    """Centered Kernel Alignment between (n, d1) and (n, d2) activations."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if kind == "linear":
        kx, ky = x @ x.T, y @ y.T
    elif kind == "rbf":
        kx, ky = _rbf_gram(x), _rbf_gram(y)
    else:
        raise ValueError(f"unknown CKA kind {kind!r}")
    if debiased:
        hsic_xy = _hsic_unbiased(kx, ky)
        hsic_xx = _hsic_unbiased(kx, kx)
        hsic_yy = _hsic_unbiased(ky, ky)
        denom = np.sqrt(max(hsic_xx * hsic_yy, 1e-30))
        return float(hsic_xy / denom)
    kxc, kyc = _center_gram(kx), _center_gram(ky)
    denom = np.linalg.norm(kxc) * np.linalg.norm(kyc)
    return float((kxc * kyc).sum() / max(denom, 1e-30))


def _rbf_gram(x: np.ndarray, sigma_frac: float = 1.0) -> np.ndarray:
    from scipy.spatial.distance import pdist, squareform

    d2 = squareform(pdist(x, "sqeuclidean"))
    med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
    return np.exp(-d2 / (2 * sigma_frac * med))


def _hsic_unbiased(k: np.ndarray, l: np.ndarray) -> float:
    """Song et al. (2012) unbiased HSIC estimator."""
    k = k.copy()
    l = l.copy()
    n = k.shape[0]
    np.fill_diagonal(k, 0.0)
    np.fill_diagonal(l, 0.0)
    kl = k @ l
    term1 = np.trace(kl)
    term2 = k.sum() * l.sum() / ((n - 1) * (n - 2))
    term3 = 2.0 * kl.sum() / (n - 2)
    return (term1 + term2 - term3) / (n * (n - 3))


def procrustes(x: np.ndarray, y: np.ndarray) -> dict:
    """Orthogonal Procrustes distance between centered, unit-norm clouds.

    Returns dict with `distance` (in [0, sqrt(2)]), `similarity` (1 - d^2/2),
    the rotation `R` mapping x -> y, and `scale`.
    """
    from scipy.linalg import orthogonal_procrustes

    x = np.asarray(x, float)
    y = np.asarray(y, float)
    d = max(x.shape[1], y.shape[1])
    if x.shape[1] < d:
        x = np.pad(x, ((0, 0), (0, d - x.shape[1])))
    if y.shape[1] < d:
        y = np.pad(y, ((0, 0), (0, d - y.shape[1])))
    x = x - x.mean(0)
    y = y - y.mean(0)
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    x, y = x / max(nx, 1e-30), y / max(ny, 1e-30)
    r, scale = orthogonal_procrustes(x, y)
    dist = float(np.linalg.norm(x @ r - y))
    return {"distance": dist, "similarity": 1.0 - dist**2 / 2.0, "R": r, "scale": float(scale)}


def _cca_correlations(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Canonical correlations via QR/SVD. Returns (rhos, x_directions)."""
    x = x - x.mean(0)
    y = y - y.mean(0)
    qx, rx = np.linalg.qr(x)
    qy, ry = np.linalg.qr(y)
    u, s, vt = np.linalg.svd(qx.T @ qy)
    rhos = np.clip(s, 0.0, 1.0)
    return rhos, qx @ u


def svcca(x: np.ndarray, y: np.ndarray, var_threshold: float = 0.99) -> float:
    """SVCCA: PCA each side to `var_threshold` variance, then mean canonical corr."""
    x = _pca_keep(np.asarray(x, float), var_threshold)
    y = _pca_keep(np.asarray(y, float), var_threshold)
    rhos, _ = _cca_correlations(x, y)
    return float(rhos.mean())


def pwcca(x: np.ndarray, y: np.ndarray) -> float:
    """Projection-weighted CCA (Morcos et al. 2018), asymmetric in x."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    rhos, xdirs = _cca_correlations(x, y)
    xc = x - x.mean(0)
    alignments = np.abs(xdirs.T @ xc).sum(axis=1)
    w = alignments / max(alignments.sum(), 1e-30)
    return float((w * rhos).sum())


def _pca_keep(x: np.ndarray, var_threshold: float) -> np.ndarray:
    xc = x - x.mean(0)
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    var = np.cumsum(s**2) / max(np.sum(s**2), 1e-30)
    k = int(np.searchsorted(var, var_threshold) + 1)
    return u[:, :k] * s[:k]
