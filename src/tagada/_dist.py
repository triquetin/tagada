"""Distance providers: pairwise distances without materializing an N x N matrix.

Each provider exposes ``n``, ``row(i)``, ``block(idx, idx2=None)`` (symmetric
block with zero diagonal when ``idx2`` is None) and ``pairs(ii, jj)``.
`DenseDist` wraps a precomputed matrix, `MetricDist` computes distances on
demand from points and `HaversineDist` gives great-circle distances in km.
`global_knn_dists` and `global_dtm_weights` compute global k-NN statistics in
chunks (numpy, or torch on CUDA).
"""

from __future__ import annotations

import os
import warnings

import numpy as np

_CHUNK_ENTRIES = 2.5e8  # exact paths: ~2 GB of float64 per row-chunk
_KNN_ENTRIES = 2.5e8    # fast numpy kNN: ~1 GB float32 per similarity chunk
_KNN_MAX_ROWS = 2048
_AUTO_TORCH_MIN_N = 20_000  # knn backend "auto": torch above this n (CUDA)
_EUC_REFINE = 1e-2          # recompute d² < 1% of (|a|²+|b|²) directly
_EUC_REFINE_MAX_FRAC = 0.02  # ... or redo the block in float64 above 2 %
_ROW_CHUNK = 2048           # rows per chunk in row()/prep passes
_PAIR_ELEMS = 1 << 22       # elements per chunk in pairs()/refinement


class DenseDist:
    """Provider view over a precomputed distance matrix.

    ``dtype`` is the storage dtype (default float64); ``None`` keeps a
    floating input as is."""

    def __init__(self, dm: np.ndarray, dtype=np.float64):
        dm = np.asarray(dm)
        if dtype is None:
            dtype = dm.dtype if np.issubdtype(dm.dtype, np.floating) else np.float64
        self.dm = np.asarray(dm, dtype=dtype)

    @property
    def n(self) -> int:
        return self.dm.shape[0]

    def row(self, i: int) -> np.ndarray:
        return self.dm[i]

    def block(self, idx, idx2=None) -> np.ndarray:
        idx2 = idx if idx2 is None else idx2
        return self.dm[np.ix_(np.asarray(idx), np.asarray(idx2))]

    def pairs(self, ii, jj) -> np.ndarray:
        return self.dm[np.asarray(ii), np.asarray(jj)]


# --- fast kernels ---

def _work_dtype(x_dtype, dtype=None) -> np.dtype:
    if dtype is not None:
        return np.dtype(dtype)
    return np.dtype(np.float32 if x_dtype in (np.float16, np.float32)
                    else np.float64)


def _gather(x: np.ndarray, idx, wd) -> np.ndarray:
    """Return an owned C-contiguous copy of rows `idx` (array or slice) in dtype wd."""
    if isinstance(idx, slice):
        return np.array(x[idx], dtype=wd, order="C", copy=True)
    a = np.take(x, np.asarray(idx), axis=0)  # always a fresh copy
    return np.ascontiguousarray(a.astype(wd, copy=False))


def _rowsq(a: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", a, a)


def _normalize_rows(a: np.ndarray) -> np.ndarray:
    """In-place L2 row normalization, as sklearn's `normalize`."""
    nrm = np.sqrt(_rowsq(a))
    nrm[nrm < 10 * np.finfo(nrm.dtype).eps] = 1.0
    a /= nrm[:, None]
    return a


def _col_mean(x: np.ndarray) -> np.ndarray:
    """Compute the float64 column mean in chunks, without a full upcast copy."""
    s = np.zeros(x.shape[1], dtype=np.float64)
    for a in range(0, len(x), 8 * _ROW_CHUNK):
        s += x[a:a + 8 * _ROW_CHUNK].sum(axis=0, dtype=np.float64)
    return s / max(len(x), 1)


def _cosine_block(a: np.ndarray, b: np.ndarray | None) -> np.ndarray:
    """Compute cosine distances with sklearn's arithmetic, in place on owned copies."""
    _normalize_rows(a)
    if b is None:
        S = a @ a.T  # syrk: exactly symmetric
    else:
        S = a @ _normalize_rows(b).T
    S *= -1
    S += 1
    np.clip(S, 0.0, 2.0, out=S)
    if b is None:
        np.fill_diagonal(S, 0.0)
    return S


def _euclid_block(a: np.ndarray, b: np.ndarray | None) -> np.ndarray:
    sym = b is None
    if a.dtype == np.float64:  # sklearn's float64 formula, bit for bit
        xx = _rowsq(a)[:, None]
        if sym:
            G, yy = a @ a.T, xx.T
        else:
            G, yy = a @ b.T, _rowsq(b)[None, :]
        G *= -2
        G += xx
        G += yy
        np.maximum(G, 0, out=G)
        if sym:
            np.fill_diagonal(G, 0)
        return np.sqrt(G, out=G)
    # float32: GEMM on centred rows, cancellation-prone entries recomputed
    if sym:
        c = a.mean(axis=0, dtype=np.float64)
        a -= c.astype(a.dtype)
        sa = sb = _rowsq(a)
        G = a @ a.T
        b = a
    else:
        c = (a.sum(axis=0, dtype=np.float64) + b.sum(axis=0, dtype=np.float64)) \
            / (len(a) + len(b))
        a -= c.astype(a.dtype)
        b -= c.astype(b.dtype)
        sa, sb = _rowsq(a), _rowsq(b)
        G = a @ b.T
    S = np.add.outer(sa, sb)  # symmetric when sym (s_i + s_j == s_j + s_i)
    G *= -2
    G += S                    # d² by the GEMM identity
    S *= _EUC_REFINE
    near = G < S
    del S
    if sym:
        np.fill_diagonal(near, False)
    cnt = int(np.count_nonzero(near))
    if cnt > _EUC_REFINE_MAX_FRAC * near.size:
        a64 = a.astype(np.float64)
        b64 = a64 if sym else b.astype(np.float64)
        G64 = a64 @ b64.T
        G64 *= -2
        G64 += np.add.outer(_rowsq(a64), _rowsq(b64))
        G = G64.astype(np.float32)
        del a64, b64, G64
    elif cnt:
        ii, jj = np.nonzero(near)
        if sym:
            keep = ii < jj
            ii, jj = ii[keep], jj[keep]
        step = max(1, _PAIR_ELEMS // a.shape[1])
        for s in range(0, len(ii), step):
            i_, j_ = ii[s:s + step], jj[s:s + step]
            diff = a[i_] - b[j_]
            v = _rowsq(diff)
            G[i_, j_] = v
            if sym:
                G[j_, i_] = v
    del near
    np.maximum(G, 0, out=G)
    if sym:
        np.fill_diagonal(G, 0)
    return np.sqrt(G, out=G)


class MetricDist:
    """On-demand distances from points under a sklearn metric name.

    Parameters
    ----------
    points : (n, d) array, not copied when C-contiguous (float16 or memmap
        rows are upcast per block).
    metric : sklearn metric name.
    exact : False uses a fast GEMM path for "euclidean"/"cosine" that agrees
        with sklearn up to float32 rounding; True, or any other metric, uses
        sklearn.pairwise_distances in float64.
    dtype : working precision of the fast path (default float32 for
        float16/float32 points, float64 otherwise).
    """

    FAST_METRICS = ("euclidean", "cosine")

    def __init__(self, points: np.ndarray, metric: str = "euclidean",
                 exact: bool = False, dtype=None):
        x = np.asarray(points)
        if not x.flags.c_contiguous:
            x = np.ascontiguousarray(x)
        self.x = x
        self.metric = metric
        self.exact = bool(exact) or metric not in self.FAST_METRICS
        self.dtype = _work_dtype(x.dtype, dtype)

    @property
    def n(self) -> int:
        return self.x.shape[0]

    # --- exact (sklearn) path ---
    def _pd(self, a, b=None) -> np.ndarray:
        from sklearn.metrics import pairwise_distances

        a = a.astype(np.float32) if a.dtype == np.float16 else a
        # the single-argument form zeroes the diagonal exactly
        if b is None:
            return pairwise_distances(a, metric=self.metric).astype(np.float64)
        b = b.astype(np.float32) if b.dtype == np.float16 else b
        return pairwise_distances(a, b, metric=self.metric).astype(np.float64)

    # --- provider API ---
    def row(self, i: int) -> np.ndarray:
        if self.exact:
            r = self._pd(self.x[i:i + 1], self.x)[0]
            r[i] = 0.0
            return r
        wd = self.dtype
        xi = _gather(self.x, slice(i, i + 1), wd)
        cos = self.metric == "cosine"
        if cos:
            _normalize_rows(xi)
            inv = self._inv_norms()
        xi = xi[0]
        out = np.empty(self.n, dtype=wd)
        step = 2 * _ROW_CHUNK
        for a in range(0, self.n, step):
            y = self.x[a:a + step]  # no copy when the storage dtype is wd
            if y.dtype != wd:
                y = y.astype(wd)
            if cos:
                s = y @ xi
                s *= inv[a:a + step]
                s *= -1
                s += 1
                out[a:a + len(y)] = np.clip(s, 0.0, 2.0)
            else:  # direct differences: no cancellation
                y = y - xi
                out[a:a + len(y)] = np.sqrt(_rowsq(y))
        out[i] = 0.0
        return out

    def _inv_norms(self) -> np.ndarray:
        """Return cached inverse L2 row norms (sklearn's zero-norm rule)."""
        inv = getattr(self, "_inv", None)
        if inv is None:
            inv = np.empty(self.n, dtype=self.dtype)
            for a in range(0, self.n, 8 * _ROW_CHUNK):
                y = _gather(self.x, slice(a, a + 8 * _ROW_CHUNK), self.dtype)
                nrm = np.sqrt(_rowsq(y))
                nrm[nrm < 10 * np.finfo(nrm.dtype).eps] = 1.0
                inv[a:a + len(y)] = 1.0 / nrm
            self._inv = inv
        return inv

    def block(self, idx, idx2=None) -> np.ndarray:
        if self.exact:
            if idx2 is None:
                return self._pd(self.x[np.asarray(idx)])
            return self._pd(self.x[np.asarray(idx)], self.x[np.asarray(idx2)])
        a = _gather(self.x, idx, self.dtype)
        b = None if idx2 is None else _gather(self.x, idx2, self.dtype)
        if self.metric == "cosine":
            return _cosine_block(a, b)
        return _euclid_block(a, b)

    def pairs(self, ii, jj) -> np.ndarray:
        ii, jj = np.asarray(ii), np.asarray(jj)
        if self.exact:
            from sklearn.metrics.pairwise import paired_distances

            a, b = self.x[ii], self.x[jj]
            if a.dtype == np.float16:
                a, b = a.astype(np.float32), b.astype(np.float32)
            return paired_distances(a, b, metric=self.metric).astype(np.float64)
        out = np.empty(len(ii), dtype=self.dtype)
        step = max(1, _PAIR_ELEMS // max(self.x.shape[1], 1))
        for s in range(0, len(ii), step):
            a = _gather(self.x, ii[s:s + step], self.dtype)
            b = _gather(self.x, jj[s:s + step], self.dtype)
            if self.metric == "cosine":  # sklearn's paired cosine formula
                a = _normalize_rows(a)
                a -= _normalize_rows(b)
                out[s:s + step] = 0.5 * _rowsq(a)
            else:
                a -= b
                out[s:s + step] = np.sqrt(_rowsq(a))
        return out


class HaversineDist:
    """On-demand great-circle distances (km) from [lat, lon] in degrees.

    Matches `geo.great_circle_rdm`. Attributes: ``latlon`` ((n, 2) degrees),
    ``rad`` (radians) and ``radius`` (km)."""

    def __init__(self, latlon_deg: np.ndarray, radius: float = 6371.0088):
        self.latlon = np.array(latlon_deg, dtype=np.float64)
        self.rad = np.radians(self.latlon)
        self.radius = radius

    @property
    def n(self) -> int:
        return self.rad.shape[0]

    def _hv(self, a, b) -> np.ndarray:
        from sklearn.metrics.pairwise import haversine_distances

        return haversine_distances(a, b) * self.radius

    def row(self, i: int) -> np.ndarray:
        return self._hv(self.rad[i:i + 1], self.rad)[0]

    def block(self, idx, idx2=None) -> np.ndarray:
        idx2 = idx if idx2 is None else idx2
        return self._hv(self.rad[np.asarray(idx)], self.rad[np.asarray(idx2)])

    def pairs(self, ii, jj) -> np.ndarray:
        a, b = self.rad[np.asarray(ii)], self.rad[np.asarray(jj)]
        la1, lo1, la2, lo2 = a[:, 0], a[:, 1], b[:, 0], b[:, 1]
        h = (np.sin((la2 - la1) / 2) ** 2
             + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2)
        return 2 * self.radius * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def as_provider(x) -> "DenseDist | MetricDist | HaversineDist":
    if isinstance(x, (DenseDist, MetricDist, HaversineDist)):
        return x
    return DenseDist(x)


def _row_chunks(n: int):
    step = max(1, int(_CHUNK_ENTRIES // max(n, 1)))
    for a in range(0, n, step):
        yield np.arange(a, min(a + step, n))


# --- global k-NN ---

def _prepare(x: np.ndarray, metric: str, wd) -> tuple[np.ndarray, np.ndarray | None]:
    """Prepare unit rows (cosine) or centred rows and squared norms (euclidean)."""
    n, d = x.shape
    Y = np.empty((n, d), dtype=wd)
    mu = _col_mean(x).astype(wd) if metric == "euclidean" else None
    for a in range(0, n, 8 * _ROW_CHUNK):
        y = Y[a:a + 8 * _ROW_CHUNK]
        y[...] = x[a:a + 8 * _ROW_CHUNK]
        if mu is None:
            _normalize_rows(y)
        else:
            y -= mu
    return Y, (None if mu is None else _rowsq(Y))


def _numpy_knn_fast(x: np.ndarray, k1: int, metric: str, wd,
                    threads: int | None = None) -> np.ndarray:
    """Return sorted (n, k1) smallest distances via chunked GEMM."""
    from concurrent.futures import ThreadPoolExecutor

    n = len(x)
    k1 = min(k1, n)
    Y, sq = _prepare(x, metric, wd)
    step = int(np.clip(_KNN_ENTRIES // max(n, 1), 64, _KNN_MAX_ROWS))
    nt = threads or max(1, min(8, os.cpu_count() or 1))
    sub = 32  # rows per selection task (bounds argpartition's int64 temps)
    out = np.empty((n, k1), dtype=np.float64)

    def select(G, a, s, e):
        g = G[s:e]
        r = np.arange(e - s)
        if metric == "cosine":
            g[r, a + s + r] = np.inf                 # self -> distance 0
            g.partition(n - k1, axis=1)
            top = g[:, n - k1:]
            d = 1.0 - top.astype(np.float64)
            np.clip(d, 0.0, 2.0, out=d)
            return np.sort(d, axis=1)
        g *= -2
        g += sq[None, :]                             # d² − |y_i|²
        g[r, a + s + r] = -np.inf                    # self
        nb = np.argpartition(g, k1 - 1, axis=1)[:, :k1]
        q = Y[a + s:a + e]
        diff = Y[nb] - q[:, None, :]                 # exact recompute
        d = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff).astype(np.float64))
        return np.sort(d, axis=1)

    with ThreadPoolExecutor(nt) as ex:
        for a in range(0, n, step):
            b = min(a + step, n)
            G = Y[a:b] @ Y.T
            parts = list(ex.map(lambda s: select(G, a, s, min(s + sub, b - a)),
                                range(0, b - a, sub)))
            out[a:b] = np.concatenate(parts, axis=0)
            del G
    return out


class _TorchFallback(RuntimeError):
    pass


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _torch_knn_smallest(x: np.ndarray, k1: int, metric: str,
                        chunk: int = 1024, budget_bytes: float | None = None):
    """Return (n, k1) smallest distances in float32 torch, halving `chunk` on OOM."""
    import torch

    cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if cuda else "cpu")
    oom = (torch.OutOfMemoryError,)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    mu = (torch.as_tensor(_col_mean(x), dtype=torch.float32, device=dev)
          if metric == "euclidean" else None)
    try:
        c = int(chunk)
        while True:
            try:
                return _torch_knn_run(torch, x, k1, metric, dev, c, mu,
                                      budget_bytes)
            except oom:
                pass
            if cuda:
                torch.cuda.empty_cache()
            if c <= 64:
                raise _TorchFallback("CUDA out of memory at 64-row chunks")
            c //= 2
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        if cuda:
            torch.cuda.empty_cache()


def _torch_upload(torch, x, a, b, metric, mu, dev):
    n_rows, d = b - a, x.shape[1]
    out = torch.empty((n_rows, d), dtype=torch.float32, device=dev)
    eps = 10 * np.finfo(np.float32).eps
    for s in range(a, b, 8 * _ROW_CHUNK):
        e = min(b, s + 8 * _ROW_CHUNK)
        g = torch.from_numpy(np.array(x[s:e])).to(dev).float()
        if metric == "cosine":
            nrm = torch.linalg.vector_norm(g, dim=1, keepdim=True)
            nrm[nrm < eps] = 1.0
            g.div_(nrm)
        else:
            g.sub_(mu)
        out[s - a:e - a] = g
        del g
    return out


def _torch_knn_run(torch, x, k1, metric, dev, C, mu, budget_bytes):
    n, d = x.shape
    k1 = min(k1, n)
    if dev.type == "cuda":
        # budget up front: some drivers spill to host RAM instead of raising OOM
        free, total = torch.cuda.mem_get_info(dev)
        avail = (free - max(512 * 2**20, 0.08 * total)
                 if budget_bytes is None else budget_bytes)
    else:
        avail = float("inf") if budget_bytes is None else budget_bytes
    euclid = metric == "euclidean"
    # euclidean recompute gathers (rs, k1, d) candidate rows at a time
    rs = max(1, min(C, (1 << 28) // max(4 * k1 * d, 1)))
    fixed = 4 * d * C + (4 * rs * k1 * d if euclid else 0)  # Q upload + gather
    # bytes per resident panel row: row + |y|² + two similarity entries per query row
    per_row = 4 * d + 4 + 8 * C
    P = (n if avail == float("inf")
         else int(min(n, max(avail - fixed, 0) // per_row)))
    if P < max(4 * k1, 1024) and P < n:
        raise torch.OutOfMemoryError("VRAM budget too small for a panel")
    best_s = best_i = None
    if P < n:
        best_s = torch.full((n, k1), -float("inf"), device=dev)
        best_i = torch.zeros((n, k1), dtype=torch.long, device=dev)
    out = np.empty((n, k1), dtype=np.float64)
    for p0 in range(0, n, P):
        p1 = min(n, p0 + P)
        panel = _torch_upload(torch, x, p0, p1, metric, mu, dev)
        psq = (torch.linalg.vector_norm(panel, dim=1).square_()
               if euclid else None)
        kk = min(k1, p1 - p0)
        for q0 in range(0, n, C):
            q1 = min(n, q0 + C)
            Q = (panel[q0:q1] if P == n
                 else _torch_upload(torch, x, q0, q1, metric, mu, dev))
            S = Q @ panel.T                                   # (c, pn)
            if euclid:
                S.mul_(2).sub_(psq[None, :])                  # |q|² − d²
            lo, hi = max(q0, p0), min(q1, p1)
            if lo < hi:
                r = torch.arange(lo, hi, device=dev)
                S[r - q0, r - p0] = float("inf")              # self
            vs, vi = torch.topk(S, kk, dim=1, largest=True, sorted=True)
            del S
            if euclid:  # exact recompute of the candidates: −d²
                for r0 in range(0, q1 - q0, rs):
                    nb = panel[vi[r0:r0 + rs]]                # (rs, kk, d)
                    nb.sub_(Q[r0:r0 + rs, None, :])
                    vs[r0:r0 + rs] = -nb.square_().sum(dim=2)
                    del nb
                vs, order = torch.sort(vs, dim=1, descending=True)
                vi = torch.gather(vi, 1, order)
            if P == n:
                res = vs
            else:
                vi = vi + p0
                cs = torch.cat([best_s[q0:q1], vs], dim=1)
                ci = torch.cat([best_i[q0:q1], vi], dim=1)
                cs, pos = torch.topk(cs, k1, dim=1, largest=True, sorted=True)
                best_s[q0:q1] = cs
                best_i[q0:q1] = torch.gather(ci, 1, pos)
                continue
            out[q0:q1] = _torch_finish(torch, res, metric)
            del Q
        del panel, psq
    if P < n:
        for q0 in range(0, n, 65536):
            out[q0:q0 + 65536] = _torch_finish(torch, best_s[q0:q0 + 65536],
                                               metric)
    return out


def _torch_finish(torch, s, metric) -> np.ndarray:
    """Convert descending scores to ascending float64 distances on the host."""
    if metric == "cosine":
        d = (1.0 - s).clamp_(0.0, 2.0)
    else:
        d = (-s).clamp_(min=0.0).sqrt_()
    return d.cpu().numpy().astype(np.float64)


def global_knn_dists(prov, k1: int, backend: str = "numpy") -> np.ndarray:
    """Return sorted (n, k1) smallest distances per row (self included, = 0).

    backend: "numpy" (exact chunked path; fast float32 GEMM for non-exact
    MetricDists), "torch" (float32 torch for euclidean/cosine MetricDists,
    numpy on persistent CUDA OOM) or "auto" (torch for a fast MetricDist when
    CUDA is available and n > 20 000).
    """
    prov = as_provider(prov)
    fast = (isinstance(prov, MetricDist)
            and prov.metric in MetricDist.FAST_METRICS)
    if fast and backend in ("torch", "auto"):
        use = backend == "torch" or (not prov.exact
                                     and prov.n > _AUTO_TORCH_MIN_N
                                     and _cuda_available())
        if use:
            try:
                return _torch_knn_smallest(prov.x, k1, prov.metric)
            except ImportError:
                pass
            except _TorchFallback as e:
                warnings.warn(f"torch kNN fell back to numpy: {e}",
                              stacklevel=2)
    if fast and not prov.exact:
        return _numpy_knn_fast(prov.x, k1, prov.metric, prov.dtype)
    n = prov.n
    all_idx = np.arange(n)
    out = np.empty((n, k1), dtype=np.float64)
    for rows in _row_chunks(n):
        blk = prov.block(rows, all_idx)
        part = np.partition(blk, k1 - 1, axis=1)[:, :k1]
        out[rows[0]:rows[-1] + 1] = np.sort(part, axis=1)
    return out


def global_dtm_weights(prov, k: int = 8, q: float = 2.0,
                       backend: str = "numpy") -> np.ndarray:
    """Compute DTM weights as `filtration.dtm_weights` would on the full matrix."""
    prov = as_provider(prov)
    k = min(k, prov.n - 1)
    d = global_knn_dists(prov, k + 1, backend=backend)[:, 1:]  # drop self
    return (np.mean(d ** q, axis=1)) ** (1.0 / q)
