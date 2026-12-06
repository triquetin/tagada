"""Fiber-bundle detection for an index-level map p: A -> B between point clouds.

Tests, up to scale, whether p is a locally trivial fiber bundle: scale
calibration and plateau detection (Level 0), Mapper pi_0 tests (Level 1),
fiberwise persistence (Level 2), overlap relative homology (Level 3) and local
rank/orientation (Level 4). See ``docs/method.md`` for the method.
"""

from __future__ import annotations

import threading
import weakref
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from ._dist import as_provider, global_dtm_weights
from ._parallel import pmap, pmap_progress
from .filtration import FiltrationSpec, compute_diagrams


# ------------------------------------------------- scoped Level-1 reuse cache

class _ScopedLRU:
    """Thread-safe LRU active only inside :func:`l1_cache`; weakref-checked."""

    def __init__(self, maxsize: int = 48):
        self.maxsize = maxsize
        self.data: OrderedDict = OrderedDict()
        self.depth = 0
        self.lock = threading.RLock()
        self.hits = self.misses = 0

    def get(self, key):
        if key is None:
            return None
        with self.lock:
            if not self.depth:
                return None
            ent = self.data.get(key[0])
            if ent is None or not all(r() is not None for r in key[1]) or \
                    not all(a() is b() for a, b in zip(ent[0], key[1])):
                if ent is not None:
                    del self.data[key[0]]
                self.misses += 1
                return None
            self.data.move_to_end(key[0])
            self.hits += 1
            return ent[1]

    def put(self, key, value):
        if key is None:
            return
        with self.lock:
            if not self.depth:
                return
            self.data[key[0]] = (key[1], value)
            self.data.move_to_end(key[0])
            while len(self.data) > self.maxsize:
                self.data.popitem(last=False)


_L1_CACHE = _ScopedLRU()


@contextmanager
def l1_cache():
    """Memoize Level-1 work (base covers, per-patch MSTs, base drift) in a scope.

    Cached values are deterministic in their keys, so results are bit-identical
    to uncached calls. Scopes nest; the cache is cleared when the outermost one
    closes. Arrays behind the providers must not be mutated inside a scope."""
    with _L1_CACHE.lock:
        _L1_CACHE.depth += 1
    try:
        yield _L1_CACHE
    finally:
        with _L1_CACHE.lock:
            _L1_CACHE.depth -= 1
            if _L1_CACHE.depth == 0:
                _L1_CACHE.data.clear()


_NOTOKEN = object()


_FP_MEMO: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _token(obj):
    """Cache identity of a provider (coordinate fingerprint or array weakref)."""
    rad = getattr(obj, "rad", None)
    if type(obj).__name__ == "HaversineDist" and isinstance(rad, np.ndarray):
        try:
            fp = _FP_MEMO.get(obj)
            if fp is None or fp[0] is not rad:
                fp = (rad, _fingerprint(rad))
                _FP_MEMO[obj] = fp
        except TypeError:
            fp = (rad, _fingerprint(rad))
        return ("hav", fp[1], getattr(obj, "radius", None))
    base = obj
    for attr in ("dm", "x"):
        a = getattr(obj, attr, None)
        if isinstance(a, np.ndarray):
            base = a
            break
    extra = (type(obj).__name__, str(getattr(obj, "metric", "")),
             getattr(obj, "radius", None), getattr(obj, "exact", None),
             str(getattr(obj, "dtype", "")), getattr(base, "shape", None))
    if isinstance(base, np.ndarray):
        # key on the root buffer + layout, not the view: callers re-wrap the
        # same data in fresh views
        owner = base
        while isinstance(owner.base, np.ndarray):
            owner = owner.base
        try:
            ref = weakref.ref(owner)
        except TypeError:
            return _NOTOKEN
        ident = (id(owner), base.__array_interface__["data"][0],
                 base.shape, base.strides, str(base.dtype))
        return (ident, extra), ref
    try:
        ref = weakref.ref(base)
    except TypeError:
        return _NOTOKEN
    return (id(base), extra), ref


def _fingerprint(w):
    """Content hash of an optional weight array."""
    if w is None:
        return None
    import hashlib

    w = np.ascontiguousarray(w)
    return (w.shape, str(w.dtype),
            hashlib.blake2b(w.view(np.uint8), digest_size=16).hexdigest())


def _cache_key(*parts):
    """(key, weakrefs) from parts; None if no scope is open or untokenizable."""
    if not _L1_CACHE.depth:
        return None
    ident, refs = [], []
    for p in parts:
        if p is _NOTOKEN:
            return None
        if isinstance(p, tuple) and len(p) == 2 and isinstance(p[1], weakref.ref):
            ident.append(p[0])            # a `_token`
            refs.append(p[1])
        elif (isinstance(p, tuple) and len(p) == 2 and isinstance(p[1], tuple)
              and all(isinstance(r, weakref.ref) for r in p[1])):
            ident.append(p[0])            # a nested `_cache_key`
            refs.extend(p[1])
        else:
            ident.append(p)
    return tuple(ident), tuple(refs)


def global_dtm_weights_cached(dA, k=8, q=2.0, backend="auto"):
    """`global_dtm_weights` with its k-NN pass memoized inside :func:`l1_cache`.

    One pass for max(k, 8) neighbours serves every smaller k exactly (the k
    smallest distances are a prefix). Outside a scope it is plain
    `global_dtm_weights`."""
    from ._dist import global_knn_dists

    prov = as_provider(dA)
    kk = min(int(k), prov.n - 1)
    key = _cache_key("knn", _token(prov), str(backend))
    hit = _L1_CACHE.get(key)
    if hit is None or hit.shape[1] < kk + 1:
        if key is None:
            return global_dtm_weights(dA, k=k, q=q, backend=backend)
        k1 = min(max(kk, 8) + 1, prov.n)
        hit = global_knn_dists(prov, k1, backend=backend)
        _L1_CACHE.put(key, hit)
    d = hit[:, 1:kk + 1]                        # drop self
    return (np.mean(d ** q, axis=1)) ** (1.0 / q)


_global_dtm_cached = global_dtm_weights_cached


# --------------------------------------------------------------- Level 0: scales

def base_drift(dA, dB, k: int = 10, max_points: int = 10000, seed: int = 0) -> float:
    """Base-drift slope delta_B: slope of d_A against d_B over mutual k-NN pairs.

    delta_B * rho estimates the spread in A due to base motion within one patch
    (should be << the fiber scale). Above `max_points` it is estimated on a
    random subsample. Accepts matrices or distance providers."""
    provA, provB = as_provider(dA), as_provider(dB)
    seed_eff = int(seed) if provA.n > max_points else None
    key = _cache_key("drift", _token(provA), _token(provB), int(k),
                     int(max_points), seed_eff)
    hit = _L1_CACHE.get(key)
    if hit is not None:
        return hit
    out = _base_drift(provA, provB, k, max_points, seed)
    _L1_CACHE.put(key, out)
    return out


def _base_drift(provA, provB, k, max_points, seed) -> float:
    if provA.n > max_points:
        sub = np.random.default_rng(seed).choice(provA.n, max_points, replace=False)
        dA = provA.block(sub)
    else:
        sub = np.arange(provA.n)
        dA = provA.block(sub)
    n = dA.shape[0]
    k = min(k, n - 1)
    knn = np.argpartition(dA, k, axis=1)[:, : k + 1]
    # mutual k-NN pairs (i < j, j in knn[i], i in knn[j]), lexicographic order
    rows = np.repeat(np.arange(n, dtype=np.int64), knn.shape[1])
    cols = knn.ravel().astype(np.int64)
    fwd = np.unique(rows * n + cols)
    lo = rows < cols
    rev = cols[lo] * n + rows[lo]
    pos = np.minimum(np.searchsorted(fwd, rev), len(fwd) - 1)
    keep = fwd[pos] == rev
    pairs = np.unique(rows[lo][keep] * n + cols[lo][keep])
    if len(pairs) < 3:
        return float("nan")
    ii, jj = pairs // n, pairs % n
    x = np.asarray(provB.pairs(sub[ii], sub[jj]), dtype=np.float64)
    y = dA[ii, jj]
    x = x[y > 0]
    y = y[y > 0]
    if x.size < 3 or np.allclose(x, x[0]):
        return float("nan")
    # least squares through the origin: y ~ slope * x
    slope = float(np.dot(x, y) / max(np.dot(x, x), 1e-30))
    return slope


def knn_radius_km(lat, lon, k: int, sample: int = 5000, seed: int = 0) -> float:
    """Median distance (km) to the k-th nearest base neighbour, on a sample.

    A Voronoi cell of a rho(k)-net holds ~k points, so this turns a
    points-per-patch target into a cover radius."""
    from sklearn.neighbors import BallTree

    pts = np.radians(np.column_stack([np.asarray(lat, float),
                                      np.asarray(lon, float)]))
    tree = BallTree(pts, metric="haversine")
    rng = np.random.default_rng(seed)
    q = pts[rng.choice(len(pts), min(sample, len(pts)), replace=False)]
    d, _ = tree.query(q, k=min(k + 1, len(pts)))
    return float(np.median(d[:, -1]) * 6371.0088)


def calibrate_k_rows(lat, lon, k_min: int, n_rows: int = 3,
                     delta_B: float | None = None, eps_hi: float | None = None,
                     factor: float = 2.0, seed: int = 0) -> list:
    """Plateau-scan rho rows rho(k) for the ladder k = k_min * factor**i.

    Rows above 0.8 * eps_hi / delta_B are dropped (base drift inside a patch
    would exceed the largest fiber scale scanned); at least one row is kept."""
    rows = [knn_radius_km(lat, lon, int(round(k_min * factor ** i)), seed=seed)
            for i in range(n_rows)]
    if (delta_B is not None and eps_hi is not None and np.isfinite(delta_B)
            and delta_B > 0):
        ceil = 0.8 * float(eps_hi) / float(delta_B)
        kept = [r for r in rows if r <= ceil]
        rows = kept or rows[:1]
    return rows


# ------------------------------------------------------------ Level 1: the cover

#: KD-tree acceleration of `HaversineDist` covers (same result; False forces
#: the provider-row reference path).
_COVER_TREE = True
_HALF_PI = 0.5 * np.pi
_GEO_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_GEO_LOCK = threading.Lock()


def _hav_geometry(prov, force: bool = False):
    """Cached (unit vectors, cKDTree, radius) of a HaversineDist, else None."""
    from ._dist import HaversineDist

    if not isinstance(prov, HaversineDist) or not (force or _COVER_TREE):
        return None
    rad = getattr(prov, "rad", None)
    R = getattr(prov, "radius", None)
    if (not isinstance(rad, np.ndarray) or rad.ndim != 2 or rad.shape[1] != 2
            or R is None or len(rad) < 2 or not np.isfinite(rad).all()):
        return None
    with _GEO_LOCK:
        ent = _GEO_CACHE.get(prov)
    if ent is not None and ent[0] is rad:
        return ent[1:]
    from scipy.spatial import cKDTree

    cl = np.cos(rad[:, 0])
    X = np.column_stack([cl * np.cos(rad[:, 1]), cl * np.sin(rad[:, 1]),
                         np.sin(rad[:, 0])])
    tree = cKDTree(X)
    with _GEO_LOCK:
        _GEO_CACHE[prov] = (rad, X, tree, float(R))
    return X, tree, float(R)


def _chord(r, R):
    """Inflated chord radius for great-circle r: KD candidates are a superset."""
    th = np.minimum(np.asarray(r, dtype=float) / R, np.pi)
    return 2.0 * np.sin(0.5 * th) * (1.0 + 1e-9) + 1e-12


class _BlockMax:
    """Blocked argmax in KD-tree leaf order; ties -> smallest original index."""

    def __init__(self, score, perm, bs: int = 512):
        self.perm = perm                       # leaf position -> original index
        self.bs = bs
        self.sp = score[perm].copy()           # score in leaf order
        self.starts = np.arange(0, len(perm), bs)
        self.bmax = np.maximum.reduceat(self.sp, self.starts)

    def update(self, pos, vals):
        """Set score at leaf positions `pos` and refresh their blocks."""
        self.sp[pos] = vals
        blocks = np.unique(pos // self.bs)
        if len(blocks) > len(self.bmax) // 8:
            self.bmax = np.maximum.reduceat(self.sp, self.starts)
        else:
            for b in blocks:
                self.bmax[b] = self.sp[b * self.bs:(b + 1) * self.bs].max()

    def max(self) -> float:
        return float(self.bmax.max())

    def argmax(self) -> int:
        v = self.bmax.max()
        best = None
        for b in np.flatnonzero(self.bmax == v):
            seg = self.sp[b * self.bs:(b + 1) * self.bs]
            cand = int(self.perm[b * self.bs + np.flatnonzero(seg == v)].min())
            best = cand if best is None else min(best, cand)
        return best


def _fps_tree(prov, geo, rho, seed, local_scale):
    """Farthest-point net touching only the ball B(c, max dmin) per center."""
    X, tree, R = geo
    n = prov.n
    rng = np.random.default_rng(seed)
    centers = [int(rng.integers(n))]
    dmin = prov.row(centers[0]).copy()
    ls = local_scale
    perm = np.asarray(tree.indices, dtype=np.int64)
    inv = np.empty(n, dtype=np.int64)
    inv[perm] = np.arange(n)
    BM = _BlockMax(dmin if ls is None else dmin / ls, perm)
    DM = None if ls is None else _BlockMax(dmin, perm)
    thr = rho if ls is None else 1.0
    while BM.max() > thr and len(centers) < n:
        c = BM.argmax()
        centers.append(c)
        M = dmin[c] if ls is None else DM.max()
        if M / R > _HALF_PI:     # huge ball (first centers): the full row
            row = prov.row(c)
            idx = np.flatnonzero(row < dmin)
            dmin[idx] = row[idx]
        else:
            cand = np.asarray(tree.query_ball_point(X[c], float(_chord(M, R))),
                              dtype=np.intp)
            if not len(cand):
                continue
            h = prov.block([c], cand)[0]
            upd = h < dmin[cand]
            idx = cand[upd]
            dmin[idx] = h[upd]
        if len(idx):
            BM.update(inv[idx], dmin[idx] if ls is None else dmin[idx] / ls[idx])
            if DM is not None:
                DM.update(inv[idx], dmin[idx])
    return centers, dmin


def _fps_net(dB, rho: float, seed: int = 0, local_scale=None,
             return_dmin: bool = False):
    """Farthest-point rho-net, or dmin <= local_scale(x) net if that is given."""
    prov = as_provider(dB)
    n = prov.n
    ls = None if local_scale is None else np.asarray(local_scale, dtype=float)
    geo = _hav_geometry(prov)
    if geo is not None:
        centers, dmin = _fps_tree(prov, geo, rho, seed, ls)
        return (centers, dmin) if return_dmin else centers
    rng = np.random.default_rng(seed)
    centers = [int(rng.integers(n))]
    dmin = prov.row(centers[0]).copy()
    if ls is None:
        while dmin.max() > rho and len(centers) < n:
            c = int(np.argmax(dmin))
            centers.append(c)
            np.minimum(dmin, prov.row(c), out=dmin)
    else:
        score = dmin / ls
        while score.max() > 1.0 and len(centers) < n:
            c = int(np.argmax(score))
            centers.append(c)
            np.minimum(dmin, prov.row(c), out=dmin)
            np.divide(dmin, ls, out=score)
    return (centers, dmin) if return_dmin else centers


def _local_radii(prov, k: int) -> np.ndarray:
    """Distance to the k-th nearest other point, floored for duplicate stacks."""
    n = prov.n
    kk = int(min(max(k, 1) + 1, n))
    geo = _hav_geometry(prov, force=True)
    if geo is not None:
        X, tree, R = geo
        d, _ = tree.query(X, k=kk, workers=-1)
        d = d.reshape(n, -1)[:, -1]
        r = 2.0 * R * np.arcsin(np.clip(0.5 * d, 0.0, 1.0))
    else:
        from ._dist import global_knn_dists

        r = global_knn_dists(prov, kk)[:, -1]
    pos = r[r > 0]
    floor = 1e-6 * (float(np.median(pos)) if pos.size else 1.0)
    return np.maximum(r, floor)


def _center_spacing(prov, centers) -> float:
    """Median distance from a center to its nearest other center."""
    centers = np.asarray(centers, dtype=np.int64)
    if len(centers) < 2:
        return float("nan")
    geo = _hav_geometry(prov, force=True)
    if geo is not None:
        X, _, R = geo
        from scipy.spatial import cKDTree

        d, _ = cKDTree(X[centers]).query(X[centers], k=2)
        return float(np.median(2.0 * R * np.arcsin(np.clip(0.5 * d[:, 1], 0, 1))))
    nn = np.empty(len(centers))
    step = max(1, int(2e7 // len(centers)))
    for a in range(0, len(centers), step):
        blk = np.array(prov.block(centers[a:a + step], centers), dtype=float)
        blk[np.arange(len(blk)), np.arange(a, a + len(blk))] = np.inf
        nn[a:a + len(blk)] = blk.min(axis=1)
    return float(np.median(nn))


def _ball_patches(prov, centers, radii) -> list:
    """Patch i = points within radii[i] of center i."""
    radii = np.broadcast_to(np.asarray(radii, dtype=float), (len(centers),))
    geo = _hav_geometry(prov)
    if geo is None:
        return [np.where(prov.row(c) <= r)[0] for c, r in zip(centers, radii)]
    X, tree, R = geo
    out = [None] * len(centers)
    near = [t for t in range(len(centers)) if radii[t] / R <= _HALF_PI]
    for t in range(len(centers)):
        if radii[t] / R > _HALF_PI:
            out[t] = np.where(prov.row(centers[t]) <= radii[t])[0]
    if near:
        cs = np.asarray(centers, dtype=np.int64)[near]
        lists = tree.query_ball_point(X[cs], _chord(radii[near], R), workers=-1)
        for t, c, lst in zip(near, cs, lists):
            cand = np.sort(np.asarray(lst, dtype=np.intp))
            h = prov.block([int(c)], cand)[0]
            out[t] = cand[h <= radii[t]]
    return out


def _voronoi_patches(prov, centers, collar, dmin=None) -> list:
    """Collared Voronoi cells: x in patch i iff d(x, c_i) <= dmin(x) + collar."""
    if dmin is None:
        dmin = np.full(prov.n, np.inf)
        for c in centers:
            np.minimum(dmin, prov.row(c), out=dmin)
    scalar = np.ndim(collar) == 0
    collars = np.broadcast_to(np.asarray(collar, dtype=float), (len(centers),))
    geo = _hav_geometry(prov)
    if geo is None:
        if scalar:
            thr = dmin + collar
            return [np.where(prov.row(c) <= thr)[0] for c in centers]
        return [np.where(prov.row(c) <= dmin + cl)[0]
                for c, cl in zip(centers, collars)]
    X, tree, R = geo
    dmax = float(dmin.max())
    thr = dmin + collar if scalar else None
    out = [None] * len(centers)
    rq = dmax + collars
    near = [t for t in range(len(centers)) if rq[t] / R <= _HALF_PI]
    for t in range(len(centers)):
        if rq[t] / R > _HALF_PI:
            th = thr if scalar else dmin + collars[t]
            out[t] = np.where(prov.row(centers[t]) <= th)[0]
    if near:
        cs = np.asarray(centers, dtype=np.int64)[near]
        lists = tree.query_ball_point(X[cs], _chord(rq[near], R), workers=-1)
        for t, c, lst in zip(near, cs, lists):
            cand = np.sort(np.asarray(lst, dtype=np.intp))
            h = prov.block([int(c)], cand)[0]
            th = thr[cand] if scalar else dmin[cand] + collars[t]
            out[t] = cand[h <= th]
    return out


def _overlap_counts(patches, alive=None) -> dict:
    """Reference {(i, j): |P_i & P_j|}, i < j; see `_sparse_overlaps`."""
    from collections import Counter
    from itertools import combinations

    ids = [i for i in range(len(patches))
           if (alive is None or alive[i]) and len(patches[i])]
    if not ids:
        return {}
    pid = np.concatenate([np.full(len(patches[i]), i) for i in ids])
    pt = np.concatenate([patches[i] for i in ids])
    order = np.argsort(pt, kind="stable")
    pt, pid = pt[order], pid[order]
    bounds = np.flatnonzero(np.diff(pt)) + 1
    counts: Counter = Counter()
    for grp in np.split(pid, bounds):
        if len(grp) > 1:
            g = sorted(int(x) for x in grp)
            counts.update(combinations(g, 2))
    return dict(counts)


def _sparse_overlaps(patches) -> dict:
    """Overlapping pairs I < J with counts, from the sparse incidence product."""
    from scipy.sparse import csr_matrix, triu

    C = len(patches)
    lens = np.fromiter((len(p) for p in patches), dtype=np.int64, count=C)
    e = np.empty(0, dtype=np.int64)
    if C == 0 or lens.sum() == 0:
        return {"I": e, "J": e, "cnt": e, "pmin": e, "Mt": None}
    idx = np.concatenate([np.asarray(p, dtype=np.int64).ravel()
                          for p in patches])
    indptr = np.zeros(C + 1, dtype=np.int64)
    np.cumsum(lens, out=indptr[1:])
    Mt = csr_matrix((np.ones(len(idx), dtype=np.int32), idx, indptr),
                    shape=(C, int(idx.max()) + 1))
    G = triu(Mt @ Mt.T, k=1, format="coo")
    keep = G.data > 0
    return {"I": G.row[keep].astype(np.int64), "J": G.col[keep].astype(np.int64),
            "cnt": G.data[keep].astype(np.int64),
            "pmin": np.full(int(keep.sum()), -1, dtype=np.int64), "Mt": Mt}


def _pair_pmin(t: dict, sel: np.ndarray) -> np.ndarray:
    """Memoized smallest shared point of pairs `sel` (fixes nerve edge order)."""
    pm = t["pmin"]
    need = sel[pm[sel] < 0]
    if len(need):
        Mt = t["Mt"]
        rl = np.diff(Mt.indptr)
        cost = np.cumsum(rl[t["I"][need]])
        lo = 0
        while lo < len(need):
            base = cost[lo - 1] if lo else 0
            hi = max(int(np.searchsorted(cost, base + 2e7, side="right")), lo + 1)
            ch = need[lo:hi]
            P = Mt[t["I"][ch]].multiply(Mt[t["J"][ch]]).tocsr()
            P.eliminate_zeros()
            pm[ch] = np.minimum.reduceat(P.indices, P.indptr[:-1])
            lo = hi
    return pm[sel]


@dataclass
class BaseCover:
    """Cover of B by patches around a farthest-point rho-net.

    kind="ball": balls of radius gain*rho (Ball Mapper); kind="voronoi":
    Voronoi cells with a collar of width (gain-1)*rho. With ``k`` the net is
    density-normalized (~k points per cell). Nested patches are merged (a
    strong collapse of the nerve). ``patches[i]`` holds global point indices.
    """

    rho: float
    gain: float = 2.0
    min_patch_size: int = 50
    centers: list = field(default_factory=list)
    patches: list = field(default_factory=list)
    kind: str = "ball"
    n_collapsed: int = 0
    k: int | None = None
    center_radius: list | None = None

    @classmethod
    def fit(cls, dB, rho: float, gain: float | None = None,
            min_patch_size: int = 50, seed: int = 0, kind: str = "ball",
            collapse_nested: bool = True,
            nested_theta: float = 0.9, k: int | None = None) -> "BaseCover":
        """Build the cover; `k` gives ~k points per cell (`rho` is then ignored)."""
        prov = as_provider(dB)
        if gain is None:
            gain = 2.0 if kind == "ball" else 1.5
        if kind not in ("ball", "voronoi"):
            raise ValueError(f"unknown cover kind {kind!r}")
        key = _cache_key("cover", _token(prov),
                         None if k is not None else float(rho), float(gain),
                         int(min_patch_size), int(seed), kind,
                         bool(collapse_nested), float(nested_theta),
                         None if k is None else int(k))
        hit = _L1_CACHE.get(key)
        if hit is not None:
            return hit._copy()
        ls = None if k is None else _local_radii(prov, int(k))
        centers, dmin = _fps_net(prov, rho, seed=seed, local_scale=ls,
                                 return_dmin=True)
        centers = list(centers)
        scale = rho if ls is None else ls[np.asarray(centers, dtype=np.int64)]
        if kind == "ball":
            patches = _ball_patches(prov, centers, gain * scale)
        else:
            patches = _voronoi_patches(prov, centers, (gain - 1.0) * scale,
                                       dmin=dmin)
        if ls is None:
            cover = cls(rho=rho, gain=gain, min_patch_size=min_patch_size,
                        centers=centers, patches=patches, kind=kind)
        else:
            cover = cls(rho=_center_spacing(prov, centers), gain=gain,
                        min_patch_size=min_patch_size, centers=centers,
                        patches=patches, kind=kind, k=int(k),
                        center_radius=[float(x) for x in scale])
        if collapse_nested:
            cover.collapse_nested(nested_theta)
        _L1_CACHE.put(key, cover._copy())
        return cover

    def _copy(self) -> "BaseCover":
        """Shallow copy with fresh lists (cache hits must not alias)."""
        import copy

        c = copy.copy(self)
        c.centers = list(self.centers)
        c.patches = list(self.patches)
        if self.center_radius is not None:
            c.center_radius = list(self.center_radius)
        return c

    @property
    def collar(self) -> float:
        """Typical collar width (voronoi) or 0 (balls); see `collars`."""
        return (self.gain - 1.0) * self.rho if self.kind == "voronoi" else 0.0

    @property
    def collars(self) -> np.ndarray:
        """Per-center collar widths ((gain-1)*r_K(center) for k-covers)."""
        if self.kind != "voronoi":
            return np.zeros(len(self.centers))
        if self.center_radius is not None:
            return (self.gain - 1.0) * np.asarray(self.center_radius, dtype=float)
        return np.full(len(self.centers), (self.gain - 1.0) * self.rho)

    def _pair_table(self) -> dict:
        """Sparse overlap table, memoized while the patch arrays are unchanged."""
        t = self.__dict__.get("_ov_table")
        if (t is not None and len(t["refs"]) == len(self.patches)
                and all(a is b for a, b in zip(t["refs"], self.patches))):
            return t
        t = _sparse_overlaps(self.patches)
        t["refs"] = list(self.patches)
        self.__dict__["_ov_table"] = t
        return t

    def collapse_nested(self, theta: float = 0.9) -> int:
        """Merge each patch with >= theta of its points inside a larger one.

        A dominated nerve vertex, so merging is a strong collapse (homotopy type
        preserved). Returns the number of patches removed (see `n_collapsed`)."""
        removed = 0
        while True:
            sizes = np.array([len(p) for p in self.patches], dtype=np.int64)
            t = self._pair_table()
            pa, pb, cnt = t["I"], t["J"], t["cnt"]
            first = sizes[pa] <= sizes[pb]
            small = np.where(first, pa, pb)
            big = np.where(first, pb, pa)
            ss = sizes[small]
            ok = (ss > 0) & (cnt >= theta * ss)
            cand = list(zip(ss[ok].tolist(), small[ok].tolist(),
                            big[ok].tolist()))
            if not cand:
                break
            dead = set()
            for _, small, big in sorted(cand):
                if small in dead or big in dead:
                    continue
                self.patches[big] = np.union1d(self.patches[big],
                                               self.patches[small])
                dead.add(small)
            keep = [k for k in range(len(self.patches)) if k not in dead]
            self.patches = [self.patches[k] for k in keep]
            self.centers = [self.centers[k] for k in keep]
            if self.center_radius is not None:
                self.center_radius = [self.center_radius[k] for k in keep]
            removed += len(dead)
        self.n_collapsed += removed
        return removed

    @property
    def sizes(self) -> np.ndarray:
        return np.array([len(p) for p in self.patches])

    @property
    def valid(self) -> np.ndarray:
        """Patch indices with enough points to be trustworthy."""
        return np.where(self.sizes >= self.min_patch_size)[0]

    def nerve(self, min_overlap: int):
        """Nerve on :attr:`valid` patches: edge (i, j) if they share >= min_overlap.

        Edges are inserted in first-shared-point order, so adjacency order (and
        networkx traversals) are deterministic."""
        import networkx as nx

        g = nx.Graph()
        valid = set(int(v) for v in self.valid)
        g.add_nodes_from(valid)
        t = self._pair_table()
        if not len(t["I"]) or not valid:
            return g
        isv = np.zeros(len(self.patches), dtype=bool)
        isv[np.fromiter(valid, dtype=np.int64, count=len(valid))] = True
        pa, pb, cnt = t["I"], t["J"], t["cnt"]
        sel = np.flatnonzero(isv[pa] & isv[pb] & (cnt >= min_overlap))
        if len(sel):
            pm = _pair_pmin(t, sel)
            sel = sel[np.lexsort((pb[sel], pa[sel], pm))]
            g.add_edges_from((int(pa[s]), int(pb[s]), {"overlap": int(cnt[s])})
                             for s in sel)
        return g


# --------------------------------------------------------- Level 1: pi0 clusters

def pi0_clusters(dm_sub: np.ndarray, eps: float, min_size: int = 1,
                 weights: np.ndarray | None = None) -> list[np.ndarray]:
    """Clusters (local indices, size >= min_size) of pi_0(Rips_eps) on a patch.

    With global DTM `weights`: weighted-Rips sublevel graph, vertex i at w_i,
    edge (i, j) at max(w_i, w_j, (d + w_i + w_j)/2); points with w_i > eps are
    dropped. Reference form of :func:`_patch_mst` + :func:`_patch_sweep`."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    if weights is None:
        adj = (dm_sub <= eps)
    else:
        w = np.asarray(weights, dtype=float)
        active = w <= eps
        vals = np.maximum(np.maximum(w[:, None], w[None, :]),
                          0.5 * (dm_sub + w[:, None] + w[None, :]))
        adj = (vals <= eps) & active[:, None] & active[None, :]
    np.fill_diagonal(adj, False)
    n_comp, labels = connected_components(csr_matrix(adj), directed=False)
    clusters = [np.where(labels == c)[0] for c in range(n_comp)]
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        clusters = [c for c in clusters if (w[c] <= eps).all()]
    return [c for c in clusters if len(c) >= min_size]


# MST form of pi0_clusters: the eps-graph's components are those of any
# minimum spanning forest restricted to edges <= eps, so one Prim pass and one
# union-find sweep answer every eps exactly. Edge values reproduce the
# reference's float expression f_ij = max(max(w_i, w_j), 0.5*((d_ij + w_i) + w_j)),
# symmetrized as fmin(f_ij, f_ji), and thresholds keep the reference dtype so
# every comparison matches. Weighted: f_ij >= max(w_i, w_j), so inactive points
# stay singletons and are dropped.

def _k_edge_values(d, w, weighted):
    """numba kernel, in place: d[i, j] = d[j, i] = fmin(f_ij, f_ji)."""
    n = d.shape[0]
    T = 64
    for bi in range(0, n, T):
        ie = min(bi + T, n)
        for bj in range(bi, n, T):
            je = min(bj + T, n)
            for i in range(bi, ie):
                j0 = bj
                if bj == bi:
                    j0 = i + 1
                for j in range(j0, je):
                    a = d[i, j]
                    b = d[j, i]
                    if weighted:
                        wi = w[i]
                        wj = w[j]
                        if wi != wi or wj != wj:
                            m = np.nan
                        elif wi >= wj:
                            m = wi
                        else:
                            m = wj
                        ha = 0.5 * ((a + wi) + wj)
                        hb = 0.5 * ((b + wj) + wi)
                        if m != m or ha != ha:
                            fa = np.nan
                        elif m >= ha:
                            fa = m
                        else:
                            fa = ha
                        if m != m or hb != hb:
                            fb = np.nan
                        elif m >= hb:
                            fb = m
                        else:
                            fb = hb
                    else:
                        fa = a
                        fb = b
                    if fa != fa:
                        g = fb
                    elif fb != fb:
                        g = fa
                    elif fa <= fb:
                        g = fa
                    else:
                        g = fb
                    d[i, j] = g
                    d[j, i] = g


def _k_prim(g):
    """numba kernel: dense Prim forest edges (u, v, value); NaN/inf never join."""
    n = g.shape[0]
    m = n - 1 if n > 0 else 0
    eu = np.empty(m, dtype=np.int64)
    ev = np.empty(m, dtype=np.int64)
    ew = np.empty(m, dtype=np.float64)
    ne = 0
    if n < 2:
        return eu[:0], ev[:0], ew[:0]
    key = np.full(n, np.inf)
    par = np.full(n, -1, dtype=np.int64)
    rem = np.arange(n)
    rem[0] = n - 1
    nrem = n - 1
    u = 0
    while nrem > 0:
        best = -1
        bk = np.inf
        for p in range(nrem):
            v = rem[p]
            x = g[u, v]
            if x < key[v]:
                key[v] = x
                par[v] = u
            if best < 0 or key[v] < bk:
                best = p
                bk = key[v]
        v = rem[best]
        if par[v] >= 0:
            eu[ne] = par[v]
            ev[ne] = v
            ew[ne] = key[v]
            ne += 1
        nrem -= 1
        rem[best] = rem[nrem]
        u = v
    return eu[:ne], ev[:ne], ew[:ne]


def _k_sweep(n, eu, ev, ks, act, use_act, min_size):
    """numba kernel: union-find sweep emitting kept components per threshold."""
    T = ks.shape[0]
    parent = np.arange(n)
    flat = np.empty(T * n, dtype=np.int64)
    csz = np.empty(T * n, dtype=np.int64)
    ncl = np.zeros(T, dtype=np.int64)
    rootlab = np.empty(n, dtype=np.int64)
    lab = np.empty(n, dtype=np.int64)
    size = np.empty(n, dtype=np.int64)
    bad = np.empty(n, dtype=np.bool_)
    pos = np.empty(n, dtype=np.int64)
    done = 0
    fpos = 0
    cpos = 0
    for t in range(T):
        k = ks[t]
        while done < k:
            a = eu[done]
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            b = ev[done]
            while parent[b] != b:
                parent[b] = parent[parent[b]]
                b = parent[b]
            if a < b:
                parent[b] = a
            elif b < a:
                parent[a] = b
            done += 1
        for i in range(n):
            rootlab[i] = -1
        nc = 0
        for i in range(n):
            r = i
            while parent[r] != r:
                parent[r] = parent[parent[r]]
                r = parent[r]
            lb = rootlab[r]
            if lb < 0:
                lb = nc
                rootlab[r] = lb
                size[lb] = 0
                bad[lb] = False
                nc += 1
            lab[i] = lb
            size[lb] += 1
            if use_act and not act[t, i]:
                bad[lb] = True
        off = fpos
        for lb in range(nc):
            if size[lb] >= min_size and not bad[lb]:
                pos[lb] = off
                off += size[lb]
                csz[cpos] = size[lb]
                cpos += 1
                ncl[t] += 1
            else:
                pos[lb] = -1
        for i in range(n):
            lb = lab[i]
            if pos[lb] >= 0:
                flat[pos[lb]] = i
                pos[lb] += 1
        fpos = off
    return flat[:fpos], csz[:cpos], ncl


#: Compile the MST kernels with numba when available; False forces the
#: numpy/scipy fallback (identical results).
_USE_NUMBA = True
_NB = None
_NB_LOCK = threading.Lock()
_NO_W = np.empty(0, dtype=np.float64)
_NO_ACT = np.zeros((1, 1), dtype=np.bool_)


def _nb():
    global _NB
    if not _USE_NUMBA:
        return None
    if _NB is None:
        with _NB_LOCK:
            if _NB is None:
                try:
                    import numba

                    jit = numba.njit(cache=True, nogil=True)
                    _NB = (jit(_k_edge_values), jit(_k_prim), jit(_k_sweep))
                except Exception:  # pragma: no cover - numba unavailable
                    _NB = False
    return _NB or None


def _np_prim(g):
    """numpy fallback of `_k_prim` (same edge set semantics)."""
    n = g.shape[0]
    eu, ev, ew = [], [], []
    if n < 2:
        return (np.empty(0, np.int64), np.empty(0, np.int64),
                np.empty(0, np.float64))
    key = np.full(n, np.inf)
    par = np.full(n, -1, dtype=np.int64)
    out = np.ones(n, dtype=bool)
    out[0] = False
    u = 0
    for _ in range(n - 1):
        row = g[u].astype(np.float64)
        upd = out & (row < key)
        key[upd] = row[upd]
        par[upd] = u
        cand = np.flatnonzero(out)
        v = int(cand[np.argmin(key[cand])])
        if par[v] >= 0:
            eu.append(par[v])
            ev.append(v)
            ew.append(key[v])
        out[v] = False
        u = v
    return (np.asarray(eu, dtype=np.int64), np.asarray(ev, dtype=np.int64),
            np.asarray(ew, dtype=np.float64))


def _own(a, dtype, overwrite: bool):
    if (overwrite and a.dtype == dtype and a.flags.c_contiguous
            and a.flags.writeable):
        return a
    return np.array(a, dtype=dtype, order="C")


def _patch_mst(sub, w=None, overwrite: bool = False):
    """Sorted MST edges (eu, ev, ew) of a patch; `overwrite` may destroy `sub`."""
    sub = np.asarray(sub)
    n = sub.shape[0]
    if w is not None:
        w = np.asarray(w, dtype=float)
        dt = np.dtype(np.float64)
    else:
        dt = sub.dtype if sub.dtype in (np.float32, np.float64) else np.dtype(np.float64)
    nb = _nb()
    if nb is not None and n >= 2:
        g = _own(sub, dt, overwrite)
        nb[0](g, _NO_W if w is None else w, w is not None)
        eu, ev, ew = nb[1](g)
    elif n >= 2:
        if w is None:
            f = sub
        else:
            f = np.maximum(np.maximum(w[:, None], w[None, :]),
                           0.5 * (sub + w[:, None] + w[None, :]))
        eu, ev, ew = _np_prim(np.fmin(f, f.T))
    else:
        eu = ev = np.empty(0, dtype=np.int64)
        ew = np.empty(0, dtype=np.float64)
    ew = ew.astype(dt)
    order = np.argsort(ew, kind="stable")
    return eu[order], ev[order], ew[order]


def _patch_sweep(n: int, edges, epss, min_size, w=None) -> list:
    """`pi0_clusters` at every eps in `epss`, from a patch's sorted MST edges."""
    eu, ev, ew = edges
    T = len(epss)
    if T == 0:
        return []
    ks = np.array([np.count_nonzero(ew <= e) for e in epss], dtype=np.int64)
    if w is not None:
        w = np.asarray(w, dtype=float)
        act = np.array([w <= e for e in epss], dtype=bool).reshape(T, n)
    else:
        act = None
    ms = int(np.ceil(min_size)) if min_size is not None else 1
    order = np.argsort(ks, kind="stable")
    out: list = [None] * T
    nb = _nb()
    if nb is not None:
        flat, csz, ncl = nb[2](n, eu, ev, ks[order],
                               _NO_ACT if act is None else act[order],
                               act is not None, ms)
        ci = fo = 0
        for tp, t in enumerate(order):
            parts = []
            for s in csz[ci:ci + ncl[tp]]:
                parts.append(flat[fo:fo + s])
                fo += s
            ci += ncl[tp]
            out[t] = parts
        return out
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    for t in order:
        k = int(ks[t])
        A = csr_matrix((np.ones(k, dtype=bool), (eu[:k], ev[:k])), shape=(n, n))
        nc, lab = connected_components(A, directed=False)
        size = np.bincount(lab, minlength=nc)
        keep = size >= ms
        if act is not None:
            keep &= np.bincount(lab, weights=(~act[t]).astype(float),
                                minlength=nc) == 0
        mem = np.flatnonzero(keep[lab])
        mem = mem[np.argsort(lab[mem], kind="stable")]
        sizes = size[keep]
        out[t] = (np.split(mem, np.cumsum(sizes)[:-1]) if len(sizes) else [])
    return out


def _cap_indices(gi: np.ndarray, cap: int | None, seed: int, patch_id: int):
    """Seeded subsample of a patch, deterministic per patch id across cells."""
    if cap and len(gi) > cap:
        rng = np.random.default_rng(1_000_003 * (seed + 1) + int(patch_id))
        return np.sort(rng.choice(gi, cap, replace=False))
    return gi


class MapperFiberGraph:
    """Mapper graph of p with the base cover as lens (tests T1a, T1b, T1c).

    Vertices are (patch, pi_0 cluster) with their global point indices; edges
    link clusters of overlapping patches that share points."""

    def __init__(self, dA, cover: BaseCover, eps: float,
                 min_cluster_size: int = 1,
                 gweights: np.ndarray | None = None,
                 l1_max_patch: int | None = 4000, seed: int = 0,
                 progress=None, n_jobs: int = 1):
        """Cluster every valid patch at scale `eps`.

        `l1_max_patch` caps each patch with a seeded per-patch subsample (bounds
        the dense block; None = exact). `gweights` are global DTM weights.
        `n_jobs != 1` runs the patches in threads (identical clusters)."""
        prov = as_provider(dA)
        self.cover = cover
        self.eps = eps
        self.min_cluster_size = min_cluster_size
        self.l1_max_patch = l1_max_patch
        # clusters[i] : list of global-index arrays for patch i (valid patches)
        self.clusters: dict[int, list[np.ndarray]] = {}
        if n_jobs != 1:
            per_eps, ctx = _l1_row(prov, cover, [eps], min_cluster_size,
                                   gweights, l1_max_patch, seed, n_jobs=n_jobs,
                                   progress=progress)
            self.clusters = per_eps[0]
            self._row_ctx = ctx
            return
        for k, i in enumerate(cover.valid):
            if progress:
                progress(k + 1, len(cover.valid))
            gi = _cap_indices(cover.patches[i], l1_max_patch, seed, i)
            w_gi = None if gweights is None else gweights[gi]
            edges = _patch_mst(prov.block(gi), w_gi, overwrite=True)
            loc = _patch_sweep(len(gi), edges, [eps], min_cluster_size, w_gi)[0]
            self.clusters[int(i)] = [gi[c] for c in loc]

    @classmethod
    def from_clusters(cls, cover: BaseCover, eps: float, clusters: dict,
                      min_cluster_size: int = 1):
        """Assemble a mapper from precomputed per-patch clusters."""
        self = cls.__new__(cls)
        self.cover = cover
        self.eps = eps
        self.min_cluster_size = min_cluster_size
        self.l1_max_patch = None
        self.clusters = clusters
        return self

    # -- T1a ------------------------------------------------------------------
    def cluster_counts(self) -> dict[int, int]:
        return {i: len(cs) for i, cs in self.clusters.items()}

    # -- T1b ------------------------------------------------------------------
    def _sorted_members(self, i):
        """(sorted points, cluster index) of patch i, memoized per clusters list."""
        cache = self.__dict__.setdefault("_member_cache", {})
        cl = self.clusters[i]
        ent = cache.get(i)
        if ent is not None and ent[0] is cl:
            return ent[1], ent[2]
        if cl:
            pts = np.concatenate([np.asarray(c).ravel() for c in cl])
            lab = np.repeat(np.arange(len(cl), dtype=np.int64),
                            [len(c) for c in cl])
            o = np.argsort(pts, kind="stable")
            pts, lab = pts[o], lab[o]
        else:
            pts = lab = np.empty(0, dtype=np.int64)
        cache[i] = (cl, pts, lab)
        return pts, lab

    def _row_labels(self, i):
        """Cluster label (-1 = none) per point of a row-built patch sample."""
        ctx = self.__dict__.get("_row_ctx")
        if ctx is None or i not in ctx["gi"]:
            return None
        cache = self.__dict__.setdefault("_label_cache", {})
        cl = self.clusters[i]
        ent = cache.get(i)
        if ent is not None and ent[0] is cl:
            return ent[1]
        gi = ctx["gi"][i]
        lab = np.full(len(gi), -1, dtype=np.int64)
        for c, arr in enumerate(cl):
            pos = np.minimum(np.searchsorted(gi, arr), max(len(gi) - 1, 0))
            if len(arr) and (not len(gi) or not np.array_equal(gi[pos], arr)):
                lab = None
                break
            lab[pos] = c
        cache[i] = (cl, lab)
        return lab

    def _cluster_pairs(self, i, j):
        """Sorted distinct (ci, cj) cluster pairs linked by a shared point."""
        e = np.empty(0, dtype=np.int64)
        nb = max(len(self.clusters[j]), 1)
        la_i, la_j = self._row_labels(i), self._row_labels(j)
        if la_i is not None and la_j is not None:
            ctx = self._row_ctx
            sh = ctx["shared"].get((i, j))
            if sh is None:
                _, pa, pb = np.intersect1d(ctx["gi"][i], ctx["gi"][j],
                                           assume_unique=True,
                                           return_indices=True)
                sh = (pa.astype(np.int32), pb.astype(np.int32))
                ctx["shared"][(i, j)] = sh
                ctx["shared"][(j, i)] = (sh[1], sh[0])
            a, b = la_i[sh[0]], la_j[sh[1]]
            ok = (a >= 0) & (b >= 0)
            if not ok.any():
                return e, e
            key = np.unique(a[ok] * nb + b[ok])
            return key // nb, key % nb
        pi_, li = self._sorted_members(i)
        pj, lj = self._sorted_members(j)
        if not len(pi_) or not len(pj):
            return e, e
        pos = np.searchsorted(pj, pi_)
        pos_c = np.minimum(pos, len(pj) - 1)
        hit = pj[pos_c] == pi_
        if not hit.any():
            return e, e
        key = np.unique(li[hit] * nb + lj[pos_c[hit]])
        return key // nb, key % nb

    def _match_edge_ref(self, i: int, j: int):
        """REFERENCE `_match_edge` (per-point dicts and sets)."""
        ci_of = {}
        for ci, arr in enumerate(self.clusters[i]):
            for x in arr:
                ci_of[x] = ci
        cj_of = {}
        for cj, arr in enumerate(self.clusters[j]):
            for x in arr:
                cj_of[x] = cj
        shared = set(ci_of) & set(cj_of)
        pairs = {(ci_of[x], cj_of[x]) for x in shared}
        i_to_j: dict[int, set] = {}
        j_to_i: dict[int, set] = {}
        for a, b in pairs:
            i_to_j.setdefault(a, set()).add(b)
            j_to_i.setdefault(b, set()).add(a)
        split = any(len(v) > 1 for v in i_to_j.values())   # one i-cluster -> many j
        merge = any(len(v) > 1 for v in j_to_i.values())   # many i -> one j-cluster
        matching = {a: next(iter(b)) for a, b in i_to_j.items()}
        kind = "split" if split else "merge" if merge else "ok"
        return matching, (split or merge), kind

    def _match_edge(self, i: int, j: int):
        """Cluster matching across edge (i, j): (ci -> cj, violation, kind)."""
        ua, ub = self._cluster_pairs(i, j)
        # split edge: only the reference reproduces its set-order matching
        if len(ua) > 1 and bool(np.any(ua[1:] == ua[:-1])):
            return self._match_edge_ref(i, j)
        merge = len(ub) > 1 and len(np.unique(ub)) < len(ub)
        matching = {int(a): int(b) for a, b in zip(ua, ub)}
        return matching, bool(merge), ("merge" if merge else "ok")

    def covering_defects(self, nerve) -> list[dict]:
        """T1b per nerve edge: bijection of clusters across the overlap."""
        out = []
        for i, j in nerve.edges():
            matching, viol, kind = self._match_edge(i, j)
            out.append({"edge": (i, j), "violation": viol, "kind": kind,
                        "n_i": len(self.clusters[i]), "n_j": len(self.clusters[j]),
                        "matching": matching})
        return out

    # -- T1c ------------------------------------------------------------------
    def pi0_monodromy(self, nerve, matchings: dict | None = None) -> list[dict]:
        """T1c: compose T1b matchings around a nerve cycle basis, per loop.

        Each loop yields a permutation of pi_0(F); non-identity is genuine
        covering monodromy (structure, not failure). `matchings` may supply
        precomputed {(a, b): (matching, violation, kind)}."""
        import networkx as nx

        memo = dict(matchings) if matchings else {}
        results = []
        for cycle in nx.cycle_basis(nerve):
            perm = None
            ok = True
            loop = cycle + [cycle[0]]
            for a, b in zip(loop[:-1], loop[1:]):
                if nerve.has_edge(a, b):
                    r = memo.get((a, b))
                    if r is None:
                        rv = memo.get((b, a))
                        if rv is not None and rv[2] == "ok":
                            # bijective edge read backwards: its inverse
                            # equals _match_edge(a, b)
                            r = ({v: k for k, v in rv[0].items()}, False, "ok")
                        else:
                            r = self._match_edge(a, b)
                        memo[(a, b)] = r
                    m, viol, _ = r
                else:
                    ok = False
                    break
                perm = m if perm is None else {k: m.get(v) for k, v in perm.items()}
            if ok and perm:
                is_id = all(k == v for k, v in perm.items())
                results.append({"cycle": cycle, "permutation": perm,
                                "identity": is_id})
        return results

    def _pi0_match_count(self, i: int, j: int) -> tuple[int, int, int]:
        """(maximum component matching size, n_i, n_j) across overlap (i, j)."""
        ua, ub = self._cluster_pairs(i, j)
        n1, n2 = len(self.clusters[i]), len(self.clusters[j])
        if not len(ua):
            return 0, n1, n2
        if len(np.unique(ua)) == len(ua) and len(np.unique(ub)) == len(ub):
            return len(ua), n1, n2
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import maximum_bipartite_matching

        B = csr_matrix((np.ones(len(ua), dtype=np.int8), (ua, ub)),
                       shape=(n1, n2))
        n = int((maximum_bipartite_matching(B, perm_type="column") >= 0).sum())
        return n, n1, n2

    def pi0_jaccard(self, i: int, j: int) -> float:
        """Component-level Jaccard index n_matched / (n_i + n_j - n_matched)."""
        n, n1, n2 = self._pi0_match_count(i, j)
        denom = n1 + n2 - n
        return float(n / denom) if denom > 0 else float("nan")

    def pi0_overlap_coeff(self, i: int, j: int) -> float:
        """Overlap coefficient n_matched / min(n_i, n_j).

        Unlike Jaccard it ignores a component-count gap, isolating genuine
        mismatch from the appearance of new components."""
        n, n1, n2 = self._pi0_match_count(i, j)
        denom = min(n1, n2)
        return float(n / denom) if denom > 0 else float("nan")

    # -- graph export ---------------------------------------------------------
    def to_networkx(self):
        import networkx as nx

        g = nx.Graph()
        node_id = {}
        for i, cs in self.clusters.items():
            for k, arr in enumerate(cs):
                nid = (i, k)
                node_id[nid] = arr
                g.add_node(nid, patch=i, cluster=k, size=len(arr))
        keys = list(self.clusters)
        for a, b in combinations(keys, 2):
            for ka, aa in enumerate(self.clusters[a]):
                sa = set(aa.tolist())
                for kb, bb in enumerate(self.clusters[b]):
                    ov = len(sa & set(bb.tolist()))
                    if ov > 0:
                        g.add_edge((a, ka), (b, kb), weight=ov)
        return g


# --------------------------------------------------- Level 2: fiberwise homology

def _diag_coords(dg, dim, log: bool):
    d = dg.finite(dim)
    if d.size == 0:
        return np.empty((0, 2))
    return np.log(np.clip(d, 1e-9, None)) if log else d


def _multi_bottleneck(dgA, dgB, dims, log: bool) -> float:
    """Sum of per-degree bottleneck distances (log mode skips H0: births at 0)."""
    import gudhi

    return float(sum(gudhi.bottleneck_distance(_diag_coords(dgA, q, log and q >= 1),
                                               _diag_coords(dgB, q, log and q >= 1))
                     for q in dims))


def _l2_diagram(dA, gi, l2_backend, spec, gweights, m, seed):
    """(diagram of a patch on a random m-point subsample, coverage radius)."""
    prov = as_provider(dA)
    rng = np.random.default_rng(seed)
    if m and len(gi) > m:
        g2 = gi[rng.choice(len(gi), size=m, replace=False)]
        delta = float(prov.block(gi, g2).min(axis=1).max())
    else:
        g2, delta = gi, 0.0
    dm = prov.block(g2)
    if l2_backend == "dtm-net":
        dg = compute_diagrams(dm, spec, weights=gweights[g2])
    elif l2_backend == "sparse":
        dg = compute_diagrams(dm, spec.with_(kind="sparse"))
    elif l2_backend == "dtm-dense":
        dg = compute_diagrams(dm, spec.with_(kind="dtm"))
    else:
        raise ValueError(f"unknown l2_backend {l2_backend!r}")
    # reused by the noise floor when floor_reuse_base=True
    dg.sample_idx = g2
    return dg, delta


def _patch_floor(dA, gi, base, l2_backend, spec, gweights, m, dims, log,
                 n_boot, seed, reuse_base=False):
    """Noise floor: mean distance between disjoint m-subsample diagrams."""
    rng = np.random.default_rng(seed)
    k = min(2 * m, len(gi)) if m else len(gi)
    spreads = []
    b_idx = getattr(base, "sample_idx", None) if reuse_base else None
    if b_idx is not None and m and len(gi) - len(b_idx) >= len(b_idx):
        rest = np.setdiff1d(gi, b_idx)
        for _ in range(max(n_boot, 2) // 2):
            fresh = rest[rng.choice(len(rest), size=len(b_idx), replace=False)]
            d2, _ = _l2_diagram(dA, fresh, l2_backend, spec, gweights, None, 0)
            spreads.append(_multi_bottleneck(base, d2, dims, log))
        return float(np.mean(spreads))
    for _ in range(max(n_boot, 2) // 2):
        both = gi[rng.choice(len(gi), size=k, replace=False)]
        d1, _ = _l2_diagram(dA, both[: k // 2], l2_backend, spec, gweights, None, 0)
        d2, _ = _l2_diagram(dA, both[k // 2:], l2_backend, spec, gweights, None, 0)
        spreads.append(_multi_bottleneck(d1, d2, dims, log))
    return float(np.mean(spreads))


def common_patch_size(cover: BaseCover, cap: int | None) -> int:
    """Common Level-2 subsample size m: half the 25th-percentile patch size.

    Halving lets the noise floor compare two disjoint m-subsets of a patch;
    the lower quartile (not the minimum) keeps one tiny patch from costing
    every patch its power. Capped by `cap`."""
    sizes = [len(cover.patches[i]) for i in cover.valid]
    m = int(0.5 * np.quantile(sizes, 0.25)) if sizes else 0
    if cap:
        m = min(m, cap)
    return max(m, 3)


def fiberwise_diagrams(dA: np.ndarray, cover: BaseCover, spec: FiltrationSpec,
                       n_jobs: int = 1, l2_backend: str = "dtm-net",
                       gweights: np.ndarray | None = None,
                       m: int | None = None, seed: int = 0, frac: float = 0.8,
                       progress=None):
    """Persistence diagram of each valid patch on a random m-point subsample.

    Patches too small to host two disjoint m-subsets are skipped.
    Returns (diagrams, coverage radii deltas, skipped ids)."""
    ids, skipped = [], []
    for i in cover.valid:
        (ids if m is None or len(cover.patches[i]) >= 2 * m
         else skipped).append(int(i))
    out = pmap_progress(n_jobs, _l2_diagram,
                        [(dA, cover.patches[i], l2_backend, spec, gweights, m,
                          seed + i) for i in ids],
                        cb=((lambda k, n: progress(f"diagram {k}/{n}"))
                            if progress else None))
    diags = {i: dg for i, (dg, _) in zip(ids, out)}
    deltas = {i: d for i, (_, d) in zip(ids, out)}
    return diags, deltas, skipped


def level2_stats(dA, cover, diags, spec, q_max: int,
                 n_boot: int = 10, seed: int = 0,
                 n_jobs: int = 1, l2_backend: str = "dtm-net",
                 gweights: np.ndarray | None = None, m: int | None = None,
                 deltas: dict | None = None,
                 floor_reuse_base: bool = False) -> dict:
    """Level 2: s2 = T2a / T2b (max distance to the medoid diagram / noise floor).

    Sparse backends compare in log scale, net backends in linear scale (delta
    reported). `floor_reuse_base` pairs each floor draw with the patch's own
    diagram: half the diagrams, but a correlated estimator."""
    log = l2_backend == "sparse"
    dims = tuple(range(q_max + 1))
    ids = list(diags)
    if len(ids) < 2:
        return {"s2": float("nan"), "inter": float("nan"), "floor": float("nan"),
                "medoid": None, "dist_to_medoid": {}, "ids": ids}
    from .homology import pairwise_bottleneck

    n_dg = len(ids)
    D = pairwise_bottleneck(diags, ids, dims, log, n_jobs)
    medoid = int(np.argmin(D.sum(axis=1)))
    dist_to_medoid = {ids[a]: float(D[a, medoid]) for a in range(n_dg)}
    inter = float(max(dist_to_medoid.values()))

    floors = pmap(n_jobs, _patch_floor,
                  [(dA, cover.patches[i], diags[i], l2_backend, spec, gweights, m,
                    dims, log, n_boot, seed + k, floor_reuse_base)
                   for k, i in enumerate(ids)])
    floor = float(np.mean(floors)) if floors else float("nan")
    s2 = inter / floor if floor and floor > 0 else (float("inf") if inter > 0 else 0.0)
    deltas = deltas or {}
    return {"s2": float(s2), "inter": inter, "floor": floor,
            "medoid": ids[medoid], "dist_to_medoid": dist_to_medoid,
            "dist_matrix": D, "ids": ids, "backend": l2_backend, "m": m,
            "floor_reuse_base": bool(floor_reuse_base),
            "net_delta": {i: float(deltas.get(i, 0.0)) for i in ids},
            "net_delta_max": float(max(deltas.values())) if deltas else 0.0}


# ---------------------------------------------- Level 3: overlap inclusion maps

def _reduced_relative_betti(sub_dm: np.ndarray, overlap_local, eps: float,
                            q_max: int) -> list[int]:
    """Reduced Betti numbers of H_q(K_i, K_ij), q = 0..q_max+1 (mapping cone)."""
    import gudhi

    n = sub_dm.shape[0]
    # apex at distance 0 from the overlap, out of range elsewhere: its
    # simplices are exactly the cone over K_ij
    aug = np.full((n + 1, n + 1), 3.0 * eps + 1.0)
    aug[:n, :n] = sub_dm
    aug[n, n] = 0.0
    ov = np.asarray(list(overlap_local), dtype=int)
    aug[n, ov] = 0.0
    aug[ov, n] = 0.0
    st = gudhi.RipsComplex(distance_matrix=aug, max_edge_length=eps
                           ).create_simplex_tree(max_dimension=q_max + 2)
    st.compute_persistence(persistence_dim_max=True)
    betti = list(st.betti_numbers())
    if betti:
        betti[0] -= 1  # reduced H0
    while len(betti) < q_max + 2:
        betti.append(0)
    return [int(b) for b in betti[: q_max + 2]]


def _rips_size_estimate(n: int, p: float, dim: int) -> float:
    """Erdos-Renyi Rips size estimate (underestimates clustered graphs)."""
    from math import comb

    return float(sum(comb(n, k + 1) * p ** comb(k + 1, 2) for k in range(dim + 1)))


def _mc_size_estimate(adj: np.ndarray, n_target: int, dim: int, rng,
                      samples: int = 4000) -> float:
    """Monte-Carlo Rips size estimate from clique fractions of random subsets."""
    from math import comb

    npb = adj.shape[0]
    est = float(n_target)
    for k in range(1, dim + 1):
        idx = rng.integers(0, npb, size=(samples, k + 1))
        ok = np.all(adj[idx[:, :, None], idx[:, None, :]], axis=(1, 2))
        est += comb(n_target, k + 1) * float(ok.mean())
    return est


def _fps_net_local(sub_dm: np.ndarray, cap: int, seed: int):
    """Farthest-point net of <= cap points: (local indices, net radius)."""
    n = sub_dm.shape[0]
    if n <= cap:
        return np.arange(n), 0.0
    rng = np.random.default_rng(seed)
    idx = [int(rng.integers(n))]
    dmin = sub_dm[idx[0]].copy()
    for _ in range(cap - 1):
        nxt = int(np.argmax(dmin))
        idx.append(nxt)
        np.minimum(dmin, sub_dm[nxt], out=dmin)
    return np.array(idx), float(dmin.max())


def _edge_defect(dA, i, j, gi0, gj0, overlap, eps_star, q_max, cap, seed,
                 simplex_budget=150_000, n_min=16):
    """Level-3 test of one edge for method="legacy" (subsampled Rips cones)."""
    from math import comb

    prov = as_provider(dA)
    rng = np.random.default_rng(seed)
    union = np.union1d(gi0, gj0)
    probe = union if len(union) <= 400 else rng.choice(union, 400, replace=False)
    dsub = prov.block(probe)
    iu = np.triu_indices(len(probe), 1)
    p = float((dsub[iu] <= eps_star).mean()) if len(probe) > 1 else 0.0

    # Monte-Carlo clique fractions (Erdos-Renyi underestimates clustered graphs)
    adj = dsub <= eps_star
    fracs = []
    for k in range(1, q_max + 3):
        idx = rng.integers(0, len(probe), size=(4000, k + 1))
        fracs.append(float(np.all(adj[idx[:, :, None], idx[:, None, :]],
                                  axis=(1, 2)).mean()))

    def size_est(n):
        return n + sum(comb(n, k + 2) * f for k, f in enumerate(fracs))

    n_eff = min(cap, max(len(gi0), len(gj0)))
    while n_eff > n_min and size_est(n_eff) > simplex_budget:
        n_eff = int(n_eff * 0.8)
    if size_est(n_eff) > simplex_budget:
        return {"edge": (int(i), int(j)), "rel_betti_i": None, "rel_betti_j": None,
                "defect": 0, "n_overlap": int(len(overlap)), "n_eff": int(n_eff),
                "edge_density": p, "skipped": True}

    # the same overlap subset on both sides keeps the inclusions simplicial;
    # thinning opens gaps read as spurious relative classes, so keep it whole
    # when it fits, else an FPS net
    o_cap = max(int(0.75 * n_eff), 1)
    if len(overlap) <= o_cap:
        o_keep = overlap
    else:
        loc, _ = _fps_net_local(prov.block(overlap), o_cap, seed)
        o_keep = overlap[loc]

    def build(g0):
        own = np.setdiff1d(g0, overlap)
        n_fill = max(n_eff - len(o_keep), 0)
        fill = (own if len(own) <= n_fill
                else rng.choice(own, size=n_fill, replace=False))
        return np.sort(np.concatenate([o_keep, fill]))

    gi, gj = build(gi0), build(gj0)
    pos_i = {int(v): k for k, v in enumerate(gi)}
    pos_j = {int(v): k for k, v in enumerate(gj)}
    oi = [pos_i[int(v)] for v in o_keep]
    oj = [pos_j[int(v)] for v in o_keep]
    rb_i = _reduced_relative_betti(prov.block(gi), oi, eps_star, q_max)
    rb_j = _reduced_relative_betti(prov.block(gj), oj, eps_star, q_max)
    return {"edge": (int(i), int(j)), "rel_betti_i": rb_i, "rel_betti_j": rb_j,
            "defect": int(sum(rb_i) + sum(rb_j)), "n_overlap": int(len(overlap)),
            "n_eff": int(n_eff), "edge_density": round(p, 4), "skipped": False}


def level3_stats(dA: np.ndarray, cover: BaseCover, nerve, eps_star: float,
                 q_max: int, l3_max_patch: int = 1500, seed: int = 0,
                 n_jobs: int = 1, simplex_budget: int = 150_000,
                 method: str = "flat", max_edges: int | None = None) -> dict:
    """Level 3: mapping-cone relative homology of both inclusions of each edge.

    s3 = number of nerve edges with a nonzero relative Betti number; `s3_whole`
    counts whole-patch edges only. method="flat" uses edge-collapsed cones
    (:func:`tagada.homology.edge_defect_flat`), "legacy" subsampled Rips."""
    from .homology import L3_MAX_EDGES, edge_defect_flat

    if method not in ("flat", "legacy"):
        raise ValueError(f"unknown L3 method {method!r}")
    max_edges = L3_MAX_EDGES if max_edges is None else int(max_edges)
    budget = max_edges if method == "flat" else simplex_budget
    args = []
    for k, (i, j) in enumerate(nerve.edges()):
        gi0, gj0 = cover.patches[i], cover.patches[j]
        overlap = np.intersect1d(gi0, gj0)
        args.append((dA, i, j, gi0, gj0, overlap, eps_star, q_max, l3_max_patch,
                     seed + k, budget))
    edges = pmap(n_jobs, edge_defect_flat if method == "flat" else _edge_defect,
                 args)
    tested = [e for e in edges if not e.get("skipped")]
    defect_edges = sum(1 for e in tested if e["defect"])
    return {"s3": int(defect_edges),
            "total_defect": int(sum(e["defect"] for e in tested)),
            "n_tested": len(tested), "simplex_budget": int(simplex_budget),
            "method": method, "max_edges": int(max_edges),
            # subsampled cones can manufacture relative classes
            "n_whole": sum(1 for e in tested if e.get("whole")),
            "s3_whole": sum(1 for e in tested if e.get("whole") and e["defect"]),
            "n_subsampled": sum(1 for e in tested if not e.get("whole")),
            "n_skipped_dense": len(edges) - len(tested), "edges": edges}


# ------------------------------------ Level 4 (optional): rank + orientation

def _patch_frame(points: np.ndarray, k: int):
    """Top-k PCA frame (columns) of centered patch points, plus singular values."""
    x = points - points.mean(0)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    kk = min(k, vt.shape[0])
    return vt[:kk].T, s


def level4_stats(points_A: np.ndarray, cover: BaseCover, nerve, fiber_dim: int,
                 var_ratio: float = 0.9) -> dict:
    """Level 4: local PCA rank per patch and orientation monodromy (sign of det
    of the composed frame transitions around each nerve cycle)."""
    import networkx as nx

    ranks = {}
    for i in cover.valid:
        pts = points_A[cover.patches[i]]
        _, s = _patch_frame(pts, fiber_dim)
        var = np.cumsum(s ** 2) / max(np.sum(s ** 2), 1e-30)
        ranks[int(i)] = int(np.searchsorted(var, var_ratio) + 1)

    def transition_sign(i, j):
        shared = np.intersect1d(cover.patches[i], cover.patches[j])
        if len(shared) < fiber_dim + 1:
            return 1
        Vi = _patch_frame(points_A[shared], fiber_dim)[0]
        Vj = _patch_frame(points_A[shared], fiber_dim)[0]
        # aligned via the same shared points; sign of det of the change of frame
        d = np.linalg.det(Vi.T @ Vj)
        return -1 if d < 0 else 1

    orientation = []
    for cycle in nx.cycle_basis(nerve):
        loop = cycle + [cycle[0]]
        sign = 1
        for a, b in zip(loop[:-1], loop[1:]):
            if nerve.has_edge(a, b):
                sign *= transition_sign(a, b)
        orientation.append({"cycle": cycle, "sign": int(sign)})
    rank_vals = list(ranks.values())
    return {"ranks": ranks, "constant_rank": len(set(rank_vals)) <= 1,
            "orientation": orientation,
            "orientation_reversing": [o for o in orientation if o["sign"] < 0]}


def _mode(vals):
    if not vals:
        return None
    u, c = np.unique(vals, return_counts=True)
    return int(u[np.argmax(c)])


# ------------------------------------------------------------------- result

@dataclass
class FiberBundleResult:
    """All levels for one (rho, eps) cell, with a scale-indexed verdict.

    s1 = variance of the per-patch pi_0 counts + number of T1b violations;
    s1_local = median neighbour pi_0 count gap + T1b violation rate; s2, s3 are
    the Level-2 and Level-3 statistics (see `level2`, `level3`)."""

    rho: float
    eps: float
    gain: float
    q_max: int
    eps_star: float
    delta_B: float
    n_patches: int
    n_valid: int
    cover: BaseCover
    nerve: object
    mapper: MapperFiberGraph
    counts: dict
    covering: list
    monodromy: list
    s1: float
    s1_local: float = 0.0
    min_overlap: int = 0
    level2: dict | None = None
    level3: dict | None = None
    level4: dict | None = None
    diags: dict | None = None
    links: dict | None = None   # link evidence (tagada.fibergraph.link_summary)

    @property
    def l1_pass(self) -> bool:
        counts = list(self.counts.values())
        const = len(set(counts)) <= 1 and len(counts) > 0
        no_viol = not any(e["violation"] for e in self.covering)
        return bool(const and no_viol)

    #: inter-patch fiber-diagram spread may exceed the intra-patch bootstrap
    #: floor by this factor and still pass (absorbs bootstrap noise).
    L2_TOL: float = 1.5

    @property
    def l2_pass(self) -> bool | None:
        return None if self.level2 is None else bool(self.level2["s2"] <= self.L2_TOL)

    @property
    def l3_pass(self) -> bool | None:
        return None if self.level3 is None else bool(self.level3["s3"] == 0)

    @property
    def has_pi0_monodromy(self) -> bool:
        return any(not m["identity"] for m in self.monodromy)

    def verdict(self) -> str:
        """Decision-table reading of the levels for this cell."""
        if not self.l1_pass:
            return ("L1 FAIL - Reeb-type singularity: fiber components merge/split; "
                    "not a bundle at this scale (offending patches carry the "
                    "critical values).")
        if self.l2_pass is False:
            return ("L1 pass, L2 FAIL - components persist but fiber homotopy type "
                    "drifts (degenerating fibers): at best a stratified fibration.")
        if self.l3_pass is False:
            return ("L1,L2 pass, L3 FAIL - fibers abstractly alike but gluing not "
                    "invertible; suspect scale artefacts (re-check plateau) then a "
                    "genuine failure of local triviality.")
        levels = "L1" + ("+L2" if self.l2_pass else "") + ("+L3" if self.l3_pass else "")
        mono = " with pi0-monodromy (nontrivial covering)" if self.has_pi0_monodromy else ""
        return (f"no obstruction found at (rho={self.rho:.3g}, eps={self.eps:.3g}) "
                f"[{levels}]{mono}. Scale-indexed - not a proof of bundle-ness.")

    def summary(self) -> dict:
        return {
            "rho": self.rho, "eps": self.eps, "gain": self.gain, "q_max": self.q_max,
            "delta_B": self.delta_B, "n_patches": self.n_patches, "n_valid": self.n_valid,
            "n_nerve_edges": self.nerve.number_of_edges(),
            "min_overlap": self.min_overlap,
            "cover": getattr(self.cover, "kind", "ball"),
            "n_collapsed": int(getattr(self.cover, "n_collapsed", 0)),
            "fiber_components": _mode(list(self.counts.values())),
            "pi0_hist": self._pi0_hist(),
            "s1": self.s1, "s1_local": self.s1_local, "l1_pass": self.l1_pass,
            "s2": None if self.level2 is None else self.level2["s2"], "l2_pass": self.l2_pass,
            "s3": None if self.level3 is None else self.level3["s3"], "l3_pass": self.l3_pass,
            "pi0_monodromy": self.has_pi0_monodromy,
            # link evidence: shared points alone are tautological when a
            # component lives in the overlap band
            "links": (self.links or {}).get("links"),
            "supported_links": (self.links or {}).get("supported_links"),
            "median_min_exclusive": (self.links or {}).get(
                "median_min_exclusive"),
            "monodromy_sheets": (self.links or {}).get("monodromy_sheets"),
            "monodromy_sheets_all": (self.links or {}).get(
                "monodromy_sheets_all"),
            "breaking_components": (self.links or {}).get(
                "breaking_components"),
            "constant_rank": None if self.level4 is None else self.level4["constant_rank"],
            "orientation_reversing": None if self.level4 is None
            else len(self.level4["orientation_reversing"]) > 0,
            "verdict": self.verdict(),
        }

    def _pi0_hist(self) -> dict:
        """Fraction of patches per pi_0 count (the mode hides minority regions)."""
        from collections import Counter

        cnt = Counter(self.counts.values())
        tot = sum(cnt.values())
        return ({int(k): round(v / tot, 4) for k, v in sorted(cnt.items())}
                if tot else {})

    def plot_nerve(self, **kw):
        from . import viz

        return viz.plot_fiber_nerve(self, **kw)

    def plot_patch_diagram_mds(self, **kw):
        from . import viz

        return viz.plot_patch_diagram_mds(self, **kw)


# --------------------------------------------------------------- orchestration

def _l1_assemble(cover, mapper, rho, eps, gain, q_max, eps_star, delta,
                 min_patch_size, min_overlap=None) -> "FiberBundleResult":
    """Level-1 result (nerve, T1a-T1c, s1, s1_local) from a built mapper."""
    counts = mapper.cluster_counts()
    if min_overlap is None:
        # an overlap must sample every fiber component (~10 points each)
        min_overlap = max(min_patch_size // 5,
                          10 * (_mode(list(counts.values())) or 1))
    nerve = cover.nerve(min_overlap)
    covering = mapper.covering_defects(nerve)
    # T1c reuses the T1b matchings
    monodromy = mapper.pi0_monodromy(
        nerve, matchings={e["edge"]: (e["matching"], e["violation"], e["kind"])
                          for e in covering})
    s1 = float(np.var(list(counts.values())) if counts else np.nan) + \
        sum(1 for e in covering if e["violation"])
    # s1_local (plateau search): the median ignores regional seams (a
    # minority of patches) and a rate, not a count, is comparable across rho
    n_edges = nerve.number_of_edges()
    viol_rate = (sum(1 for e in covering if e["violation"]) / n_edges
                 if n_edges else 0.0)
    disc = [float(np.mean([abs(counts[i] - counts.get(j, counts[i]))
                           for j in nerve.neighbors(i)]))
            for i in nerve.nodes()
            if i in counts and any(True for _ in nerve.neighbors(i))]
    s1_local = (float(np.median(disc)) if disc else 0.0) + viol_rate
    return FiberBundleResult(
        rho=rho, eps=eps, gain=gain, q_max=q_max, eps_star=eps_star,
        delta_B=delta, n_patches=len(cover.centers),
        n_valid=len(cover.valid), cover=cover, nerve=nerve, mapper=mapper,
        counts=counts, covering=covering, monodromy=monodromy, s1=float(s1),
        s1_local=float(s1_local), min_overlap=int(min_overlap))


# ------------------------------------------- Level 1: per-row patch machinery

#: patches below this size are batched several per task (per-call overhead
#: dominates small patches); a batch holds ~_BATCH_POINTS capped points.
_SMALL_PATCH = 500
_BATCH_POINTS = 4000


def _row_task(dA, items, epss, mcs):
    """[(MST edges, global clusters per eps)] for a batch of patches."""
    prov = as_provider(dA)
    out = []
    for gi, w_gi, edges in items:
        if edges is None:
            edges = _patch_mst(prov.block(gi), w_gi, overwrite=True)
        per_eps = _patch_sweep(len(gi), edges, epss, mcs, w_gi)
        out.append((edges, [[gi[c] for c in loc] for loc in per_eps]))
    return out


def _row_patch(dA, gi, epss, min_cluster_size, w_gi):
    """Global clusters of one patch at every eps of a rho-row."""
    return _row_task(dA, [(gi, w_gi, None)], epss, min_cluster_size)[0][1]


def _batches(sizes):
    """Index groups: large patches alone, small ones packed to ~_BATCH_POINTS."""
    out, cur, tot = [], [], 0
    for k, m in enumerate(sizes):
        if m >= _SMALL_PATCH:
            if cur:
                out.append(cur)
                cur, tot = [], 0
            out.append([k])
            continue
        cur.append(k)
        tot += m
        if tot >= _BATCH_POINTS:
            out.append(cur)
            cur, tot = [], 0
    if cur:
        out.append(cur)
    return out


def _l1_row(dA, cover, epss, mcs, l1_weights=None, l1_max_patch=4000, seed=0,
            n_jobs=1, prefer="threads", progress=None, cover_key=None):
    """([{patch: clusters} per eps], row context) for every valid patch."""
    dA = as_provider(dA)
    valid = [int(i) for i in cover.valid]
    gis = [_cap_indices(cover.patches[i], l1_max_patch, seed, i) for i in valid]
    wgis = [None if l1_weights is None else l1_weights[gi] for gi in gis]
    ekey = (None if cover_key is None else
            _cache_key("edges", cover_key, _token(dA),
                       None if not l1_max_patch else int(l1_max_patch),
                       _fingerprint(l1_weights), int(seed)))
    cached = _L1_CACHE.get(ekey)
    if cached is not None and len(cached) != len(valid):
        cached = None
    items = [(gi, w, None if cached is None else cached[p])
             for p, (gi, w) in enumerate(zip(gis, wgis))]
    groups = _batches([len(gi) for gi in gis])
    n_done = np.cumsum([len(g) for g in groups])

    def cb(k, n):
        if progress:
            progress(int(n_done[k - 1]), len(valid))

    pref = None if prefer in (None, "processes", "loky") else prefer
    res = pmap_progress(n_jobs, _row_task,
                        [(dA, [items[p] for p in g], epss, mcs) for g in groups],
                        cb, prefer=pref)
    flat = [r for part in res for r in part]
    if cached is None:
        _L1_CACHE.put(ekey, [e for e, _ in flat])
    ctx = {"gi": dict(zip(valid, gis)), "shared": {}}
    return [{i: flat[p][1][b] for p, i in enumerate(valid)}
            for b in range(len(epss))], ctx


def _row_mapper(cover, eps, clusters, mcs, ctx):
    """Mapper of one row cell; `ctx` shares eps-independent sample overlaps."""
    mapper = MapperFiberGraph.from_clusters(cover, eps, clusters, mcs)
    mapper._row_ctx = ctx
    return mapper


def _cover_key(dB, rho, gain, min_patch_size, seed, kind):
    """The cache key `BaseCover.fit` uses for these arguments and defaults."""
    if gain is None:
        gain = 2.0 if kind == "ball" else 1.5
    return _cache_key("cover", _token(as_provider(dB)), float(rho), float(gain),
                      int(min_patch_size), int(seed), kind, True, 0.9, None)


def fiber_bundle_test(dA, dB, points_A, rho, eps, gain=None, q_max=1,
                      eps_star=None, min_patch_size=50, min_overlap=None,
                      min_cluster_size=None, levels=(1, 2, 3), level4_fiber_dim=None,
                      n_boot=10, l2_backend="dtm-net", l2_max_patch=250,
                      l3_max_patch=1500, l3_budget=150_000, seed=0,
                      l3_method="flat", l3_max_edges=None,
                      floor_reuse_base=False,
                      n_jobs=1, knn_backend="auto",
                      l1_weights: np.ndarray | None = None,
                      l1_max_patch: int | None = 4000,
                      cover_kind: str = "ball",
                      delta_B: float | None = None,
                      link_evidence: bool = True) -> FiberBundleResult:
    """Run the fiber-bundle `levels` for one (rho, eps) cell.

    `dA`/`dB` are matrices or distance providers. `delta_B` is a precomputed
    :func:`base_drift` (NaN when only `s1_local` is needed). See
    :meth:`tagada.compare.ComparePointClouds.fiber_bundle_test`."""
    dA, dB = as_provider(dA), as_provider(dB)
    eps_star = eps if eps_star is None else eps_star
    delta = base_drift(dA, dB, seed=seed) if delta_B is None else float(delta_B)
    cover = BaseCover.fit(dB, rho, gain=gain, min_patch_size=min_patch_size,
                          seed=seed, kind=cover_kind)
    gain = cover.gain
    if min_cluster_size is None:
        min_cluster_size = max(min_patch_size // 10, 3)
    per_eps, ctx = _l1_row(dA, cover, [eps], min_cluster_size, l1_weights,
                           l1_max_patch, seed, n_jobs=n_jobs,
                           cover_key=_cover_key(dB, rho, gain, min_patch_size,
                                                seed, cover_kind))
    mapper = _row_mapper(cover, eps, per_eps[0], min_cluster_size, ctx)
    mapper.l1_max_patch = l1_max_patch
    res = _l1_assemble(cover, mapper, rho, eps, gain, q_max, eps_star, delta,
                       min_patch_size, min_overlap)
    if link_evidence:
        from .fibergraph import build_mapper_graph, link_summary

        res.links = link_summary(build_mapper_graph(res.mapper, res.nerve),
                                 res.mapper, res.nerve)

    if 2 in levels:
        spec = FiltrationSpec(max_dim=q_max, dtm_k=min(8, min_cluster_size))
        # DTM weights are global on A: per-patch DTM breaks comparability
        gweights = (global_dtm_weights_cached(dA, spec.dtm_k, spec.dtm_q,
                                              knn_backend)
                    if l2_backend == "dtm-net" else None)
        m = common_patch_size(cover, l2_max_patch)
        res.diags, deltas, skipped = fiberwise_diagrams(
            dA, cover, spec, n_jobs=n_jobs, l2_backend=l2_backend,
            gweights=gweights, m=m, seed=seed)
        res.level2 = level2_stats(
            dA, cover, res.diags, spec, q_max, n_boot=n_boot, seed=seed,
            n_jobs=n_jobs, l2_backend=l2_backend, gweights=gweights,
            m=m, deltas=deltas, floor_reuse_base=floor_reuse_base)
        res.level2["skipped_small"] = skipped
    if 3 in levels:
        res.level3 = level3_stats(dA, cover, res.nerve, eps_star, q_max,
                                  l3_max_patch=l3_max_patch, seed=seed,
                                  n_jobs=n_jobs, simplex_budget=l3_budget,
                                  method=l3_method, max_edges=l3_max_edges)
    if 4 in levels and points_A is not None:
        res.level4 = level4_stats(points_A, cover, res.nerve,
                                  level4_fiber_dim or max(q_max, 1))
    return res


def _pi0_tv(h1: dict, h2: dict) -> float:
    """Total variation between two pi0 count histograms ({count: fraction})."""
    keys = set(h1) | set(h2)
    return 0.5 * sum(abs(h1.get(k, 0.0) - h2.get(k, 0.0)) for k in keys)


def detect_plateau(scan: dict, rescan=None, n_reseeds: int = 3,
                   frac_cells: float | None = None, tau: float | None = None,
                   tau_hist: float | None = None,
                   max_invalid_frac: float = 0.5, n_jobs: int = 1) -> dict:
    """Automatic plateau detection on a (rho, eps) scan.

    Masks degenerate cells, links neighbours whose pi_0 histograms agree and
    whose s1_local differ by at most the reseed noise tau (`rescan(rho, eps,
    seed)`, else `tau`), and returns the most interior cell of the largest
    component with a 2x2 block. "best" is None when no plateau exists; then
    "best_effort_cell" is a non-robust fallback."""
    from math import ceil

    rhos, epss = scan["rhos"], scan["epss"]
    # prefer s1_local; fall back to s1 for scans without it
    S1 = scan.get("s1_local")
    stat = "s1_local"
    if S1 is None or not np.isfinite(S1).any():
        S1, stat = scan["s1"], "s1"
    A, B = len(rhos), len(epss)
    cells = scan["cells"]

    # -- 1. degeneracy mask (True = excluded); only unmasked cells are reseeded
    mask = np.zeros((A, B), dtype=bool)
    reasons = np.full((A, B), "", dtype=object)
    for a in range(A):
        merged = True
        for b in range(B - 1, -1, -1):  # walk from the largest eps down
            c = cells[(a, b)]
            merged = merged and (c["fiber_components"] == 1)
            if merged:
                mask[a, b] = True
                reasons[a, b] = "merge-degenerate"
            if c["fiber_components"] == 0:
                # below the weighted entry scale: empty cells look stable
                mask[a, b] = True
                reasons[a, b] = (reasons[a, b] + "+empty").lstrip("+")
            if np.isfinite(c.get("delta_B", np.nan)) and \
                    c["delta_B"] * rhos[a] >= epss[b]:
                mask[a, b] = True
                reasons[a, b] = (reasons[a, b] + "+H-scale").lstrip("+")
            if c["n_valid"] < (1 - max_invalid_frac) * c["n_patches"]:
                mask[a, b] = True
                reasons[a, b] = (reasons[a, b] + "+undersampled").lstrip("+")

    # -- 2. per-row noise floor (s1_local noise depends mainly on rho): reseed
    # the median unmasked cell of each row; floor tau at the statistic's
    # quantum (one T1b violation = 1/#edges)
    reseeds: list = []
    if tau is not None:
        tau_rows = [float(tau)] * A
    else:
        # threads, not processes: rescan closures may be unpicklable
        rows_b0 = {}
        tasks = []
        for a in range(A):
            unb = [b for b in range(B) if not mask[a, b]]
            if not unb or rescan is None:
                continue
            b0 = unb[len(unb) // 2]
            rows_b0[a] = b0
            for s in range(1, n_reseeds + 1):
                tasks.append((a, float(rhos[a]), float(epss[b0]),
                              1000 + 97 * a + s))
        if n_jobs > 1 and len(tasks) > 1:
            from joblib import Parallel, delayed

            vals = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(rescan)(r, e, sd) for _, r, e, sd in tasks)
        else:
            vals = [rescan(r, e, sd) for _, r, e, sd in tasks]
        by_row: dict = {}
        for (a, _, _, _), v in zip(tasks, vals):
            by_row.setdefault(a, []).append(float(v))
            reseeds.append(float(v))
        tau_rows = []
        for a in range(A):
            if a not in rows_b0:
                tau_rows.append(np.nan)
                continue
            b0 = rows_b0[a]
            base = S1[a, b0]
            devs = [abs(v - base) for v in by_row[a]]
            quantum = 1.0 / max(cells[(a, b0)].get("n_nerve_edges", 1) or 1, 1)
            tau_rows.append(max(max(devs) if devs else 0.0, quantum))
        finite = [t for t in tau_rows if np.isfinite(t)]
        fill = max(finite) if finite else 0.5
        tau_rows = [t if np.isfinite(t) else fill for t in tau_rows]
    tau = max(tau_rows)  # reported summary value; links use row-specific tau

    # -- 3. equivalence components (union-find over the grid graph)
    parent = {(a, b): (a, b) for a in range(A) for b in range(B) if not mask[a, b]}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # histogram tolerance: sampling noise of an m-patch empirical count
    # distribution has TV ~ sqrt(K/(pi*m)); 1.5x margin, floored at 0.08
    if tau_hist is None:
        mv = float(np.median([c.get("n_valid", 1) for c in cells.values()]) or 1)
        tau_hist = max(0.08, 1.5 / np.sqrt(mv))

    def eq(c1, c2):
        # the count histogram (not just the mode) splits stacked plateaus: a
        # minority region changing its count moves it even when the mode and
        # s1_local do not
        h1, h2 = cells[c1].get("pi0_hist"), cells[c2].get("pi0_hist")
        if h1 and h2:
            if _pi0_tv(h1, h2) > tau_hist:
                return False
        elif cells[c1]["fiber_components"] != cells[c2]["fiber_components"]:
            return False  # scans without histograms
        return abs(S1[c1] - S1[c2]) <= max(tau_rows[c1[0]], tau_rows[c2[0]])

    deg = {c: 0 for c in parent}
    for (a, b) in list(parent):
        for (a2, b2) in ((a + 1, b), (a, b + 1)):
            if (a2, b2) in parent and eq((a, b), (a2, b2)):
                parent[find((a, b))] = find((a2, b2))
                deg[(a, b)] += 1
                deg[(a2, b2)] += 1
    comps: dict = {}
    for c in parent:
        comps.setdefault(find(c), []).append(c)

    def has_2x2(comp):
        s = set(comp)
        return any((a + 1, b) in s and (a, b + 1) in s and (a + 1, b + 1) in s
                   for a, b in s)

    # >= 4 cells and a 2x2 block (stable in both parameters), independent of
    # grid resolution; `frac_cells` is an optional extra bar
    k_min = 4 if frac_cells is None else max(4, ceil(frac_cells * A * B))
    candidates = sorted(
        (v for v in comps.values() if len(v) >= k_min and has_2x2(v)),
        key=len, reverse=True)

    # -- 4. most interior cell of the best component
    best = candidates[0] if candidates else None
    best_cell = None
    touches = {"rho_low": False, "rho_high": False,
               "eps_low": False, "eps_high": False}
    if best:
        bs = set(best)
        touches = {"rho_low": any(a == 0 for a, _ in bs),
                   "rho_high": any(a == A - 1 for a, _ in bs),
                   "eps_low": any(b == 0 for _, b in bs),
                   "eps_high": any(b == B - 1 for _, b in bs)}

        def interior(c):
            a, b = c
            d = 0
            while all((a + da * (d + 1), b + db * (d + 1)) in bs
                      for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                d += 1
            return d
        # most interior, then lowest statistic, then smallest rho (more power)
        best_cell = max(best, key=lambda c: (interior(c), -S1[c], -c[0]))
    # no plateau: the most locally stable unmasked cell (degree, informative,
    # lowest statistic, smallest rho); its verdict is non-robust
    if best_cell is not None:
        best_effort_cell = best_cell
    elif parent:
        def _info(c):
            h = cells[c].get("pi0_hist") or {}
            if h:
                return 1.0 - h.get(1, 0.0)
            return 1.0 if cells[c]["fiber_components"] > 1 else 0.0

        best_effort_cell = max(parent,
                               key=lambda c: (deg[c], _info(c), -S1[c], -c[0]))
    else:
        best_effort_cell = None

    cand_info = [{"size": len(v),
                  "rho_range": (float(rhos[min(a for a, _ in v)]),
                                float(rhos[max(a for a, _ in v)])),
                  "eps_range": (float(epss[min(b for _, b in v)]),
                                float(epss[max(b for _, b in v)]))}
                 for v in candidates]
    return {"tau": float(tau), "tau_rows": [float(t) for t in tau_rows],
            "tau_hist": float(tau_hist),
            "stat": stat, "mask": mask, "mask_reasons": reasons,
            "candidate_info": cand_info,
            "touches_edge": touches,
            "components": candidates, "best": best, "best_cell": best_cell,
            "rho_star": float(rhos[best_cell[0]]) if best_cell else None,
            "eps_star": float(epss[best_cell[1]]) if best_cell else None,
            "best_effort_cell": best_effort_cell,
            "rho_eff": (float(rhos[best_effort_cell[0]])
                        if best_effort_cell else None),
            "eps_eff": (float(epss[best_effort_cell[1]])
                        if best_effort_cell else None),
            "robust": best_cell is not None,
            "k_min": k_min, "reseeds": reseeds}


def plateau_search(scan_fn, rho_grid, eps_grid, rescan=None, max_extends: int = 2,
                   refine: bool = True, eps_floor: float | None = None,
                   verbose: bool = True, n_jobs: int = 1):
    """Level-0 driver: scan, detect, extend the grid when needed, then refine.

    Without a candidate, eps is extended down (merge-dominated, floored at
    `eps_floor`), up (empty-dominated) or widened; a plateau touching a grid
    edge extends that side. `refine` rescans a finer grid inside the best
    component. Runs in an :func:`l1_cache` scope. Returns (scan, det, history).
    """
    with l1_cache():
        return _plateau_search(scan_fn, rho_grid, eps_grid, rescan, max_extends,
                               refine, eps_floor, verbose, n_jobs)


def _plateau_search(scan_fn, rho_grid, eps_grid, rescan, max_extends, refine,
                    eps_floor, verbose, n_jobs):
    rhos = [float(r) for r in rho_grid]
    epss = [float(e) for e in eps_grid]
    hist = []
    scan = det = None
    stage = "initial scan"
    for it in range(max_extends + 1):
        scan = scan_fn(rhos, epss)
        det = detect_plateau(scan, rescan=rescan, n_jobs=n_jobs)
        hist.append({"stage": stage, "rhos": rhos[:], "epss": epss[:],
                     "found": det["best"] is not None,
                     "touches": dict(det["touches_edge"]),
                     "scan": scan, "det": det})
        if it == max_extends:
            break
        if det["best"] is None:
            flat = [str(r) for r in np.ravel(det["mask_reasons"]) if r]
            n_merge = sum("merge" in r for r in flat)
            n_empty = sum("empty" in r for r in flat)
            span = epss[-1] / max(epss[0], 1e-12)
            if flat and n_empty >= 0.5 * len(flat):
                # below the weighted entry scale: structure is at larger eps
                if verbose:
                    print(f"  [plateau_search] empty (below entry) -> extending "
                          f"eps up to {epss[-1] * span:.3g}")
                epss = list(np.geomspace(epss[0], epss[-1] * span, len(epss) + 2))
                stage = "extend ε up (empty-dominated: below weighted entry)"
                continue
            if flat and n_merge >= 0.5 * len(flat):
                lo = epss[0] / span
                if eps_floor:
                    lo = max(lo, eps_floor)
                if lo < epss[0] * 0.99:
                    if verbose:
                        print(f"  [plateau_search] merge-degenerate -> extending "
                              f"eps down to {lo:.3g}")
                    epss = list(np.geomspace(lo, epss[-1], len(epss) + 2))
                    stage = "extend ε down (merge-dominated)"
                else:
                    if verbose:
                        print("  [plateau_search] eps floor reached -> lowering rho")
                    rhos = [r * 0.6 for r in rhos]
                    stage = "lower ρ (ε floor reached)"
            else:
                if verbose:
                    print("  [plateau_search] no candidate -> widening grid")
                epss = list(np.geomspace(epss[0] / 2, epss[-1] * 1.5, len(epss) + 2))
                rhos = [rhos[0] * 0.6] + rhos
                stage = "widen grid (no candidate)"
            continue
        t = det["touches_edge"]
        if not any(t.values()):
            break
        if verbose:
            print(f"  [plateau_search] plateau touches {[k for k, v in t.items() if v]}"
                  " -> extending")
        stage = ("extend (plateau touches "
                 + ", ".join(k for k, v in t.items() if v) + ")")
        if t["eps_low"]:
            lo = epss[0] / 2
            if eps_floor:
                lo = max(lo, eps_floor)
            if lo < epss[0] * 0.99:
                epss = list(np.geomspace(lo, epss[-1], len(epss) + 1))
        if t["eps_high"]:
            epss = list(np.geomspace(epss[0], epss[-1] * 2, len(epss) + 1))
        if t["rho_low"]:
            rhos = [rhos[0] * 0.6] + rhos
        if t["rho_high"]:
            rhos = rhos + [rhos[-1] * 1.5]

    if refine and det is not None and det["best"]:
        cs = det["best"]
        rlo = min(rhos[a] for a, _ in cs)
        rhi = max(rhos[a] for a, _ in cs)
        elo = min(epss[b] for _, b in cs)
        ehi = max(epss[b] for _, b in cs)
        fine_rhos = list(np.geomspace(rlo, max(rhi, rlo * 1.05), 4))
        fine_epss = list(np.geomspace(elo, max(ehi, elo * 1.05), 6))
        fine = scan_fn(fine_rhos, fine_epss)
        det_f = detect_plateau(fine, rescan=rescan, n_jobs=n_jobs)
        kept = det_f["best"] is not None
        hist.append({"stage": "refine (fine grid over best component)"
                     + ("" if kept else " — discarded: no candidate; coarse kept"),
                     "rhos": fine_rhos, "epss": fine_epss, "found": kept,
                     "touches": dict(det_f["touches_edge"]),
                     "scan": fine, "det": det_f})
        if kept:
            scan, det = fine, det_f
    return scan, det, hist


def plateau_cells(det: dict, k: int = 3) -> list:
    """Interior plateau cell plus k-1 maximally separated ones, to check that
    the verdict does not depend on the position within the plateau."""
    if not det or not det.get("best") or det.get("best_cell") is None:
        return []
    cells = [det["best_cell"]]
    pool = [c for c in det["best"] if c != det["best_cell"]]
    while len(cells) < k and pool:
        c = max(pool, key=lambda c: min(abs(c[0] - d[0]) + abs(c[1] - d[1])
                                        for d in cells))
        cells.append(c)
        pool.remove(c)
    return cells


def fragility_cells(det: dict, k: int = 3) -> list:
    """Best-effort cell plus up to k-1 unmasked grid neighbours.

    Without a plateau, verdict changes one grid step away measure fragility."""
    c = det.get("best_effort_cell")
    if c is None:
        return []
    mask = det["mask"]
    A, B = mask.shape
    out = [c]
    for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        a, b = c[0] + da, c[1] + db
        if 0 <= a < A and 0 <= b < B and not mask[a, b] and len(out) < k:
            out.append((a, b))
    return out


def _scan_cell(dA, dB, points_A, a, b, rho, eps, gain, q_max, min_patch_size,
               levels, seed, l1_weights=None, l1_max_patch=4000,
               cover_kind="ball", delta_B=None):
    r = fiber_bundle_test(dA, dB, points_A, rho, eps, gain=gain, q_max=q_max,
                          min_patch_size=min_patch_size, levels=levels, seed=seed,
                          l1_weights=l1_weights, l1_max_patch=l1_max_patch,
                          cover_kind=cover_kind, delta_B=delta_B,
                          link_evidence=False)
    return (a, b, r.s1,
            r.level2["s2"] if r.level2 is not None else np.nan,
            r.level3["s3"] if r.level3 is not None else np.nan,
            r.summary())


def fiber_bundle_scan(dA, dB, points_A, rhos, epss, gain=None, q_max=1,
                      min_patch_size=50, levels=(1,), seed=0, n_jobs=1,
                      l1_weights: np.ndarray | None = None,
                      l1_max_patch: int | None = 4000,
                      progress=None, row_major: bool = True,
                      cover_kind: str = "ball", l1_prefer: str = "threads",
                      delta_B: float | None = None):
    """Scan the (rho, eps) grid: s1, s1_local, s2, s3 arrays and cell summaries.

    Level-1-only scans are row-major: each patch block is computed once per rho
    row and reduced to its MST, so every eps is a union-find sweep (identical
    clusters). Other levels run independent cells. `progress` gets status text.
    """
    dA, dB = as_provider(dA), as_provider(dB)
    S1 = np.full((len(rhos), len(epss)), np.nan)
    S1L = np.full((len(rhos), len(epss)), np.nan)
    S2 = np.full((len(rhos), len(epss)), np.nan)
    S3 = np.full((len(rhos), len(epss)), np.nan)
    cells = {}
    delta = base_drift(dA, dB, seed=seed) if delta_B is None else float(delta_B)
    if row_major and tuple(levels) == (1,):
        mcs = max(min_patch_size // 10, 3)
        eps_f = [float(e) for e in epss]
        for a, rho in enumerate(rhos):
            cover = BaseCover.fit(dB, rho, gain=gain,
                                  min_patch_size=min_patch_size, seed=seed,
                                  kind=cover_kind)

            def cb(k, n, _a=a):
                if progress:
                    progress(f"ρ-row {_a + 1}/{len(rhos)}: patch {k}/{n}")

            per_eps, ctx = _l1_row(dA, cover, eps_f, mcs, l1_weights,
                                   l1_max_patch, seed, n_jobs=n_jobs,
                                   prefer=l1_prefer, progress=cb,
                                   cover_key=_cover_key(dB, rho, gain,
                                                        min_patch_size, seed,
                                                        cover_kind))
            for b, eps in enumerate(epss):
                mapper = _row_mapper(cover, float(eps), per_eps[b], mcs, ctx)
                res = _l1_assemble(cover, mapper, float(rho), float(eps),
                                   cover.gain, q_max, float(eps), delta,
                                   min_patch_size)
                S1[a, b] = res.s1
                S1L[a, b] = res.s1_local
                cells[(a, b)] = res.summary()
    else:
        args = [(dA, dB, points_A, a, b, rho, eps, gain, q_max, min_patch_size,
                 levels, seed, l1_weights, l1_max_patch, cover_kind, delta)
                for a, rho in enumerate(rhos) for b, eps in enumerate(epss)]

        def cell_cb(k, n):
            if progress:
                progress(f"cell {k}/{n}")

        out = pmap_progress(n_jobs, _scan_cell, args, cell_cb)
        for a, b, s1, s2, s3, summ in out:
            S1[a, b], S2[a, b], S3[a, b] = s1, s2, s3
            S1L[a, b] = summ.get("s1_local", np.nan)
            cells[(a, b)] = summ
    return {"rhos": np.asarray(rhos), "epss": np.asarray(epss),
            "s1": S1, "s1_local": S1L, "s2": S2, "s3": S3, "cells": cells}
