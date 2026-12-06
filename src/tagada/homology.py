"""Persistent-homology kernels of the fiber-bundle levels.

Level 2: `multi_bottleneck` and its parallel drivers `pairwise_bottleneck` and
`edge_bottlenecks` (thread pool, same values as the sequential loop).
Level 3: `relative_betti_flat` (reduced Betti numbers of the mapping cone of
K_ij -> K_i at one scale, on an edge-collapsed flat flag complex; exact) and
`edge_defect_flat` (one nerve edge under exact size budgets).
"""

from __future__ import annotations

from math import sqrt

import numpy as np

from ._dist import as_provider
from ._parallel import pmap

#: whole patches up to this size at Level 3
L3_MAX_PATCH = 1500
#: per-cone edge budget before collapse (bounds the collapse cost); above it cones
#: are subsampled, which can show relative classes the whole patches lack
L3_MAX_EDGES = 250_000
#: per-cone simplex budget after collapse, dims 0..q_max+2 (exact clique count);
#: needed because collapses do not shrink topologically rich complexes
L3_MAX_SIMPLICES = 3_000_000
#: max edge-collapse passes; stops early when a pass removes < 5 % of edges
L3_COLLAPSE_ITERATIONS = 10


# --- Level 2: bottleneck ---

def diag_coords(dg, dim: int, log: bool) -> np.ndarray:
    """Finite part of a degree-`dim` diagram, log-rescaled if `log`."""
    d = dg.finite(dim)
    if d.size == 0:
        return np.empty((0, 2))
    return np.log(np.clip(d, 1e-9, None)) if log else d


def multi_bottleneck(dgA, dgB, dims, log: bool) -> float:
    """Sum of per-degree bottleneck distances.

    With `log`, only degrees >= 1 are log-rescaled (H0 bars are born at 0)."""
    import gudhi

    return float(sum(gudhi.bottleneck_distance(diag_coords(dgA, q, log and q >= 1),
                                               diag_coords(dgB, q, log and q >= 1))
                     for q in dims))


def _coords_table(dgs, dims, log) -> list:
    return [[diag_coords(dg, q, log and q >= 1) for q in dims] for dg in dgs]


def _bottleneck_chunk(coords, pairs) -> list:
    """Compute multi_bottleneck over pairs of precomputed coordinates (same sum order)."""
    import gudhi

    return [float(sum(gudhi.bottleneck_distance(ca, cb)
                      for ca, cb in zip(coords[a], coords[b])))
            for a, b in pairs]


def _n_chunks(n_jobs: int, n_items: int) -> int:
    if n_jobs == 1 or n_items <= 1:
        return 1
    from joblib import effective_n_jobs

    return max(1, min(effective_n_jobs(n_jobs), n_items))


def _pmap_threads(n_jobs, func, arglist):
    import inspect

    if "prefer" in inspect.signature(pmap).parameters:
        return pmap(n_jobs, func, arglist, prefer="threads")
    return pmap(n_jobs, func, arglist)  # pmap without `prefer`: loky processes


def _chunked(n_jobs, coords, pairs) -> list:
    """Evaluate all pairs in one interleaved chunk per worker (threads), in order."""
    k = _n_chunks(n_jobs, len(pairs))
    chunks = [pairs[c::k] for c in range(k)]
    out = _pmap_threads(n_jobs, _bottleneck_chunk, [(coords, ch) for ch in chunks])
    vals = [0.0] * len(pairs)
    for c, res in enumerate(out):
        vals[c::k] = res
    return vals


def pairwise_bottleneck(diags, ids=None, dims=(0, 1), log: bool = False,
                        n_jobs: int = 1) -> np.ndarray:
    """Return the symmetric matrix of multi_bottleneck distances, parallel over pairs.

    D[a, b] = multi_bottleneck(diags[ids[a]], diags[ids[b]]); `diags` maps
    id -> Diagrams and `ids` (default: its keys) fixes the order. Values are
    identical to the sequential loop for any `n_jobs`."""
    ids = list(diags) if ids is None else list(ids)
    n = len(ids)
    D = np.zeros((n, n))
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    if not pairs:
        return D
    coords = _coords_table([diags[i] for i in ids], dims, log)
    for (a, b), v in zip(pairs, _chunked(n_jobs, coords, pairs)):
        D[a, b] = D[b, a] = v
    return D


def edge_bottlenecks(diags, edges, dims=(0, 1), log: bool = False,
                     n_jobs: int = 1) -> dict:
    """Return {(i, j): multi_bottleneck(diags[i], diags[j])} over nerve edges.

    Computed in parallel; NaN when an endpoint has no diagram. Keys are
    ``(int(i), int(j))`` in `edges` order.
    """
    keys = [(int(i), int(j)) for i, j in edges]
    out = {e: float("nan") for e in keys}
    todo = [e for e in out if e[0] in diags and e[1] in diags]
    if not todo:
        return out
    ids = sorted({v for e in todo for v in e})
    pos = {v: k for k, v in enumerate(ids)}
    coords = _coords_table([diags[v] for v in ids], dims, log)
    pairs = [(pos[i], pos[j]) for i, j in todo]
    for e, v in zip(todo, _chunked(n_jobs, coords, pairs)):
        out[e] = v
    return out


# --- Level 3: flat collapsed cone ---

def _cone_adjacency(sub_dm: np.ndarray, overlap_local, eps: float) -> np.ndarray:
    """Return the mapping-cone adjacency at eps (apex n joined to the overlap)."""
    d = np.asarray(sub_dm)
    n = d.shape[0]
    ov = np.asarray(overlap_local, dtype=np.intp).ravel()
    A = np.zeros((n + 1, n + 1), dtype=bool)
    low = np.tril(d <= eps, -1)
    A[:n, :n] = low | low.T
    A[n, ov] = True
    A[ov, n] = True
    return A


def cone_edge_count(sub_dm: np.ndarray, overlap_local, eps: float) -> int:
    """Exact edge count of the mapping-cone complex at eps (the Level-3 size budget)."""
    d = np.asarray(sub_dm)
    ov = np.unique(np.asarray(overlap_local, dtype=np.intp).ravel())
    return int(np.count_nonzero(np.tril(d <= eps, -1))) + len(ov)


def _clique_counts(edges: np.ndarray, n: int, kmax: int, limit=None) -> list:
    """Count k-cliques exactly for k = 1..kmax, stopping past a total of `limit`."""
    deg = np.bincount(edges.ravel(), minlength=n) if len(edges) else np.zeros(n, int)
    rank = np.empty(n, dtype=np.intp)
    rank[np.argsort(deg, kind="stable")] = np.arange(n)
    U = np.zeros((n, n), dtype=bool)  # oriented: rank-low -> rank-high
    if len(edges):
        a, b = rank[edges[:, 0]], rank[edges[:, 1]]
        U[np.minimum(a, b), np.maximum(a, b)] = True
    Uf = U.astype(np.float64)
    counts = [n, int(len(edges))]
    total = counts[0] + counts[1]
    limit = np.inf if limit is None else limit

    def tri(S):
        if len(S) < 3:
            return 0
        M = Uf[np.ix_(S, S)]
        return int(round(float(((M @ M) * M).sum())))

    def count(S, k, cap):
        if k == 3:
            return tri(S)
        tot = 0
        for v in S:
            Sv = S[U[v, S]]
            if len(Sv) >= k - 1:
                tot += count(Sv, k - 1, cap - tot)
                if tot > cap:
                    break
        return tot

    allv = np.arange(n)
    for k in range(3, kmax + 1):
        if total > limit:
            break
        c = count(allv, k, limit - total)
        counts.append(c)
        total += c
        if c == 0:
            break
    return counts


def _relative_betti_flat(sub_dm, overlap_local, eps, q_max, max_edges=None,
                         max_simplices=None, n_collapse=L3_COLLAPSE_ITERATIONS):
    """Return (`relative_betti_flat` result, size info); betti is None past a budget."""
    import gudhi

    A = _cone_adjacency(sub_dm, overlap_local, eps)
    nv = A.shape[0]
    info = {"n_edges": int(np.count_nonzero(A)) // 2, "n_edges_collapsed": None,
            "n_simplices": None}
    if max_edges is not None and info["n_edges"] > max_edges:
        return None, info
    F = np.where(A, 0.0, np.inf)
    np.fill_diagonal(F, 0.0)
    del A
    st = gudhi.SimplexTree.create_from_array(F, max_filtration=0.0)
    del F
    for _ in range(n_collapse):  # passes until one removes < 5 % of the edges
        before = st.num_simplices()
        st.collapse_edges(nb_iterations=1)
        if before - st.num_simplices() < 0.05 * (before - nv):
            break
    info["n_edges_collapsed"] = st.num_simplices() - nv
    if max_simplices is not None:
        ce = np.array([s for s, _ in st.get_skeleton(1) if len(s) == 2],
                      dtype=np.intp).reshape(-1, 2)
        info["n_simplices"] = int(sum(_clique_counts(ce, nv, q_max + 3,
                                                     limit=max_simplices)))
        if info["n_simplices"] > max_simplices:
            return None, info
    st.expansion(q_max + 2)
    st.compute_persistence(persistence_dim_max=st.dimension() < q_max + 2)
    betti = list(st.betti_numbers())
    if betti:
        betti[0] -= 1  # reduced H0
    betti += [0] * (q_max + 2 - len(betti))
    return [int(b) for b in betti[: q_max + 2]], info


def relative_betti_flat(sub_dm: np.ndarray, overlap_local, eps: float, q_max: int,
                        max_edges: int | None = None,
                        max_simplices: int | None = None,
                        n_collapse: int = L3_COLLAPSE_ITERATIONS):
    """Reduced Betti numbers of the mapping cone of K_ij -> K_i, degrees 0..q_max+1.

    This is the relative homology H_q(K_i, K_ij) of the Rips complexes at the
    single scale `eps`; all zero <=> the inclusion induces isomorphisms on H_q
    for q <= q_max. Computed exactly on one flat flag complex reduced by edge
    collapses. Budgets (None = unbounded): `max_edges` on the cone's edges,
    `max_simplices` on the collapsed complex up to dim q_max+2; returns None
    when a budget is exceeded."""
    return _relative_betti_flat(sub_dm, overlap_local, eps, q_max, max_edges,
                                max_simplices, n_collapse)[0]


def _fps_order(dm: np.ndarray, cap: int, rng) -> np.ndarray:
    """Return a greedy farthest-point order of `cap` points (each prefix is a net)."""
    n = dm.shape[0]
    cap = min(cap, n)
    idx = np.empty(cap, dtype=np.intp)
    idx[0] = int(rng.integers(n))
    dmin = dm[idx[0]].copy()
    for k in range(1, cap):
        idx[k] = int(np.argmax(dmin))
        np.minimum(dmin, dm[idx[k]], out=dmin)
    return idx


def edge_defect_flat(dA, i, j, gi0, gj0, overlap, eps_star: float, q_max: int,
                     max_patch: int = L3_MAX_PATCH, seed: int = 0,
                     max_edges: int = L3_MAX_EDGES, n_min: int = 16,
                     max_simplices: int = L3_MAX_SIMPLICES) -> dict:
    """Run the Level-3 test of one nerve edge (i, j) on flat collapsed mapping cones.

    When both patches have <= `max_patch` points and both cones fit the exact
    `max_edges` and `max_simplices` budgets, whole patches and the full overlap
    are used (``whole=True``). Otherwise each side keeps n_eff points: the
    overlap (FPS-thinned only when needed, the same subset on both sides so the
    inclusion stays genuine) plus random own points, with n_eff shrinking until
    both cones fit; below `n_min` the edge is ``skipped``.
    """
    prov = as_provider(dA)
    rng = np.random.default_rng(seed)
    gi0, gj0 = np.asarray(gi0), np.asarray(gj0)
    overlap = np.asarray(overlap)
    n_ov = len(overlap)
    n_big = max(len(gi0), len(gj0))
    n0 = min(int(max_patch), n_big)
    whole0 = n_big <= max_patch

    # overlap candidates in nested (FPS) order when a cut is already needed;
    # the pool is pre-thinned at random to bound the FPS block
    o_cap0 = n_ov if (whole0 or n_ov <= int(0.75 * n0)) else max(int(0.75 * n0), 1)
    if o_cap0 < n_ov:
        pool = (overlap if n_ov <= 2 * o_cap0
                else np.sort(rng.choice(overlap, 2 * o_cap0, replace=False)))
        o_cand = pool[_fps_order(prov.block(pool), o_cap0, rng)]
        o_ranked = True
    else:
        o_cand, o_ranked = overlap, False
    L = len(o_cand)

    # each side: one block over [overlap candidates, random own fill]; every
    # smaller configuration is a sub-block of it
    sides = []
    for g0 in (gi0, gj0):
        own = np.setdiff1d(g0, overlap)
        # random order: a later shrink keeps a uniform prefix (the cut is a
        # no-op when whole: n0 - L >= len(own))
        own = own[rng.permutation(len(own))[: max(n0 - L, 0)]]
        blk = prov.block(np.concatenate([o_cand, own]))
        low = np.tril(blk <= eps_star, -1)
        sides.append({"blk": blk, "adj": low | low.T, "n_own": len(own)})
    pairs0 = sum(len(sd["blk"]) * (len(sd["blk"]) - 1) // 2 for sd in sides)
    density = (sum(int(np.count_nonzero(sd["adj"])) // 2 for sd in sides) / pairs0
               if pairs0 else 0.0)

    o_rank = None if not o_ranked else np.arange(L)

    def config(n_eff, whole):
        nonlocal o_rank
        o_n = L if (whole or L <= int(0.75 * n_eff)) else max(int(0.75 * n_eff), 1)
        if o_n < L and o_rank is None:  # first forced cut of a full overlap
            o_rank = _fps_order(sides[0]["blk"][:L, :L], L, rng)
        o_pos = np.arange(L) if o_n == L else o_rank[:o_n]
        sels, n_edges = [], []
        for sd in sides:
            f_n = sd["n_own"] if whole else min(sd["n_own"], max(n_eff - o_n, 0))
            sel = np.concatenate([o_pos, L + np.arange(f_n)])
            sels.append(sel)
            n_edges.append(int(np.count_nonzero(sd["adj"][np.ix_(sel, sel)])) // 2
                           + o_n)
        return sels, o_n, max(n_edges)

    n_eff, whole = n0, whole0
    rb, n_simp = None, None
    while True:
        sels, o_n, n_edges = config(n_eff, whole)
        if n_edges > max_edges:
            ratio = 0.95 * sqrt(max_edges / n_edges)      # edges ~ n_eff^2
        else:
            rb, n_simp = [], 0
            for sd, sel in zip(sides, sels):
                r, info = _relative_betti_flat(sd["blk"][np.ix_(sel, sel)],
                                               np.arange(o_n), eps_star, q_max,
                                               max_simplices=max_simplices)
                n_simp = max(n_simp, info["n_simplices"] or 0)
                if r is None:
                    rb = None
                    break
                rb.append(r)
            if rb is not None:
                break
            # (q_max+3)-cliques ~ n_eff^(q_max+3) under uniform thinning
            ratio = 0.95 * (max_simplices / n_simp) ** (1.0 / (q_max + 3))
        if n_eff <= n_min:
            break
        n_eff, whole = max(n_min, int(n_eff * min(0.8, ratio))), False
    out = {"edge": (int(i), int(j)), "n_overlap": int(n_ov), "n_eff": int(n_eff),
           "edge_density": round(float(density), 4), "whole": bool(whole),
           "n_overlap_kept": int(o_n), "n_edges": int(n_edges),
           "n_simplices": None if n_simp is None else int(n_simp), "method": "flat"}
    if rb is None:
        return {**out, "rel_betti_i": None, "rel_betti_j": None, "defect": 0,
                "skipped": True}
    return {**out, "rel_betti_i": rb[0], "rel_betti_j": rb[1],
            "defect": int(sum(rb[0]) + sum(rb[1])), "skipped": False}
