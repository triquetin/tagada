"""Exactness of the persistent-homology fast paths.

- L2: edge collapse in `compute_diagrams` equals the plain flag-complex build,
- L3: the flat collapsed mapping cone equals `fiber._reduced_relative_betti`,
- L3 budget: whole patches avoid the legacy method's spurious defects,
- parallel bottleneck helpers equal the sequential loop.
"""

import zlib

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from tagada import fiber, homology
from tagada.filtration import (FiltrationSpec, _flag_simplex_tree, compute_diagrams,
                               dtm_weights)

# ------------------------------------------------------------------ helpers


def _pool(n, kind, seed):
    rng = np.random.default_rng(seed)
    if kind == "circle":                      # noisy circle in 64-d
        d = 64
        th = rng.uniform(0, 2 * np.pi, n)
        x = np.zeros((n, d))
        x[:, 0], x[:, 1] = np.cos(th), np.sin(th)
        x += rng.normal(0, 0.12, (n, d)) / np.sqrt(d / 8)
    elif kind == "blob":                      # unit-normalized high-dim blob
        d = 384
        x = rng.normal(0, 1, (n, d)) + 2.0 * rng.normal(0, 1, (1, d))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    elif kind == "clusters":                  # 3 fiber components
        d = 128
        c = rng.normal(0, 1, (3, d))
        x = c[rng.integers(0, 3, n)] + rng.normal(0, 0.25, (n, d))
    else:
        raise ValueError(kind)
    return x


def _weighted_patch(m, kind, seed):
    """Random m-point subsample of a 4m pool with DTM weights computed on the pool."""
    x = _pool(4 * m, kind, seed)
    D = cdist(x, x)
    w = dtm_weights(D, k=8)
    s = np.random.default_rng(seed + 1).choice(len(x), m, replace=False)
    return D[np.ix_(s, s)], w[s]


def _assert_same_diagrams(d1, d2, dims, tol=1e-12):
    for q in dims:
        a = d1[q][np.lexsort((d1[q][:, 1], d1[q][:, 0]))]
        b = d2[q][np.lexsort((d2[q][:, 1], d2[q][:, 0]))]
        assert a.shape == b.shape, (q, a.shape, b.shape)
        fa, fb = np.isfinite(a), np.isfinite(b)
        assert np.array_equal(fa, fb), q
        assert np.all(np.abs(a[fa] - b[fb]) <= tol), (q, np.abs(a[fa] - b[fb]).max())


# ------------------------------------------------- L2: edge-collapse diagrams

@pytest.mark.parametrize("kind", ["circle", "blob", "clusters"])
@pytest.mark.parametrize("m,q", [(120, 1), (250, 1), (70, 2)])
def test_weighted_rips_collapse_is_exact(kind, m, q):
    dm, w = _weighted_patch(m, kind, seed=m + q)
    spec = FiltrationSpec(max_dim=q)
    old = compute_diagrams(dm, spec, weights=w, collapse=False)
    new = compute_diagrams(dm, spec, weights=w)            # collapse=True default
    _assert_same_diagrams(old, new, range(q + 1))
    assert len(new[0]) == m  # H0: m bars incl. the essential one, born at weights


def test_collapse_flag_propagates_through_spec():
    dm, w = _weighted_patch(80, "circle", seed=3)
    off = compute_diagrams(dm, FiltrationSpec(max_dim=1, collapse=False), weights=w)
    ref = compute_diagrams(dm, FiltrationSpec(max_dim=1), weights=w, collapse=False)
    on = compute_diagrams(dm, FiltrationSpec(max_dim=1, collapse=False), weights=w,
                          collapse=True)                    # explicit arg wins
    _assert_same_diagrams(off, ref, (0, 1), tol=0.0)
    _assert_same_diagrams(off, on, (0, 1))


@pytest.mark.parametrize("kind", ["circle", "clusters"])
def test_dtm_kind_and_plain_gudhi_collapse_are_exact(kind):
    x = _pool(150, kind, seed=11)
    D = cdist(x, x)
    for spec, backend, n in ((FiltrationSpec(kind="dtm", max_dim=1), "auto", 150),
                             (FiltrationSpec(kind="full", max_dim=1), "gudhi", 150),
                             (FiltrationSpec(kind="full", max_dim=2), "gudhi", 60)):
        D = D[:n, :n]
        old = compute_diagrams(D, spec, backend=backend, collapse=False)
        new = compute_diagrams(D, spec, backend=backend)
        _assert_same_diagrams(old, new, range(spec.max_dim + 1))


def test_collapse_exact_with_threshold_and_isolated_vertices():
    """Vertices weighted above max_edge_length stay isolated essential H0 bars."""
    dm, w = _weighted_patch(120, "circle", seed=5)
    mel = float(np.quantile(w, 0.9))           # ~10% of the vertices born above it
    spec = FiltrationSpec(max_dim=1, max_edge_length=mel)
    old = compute_diagrams(dm, spec, weights=w, collapse=False)
    new = compute_diagrams(dm, spec, weights=w)
    _assert_same_diagrams(old, new, (0, 1))
    assert np.isinf(new[0][:, 1]).sum() >= int((w > mel).sum())


def test_collapse_reads_lower_triangle_like_rips():
    """Asymmetric input: the collapse path reads the lower triangle, like RipsComplex."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 5))
    D = cdist(x, x)
    # create_from_array reads the upper triangle, RipsComplex the lower one
    D = D + np.triu(rng.uniform(0, 0.3, D.shape), 1)   # grossly asymmetric
    spec = FiltrationSpec(max_dim=1)
    old = compute_diagrams(D, spec, backend="gudhi", collapse=False)
    new = compute_diagrams(D, spec, backend="gudhi")
    _assert_same_diagrams(old, new, (0, 1))


def test_collapse_precondition_is_checked():
    F = np.array([[0.0, 1.0], [1.0, 2.0]])     # vertex 1 born after its edge
    with pytest.raises(ValueError, match="vertex"):
        _flag_simplex_tree(F, max_dim=1, max_edge_length=None,
                           vertex_values=np.array([0.0, 2.0]))


def test_collapse_degenerate_dimension_keeps_top_homology():
    """A thresholded 12-gon (a 1-dim complex) still reports its essential H1 class."""
    th = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    x = np.column_stack([np.cos(th), np.sin(th)])
    D = cdist(x, x)
    side = D[0, 1]
    spec = FiltrationSpec(max_dim=1, max_edge_length=1.01 * side)
    dg = compute_diagrams(D, spec, backend="gudhi")
    assert len(dg[1]) == 1 and np.isinf(dg[1][0, 1])
    dg = compute_diagrams(D, spec.with_(collapse=False), backend="gudhi")
    assert len(dg[1]) == 1 and np.isinf(dg[1][0, 1])


def test_q2_at_m250_is_cheap():
    import time

    dm, w = _weighted_patch(250, "circle", seed=1)
    t0 = time.perf_counter()
    dg = compute_diagrams(dm, FiltrationSpec(max_dim=2), weights=w)
    assert time.perf_counter() - t0 < 10.0      # infeasible without collapse
    assert set(dg.dims) == {0, 1, 2}


# ------------------------------------------------ L3: flat collapsed cone


def _l3_cloud(n, geom, rng):
    if geom == "cyl":          # circle x interval (trivial bundle piece)
        b = rng.uniform(0, 1, n)
        th = rng.uniform(0, 2 * np.pi, n)
        x = np.zeros((n, 8))
        x[:, 0], x[:, 1], x[:, 2] = np.cos(th), np.sin(th), 3 * b
        x += rng.normal(0, 0.05, x.shape)
        return x, b
    if geom == "blobs":        # high-dim clusters: near-complete blocks
        c = rng.normal(0, 1, (4, 32))
        x = c[rng.integers(0, 4, n)] + rng.normal(0, 0.3, (n, 32))
        return x, x[:, 0]
    x = rng.uniform(-1, 1, (n, 3))   # "cube"
    return x, x[:, 0]


# (n, density, q): the reference builds the full Rips up to dim q+2, so the
# densest cases use small n
L3_CONFIGS = [(400, 0.02, 1), (400, 0.05, 1), (400, 0.1, 1), (300, 0.05, 2),
              (200, 0.1, 2), (150, 0.2, 1), (100, 0.35, 1), (60, 0.5, 1),
              (80, 0.2, 2), (40, 0.5, 2)]


@pytest.mark.parametrize("n,p,q", L3_CONFIGS)
@pytest.mark.parametrize("geom", ["cyl", "blobs", "cube"])
@pytest.mark.parametrize("seed", [0, 1])
def test_relative_betti_flat_matches_legacy(n, p, q, geom, seed):
    rng = np.random.default_rng(zlib.crc32(repr((n, p, q, geom, seed)).encode()))
    x, b = _l3_cloud(n, geom, rng)
    dm = cdist(x, x)
    eps = float(np.quantile(dm[np.triu_indices(n, 1)], p))
    # geometric overlap (interesting relative classes) or a random one
    ov = (np.flatnonzero(b >= np.quantile(b, 0.6)) if rng.random() < 0.6
          else np.sort(rng.choice(n, int(rng.integers(1, n // 2)), replace=False)))
    ref = fiber._reduced_relative_betti(dm, ov, eps, q)
    got = homology.relative_betti_flat(dm, ov, eps, q)
    assert got == ref, (got, ref)
    assert len(got) == q + 2


def test_relative_betti_flat_nontrivial_and_edge_cases():
    th = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    x = np.column_stack([np.cos(th), np.sin(th)])
    dm = cdist(x, x)
    eps = 1.5 * dm[0, 1]
    # overlap = two disjoint arcs of a circle: H~0(K_ij)=1 -> H1(K, K_ij)=1,
    # and the circle's own H1 -> relative H1 total 2
    ov = np.r_[0:10, 30:40]
    for q in (1, 2):
        ref = fiber._reduced_relative_betti(dm, ov, eps, q)
        assert homology.relative_betti_flat(dm, ov, eps, q) == ref
        assert sum(ref) > 0
    # empty overlap: the cone is K plus an isolated apex
    assert (homology.relative_betti_flat(dm, [], eps, 1)
            == fiber._reduced_relative_betti(dm, [], eps, 1))
    # full overlap: K_ij = K_i -> zero relative homology
    assert homology.relative_betti_flat(dm, np.arange(60), eps, 1) == [0, 0, 0]
    # edge guard: nothing is built above max_edges
    n_e = homology.cone_edge_count(dm, ov, eps)
    assert n_e == int((dm[np.triu_indices(60, 1)] <= eps).sum()) + len(ov)
    assert homology.relative_betti_flat(dm, ov, eps, 1, max_edges=n_e - 1) is None
    assert homology.relative_betti_flat(dm, ov, eps, 1, max_edges=n_e) is not None


def test_clique_counts_match_gudhi_expansion():
    import gudhi

    rng = np.random.default_rng(7)
    for _ in range(25):
        n = int(rng.integers(5, 70))
        e = np.argwhere(np.triu(rng.random((n, n)) < rng.uniform(0.05, 0.9), 1))
        kmax = int(rng.integers(3, 6))
        st = gudhi.SimplexTree()
        for v in range(n):
            st.insert([v])
        for a, b in e:
            st.insert([int(a), int(b)])
        st.expansion(kmax - 1)
        ref = [0] * kmax
        for s, _ in st.get_simplices():
            ref[len(s) - 1] += 1
        got = homology._clique_counts(e, n, kmax)
        assert got + [0] * (kmax - len(got)) == ref
        # early exit: the running total passes the limit
        if sum(ref) > 10:
            assert sum(homology._clique_counts(e, n, kmax, limit=10)) > 10


def test_simplex_guard_on_rich_complex():
    """Near percolation the simplex budget trips before expansion and n_eff shrinks."""
    from tagada._dist import DenseDist

    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 64))
    dm = cdist(x, x)
    eps = float(np.quantile(dm[np.triu_indices(400, 1)], 0.15))
    ov = np.flatnonzero(x[:, 0] > np.quantile(x[:, 0], 0.6))
    rb, info = homology._relative_betti_flat(dm, ov, eps, 1)
    assert info["n_simplices"] is None and len(rb) == 3
    rb2, info2 = homology._relative_betti_flat(dm, ov, eps, 1, max_simplices=20_000)
    assert rb2 is None and info2["n_simplices"] > 20_000
    gi0, gj0 = np.arange(0, 300), np.arange(150, 400)
    r = homology.edge_defect_flat(DenseDist(dm), 0, 1, gi0, gj0, np.arange(150, 300),
                                  eps, 1, seed=0, max_simplices=20_000)
    assert r["skipped"] or (not r["whole"] and r["n_simplices"] <= 20_000)
    assert r["n_eff"] < 300


# ------------------------------------------------ L3 budget on a trivial bundle


def _trivial_bundle(N=1200, seed=0):
    """Circle x interval: two ~700-point patches (b <= 0.6, b >= 0.4), ~240 shared."""
    from tagada._dist import DenseDist

    rng = np.random.default_rng(seed)
    b = rng.uniform(0, 1, N)
    th = rng.uniform(0, 2 * np.pi, N)
    X = np.zeros((N, 16))
    X[:, 0], X[:, 1], X[:, 2] = np.cos(th), np.sin(th), 3 * b
    X += rng.normal(0, 0.05, X.shape)
    dA = DenseDist(cdist(X, X))
    gi0, gj0 = np.flatnonzero(b <= 0.6), np.flatnonzero(b >= 0.4)
    return dA, gi0, gj0, np.intersect1d(gi0, gj0)


def test_l3_whole_patches_remove_spurious_defects():
    dA, gi0, gj0, ov = _trivial_bundle()
    assert 650 < len(gi0) < 800 and 650 < len(gj0) < 800 and 200 < len(ov) < 280
    iu = np.triu_indices(dA.n, 1)
    legacy_defects = []
    for p in (0.03, 0.06, 0.15):
        eps = float(np.quantile(dA.dm[iu], p))
        new = homology.edge_defect_flat(dA, 0, 1, gi0, gj0, ov, eps, 1,
                                        max_patch=1500, seed=0)
        assert new["whole"] and not new["skipped"]
        assert new["n_eff"] == max(len(gi0), len(gj0))
        assert new["n_overlap_kept"] == len(ov)
        assert new["rel_betti_i"] == [0, 0, 0] and new["rel_betti_j"] == [0, 0, 0]
        assert new["defect"] == 0
        old = fiber._edge_defect(dA, 0, 1, gi0, gj0, ov, eps, 1, 250, 0,
                                 simplex_budget=150_000)
        legacy_defects.append(old["defect"])
    # the subsampled legacy method produces spurious rank defects here
    assert max(legacy_defects) > 0, legacy_defects


def test_l3_edge_budget_subsamples_and_skips():
    dA, gi0, gj0, ov = _trivial_bundle()
    eps = float(np.quantile(dA.dm[np.triu_indices(dA.n, 1)], 0.15))
    full = homology.edge_defect_flat(dA, 0, 1, gi0, gj0, ov, eps, 1, seed=0)
    assert full["whole"]
    budget = full["n_edges"] // 4
    r = homology.edge_defect_flat(dA, 0, 1, gi0, gj0, ov, eps, 1, seed=0,
                                  max_edges=budget)
    assert not r["whole"] and not r["skipped"]
    assert r["n_edges"] <= budget and r["n_eff"] < full["n_eff"]
    assert len(r["rel_betti_i"]) == 3
    # patch-size cap alone also subsamples (no edge pressure)
    r2 = homology.edge_defect_flat(dA, 0, 1, gi0, gj0, ov, eps, 1, max_patch=400,
                                   seed=0)
    assert not r2["whole"] and r2["n_eff"] <= 400
    # impossible budget: flagged as skipped, not crashed
    r3 = homology.edge_defect_flat(dA, 0, 1, gi0, gj0, ov, eps, 1, seed=0,
                                   max_edges=10)
    assert r3["skipped"] and r3["rel_betti_i"] is None and r3["defect"] == 0
    # result keys consumed by viz / level3_stats
    for k in ("edge", "rel_betti_i", "rel_betti_j", "defect", "n_overlap", "n_eff",
              "edge_density", "skipped"):
        assert k in r


# ---------------------------------------------- parallel bottleneck helpers


def _diag_set(n_dg=7, q=1):
    out = {}
    for k in range(n_dg):
        dm, w = _weighted_patch(40 + 3 * k, ("circle", "blob", "clusters")[k % 3], k)
        out[10 + 2 * k] = compute_diagrams(dm, FiltrationSpec(max_dim=q), weights=w)
    return out


@pytest.mark.parametrize("log", [False, True])
def test_pairwise_bottleneck_matches_loop(log):
    diags = _diag_set()
    ids = list(diags)
    dims = (0, 1)
    ref = np.zeros((len(ids), len(ids)))
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            ref[a, b] = ref[b, a] = fiber._multi_bottleneck(diags[ids[a]],
                                                            diags[ids[b]], dims, log)
    for n_jobs in (1, 2):
        D = homology.pairwise_bottleneck(diags, ids, dims, log, n_jobs)
        assert np.array_equal(D, ref)
    assert homology.multi_bottleneck(diags[10], diags[12], dims, log) == ref[0, 1]


def test_edge_bottlenecks_matches_loop():
    diags = _diag_set()
    ids = list(diags)
    edges = [(ids[0], ids[1]), (ids[2], ids[5]), (ids[3], 999), (ids[6], ids[4]),
             (ids[1], ids[2])]
    ref = {(int(i), int(j)): (fiber._multi_bottleneck(diags[i], diags[j], (0, 1), False)
                              if i in diags and j in diags else float("nan"))
           for i, j in edges}
    for n_jobs in (1, 2):
        got = homology.edge_bottlenecks(diags, edges, (0, 1), False, n_jobs)
        assert list(got) == list(ref)
        for e in ref:
            assert (got[e] == ref[e]) or (np.isnan(got[e]) and np.isnan(ref[e]))


# ------------------------------------------------------- fiber.py integration

def _cylinder_dists(nth=50, nh=20, seed=0):
    rng = np.random.default_rng(seed)
    th = np.repeat(rng.uniform(0, 2 * np.pi, nth), nh)
    u = np.tile(np.linspace(0, 8.0, nh), nth) + rng.normal(0, 0.03, nth * nh)
    A = np.column_stack([np.cos(th), np.sin(th), u])
    B = A[:, :2]
    return cdist(A, A), cdist(B, B)


def test_level3_flat_default_and_legacy_selectable():
    dA, dB = _cylinder_dists()
    kw = dict(rho=0.28, eps=0.6, eps_star=0.6, q_max=1, min_patch_size=20,
              levels=(1, 3))
    res = fiber.fiber_bundle_test(dA, dB, None, **kw)
    l3 = res.level3
    assert l3["method"] == "flat" and l3["s3"] == 0
    assert l3["n_whole"] == l3["n_tested"] == len(l3["edges"]) > 0
    assert l3["s3_whole"] == 0 and l3["n_subsampled"] == 0
    assert all(e["n_overlap_kept"] == e["n_overlap"] for e in l3["edges"])
    leg = fiber.fiber_bundle_test(dA, dB, None, l3_method="legacy",
                                  l3_max_patch=250, **kw).level3
    assert leg["method"] == "legacy" and len(leg["edges"]) == len(l3["edges"])
    with pytest.raises(ValueError):
        fiber.fiber_bundle_test(dA, dB, None, l3_method="nope", **kw)


def test_patch_floor_reuse_base_halves_floor_diagrams(monkeypatch):
    from tagada._dist import global_dtm_weights

    dA, dB = _cylinder_dists()
    cover = fiber.BaseCover.fit(dB, 0.28, min_patch_size=20)
    spec = FiltrationSpec(max_dim=1)
    gw = global_dtm_weights(dA, k=spec.dtm_k, q=spec.dtm_q)
    m = fiber.common_patch_size(cover, 250)
    diags, deltas, _ = fiber.fiberwise_diagrams(dA, cover, spec, gweights=gw, m=m)
    assert all(len(dg.sample_idx) == m for dg in diags.values())
    calls = {"n": 0}
    orig = fiber.compute_diagrams

    def counting(*a, **k):
        calls["n"] += 1
        return orig(*a, **k)

    monkeypatch.setattr(fiber, "compute_diagrams", counting)
    kw = dict(n_boot=6, gweights=gw, m=m, deltas=deltas)
    ref = fiber.level2_stats(dA, cover, diags, spec, 1, **kw)
    n_ref, calls["n"] = calls["n"], 0
    new = fiber.level2_stats(dA, cover, diags, spec, 1, floor_reuse_base=True, **kw)
    assert calls["n"] * 2 == n_ref == 6 * len(diags)
    assert new["floor_reuse_base"] and not ref["floor_reuse_base"]
    assert np.array_equal(new["dist_matrix"], ref["dist_matrix"])  # T2a unchanged
    assert np.isfinite(new["floor"]) and new["floor"] > 0
    # the default (off) reproduces floor_reuse_base=False
    again = fiber.level2_stats(dA, cover, diags, spec, 1, floor_reuse_base=False, **kw)
    assert again["floor"] == ref["floor"] and again["s2"] == ref["s2"]
