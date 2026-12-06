"""Lazy (provider-based) distances reproduce the dense pipeline exactly.

Same seeds give the same cover, s1/s2/s3 and drift-map edge distances with
dense matrices and with on-demand providers.
"""

import numpy as np
import pytest

import tagada as tg
from tagada._dist import (DenseDist, HaversineDist, MetricDist,
                          global_dtm_weights, global_knn_dists)
from tagada.filtration import dtm_weights


def make_data(n=1500, d=16, seed=0):
    rng = np.random.default_rng(seed)
    lat = rng.uniform(-60, 60, n)
    lon = rng.uniform(-170, 170, n)
    la, lo = np.radians(lat), np.radians(lon)
    xyz = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo),
                           np.sin(la)])
    X = 0.5 * (xyz @ rng.normal(size=(3, d))) + rng.normal(0, 1, (n, d))
    return X.astype(np.float64), lat, lon


# ------------------------------------------------------------------ providers

def test_metric_provider_matches_dense():
    X, _, _ = make_data(200, 8)
    for metric in ("euclidean", "cosine"):
        dm = tg.PointCloud(X, metric=metric).distance_matrix()
        prov = MetricDist(X, metric)
        idx = np.array([3, 17, 50, 199])
        np.testing.assert_array_equal(prov.block(idx), dm[np.ix_(idx, idx)])
        # row uses the two-argument path: equal to the last ulp only
        np.testing.assert_allclose(prov.row(7), dm[7], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(prov.pairs(idx, idx[::-1]),
                                   dm[idx, idx[::-1]], atol=1e-12)


def test_haversine_provider_matches_dense():
    _, lat, lon = make_data(300)
    dm = tg.geo.great_circle_rdm(lat, lon)
    prov = HaversineDist(np.column_stack([lat, lon]))
    idx = np.arange(0, 300, 7)
    np.testing.assert_array_equal(prov.block(idx), dm[np.ix_(idx, idx)])
    np.testing.assert_allclose(prov.pairs(idx, idx[::-1]),
                               dm[idx, idx[::-1]], atol=1e-9)


def test_global_dtm_weights_matches_dense():
    X, _, _ = make_data(400, 8)
    dm = tg.PointCloud(X).distance_matrix()
    w_dense = dtm_weights(dm, k=8, q=2.0)
    np.testing.assert_allclose(global_dtm_weights(DenseDist(dm), k=8, q=2.0),
                               w_dense, rtol=1e-12)
    np.testing.assert_allclose(global_dtm_weights(MetricDist(X), k=8, q=2.0),
                               w_dense, rtol=1e-12)


# ------------------------------------------------------------- full pipelines

def _clouds(n=1500, metric="euclidean"):
    X, lat, lon = make_data(n)
    rep = tg.PointCloud(X, metadata={"lat": lat, "lon": lon}, metric=metric)
    geo = tg.PointCloud.from_latlon(lat, lon)
    return rep, geo, lat, lon


def test_fiber_bundle_dense_vs_lazy_equality():
    rep, geo, _, _ = _clouds()
    cmp = tg.ComparePointClouds(rep, geo)
    kw = dict(rho=1500.0, eps=4.0, eps_star=4.0, q_max=1, min_patch_size=40,
              levels=(1, 2, 3), n_boot=4, seed=0)
    r_dense = cmp.fiber_bundle_test(lazy=False, **kw)
    r_lazy = cmp.fiber_bundle_test(lazy=True, **kw)

    assert r_dense.cover.centers == r_lazy.cover.centers
    for p1, p2 in zip(r_dense.cover.patches, r_lazy.cover.patches):
        np.testing.assert_array_equal(p1, p2)
    assert r_dense.counts == r_lazy.counts
    assert r_dense.s1 == r_lazy.s1
    assert r_dense.level2["m"] == r_lazy.level2["m"]
    assert r_dense.level2["s2"] == pytest.approx(r_lazy.level2["s2"], rel=1e-9)
    assert r_dense.level3["s3"] == r_lazy.level3["s3"]
    d1 = [e["defect"] for e in r_dense.level3["edges"]]
    d2 = [e["defect"] for e in r_lazy.level3["edges"]]
    assert d1 == d2
    assert r_dense.summary()["verdict"] == r_lazy.summary()["verdict"]


def test_drift_maps_dense_vs_lazy_equality():
    rep, _, lat, lon = _clouds(1200, metric="cosine")
    kw = dict(rho_km=1500.0, eps=0.9, q_max=0, min_patch_size=40, seed=0)
    r_dense, _ = tg.geo.fiber_drift_maps(rep, lat, lon, lazy=False, **kw)
    r_lazy, _ = tg.geo.fiber_drift_maps(rep, lat, lon, lazy=True, **kw)
    assert r_dense["counts"] == r_lazy["counts"]
    assert set(r_dense["edge_dists"]) == set(r_lazy["edge_dists"])
    for e, v in r_dense["edge_dists"].items():
        assert v == pytest.approx(r_lazy["edge_dists"][e], rel=1e-9, nan_ok=True)


def test_lazy_auto_threshold():
    rep, geo, _, _ = _clouds(300)
    cmp = tg.ComparePointClouds(rep, geo)
    dA, dB = cmp._fiber_dists("auto")          # small n -> dense arrays
    assert isinstance(dA, np.ndarray) and isinstance(dB, np.ndarray)
    dA2, dB2 = cmp._fiber_dists(True)          # forced lazy -> providers
    assert isinstance(dA2, MetricDist) and isinstance(dB2, HaversineDist)


# ---------------------------------------------------------- fast float32 path
#
# MetricDist uses the fast path by default. For float64 points it is
# arithmetically identical to sklearn (the bitwise tests above hold); for
# float32/float16 points euclidean differs at float32 level, hence the
# rtol/atol 1e-5 below. `exact=True` selects the sklearn float64 path.

def _f32_data(n=600, d=24, seed=1):
    X, _, _ = make_data(n, d, seed)
    return (X + 3.0).astype(np.float32)  # common offset: worst case for GEMM


def test_fast_provider_float32_matches_exact():
    X = _f32_data()
    idx = np.sort(np.random.default_rng(0).choice(len(X), 150, replace=False))
    idx2 = np.arange(0, len(X), 5)  # overlaps idx: self pairs in cross blocks
    for metric in ("euclidean", "cosine"):
        fast, ex = MetricDist(X, metric), MetricDist(X, metric, exact=True)
        B, Be = fast.block(idx), ex.block(idx)
        assert B.dtype == np.float32 and Be.dtype == np.float64
        np.testing.assert_allclose(B, Be, rtol=1e-5, atol=1e-5)
        assert np.array_equal(B, B.T) and not np.diag(B).any()
        C, Ce = fast.block(idx, idx2), ex.block(idx, idx2)
        np.testing.assert_allclose(C, Ce, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(fast.row(11), ex.row(11), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(fast.pairs(idx, idx[::-1]),
                                   ex.pairs(idx, idx[::-1]), rtol=1e-5, atol=1e-5)
        if metric == "cosine":  # mirrors the sklearn float32 arithmetic
            np.testing.assert_array_equal(B, Be)
        else:  # identical points get an exact 0, even across blocks
            common = np.intersect1d(idx, idx2)
            ii = np.searchsorted(idx, common)
            jj = np.searchsorted(idx2, common)
            assert not C[ii, jj].any()
    # float16 storage is upcast per block: same values as float32 storage
    X16 = X.astype(np.float16)
    for metric in ("euclidean", "cosine"):
        np.testing.assert_array_equal(
            MetricDist(X16, metric).block(idx),
            MetricDist(X16.astype(np.float32), metric).block(idx))
        np.testing.assert_array_equal(
            MetricDist(X16, metric, exact=True).block(idx),
            MetricDist(X16.astype(np.float32), metric, exact=True).block(idx))
    assert MetricDist(X16).x.dtype == np.float16  # storage kept


def test_fast_euclidean_near_duplicates_are_refined():
    """Near-duplicate rows (GEMM cancellation) are recomputed directly or in float64."""
    rng = np.random.default_rng(3)
    base = rng.normal(size=(40, 64)).astype(np.float32) + 50.0
    X = np.repeat(base, 5, axis=0)
    X += rng.normal(0, 1e-3, X.shape).astype(np.float32)
    ex = MetricDist(X, exact=True).block(np.arange(len(X)))
    fast = MetricDist(X).block(np.arange(len(X)))  # many near pairs: float64 GEMM
    np.testing.assert_allclose(fast, ex, rtol=1e-4, atol=1e-6)
    few = np.arange(0, len(X), 5).tolist() + [1]  # one near pair: direct recompute
    np.testing.assert_allclose(MetricDist(X).block(few),
                               MetricDist(X, exact=True).block(few),
                               rtol=1e-4, atol=1e-6)


def test_global_knn_fast_numpy_matches_exact():
    X64, _, _ = make_data(500, 12)
    X32 = _f32_data(500, 12)
    for metric in ("euclidean", "cosine"):
        # float64 points: float64 arithmetic, ~ulp-level
        np.testing.assert_allclose(
            global_knn_dists(MetricDist(X64, metric), 9)[:, 1:],
            global_knn_dists(MetricDist(X64, metric, exact=True), 9)[:, 1:],
            rtol=1e-12, atol=1e-12)
        # float32 points: float32-level
        k_fast = global_knn_dists(MetricDist(X32, metric), 9)
        k_ex = global_knn_dists(MetricDist(X32, metric, exact=True), 9)
        assert not k_fast[:, 0].any()  # self distance exactly 0
        np.testing.assert_allclose(k_fast[:, 1:], k_ex[:, 1:], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(
            global_dtm_weights(MetricDist(X32, metric), k=8),
            global_dtm_weights(MetricDist(X32, metric, exact=True), k=8),
            rtol=1e-5, atol=1e-6)


def test_knn_backend_auto_selection(monkeypatch):
    from tagada import _dist

    calls = []
    monkeypatch.setattr(_dist, "_cuda_available", lambda: True)
    monkeypatch.setattr(_dist, "_AUTO_TORCH_MIN_N", 100)
    monkeypatch.setattr(_dist, "_torch_knn_smallest",
                        lambda x, k1, metric: calls.append(len(x))
                        or np.zeros((len(x), k1)))
    X = _f32_data(150, 8)
    global_knn_dists(MetricDist(X), 5, backend="auto")             # n > 100
    global_knn_dists(MetricDist(X[:80]), 5, backend="auto")        # small n
    global_knn_dists(MetricDist(X, exact=True), 5, backend="auto")  # exact
    global_knn_dists(DenseDist(np.zeros((150, 150))), 5, backend="auto")
    assert calls == [150]
    global_knn_dists(MetricDist(X, exact=True), 5, backend="torch")  # explicit
    assert calls == [150, 150]


def _cuda():
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def _old_torch_knn(x, k1, metric):
    """Reference torch k-NN: chunked full-row top-k, no column panels."""
    import torch

    t = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device="cuda")
    tn = torch.nn.functional.normalize(t, dim=1) if metric == "cosine" else None
    out = np.empty((len(x), k1))
    step = max(1, int(2e8 // max(len(x), 1)))
    for a in range(0, len(x), step):
        if metric == "cosine":
            d = (1.0 - tn[a:a + step] @ tn.T).clamp_(min=0)
        else:
            d = torch.cdist(t[a:a + step], t)
        out[a:a + step] = torch.topk(d, k1, dim=1, largest=False)[0].cpu().numpy()
    return out


@pytest.mark.skipif(not _cuda(), reason="CUDA required")
def test_torch_knn_matches_old_torch_and_numpy():
    from tagada._dist import _torch_knn_smallest

    X = _f32_data(3000, 64)
    for metric in ("euclidean", "cosine"):
        new = _torch_knn_smallest(X, 9, metric)
        old = _old_torch_knn(X, 9, metric)
        ref = global_knn_dists(MetricDist(X, metric, exact=True), 9)
        assert not new[:, 0].any()
        np.testing.assert_allclose(new[:, 1:], old[:, 1:], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(new[:, 1:], ref[:, 1:], rtol=1e-5, atol=2e-6)
        # forced column panels (VRAM budget for ~1100 resident rows) + small
        # query chunks: same neighbors through the running top-k merge
        pan = _torch_knn_smallest(X, 9, metric, chunk=256,
                                  budget_bytes=1100 * (4 * 64 + 4 + 8 * 256))
        np.testing.assert_allclose(pan, new, rtol=1e-6, atol=1e-6)
        via_api = global_knn_dists(MetricDist(X, metric), 9, backend="torch")
        np.testing.assert_array_equal(via_api, new)


@pytest.mark.skipif(not _cuda(), reason="CUDA required")
def test_torch_knn_oom_falls_back(monkeypatch):
    import torch
    from tagada import _dist

    tried = []

    def boom(torch_, x, k1, metric, dev, C, mu, budget):
        tried.append(C)
        raise torch.OutOfMemoryError("simulated")

    monkeypatch.setattr(_dist, "_torch_knn_run", boom)
    X = _f32_data(400, 16)
    with pytest.warns(UserWarning, match="fell back to numpy"):
        k = global_knn_dists(MetricDist(X), 6, backend="torch")
    assert tried == [1024, 512, 256, 128, 64]  # chunk halved down to 64 rows
    np.testing.assert_array_equal(k, global_knn_dists(MetricDist(X), 6))


def test_fiber_bundle_dense_vs_lazy_float32():
    """float32 features: dense and lazy agree on discrete outputs, s2 to float32 level."""
    X, lat, lon = make_data(1500)
    rep = tg.PointCloud(X.astype(np.float32), metadata={"lat": lat, "lon": lon})
    geo = tg.PointCloud.from_latlon(lat, lon)
    cmp = tg.ComparePointClouds(rep, geo)
    kw = dict(rho=1500.0, eps=4.0, eps_star=4.0, q_max=1, min_patch_size=40,
              levels=(1, 2, 3), n_boot=4, seed=0)
    r_dense = cmp.fiber_bundle_test(lazy=False, **kw)
    r_lazy = cmp.fiber_bundle_test(lazy=True, **kw)
    assert r_dense.counts == r_lazy.counts
    assert r_dense.s1 == r_lazy.s1
    assert r_dense.level2["s2"] == pytest.approx(r_lazy.level2["s2"], rel=1e-5, abs=1e-5)
    assert r_dense.level3["s3"] == r_lazy.level3["s3"]
    assert r_dense.summary()["verdict"] == r_lazy.summary()["verdict"]


def test_dense_and_haversine_provider_attributes():
    dm32 = np.random.default_rng(0).random((5, 5)).astype(np.float32)
    assert DenseDist(dm32).dm.dtype == np.float64            # float64 by default
    keep = DenseDist(dm32, dtype=None)
    assert keep.dm.dtype == np.float32 and np.shares_memory(keep.dm, dm32)
    ll = np.array([[48.85, 2.35], [51.5, -0.13]])
    h = HaversineDist(ll)
    np.testing.assert_array_equal(h.latlon, ll)               # degrees
    np.testing.assert_array_equal(h.rad, np.radians(ll))      # radians
    assert h.radius == pytest.approx(6371.0088)
