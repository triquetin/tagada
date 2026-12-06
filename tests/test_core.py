"""Sanity tests: known topology, known invariances, known distances."""

import json
import tarfile
import io as _io

import numpy as np
import pytest

import tagada as tg


def circle(n=120, r=1.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 2 * np.pi, n)
    pts = np.column_stack([r * np.cos(t), r * np.sin(t)])
    if noise:
        pts += rng.normal(0, noise, pts.shape)
    return pts


def clusters(n=100, k=2, sep=10.0, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, sep, (k, 2))
    return centers[np.arange(n) % k] + rng.normal(0, 0.5, (n, 2))


# ---------------------------------------------------------------- topology

def test_circle_has_one_loop():
    pc = tg.PointCloud(circle(), name="circle")
    dg = pc.diagrams(tg.FiltrationSpec(kind="full", max_dim=1))
    lt = dg.lifetimes(1)
    assert lt.size >= 1
    top = np.sort(lt)[::-1]
    assert top[0] > 1.0  # dominant loop
    if top.size > 1:
        assert top[0] > 5 * top[1]  # clearly separated from noise


@pytest.mark.parametrize("kind", ["full", "sparse", "dtm", "dtm-sparse"])
def test_all_filtration_kinds_find_the_loop(kind):
    pc = tg.PointCloud(circle(noise=0.03))
    dg = pc.diagrams(tg.FiltrationSpec(kind=kind, max_dim=1, sparse=0.3, dtm_k=6))
    assert dg.lifetimes(1).size >= 1
    assert dg.lifetimes(1).max() > 0.3


def test_dtm_is_robust_to_outliers():
    rng = np.random.default_rng(1)
    noisy = np.vstack([circle(100), rng.uniform(-1, 1, (15, 2))])  # outliers inside
    full = tg.PointCloud(noisy).diagrams(tg.FiltrationSpec(kind="full", max_dim=1))
    dtm = tg.PointCloud(noisy).diagrams(tg.FiltrationSpec(kind="dtm", max_dim=1, dtm_k=8))

    def gap(dg):  # dominance ratio of the top H1 bar
        lt = np.sort(dg.lifetimes(1))[::-1]
        return lt[0] / lt[1] if lt.size > 1 else np.inf

    assert gap(dtm) > gap(full)  # DTM separates the true loop better


def test_diagram_featurizations_run():
    dg = tg.PointCloud(circle()).diagrams(tg.FiltrationSpec(max_dim=1))
    grid, vals = dg.landscape(1, num_landscapes=3, resolution=50)
    assert vals.shape == (3, 50) and vals.max() > 0
    grid, betti = dg.betti_curve(1, resolution=50)
    assert betti.max() >= 1
    img = dg.image(1, resolution=(20, 20))
    assert img.shape == (20, 20) and img.max() > 0
    assert dg.entropy(1) >= 0
    assert dg.total_persistence(1) > 0


def test_diagram_distances():
    a = tg.PointCloud(circle(seed=0)).diagrams()
    b = tg.PointCloud(circle(seed=1)).diagrams()
    c = tg.PointCloud(clusters()).diagrams()
    assert a.bottleneck(b, 1) < a.bottleneck(c, 1)
    assert a.wasserstein(b, 1) < a.wasserstein(c, 1)


# ---------------------------------------------------------------- RTD

def test_rtd_identical_clouds_is_zero():
    x = circle(80)
    cmp = tg.ComparePointClouds(tg.PointCloud(x), tg.PointCloud(x.copy()))
    assert cmp.rtd(dims=(1,)) < 1e-10


def test_rtd_detects_topology_change():
    n = 80
    x = circle(n)
    rng = np.random.default_rng(2)
    y = rng.normal(0, 1, (n, 2))  # same points count, no loop
    x_pc, y_pc = tg.PointCloud(x, name="circle"), tg.PointCloud(y, name="blob")
    same = tg.ComparePointClouds(x_pc, tg.PointCloud(x + rng.normal(0, 0.01, x.shape)))
    diff = tg.ComparePointClouds(x_pc, y_pc)
    assert diff.rtd() > 5 * same.rtd()


def test_rtd_modes_and_asymmetry():
    n = 60
    x, y = circle(n), clusters(n)
    cmp = tg.ComparePointClouds(tg.PointCloud(x), tg.PointCloud(y))
    det = cmp.rtd(mode="min", symmetric=True, return_details=True)
    assert det["rtd"] == pytest.approx(0.5 * (det["rtd_ab"] + det["rtd_ba"]))
    assert cmp.rtd(mode="max") >= 0
    assert cmp.rtd(spec=tg.FiltrationSpec(kind="dtm", max_dim=1)) >= 0
    assert cmp.rtd(batch=40, trials=2) >= 0


def test_cross_barcode_shapes():
    x, y = circle(50), clusters(50)
    cmp = tg.ComparePointClouds(tg.PointCloud(x), tg.PointCloud(y))
    bar = cmp.cross_barcode("AB", mode="min")
    assert 0 in bar and 1 in bar


# ---------------------------------------------------------------- similarity

def test_cka_invariances():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(100, 8))
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    y = 3.0 * x @ q  # orthogonal + isotropic scale
    assert tg.cka(x, y) == pytest.approx(1.0, abs=1e-6)
    assert tg.cka(x, y, debiased=True) == pytest.approx(1.0, abs=1e-3)
    z = rng.normal(size=(100, 8))
    assert tg.cka(x, z) < 0.5


def test_procrustes_recovers_rotation():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(60, 5))
    q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    res = tg.procrustes(x, x @ q)
    assert res["distance"] == pytest.approx(0.0, abs=1e-8)
    assert res["similarity"] == pytest.approx(1.0, abs=1e-8)


def test_cca_family():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(120, 6))
    y = x @ rng.normal(size=(6, 9))  # invertible-linear related
    assert tg.svcca(x, y, var_threshold=0.999) == pytest.approx(1.0, abs=1e-6)
    assert tg.pwcca(x, y) == pytest.approx(1.0, abs=1e-6)


def test_rsa_self_is_one():
    pc = tg.PointCloud(circle())
    assert tg.ComparePointClouds(pc, pc).rsa() == pytest.approx(1.0)


def test_gromov_wasserstein_runs():
    x, y = circle(40), clusters(40)
    cmp = tg.ComparePointClouds(tg.PointCloud(x), tg.PointCloud(y))
    same = tg.ComparePointClouds(tg.PointCloud(x), tg.PointCloud(x.copy()))
    assert cmp.gromov_wasserstein() > same.gromov_wasserstein()


# ---------------------------------------------------------------- geo & geometry

def test_haversine_paris_london():
    pc = tg.PointCloud.from_latlon([48.8566, 51.5074], [2.3522, -0.1278])
    d = pc.distance_matrix()[0, 1]
    assert d == pytest.approx(343.5, rel=0.02)  # km


def test_rsa_representation_vs_geolocation():
    # representations that ARE noisy 3D embeddings of points on the sphere
    rng = np.random.default_rng(6)
    lat = rng.uniform(-60, 60, 80)
    lon = rng.uniform(-180, 180, 80)
    xyz = np.column_stack([
        np.cos(np.radians(lat)) * np.cos(np.radians(lon)),
        np.cos(np.radians(lat)) * np.sin(np.radians(lon)),
        np.sin(np.radians(lat)),
    ])
    reps = tg.PointCloud(xyz + rng.normal(0, 0.01, xyz.shape),
                         metadata={"lat": lat, "lon": lon}, name="reps")
    geo = reps.geo()
    r = tg.ComparePointClouds(reps, geo).rsa()
    assert r > 0.9


def test_intrinsic_dim_plane_in_10d():
    rng = np.random.default_rng(7)
    x2 = rng.normal(size=(400, 2))
    emb = np.hstack([x2, np.zeros((400, 8))]) @ np.linalg.qr(rng.normal(size=(10, 10)))[0]
    est = tg.intrinsic_dim(emb, method="twonn")
    assert 1.5 < est < 2.6
    panel = tg.intrinsic_dim(emb, method="all")
    assert set(panel) == {"twonn", "mle", "lpca", "corrint"}


def test_morans_i_smooth_vs_random():
    rng = np.random.default_rng(8)
    lat = rng.uniform(-60, 60, 150)
    lon = rng.uniform(-180, 180, 150)
    smooth = np.sin(np.radians(lat))  # spatially smooth signal
    noise = rng.normal(size=150)
    assert tg.geo.morans_i(smooth, lat, lon) > 0.5
    assert abs(tg.geo.morans_i(noise, lat, lon)) < 0.3


# ---------------------------------------------------------------- pointcloud mechanics

def test_subsample_preserves_correspondence():
    x, y = circle(100), circle(100, r=2.0)
    a, b = tg.PointCloud(x, metadata={"i": np.arange(100)}), tg.PointCloud(y)
    sub_a, idx = a.subsample(30, method="fps", return_indices=True)
    sub_b = b.take(idx)
    assert len(sub_a) == len(sub_b) == 30
    assert (sub_a.metadata["i"].to_numpy() == idx).all()
    tg.ComparePointClouds(sub_a, sub_b).rtd()  # runs


def test_parallel_and_torch_backend_equivalence():
    # torch backend: float32/GPU distances when CUDA is present (loose
    # tolerance), exact sklearn fallback otherwise
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 24))
    d_sk = tg.PointCloud(x, dist_backend="sklearn").distance_matrix()
    d_tt = tg.PointCloud(x, dist_backend="torch").distance_matrix()
    try:
        import torch

        cuda = torch.cuda.is_available()
    except ImportError:
        cuda = False
    if cuda:
        np.testing.assert_allclose(d_sk, d_tt, rtol=1e-4, atol=1e-4)
        # float64 points give a float64 result; float32 points are not upcast
        # (the GPU computes in float32 either way)
        assert d_tt.dtype == np.float64
        d32 = tg.PointCloud(x.astype(np.float32),
                            dist_backend="torch").distance_matrix()
        assert d32.dtype == np.float32
    else:
        np.testing.assert_allclose(d_sk, d_tt)
    # RTD trials: n_jobs>1 gives identical results to sequential
    cmp = tg.ComparePointClouds(tg.PointCloud(circle(seed=0)), tg.PointCloud(circle(seed=1)))
    assert cmp.rtd(batch=60, trials=4, seed=0, n_jobs=1) == pytest.approx(
        cmp.rtd(batch=60, trials=4, seed=0, n_jobs=2))


def test_float16_storage_is_kept():
    """float16 points are stored as given and give the same values as float32 points."""
    rng = np.random.default_rng(1)
    x16 = rng.normal(size=(80, 6)).astype(np.float16)
    pc16 = tg.PointCloud(x16, metric="cosine")
    assert pc16.points.dtype == np.float16
    pc32 = tg.PointCloud(x16.astype(np.float32), metric="cosine")
    np.testing.assert_array_equal(pc16.distance_matrix(), pc32.distance_matrix())
    assert pc16.take(np.arange(10)).points.dtype == np.float16
    np.testing.assert_array_equal(pc16.embed("pca"), pc32.embed("pca"))
    np.testing.assert_array_equal(pc16.provider().block(np.arange(20)),
                                  pc32.provider().block(np.arange(20)))


def test_subsample_fps_lazy_rows(monkeypatch):
    """FPS through provider rows picks the dense path's points without an n x n matrix."""
    import tagada.pointcloud as pcm

    x = np.vstack([circle(300, seed=3), circle(200, r=3.0, seed=4)])
    _, i_dense = tg.PointCloud(x).subsample(40, "fps", seed=2, return_indices=True)
    lazy_pc = tg.PointCloud(x)
    _, i_lazy = lazy_pc.subsample(40, "fps", seed=2, return_indices=True, lazy=True)
    np.testing.assert_array_equal(i_dense, i_lazy)
    assert not lazy_pc._dm_cache  # no dense matrix materialized
    # auto: above LAZY_THRESHOLD the provider path is taken
    monkeypatch.setattr(pcm, "LAZY_THRESHOLD", 100)
    auto_pc = tg.PointCloud(x.astype(np.float32))
    _, i_auto = auto_pc.subsample(40, "fps", seed=2, return_indices=True)
    assert not auto_pc._dm_cache
    np.testing.assert_array_equal(i_auto, i_dense)
    lat, lon = np.linspace(-60, 60, 300), np.linspace(-170, 170, 300)
    geo = tg.PointCloud.from_latlon(lat, lon)
    _, g_lazy = geo.subsample(25, "fps", return_indices=True, lazy=True)
    _, g_dense = geo.subsample(25, "fps", return_indices=True, lazy=False)
    np.testing.assert_array_equal(g_lazy, g_dense)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_normalize_matrix_chunked_is_exact(monkeypatch, dtype):
    """Chunked off-diagonal statistics equal the dense reductions (mean: to rounding)."""
    import tagada.pointcloud as pcm

    rng = np.random.default_rng(5)
    for n, rnd in ((157, False), (230, True)):  # rnd: many ties
        dm = tg.PointCloud(rng.normal(size=(n, 4))).distance_matrix().astype(dtype)
        if rnd:
            dm = np.round(dm, 1).astype(dtype)
        ref = {nm: pcm.normalize_matrix(dm, nm)
               for nm in ("quantile", "median", "mean", "max")}
        monkeypatch.setattr(pcm, "_OFFDIAG_CHUNKED_MIN_N", 10)
        monkeypatch.setattr(pcm, "_OFFDIAG_CHUNK_ENTRIES", 1009)
        monkeypatch.setattr(pcm, "_OFFDIAG_SAMPLE", 300)
        for nm, r in ref.items():
            got = pcm.normalize_matrix(dm, nm)
            assert got.dtype == r.dtype
            if nm == "mean":
                np.testing.assert_allclose(got, r, rtol=1e-6)
            else:
                np.testing.assert_array_equal(got, r)
        monkeypatch.undo()
    with pytest.raises(ValueError):
        pcm.normalize_matrix(dm, "nope")


def test_precomputed_metric():
    x = circle(50)
    dm = tg.PointCloud(x).distance_matrix()
    pc = tg.PointCloud(dm, metric="precomputed")
    dg = pc.diagrams(tg.FiltrationSpec(max_dim=1))
    assert dg.lifetimes(1).max() > 1.0


# ---------------------------------------------------------------- viz & io

def test_viz_figures_and_report(tmp_path):
    import plotly.graph_objects as go

    pc = tg.PointCloud(circle(), metadata={"lat": np.linspace(-60, 60, 120),
                                           "lon": np.linspace(-170, 170, 120)}, name="c")
    dg = pc.diagrams(tg.FiltrationSpec(max_dim=1))
    figs = [dg.plot(), dg.plot_barcode(), dg.plot_landscape(1),
            dg.plot_betti_curves(), dg.plot_image(1),
            pc.plot(method="pca", color="lat"), pc.plot_geo(color="lat")]
    assert all(isinstance(f, go.Figure) for f in figs)
    out = tg.viz.report([("sec", f) for f in figs], str(tmp_path / "r.html"))
    text = open(out, encoding="utf-8").read()
    assert "plotly" in text and text.count("<h2>") == len(figs)


def test_webdataset_roundtrip(tmp_path):
    tar_path = tmp_path / "shard-000000.tar"
    rng = np.random.default_rng(9)
    with tarfile.open(tar_path, "w") as tf:
        for i in range(10):
            buf = _io.BytesIO()
            np.save(buf, rng.normal(size=16))
            data = buf.getvalue()
            info = tarfile.TarInfo(f"sample{i:04d}.npy")
            info.size = len(data)
            tf.addfile(info, _io.BytesIO(data))
            meta = json.dumps({"latitude": float(i), "longitude": float(2 * i),
                               "city": f"c{i}"}).encode()
            info = tarfile.TarInfo(f"sample{i:04d}.json")
            info.size = len(meta)
            tf.addfile(info, _io.BytesIO(meta))
    pc = tg.load_webdataset(str(tar_path))
    assert pc.points.shape == (10, 16)
    assert {"key", "latitude", "longitude", "city"} <= set(pc.metadata.columns)
    geo = pc.geo(lat="latitude", lon="longitude")
    assert geo.distance_matrix()[0, 1] > 0
