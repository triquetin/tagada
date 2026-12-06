"""Multi-representation webdataset loading, control representation, geo report."""

import io as _io
import json
import tarfile

import numpy as np
import pandas as pd
import pytest

import tagada as tg
from tagada import osv5m_vlm


def make_shard(path, n=40, seed=0):
    """Write an osv5m_vlm-style shard: <id>.json + <id>.good.npy + <id>.noise.npy.

    'good' linearly embeds the coordinates, 'noise' is unrelated. Returns (lat, lon).
    """
    rng = np.random.default_rng(seed)
    lat = rng.uniform(-60, 60, n)
    lon = rng.uniform(-170, 170, n)
    la, lo = np.radians(lat), np.radians(lon)
    xyz = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    proj = rng.normal(size=(3, 8))
    good = xyz @ proj + rng.normal(0, 0.01, (n, 8))
    noise = rng.normal(size=(n, 16))

    def npy_bytes(a):
        buf = _io.BytesIO()
        np.save(buf, a)
        return buf.getvalue()

    with tarfile.open(path, "w") as tf:
        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, _io.BytesIO(data))

        for i in range(n):
            key = f"{i:06d}"
            add(f"{key}.json", json.dumps(
                {"latitude": float(lat[i]), "longitude": float(lon[i]),
                 "country": "xx"}).encode())
            add(f"{key}.good.npy", npy_bytes(good[i]))
            add(f"{key}.noise.npy", npy_bytes(noise[i]))
    return lat, lon


@pytest.fixture()
def shard(tmp_path):
    p = tmp_path / "shard-000000.tar"
    lat, lon = make_shard(p)
    return p, lat, lon


def test_discover_representations(shard):
    p, _, _ = shard
    assert tg.discover_representations(str(p)) == ["good", "noise"]


def test_load_webdataset_multi(shard):
    p, lat, lon = shard
    clouds = tg.load_webdataset_multi(str(p))
    assert set(clouds) == {"good", "noise"}
    assert clouds["good"].points.shape == (40, 8)
    assert clouds["noise"].points.shape == (40, 16)
    md = clouds["good"].metadata
    pd.testing.assert_frame_equal(md, clouds["noise"].metadata)  # shared content
    np.testing.assert_allclose(md["latitude"], lat)
    # subset selection works too
    only = tg.load_webdataset_multi(str(p), rep_names=["noise"])
    assert set(only) == {"noise"}


def test_pooling_and_dtype(tmp_path):
    """Token-level (T, d) entries are pooled to d-vectors, stored float32."""
    p = tmp_path / "tok-000000.tar"
    rng = np.random.default_rng(0)
    toks = rng.normal(size=(6, 5, 8))  # 6 samples, 5 tokens, dim 8

    def npy_bytes(a):
        buf = _io.BytesIO()
        np.save(buf, a)
        return buf.getvalue()

    with tarfile.open(p, "w") as tf:
        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, _io.BytesIO(data))

        for i in range(6):
            add(f"{i:04d}.json", json.dumps({"latitude": 1.0 * i,
                                             "longitude": 2.0 * i}).encode())
            add(f"{i:04d}.tok.npy", npy_bytes(toks[i]))

    with pytest.warns(UserWarning, match="reduced via 'mean'"):
        clouds = tg.load_webdataset_multi(str(p), progress=False)
    pc = clouds["tok"]
    assert pc.points.shape == (6, 8)
    assert pc.points.dtype == np.float32
    np.testing.assert_allclose(pc.points, toks.mean(axis=1), rtol=1e-6)

    first = tg.load_webdataset_multi(str(p), pool="first", progress=False)["tok"]
    np.testing.assert_allclose(first.points, toks[:, 0], rtol=1e-6)

    with pytest.warns(UserWarning, match="'flatten'"):
        flat = tg.load_webdataset_multi(str(p), pool=None, dtype=np.float64,
                                        progress=False)["tok"]
    assert flat.points.shape == (6, 40) and flat.points.dtype == np.float64


def _backing_file(a):
    """Filename of the np.memmap an array view is backed by (or None)."""
    while a is not None and not isinstance(a, np.memmap):
        a = getattr(a, "base", None)
    return None if a is None else str(a.filename)


def test_memmap_cache_roundtrip(shard, tmp_path, monkeypatch):
    p, lat, _ = shard
    cache = tmp_path / "cache"
    ram = tg.load_webdataset_multi(str(p), memmap=False, progress=False)
    first = tg.load_webdataset_multi(str(p), cache_dir=cache, progress=False)
    for name in ("good", "noise"):
        pts = first[name].points
        assert _backing_file(pts) is not None
        assert str(cache) in _backing_file(pts)
        assert not pts.flags.writeable
        assert ram[name].points.flags.writeable and _backing_file(ram[name].points) is None
        np.testing.assert_array_equal(pts, ram[name].points)
        assert pts.dtype == ram[name].points.dtype == np.float32
        pd.testing.assert_frame_equal(first[name].metadata, ram[name].metadata)
    # second identical call: cache hit, the shard is not read at all
    from tagada import io as tio

    def no_read(*a, **k):
        raise AssertionError("shard re-read on a cache hit")

    monkeypatch.setattr(tio, "_iter_tar_samples", no_read)
    again = tg.load_webdataset_multi(str(p), rep_names=["noise"], cache_dir=cache,
                                     progress=False)
    np.testing.assert_array_equal(again["noise"].points, ram["noise"].points)
    pd.testing.assert_frame_equal(again["noise"].metadata, ram["noise"].metadata)
    monkeypatch.undo()
    # a different key (limit) is a separate entry
    lim = tg.load_webdataset_multi(str(p), limit=7, cache_dir=cache, progress=False)
    assert lim["good"].points.shape == (7, 8)
    np.testing.assert_array_equal(lim["good"].points, ram["good"].points[:7])
    # changed shard -> new key -> re-read
    import os

    os.utime(p, ns=(os.stat(p).st_atime_ns, os.stat(p).st_mtime_ns + 10**9))
    calls = []
    orig = tio._iter_tar_samples
    monkeypatch.setattr(tio, "_iter_tar_samples",
                        lambda *a, **k: calls.append(1) or orig(*a, **k))
    tg.load_webdataset_multi(str(p), cache_dir=cache, progress=False)
    assert calls


def test_memmap_partial_cache(shard, tmp_path, monkeypatch):
    """Cache entries are per representation: a later call reads only the missing ones."""
    from tagada import io as tio

    p, _, _ = shard
    cache = tmp_path / "cache"
    tg.load_webdataset_multi(str(p), rep_names=["good"], cache_dir=cache,
                             progress=False)
    seen = []
    orig = tio._iter_tar_samples

    def spy(path, want=None):
        for sample in orig(path, want):
            seen.append(set(sample) - {"__key__"})
            yield sample

    monkeypatch.setattr(tio, "_iter_tar_samples", spy)
    both = tg.load_webdataset_multi(str(p), cache_dir=cache, progress=False)
    assert set(both) == {"good", "noise"}
    # the main pass (last 40 samples; the first ones are name discovery)
    # reads only the missing representation: no good.npy, no json
    assert len(seen) >= 40 and all(s == {"noise.npy"} for s in seen[-40:])
    ram = tg.load_webdataset_multi(str(p), memmap=False, progress=False)
    for nm in ("good", "noise"):
        np.testing.assert_array_equal(both[nm].points, ram[nm].points)
        pd.testing.assert_frame_equal(both[nm].metadata, ram[nm].metadata)


def test_memmap_default_location_and_env(shard, tmp_path, monkeypatch):
    p, _, _ = shard
    clouds = tg.load_webdataset_multi(str(p), progress=False)
    assert (p.parent / ".tagada_cache").is_dir()
    assert ".tagada_cache" in _backing_file(clouds["good"].points)
    env_dir = tmp_path / "envcache"
    monkeypatch.setenv("TAGADA_CACHE_DIR", str(env_dir))
    clouds = tg.load_webdataset_multi(str(p), progress=False)
    assert str(env_dir) in _backing_file(clouds["good"].points)


def test_memmap_pooling_warning_on_cache_hit(tmp_path):
    p = tmp_path / "tok-000000.tar"
    rng = np.random.default_rng(1)
    with tarfile.open(p, "w") as tf:
        for i in range(5):
            for name, data in ((f"{i:04d}.json", json.dumps({"latitude": 1.0}).encode()),
                               (f"{i:04d}.tok.npy", _npy(rng.normal(size=(3, 4))))):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tf.addfile(info, _io.BytesIO(data))
    for _ in range(2):  # fresh, then cached: same warning, same values
        with pytest.warns(UserWarning, match="reduced via 'mean'"):
            pc = tg.load_webdataset_multi(str(p), progress=False)["tok"]
        assert pc.points.shape == (5, 4)


def _npy(a):
    buf = _io.BytesIO()
    np.save(buf, a)
    return buf.getvalue()


def test_tar_reader_skips_unneeded_members(tmp_path, monkeypatch):
    """Image (and unrequested representation) members are never read."""
    p = tmp_path / "img-000000.tar"
    rng = np.random.default_rng(2)
    with tarfile.open(p, "w") as tf:
        for i in range(6):
            for name, data in ((f"{i:04d}.jpg", rng.bytes(5000)),
                               (f"{i:04d}.json", json.dumps({"latitude": i}).encode()),
                               (f"{i:04d}.a.npy", _npy(rng.normal(size=4))),
                               (f"{i:04d}.b.npy", _npy(rng.normal(size=4)))):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tf.addfile(info, _io.BytesIO(data))
    read = []
    orig = tarfile.TarFile.extractfile

    def spy(self, member):
        read.append(member.name.partition(".")[2])
        return orig(self, member)

    monkeypatch.setattr(tarfile.TarFile, "extractfile", spy)
    for memmap in (False, True):
        read.clear()
        clouds = tg.load_webdataset_multi(str(p), rep_names=["a"], memmap=memmap,
                                          cache_dir=tmp_path / "c", progress=False)
        assert set(clouds) == {"a"} and clouds["a"].points.shape == (6, 4)
        assert set(read) == {"json", "a.npy"}
    read.clear()
    assert tg.discover_representations(str(p)) == ["a", "b"]
    assert "jpg" not in read and "json" not in read


def _worker_backing(prov, i):
    a = prov.x
    while a is not None and not isinstance(a, np.memmap):
        a = getattr(a, "base", None)
    return None if a is None else str(a.filename)


def test_joblib_passes_memmap_by_name(tmp_path):
    """Memmap-backed points reach loky workers by filename; in-RAM points are dumped."""
    from tagada._dist import MetricDist
    from tagada._parallel import pmap

    p = tmp_path / "big-000000.tar"
    rng = np.random.default_rng(3)
    with tarfile.open(p, "w") as tf:  # 2 MB of features > joblib's 1 MB threshold
        for i in range(256):
            for name, data in ((f"{i:05d}.json", b"{}"),
                               (f"{i:05d}.f.npy", _npy(rng.normal(size=2048).astype(np.float32)))):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tf.addfile(info, _io.BytesIO(data))
    pc = tg.load_webdataset_multi(str(p), cache_dir=tmp_path / "c", progress=False)["f"]
    prov = MetricDist(pc.points, "cosine")
    own = _backing_file(pc.points)
    names = pmap(2, _worker_backing, [(prov, i) for i in range(4)])
    assert names == [own] * 4
    ram = MetricDist(np.array(pc.points), "cosine")
    names = pmap(2, _worker_backing, [(ram, i) for i in range(4)])
    assert all(nm is not None and nm != own for nm in names)  # joblib's dump


def test_load_webdataset_single_named(shard):
    p, _, _ = shard
    pc = tg.load_webdataset(str(p), rep_key="good")
    assert pc.points.shape == (40, 8) and pc.name == "good"


def test_control_representation_reconstructs_coordinates():
    rng = np.random.default_rng(0)
    lat = rng.uniform(-60, 60, 100)
    lon = rng.uniform(-170, 170, 100)
    ctrl = tg.geo.control_representation(lat, lon, n_extra=13)
    assert ctrl.shape == (100, 16)
    # first 3 dims are an exact sphere embedding: RSA with great-circle ~ 1
    geo = tg.PointCloud.from_latlon(lat, lon)
    first3 = tg.PointCloud(ctrl[:, :3])
    assert tg.ComparePointClouds(first3, geo).rsa() > 0.98
    # full control is diluted but still geographically informative
    full = tg.PointCloud(ctrl)
    r_full = tg.ComparePointClouds(full, geo).rsa()
    assert 0.0 < r_full < 0.98


def test_osv5m_load_adds_control(shard):
    p, lat, lon = shard
    clouds, la, lo = osv5m_vlm.load(str(p), with_control=True, control_extra_dims=5)
    assert set(clouds) == {"good", "noise", "control"}
    assert clouds["control"].points.shape == (40, 8)
    np.testing.assert_allclose(la, lat)


def test_geo_report_end_to_end(shard, tmp_path):
    p, lat, lon = shard
    clouds, la, lo = osv5m_vlm.load(str(p))
    out = tmp_path / "rep"
    # clean, non-truncated filtration so the ranking is reliable at test scale
    # (the defaults are exercised by test_geo_report_default_spec_runs)
    results = tg.geo.geo_report(
        clouds, la, lo, out, n=40, rtd_batch=40, rtd_trials=1, gw_n=30,
        spec=tg.FiltrationSpec(kind="dtm", max_dim=1), pca_dim=None,
        embed_method="pca", seed=0,
    )
    assert (out / "report.html").exists()
    assert (out / "report.json").exists()
    assert (out / "scores.csv").exists()
    # parsable json with the requested RTD structure: both modes, both directions
    loaded = json.loads((out / "report.json").read_text())
    assert set(loaded["representations"]) == {"good", "noise", "control"}
    for name, r in loaded["representations"].items():
        rtd = r["vs_coordinates"]["rtd"]
        for mode in ("min", "max"):
            assert {"ab", "ba", "sym"} <= set(rtd[mode])
        assert "intrinsic_dim" in r
    # the geometry-respecting model beats pure noise on RSA and RTD(min)
    good = loaded["representations"]["good"]["vs_coordinates"]
    noise = loaded["representations"]["noise"]["vs_coordinates"]
    assert good["rsa_spearman"] > noise["rsa_spearman"]
    assert good["rtd"]["min"]["sym"] < noise["rtd"]["min"]["sym"]
    # csv table has one row per representation
    df = pd.read_csv(out / "scores.csv", index_col=0)
    assert set(df.index) == {"good", "noise", "control"}
    assert "vs_coordinates.rtd.min.ab" in df.columns
    # html includes a tabbed RTD panel per representation, with all viz tabs
    # and all four min/max x direction cross-barcodes
    html = (out / "report.html").read_text(encoding="utf-8")
    for name in ("good", "noise", "control"):
        assert f"{name} — R-Cross-Barcode views" in html
    for tab in ("Diagram", "Barcode", "Landscape", "Betti curve", "Image"):
        assert f">{tab}</button>" in html


def test_geo_report_default_spec_runs(shard, tmp_path):
    """The default filtration runs end-to-end and the settings are recorded."""
    p, lat, lon = shard
    clouds, la, lo = osv5m_vlm.load(str(p))
    out = tmp_path / "rep"
    res = tg.geo.geo_report(clouds, la, lo, out, n=40, rtd_batch=40, rtd_trials=1,
                            gw_n=0, embed_method="pca", pca_dim=4, seed=0)
    assert res["settings"]["filtration"]["kind"] == "dtm-sparse"
    assert res["settings"]["filtration"]["max_edge_length"] is None
    assert res["settings"]["pca_dim"] == 4  # explicitly requested here (off by default)
    # pca_dim=4 < dim(8/16/32) so reduction is recorded on every rep
    for name, r in res["representations"].items():
        assert r.get("pca_reduced_to") == 4
        assert 0.0 < r["pca_variance_kept"] <= 1.0
        for mode in ("min", "max"):
            assert {"ab", "ba", "sym"} <= set(r["vs_coordinates"]["rtd"][mode])


def test_geo_decodability_and_align():
    rng = np.random.default_rng(0)
    lat = rng.uniform(-60, 60, 400); lon = rng.uniform(-170, 170, 400)
    ctrl = tg.geo.control_representation(lat, lon, n_extra=13)  # coords in first 3 dims
    noise = rng.normal(size=(400, 16))
    dc = tg.geo.geo_decodability(ctrl, lat, lon, seed=0)
    dn = tg.geo.geo_decodability(noise, lat, lon, seed=0)
    assert dc["r2"] > 0.95 and dc["km_median"] < 500      # coords are decodable
    assert dn["r2"] < 0.3                                 # noise is not
    # probe projection is the 3-d decoded location; RSA to true coords ~ 1
    proj = tg.geo.geo_align(ctrl, lat, lon, method="probe")
    assert proj.shape == (400, 3)
    assert tg.ComparePointClouds(tg.PointCloud(proj), tg.PointCloud.from_latlon(lat, lon)).rsa() > 0.95
    assert tg.geo.geo_align(ctrl, lat, lon, method="pls", k=8).shape == (400, 8)


def test_geo_report_aligned_track(shard, tmp_path):
    p, lat, lon = shard
    clouds, la, lo = osv5m_vlm.load(str(p))
    out = tmp_path / "rep"
    res = tg.geo.geo_report(clouds, la, lo, out, n=40, rtd_batch=40, rtd_trials=1,
                            gw_n=0, spec=tg.FiltrationSpec(kind="dtm", max_dim=1),
                            geo_align_method="probe", embed_method="pca", seed=0)
    assert res["settings"]["geo_align_method"] == "probe"
    for name, r in res["representations"].items():
        ga = r["geo_aligned"]
        assert ga["method"] == "probe" and ga["k"] == 3
        assert {"r2", "km_median", "km_mean"} <= set(ga["decodability"])
        for mode in ("min", "max"):
            assert {"ab", "ba", "sym"} <= set(ga["rtd"][mode])
    # the coordinate-encoding 'good' rep decodes better than pure noise
    assert (res["representations"]["good"]["geo_aligned"]["decodability"]["r2"]
            > res["representations"]["noise"]["geo_aligned"]["decodability"]["r2"])
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "[geo-aligned]" in html


def test_geo_report_checkpoint_resume(shard, tmp_path):
    """Checkpoints let a killed run resume without recomputing."""
    p, lat, lon = shard
    clouds, la, lo = osv5m_vlm.load(str(p))
    out = tmp_path / "rep"
    kw = dict(n=40, rtd_batch=30, rtd_trials=1, gw_n=0, embed_method="pca", seed=0)

    # first pass: compute everything; checkpoints appear
    tg.geo.geo_report(clouds, la, lo, out, **kw)
    ck = out / "checkpoints"
    assert {f.stem for f in ck.glob("*.json")} == {"good", "noise", "control"}
    good_ckpt = json.loads((ck / "good.json").read_text())
    assert "scores" in good_ckpt and "figures" in good_ckpt and "elapsed_s" in good_ckpt

    # drop one checkpoint + mark the others so we can tell they were NOT recomputed
    (ck / "good.json").unlink()
    sentinel = json.loads((ck / "noise.json").read_text())
    sentinel["scores"]["_sentinel"] = 123
    (ck / "noise.json").write_text(json.dumps(sentinel))

    # second pass with resume=True: 'good' recomputed, 'noise'/'control' loaded
    res = tg.geo.geo_report(clouds, la, lo, out, resume=True, **kw)
    assert (ck / "good.json").exists()  # recomputed
    assert res["representations"]["noise"].get("_sentinel") == 123  # loaded, not recomputed
    # aggregate report reflects all three again
    loaded = json.loads((out / "report.json").read_text())
    assert set(loaded["representations"]) == {"good", "noise", "control"}


def test_cli_main(shard, tmp_path, capsys):
    p, _, _ = shard
    out = tmp_path / "cli_out"
    rc = osv5m_vlm.main([
        str(p), "--out", str(out), "--n", "40", "--rtd-batch", "30",
        "--rtd-trials", "1", "--gw-n", "0", "--embed", "pca",
        "--control-extra-dims", "5",
    ])
    assert rc == 0
    assert (out / "report.html").exists() and (out / "report.json").exists()
    assert "control" in capsys.readouterr().out


def test_cli_list(shard, capsys):
    p, _, _ = shard
    assert osv5m_vlm.main([str(p), "--list"]) == 0
    assert capsys.readouterr().out.split() == ["good", "noise"]
