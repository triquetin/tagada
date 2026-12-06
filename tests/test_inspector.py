"""Fiber-component inspector: image store, state build, app construction."""

import io
import json
import tarfile

import numpy as np
import pytest

import tagada as tg
from tagada.inspector import ImageStore, build_state, create_app


@pytest.fixture(autouse=True)
def _isolated_sessions(tmp_path, monkeypatch):
    """Keep autosaved sessions out of ~/.tagada/sessions during tests."""
    monkeypatch.setenv("TAGADA_SESSION_DIR", str(tmp_path / "sessions"))


@pytest.fixture()
def img_shard(tmp_path):
    """Tiny shard: 24 images (2 color families = 2 fiber components) with
    features separated accordingly, spread over 2 lon regions."""
    from PIL import Image

    rng = np.random.default_rng(0)
    path = tmp_path / "imgs-000000.tar"
    lat = rng.uniform(40, 50, 24)
    lon = np.where(np.arange(24) < 12, rng.uniform(0, 5, 24),
                   rng.uniform(20, 25, 24))  # regions independent of family
    with tarfile.open(path, "w") as tf:
        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

        for i in range(24):
            key = f"im{i:04d}"
            fam = i % 2  # two visual families
            img = Image.new("RGB", (64, 64),
                            (200, 40, 40) if fam == 0 else (40, 40, 200))
            buf = io.BytesIO()
            img.save(buf, "JPEG")
            add(f"{key}.jpg", buf.getvalue())
            feat = np.array([fam * 5.0, 0.0]) + rng.normal(0, 0.1, 2)
            fbuf = io.BytesIO()
            np.save(fbuf, feat)
            add(f"{key}.feat.npy", fbuf.getvalue())
            add(f"{key}.json", json.dumps({"latitude": float(lat[i]),
                                           "longitude": float(lon[i])}).encode())
    return path, lat, lon


def test_image_store(img_shard, tmp_path):
    path, _, _ = img_shard
    store = ImageStore(str(path), cache_dir=tmp_path / "thumbs")
    assert len(store) == 24
    b64 = store.thumbnail_b64("im0003")
    assert b64 and b64.startswith("data:image/jpeg;base64,")
    assert (tmp_path / "thumbs" / "im0003.jpg").exists()
    # cached second call returns identical content
    assert store.thumbnail_b64("im0003") == b64
    assert store.thumbnail_b64("missing") is None
    # full-size zoom image
    full = store.full_b64("im0003")
    assert full and full.startswith("data:image/jpeg;base64,")
    assert store.full_b64("missing") is None


def test_detect_reps(img_shard):
    from tagada.inspector import detect_reps

    path, _, _ = img_shard
    assert detect_reps(str(path)) == ["feat"]


def test_shell_app(img_shard):
    from tagada.inspector import create_shell_app

    path, _, _ = img_shard
    app = create_shell_app(default_shards=str(path), default_rep="feat")
    layout = str(app.layout)
    for needle in ("Parameters", "Fibers Visualization", "plateau-mode",
                   "search-btn", "rho-in", "eps-in", "load-btn", "shards",
                   "zoom-wrap", "breaks-list", "breaks-sup"):
        assert needle in layout
    sess = app._tagada_session
    assert sess.state is None and not sess.status["busy"]
    # job bodies: dataset -> manual single-pass search -> load scales
    ok = sess.start_load_dataset(str(path), "feat", "euclidean", None)
    assert ok
    _wait_idle(sess)
    assert sess.pc is not None and len(sess.pc) == 24
    # the reseed closure reports its progress
    rescan = sess._make_rescan(5)
    val = rescan(300.0, 1.0, 123)
    assert isinstance(val, float)
    assert "reseed L1 test #1" in sess.status["msg"]
    sess.start_search("manual", refine=False, l1_dtm=False, backend="numpy")
    _wait_idle(sess)
    assert sess.status["error"] is None, sess.status["error"]
    assert sess.hist and sess.hist[0]["stage"] == "initial scan"
    sess.start_load_scales(300.0, 1.0, l1_dtm=False, backend="numpy")
    _wait_idle(sess)
    assert sess.status["error"] is None, sess.status["error"]
    assert sess.state is not None and sess.loaded == (300.0, 1.0)
    # current_cell maps the loaded scales onto the search grid (black star)
    cell = sess.current_cell(sess.scan)
    assert cell is None or (0 <= cell[0] and 0 <= cell[1])

    # exposed load parameters: min_patch_size, min_overlap, no-diagrams
    sess.start_load_scales(300.0, 1.0, l1_dtm=False, backend="numpy",
                           mps=5, min_overlap=3, with_diagrams=False)
    _wait_idle(sess)
    assert sess.status["error"] is None, sess.status["error"]
    assert sess.state.edge_dists is None          # diagrams skipped
    assert sess.state.counts and max(sess.state.counts.values()) == 2

    # -- manual-plateau grid actions ----------------------------------------
    # selection + refine: 2 rows x 2 cols selected, each cell split in 2 per
    # axis -> 4x4 over the padded bbox
    sess.selected_cells = {(0, 0), (1, 2)}
    sess.start_manual_apply(refine=True)
    _wait_idle(sess)
    assert sess.status["error"] is None, sess.status["error"]
    assert len(sess.hist) == 2
    assert sess.hist[-1]["stage"] == "manual: 2 cells + refine"
    assert len(sess.hist[-1]["rhos"]) == 4 and len(sess.hist[-1]["epss"]) == 4
    assert sess.selected_cells == set() and sess.pending_ext == set()
    # extensions only, no refine: +1 node on each extended axis over the
    # stretched window
    n_eps = len(sess.scan["epss"])
    n_rho = len(sess.scan["rhos"])
    hi = float(sess.scan["epss"][-1])
    rlo = float(sess.scan["rhos"][0])
    sess.pending_ext = {"eps_high", "rho_low"}
    sess.start_manual_apply(refine=False)
    _wait_idle(sess)
    assert sess.status["error"] is None, sess.status["error"]
    h = sess.hist[-1]
    assert h["stage"] == "manual: extend eps_high, rho_low"
    assert len(h["epss"]) == n_eps + 1 and len(h["rhos"]) == n_rho + 1
    assert h["epss"][-1] == pytest.approx(hi * 2)
    assert h["rhos"][0] == pytest.approx(rlo * 0.6)
    # combined: 1 cell selected (kr=1, ke=1) + eps_high (ke->2) + refine
    # (kr->2, ke->4)
    sess.selected_cells = {(0, 0)}
    sess.pending_ext = {"eps_high"}
    sess.start_manual_apply(refine=True)
    _wait_idle(sess)
    assert sess.status["error"] is None, sess.status["error"]
    h = sess.hist[-1]
    assert h["stage"] == "manual: 1 cells + extend eps_high + refine"
    assert len(h["rhos"]) == 2 and len(h["epss"]) == 4

    # voronoi cover + points-per-patch rows (k) through the session
    sess.start_search("manual", refine=False, l1_dtm=False, backend="numpy",
                      cover_kind="voronoi", k=5)
    _wait_idle(sess)
    assert sess.status["error"] is None, sess.status["error"]
    assert sess._sctx["cover_kind"] == "voronoi" and sess._sctx["k"] == 5
    assert all(c["cover"] == "voronoi" for c in sess.scan["cells"].values())
    assert len(sess.scan["rhos"]) <= 3


def test_demote_edge_touching():
    """Only candidates touching a manual window's edge are demoted."""
    from tagada.inspector import _demote_edge_touching

    det = {"best": [(0, 0), (0, 1)], "best_cell": (0, 0), "robust": True,
           "touches_edge": {"eps_low": True, "eps_high": False,
                            "rho_low": False, "rho_high": False}}
    out, demoted = _demote_edge_touching(det)
    assert demoted and out["best"] is None and out["best_cell"] is None
    assert not out["robust"]
    assert det["best"] is not None            # original untouched (copy)
    interior = {"best": [(1, 1)], "best_cell": (1, 1), "robust": True,
                "touches_edge": {"eps_low": False, "eps_high": False,
                                 "rho_low": False, "rho_high": False}}
    out2, demoted2 = _demote_edge_touching(interior)
    assert not demoted2 and out2["best"] == [(1, 1)]
    none_det = {"best": None, "best_cell": None, "robust": False,
                "touches_edge": {"eps_low": True, "eps_high": True,
                                 "rho_low": True, "rho_high": True}}
    out3, demoted3 = _demote_edge_touching(none_det)
    assert not demoted3 and out3["best"] is None


def _wait_idle(sess, timeout=120.0):
    import time

    t0 = time.time()
    while sess.status["busy"]:
        assert time.time() - t0 < timeout, "job timed out"
        time.sleep(0.1)


def test_build_state_and_app(img_shard, tmp_path):
    path, lat, lon = img_shard
    clouds = tg.load_webdataset_multi(str(path), progress=False)
    pc = clouds["feat"]
    st = build_state(pc, lat, lon, rho=300.0, eps=1.0, min_patch_size=5,
                     with_diagrams=False)
    # two visual families -> 2 components in well-sampled patches
    assert st.counts and max(st.counts.values()) == 2
    # Jaccard is always available; diagrams were skipped
    assert st.edge_jaccard is not None and st.edge_dists is None
    assert all(0.0 <= v <= 1.0 for v in st.edge_jaccard.values())
    assert st.edge_overlap is not None and set(st.edge_overlap) == set(st.edge_jaccard)
    assert all(st.edge_overlap[e] >= st.edge_jaccard[e] - 1e-12
               for e in st.edge_jaccard)
    # component -> image keys mapping works
    some_patch = next(i for i, c in st.counts.items() if c == 2)
    arr = st.mapper.clusters[some_patch][0]
    keys = st.keys[arr]
    assert all(str(k).startswith("im") for k in keys)
    # app constructs with the expected panes
    store = ImageStore(str(path), cache_dir=tmp_path / "thumbs")
    app = create_app(st, store)
    layout = str(app.layout)
    assert "map" in layout and "components" in layout and "gallery" in layout
    assert "mapmode" in layout and "hide-overlap" in layout


def test_geo_circle():
    from tagada.inspector import _geo_circle

    la, lo = _geo_circle(45.0, 10.0, 800.0, n=36)
    assert len(la) == 36 and len(lo) == 36
    # every point sits at great-circle distance ~radius from the center
    R = 6371.0088
    la1, lo1 = np.radians(45.0), np.radians(10.0)
    for a, o in zip(la, lo):
        a, o = np.radians(a), np.radians(o)
        d = 2 * R * np.arcsin(np.sqrt(
            np.sin((a - la1) / 2) ** 2
            + np.cos(la1) * np.cos(a) * np.sin((o - lo1) / 2) ** 2))
        assert abs(d - 800.0) < 1.0
    # closed loop
    assert la[0] == pytest.approx(la[-1]) and lo[0] == pytest.approx(lo[-1])


def test_merc_mid_lat():
    from tagada.inspector import _merc_mid_lat

    assert _merc_mid_lat(10.0, 10.0) == pytest.approx(10.0)
    # Mercator stretches high latitudes: projected midpoint is poleward of
    # the arithmetic mean, symmetrically in both hemispheres
    m = _merc_mid_lat(40.0, 60.0)
    assert 50.0 < m < 60.0
    assert _merc_mid_lat(-40.0, -60.0) == pytest.approx(-m)


def test_map_modes(img_shard):
    from tagada.inspector import _map_figure

    path, lat, lon = img_shard
    clouds = tg.load_webdataset_multi(str(path), progress=False)
    pc = clouds["feat"]
    st = build_state(pc, lat, lon, rho=300.0, eps=1.0, min_patch_size=5,
                     with_diagrams=True, l2_max_patch=8, min_overlap=3)
    assert st.edge_dists is not None
    assert st.nerve.number_of_edges() > 0
    assert set(st.edge_dists) == set(st.edge_jaccard)
    for mode in ("plain", "jaccard", "overlap", "drift"):
        fig = _map_figure(st, mode)
        # traces 0/1 are always the empty frontier and picture-marker
        # placeholders (hover targets: dash.Patch / gallery_hover.js)
        assert fig.data[0].name == "frontier" and len(fig.data[0].lat) == 0
        assert fig.data[1].name == "pic-marker" and len(fig.data[1].lat) == 0
        # last two traces stay the clickable midpoints and pi0 patch markers
        cds = [t.customdata for t in fig.data if t.customdata is not None]
        assert any(cd[0][0] == "edge" for cd in cds)
        assert any(cd[0][0] == "patch" for cd in cds)
    # midpoint hover text reports the overlap image count
    mids = next(t for t in _map_figure(st).data
                if t.customdata is not None and t.customdata[0][0] == "edge")
    assert all("images in overlap" in tx for tx in mids.text)
    # overlap flags (gallery edge context): cover.patches is a list of arrays
    from tagada.inspector import _overlap_flags

    i, j = next(iter(st.nerve.edges()))
    arr = st.mapper.clusters[i][0]
    flags = _overlap_flags(st, arr, j)
    assert flags.dtype == bool and len(flags) == len(arr)
    assert flags.sum() == np.isin(arr, st.cover.patches[j]).sum()
    assert not _overlap_flags(st, arr, -1).any()       # patch view: no context
    assert not _overlap_flags(st, arr, 10 ** 6).any()  # out of range: safe
    # jaccard mode adds >=1 colored (width 3) edge trace + a colorbar
    fig = _map_figure(st, "jaccard")
    assert any(t.mode == "lines" and t.line.width == 3 for t in fig.data)
    assert any(t.marker.showscale for t in fig.data
               if t.mode == "markers" and t.marker.colorscale is not None)


# ------------------------------------------------- image index + HTTP serving

def test_image_store_index_persisted(img_shard, tmp_path, monkeypatch):
    """The tar index is persisted and reused; a touched shard is re-indexed."""
    import os

    path, _, _ = img_shard
    cache = tmp_path / "thumbs"
    s1 = ImageStore(str(path), cache_dir=cache)
    assert (cache / ImageStore.INDEX_FILE).exists()
    with tarfile.open(path) as tf:
        ref = tf.extractfile("im0005.jpg").read()
    assert s1._read("im0005") == ref
    assert s1._loc["im0005"][1] > 0                 # seekable data offset

    def boom(*a, **k):
        raise AssertionError("re-scanned an unchanged shard")

    monkeypatch.setattr(ImageStore, "_scan_shard", classmethod(boom))
    s2 = ImageStore(str(path), cache_dir=cache)
    assert s2.member_of == s1.member_of and s2.token == s1.token
    assert s2._read("im0005") == ref
    monkeypatch.undo()
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
    s3 = ImageStore(str(path), cache_dir=cache)
    assert s3.token != s1.token and len(s3) == 24   # re-indexed, new URLs


def _dash_call(app, out_needle, values, changed=None, via=None, lists=None):
    """POST one callback through Flask's test client.

    `values` maps 'id.prop' -> value; `via` (an input id) picks among
    callbacks sharing an output; `lists` maps a pattern-matching input id (as
    in callback_map) to the {id, property, value} items the browser sends."""
    key = next(k for k in app.callback_map if out_needle in k
               and (via is None or any(d["id"] == via for d in
                                       app.callback_map[k]["inputs"])))
    cb = app.callback_map[key]

    def deps(lst):
        return [(lists or {}).get(d["id"])
                or {"id": d["id"], "property": d["property"],
                    "value": values.get(f"{d['id']}.{d['property']}")}
                for d in lst]

    specs = key.strip(".").split("...") if key.startswith("..") else [key]
    outputs = [{"id": s.rsplit(".", 1)[0], "property": s.rsplit(".", 1)[1]}
               for s in specs]
    inputs = deps(cb["inputs"])
    body = {"output": key,
            "outputs": outputs if len(outputs) > 1 else outputs[0],
            "inputs": inputs, "state": deps(cb.get("state", [])),
            "changedPropIds": changed
            or [f"{inputs[0]['id']}.{inputs[0]['property']}"]}
    r = app.server.test_client().post("/_dash-update-component", json=body)
    assert r.status_code in (200, 204), r.get_data(as_text=True)[:500]
    return json.loads(r.data) if r.status_code == 200 else {}


def _find_props(obj, prop):
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == prop:
                out.append(v)
            else:
                out += _find_props(v, prop)
    elif isinstance(obj, list):
        for v in obj:
            out += _find_props(v, prop)
    return out


def test_image_routes_and_gallery_urls(img_shard, tmp_path):
    """Images are served by immutable Flask routes; the gallery sends URLs."""
    path, lat, lon = img_shard
    pc = tg.load_webdataset_multi(str(path), progress=False)["feat"]
    st = build_state(pc, lat, lon, rho=300.0, eps=1.0, min_patch_size=5,
                     with_diagrams=False)
    store = ImageStore(str(path), cache_dir=tmp_path / "thumbs")
    app = create_app(st, store)
    client = app.server.test_client()
    r = client.get("/thumb/im0003")
    assert r.status_code == 200 and r.mimetype == "image/jpeg"
    assert "immutable" in r.headers["Cache-Control"]
    assert r.data == store.thumbnail_bytes("im0003")
    r = client.get("/full/im0003")
    assert r.status_code == 200 and r.data == store.full_image("im0003")[0]
    assert client.get("/thumb/missing").status_code == 404
    assert client.get("/full/../../etc").status_code == 404
    i = next(i for i, c in st.counts.items() if c == 2)
    resp = _dash_call(app, "gallery.children",
                      {"sel_comp.data": {"patch": i, "ci": 0, "other": -1},
                       "page.data": 0, "hide-overlap.value": []})
    srcs = _find_props(resp["response"]["gallery"]["children"], "data-src")
    assert srcs and all(s.startswith("/thumb/im") and f"?v={store.token}" in s
                        for s in srcs)
    assert "base64" not in json.dumps(resp)
    assert _find_props(resp, "data-lat")          # map marker hover kept
    # every served URL resolves
    assert all(client.get(s).status_code == 200 for s in srcs)


# ------------------------------------------------------------- render pipeline

def _fake_history():
    from tagada.fiber import plateau_search

    def scan_fn(rhos, epss):
        A, B = len(rhos), len(epss)
        cells = {(a, b): {"fiber_components": 2 if 0.2 <= epss[b] < 0.5 else 1,
                          "delta_B": 1e-4, "n_valid": 10, "n_patches": 10,
                          "s1_local": 0.0}
                 for a in range(A) for b in range(B)}
        return {"rhos": np.asarray(rhos, float),
                "epss": np.asarray(epss, float), "s1": np.zeros((A, B)),
                "s1_local": np.zeros((A, B)), "cells": cells}

    return plateau_search(scan_fn, [1.0, 2.0, 3.0], [0.6, 0.9, 1.4, 2.0],
                          refine=True, verbose=False)


def test_render_pipeline(img_shard):
    """The tick only bumps render-version; renders resend only what changed."""
    from tagada.inspector import create_shell_app

    path, lat, lon = img_shard
    pc = tg.load_webdataset_multi(str(path), progress=False)["feat"]
    st = build_state(pc, lat, lon, rho=300.0, eps=1.0, min_patch_size=5,
                     with_diagrams=False, min_overlap=3)
    scan, det, hist = _fake_history()
    app = create_shell_app()
    sess = app._tagada_session
    with sess.lock:
        sess.hist, sess.scan, sess.det, sess.mode = hist, scan, det, "manual"
        sess.state = st
        sess._set_autofill(2.0, 0.3)
        sess.grid_serial += 1
        sess.hist_serial += 1
    sess.set_status(msg="hello", bump=True)

    tick = _dash_call(app, "render-version.data", {"render-version.data": 0})
    assert set(tick["response"]) == {"status", "render-version"}
    v = tick["response"]["render-version"]["data"]
    idle = _dash_call(app, "render-version.data", {"render-version.data": v})
    assert set(idle["response"]) == {"status"}           # nothing to render

    client = {"render-version.data": v, "mapmode.value": "jaccard"}

    def render():
        resp = _dash_call(app, "grid-tabs.children", client)["response"]
        for cid, prop in (("grid-token", "data"), ("map-token", "data"),
                          ("grid-tabs", "value"), ("autofill-seen", "data")):
            if cid in resp:
                client[f"{cid}.{prop}"] = resp[cid][prop]
        return resp

    r1 = render()
    n_tabs = len([h for h in hist if h.get("scan") is not None]) + 1
    assert len(r1["grid-tabs"]["children"]) == n_tabs
    assert r1["grid-tabs"]["value"] == f"t{n_tabs - 1}"   # final grid shown
    assert r1["manual-ctl"]["style"]["display"] == "flex"
    # map drawn in the radio's mode
    assert client["map-token.data"].endswith(":jaccard")
    widths = [t.get("line", {}).get("width") for t in r1["map"]["figure"]["data"]]
    assert 3 in widths
    assert r1["rho-in"]["value"] == 2.0 and r1["eps-in"]["value"] == 0.3
    # second render, nothing changed: no grid / map / autofill resent
    r2 = render()
    assert not {"grid-tabs", "map", "rho-in", "autofill-seen", "explore-store",
                "sel_comp", "components"} & set(r2)
    # an older tab shown; the loaded cell moves -> grids redrawn, tab kept
    client["grid-tabs.value"] = "t0"
    with sess.lock:
        sess.loaded = (2.0, 0.3)
        sess.grid_serial += 1
    r3 = render()
    assert r3["grid-tabs"]["value"] == "t0" and "map" not in r3
    # a new pass -> the final grid is selected
    with sess.lock:
        sess.hist.append(dict(hist[-1], stage="manual: x"))
        sess.grid_serial += 1
    r4 = render()
    assert len(r4["grid-tabs"]["children"]) == n_tabs + 1
    assert r4["grid-tabs"]["value"] == f"t{n_tabs}"
    # a new state -> map resent (still in the radio's mode)
    st2 = build_state(pc, lat, lon, rho=300.0, eps=1.0, min_patch_size=5,
                      with_diagrams=False, min_overlap=3)
    with sess.lock:
        sess.state = st2
    r5 = render()
    assert "map" in r5 and client["map-token.data"].endswith(":jaccard")
    assert "grid-tabs" not in r5
    # ... and the previous state's selection / exploration are dropped
    assert r5["explore-store"]["data"] is None and r5["sel_comp"]["data"] is None
    assert "Click a patch" in json.dumps(r5["components"]["children"])


def test_grid_click_patch_and_errors(img_shard):
    """Cell toggles patch the grid in place; errors last until the next job."""
    from tagada.inspector import (_final_grid_figure, _sel_rect,
                                  create_shell_app)

    scan, det, hist = _fake_history()
    app = create_shell_app()
    sess = app._tagada_session
    with sess.lock:
        sess.hist, sess.scan, sess.det, sess.mode = hist, scan, det, "manual"
    v0 = sess.status["version"]
    x, y = f"{scan['epss'][1]:.3g}", f"{scan['rhos'][0]:.3g}"
    click = {"mgrid.clickData": {"points": [{"x": x, "y": y}]}}
    resp = _dash_call(app, "mgrid.figure", click)
    patch = resp["response"]["mgrid"]["figure"]
    ops = [o["operation"] for o in patch["operations"]]
    assert ops == ["Remove", "Append", "Assign"]
    assert patch["operations"][1]["params"]["value"] == _sel_rect((0, 1))
    assert sess.selected_cells == {(0, 1)} and sess.status["version"] == v0
    assert "1 cell(s) selected" in json.dumps(resp["sideUpdate"])
    assert resp["response"]["rho-in"]["value"] == pytest.approx(scan["rhos"][0])
    # toggle off: remove only, legend hidden
    resp = _dash_call(app, "mgrid.figure", click)
    patch = resp["response"]["mgrid"]["figure"]
    assert [o["operation"] for o in patch["operations"]] == ["Remove", "Assign"]
    assert patch["operations"][-1]["params"]["value"] is False
    assert sess.selected_cells == set()
    # the full render draws the same rect values the patch removes
    base = {"data": [{"type": "heatmap"}], "layout": {"shapes": [{"a": 1}]}}
    fig = _final_grid_figure(base, {(0, 1)})
    assert fig["layout"]["shapes"][-1] == _sel_rect((0, 1))
    assert fig["data"][1]["name"] == "selected cell(s)"
    assert base["layout"]["shapes"] == [{"a": 1}]          # cache untouched
    # extension toggle: button style via set_props, no bump
    resp = _dash_call(app, "status.children",
                      {"ext-eps-high.n_clicks": 1, "ext-eps-low.n_clicks": None,
                       "ext-rho-low.n_clicks": None,
                       "ext-rho-high.n_clicks": None,
                       "clear-sel.n_clicks": None},
                      changed=["ext-eps-high.n_clicks"], via="ext-eps-high")
    assert sess.pending_ext == {"eps_high"} and sess.status["version"] == v0
    assert resp["sideUpdate"]["ext-eps-high"]["style"]["background"] == "#00bfff"
    # errors survive later messages, cleared when a job starts
    sess.set_status(msg="failed", error="Boom")
    sess.set_status(msg="2 cell(s) selected")
    assert sess.status["error"] == "Boom"
    assert "ERROR: Boom" in sess.status_text()
    assert sess._run("noop", lambda: None)
    _wait_idle(sess)
    assert sess.status["error"] is None


def test_edge_bottlenecks_parallel_identical():
    """edge_bottlenecks gives the same keys, NaNs and values for any n_jobs."""
    from tagada.diagrams import Diagrams
    from tagada.fiber import _multi_bottleneck
    from tagada.homology import edge_bottlenecks

    rng = np.random.default_rng(0)

    def dg():
        b0 = np.column_stack([np.zeros(6), rng.uniform(0.1, 2, 6)])
        b = rng.uniform(0, 1, (5, 1))
        b1 = np.column_stack([b, b + rng.uniform(0.05, 1, (5, 1))])
        return Diagrams({0: b0, 1: b1})

    diags = {i: dg() for i in range(12)}
    edges = [(i, j) for i in range(13) for j in range(i + 1, 13)
             if (i + j) % 3 == 0]                       # 12 has no diagram
    ref = {e: (_multi_bottleneck(diags[e[0]], diags[e[1]], (0, 1), False)
               if e[0] in diags and e[1] in diags else float("nan"))
           for e in edges}
    seq = edge_bottlenecks(diags, edges, (0, 1), False, 1)
    par = edge_bottlenecks(diags, edges, (0, 1), False, 2)
    assert list(seq) == edges and list(par) == edges
    for e in edges:
        if np.isnan(ref[e]):
            assert np.isnan(seq[e]) and np.isnan(par[e])
        else:
            assert seq[e] == ref[e] and par[e] == ref[e]   # bit-identical


def test_session_providers_and_l2_cache(img_shard):
    """Providers are built once; the L2 cache reuses covers and diagrams."""
    from tagada._dist import DenseDist
    from tagada.inspector import AppSession, _F32DenseDist

    path, lat, lon = img_shard
    pc = tg.load_webdataset_multi(str(path), progress=False)["feat"]
    sess = AppSession()
    sess.pc, sess.lat, sess.lon = pc, lat, lon
    p1 = sess._providers()
    assert sess._providers() is p1 and sess._make_rescan(5) is not None
    dm32 = np.random.default_rng(0).random((7, 7)).astype(np.float32)
    f32 = _F32DenseDist(dm32)
    ref = DenseDist(dm32)
    idx = np.array([0, 3, 5])
    assert f32.dm.dtype == np.float32 and ref.dm.dtype == np.float64
    assert np.array_equal(f32.block(idx), ref.block(idx))
    assert np.array_equal(f32.row(2), ref.row(2))
    assert np.array_equal(f32.pairs([0, 1], [2, 3]), ref.pairs([0, 1], [2, 3]))
    assert f32.block(idx).dtype == np.float64
    cache, notes = {}, []
    kw = dict(min_patch_size=5, with_diagrams=True, l2_max_patch=8,
              min_overlap=3)
    build_state(pc, lat, lon, rho=300.0, eps=1.0, cache=cache,
                providers=p1, **kw)
    st2 = build_state(pc, lat, lon, rho=300.0, eps=0.8, cache=cache,
                      providers=p1, progress=notes.append, **kw)
    assert any("reused" in s for s in notes)
    assert not any("fitting the base cover" in s for s in notes)
    fresh = build_state(pc, lat, lon, rho=300.0, eps=0.8, **kw)
    assert set(fresh.edge_dists) == set(st2.edge_dists)
    for e, v in fresh.edge_dists.items():
        assert (np.isnan(v) and np.isnan(st2.edge_dists[e])) \
            or v == st2.edge_dists[e]
    assert fresh.counts == st2.counts


def test_map_overlap_from_nerve_and_hover_customdata(img_shard):
    from tagada.inspector import _edge_overlap_count, _map_figure, _map_payload

    path, lat, lon = img_shard
    pc = tg.load_webdataset_multi(str(path), progress=False)["feat"]
    st = build_state(pc, lat, lon, rho=300.0, eps=1.0, min_patch_size=5,
                     with_diagrams=False, min_overlap=3)
    for i, j in st.nerve.edges():
        assert _edge_overlap_count(st, i, j) == len(
            np.intersect1d(st.cover.patches[i], st.cover.patches[j]))
    fig = _map_figure(st)
    pts = next(t for t in fig.data
               if t.customdata is not None and t.customdata[0][0] == "patch")
    cd = pts.customdata[0]
    i = int(cd[1])
    assert cd[2] == pytest.approx(lat[st.cover.centers[i]])
    assert cd[4] == pytest.approx(st.gain * st.rho) and cd[5] == "ball"
    # built once per (state, mode)
    assert _map_payload(st, "plain") is _map_payload(st, "plain")
    assert _map_payload(st, "jaccard") is not _map_payload(st, "plain")


def test_session_save_restore(img_shard, tmp_path, monkeypatch):
    """A saved session restores into a fresh AppSession; autosave exists."""
    from tagada.inspector import AppSession, list_sessions, read_session

    monkeypatch.setenv("TAGADA_SESSION_DIR", str(tmp_path / "sessions"))
    path, _, _ = img_shard
    s1 = AppSession()
    s1.start_load_dataset(str(path), "feat", "euclidean", None)
    _wait_idle(s1)
    s1.start_search("manual", refine=False, l1_dtm=False, backend="numpy",
                    cover_kind="voronoi", k=5)
    _wait_idle(s1)
    assert s1.status["error"] is None, s1.status["error"]
    s1.start_load_scales(300.0, 1.0, l1_dtm=False, backend="numpy", mps=5,
                         min_overlap=3, with_diagrams=True)
    _wait_idle(s1)
    assert s1.status["error"] is None, s1.status["error"]
    assert "autosave" in list_sessions()

    s1.selected_cells = {(0, 0)}
    s1.save_session("my run")
    assert list_sessions()[0] == "my_run"
    payload = read_session("my run")
    assert payload["n_points"] == 24 and payload["state"] is not None
    assert "_uid" not in payload["state"].__dict__      # no stale memo

    s2 = AppSession()
    assert s2.start_restore_session("my run")
    _wait_idle(s2)
    assert s2.status["error"] is None, s2.status["error"]
    assert s2.dataset_spec == s1.dataset_spec and len(s2.pc) == 24
    assert len(s2.hist) == len(s1.hist) and s2.mode == "manual"
    assert s2.loaded == s1.loaded and s2.selected_cells == {(0, 0)}
    assert s2._sctx == s1._sctx and s2.load_params == s1.load_params
    assert s2.state.counts == s1.state.counts
    assert set(s2.state.edge_dists) == set(s1.state.edge_dists)
    np.testing.assert_array_equal(
        [s2.state.edge_dists[e] for e in sorted(s1.state.edge_dists)],
        [s1.state.edge_dists[e] for e in sorted(s1.state.edge_dists)])
    assert s2.autofill[1:] == s1.loaded                # inputs refilled
    assert s2.store is not None and len(s2.store) == 24


def test_session_restore_rejects_changed_dataset(img_shard, tmp_path,
                                                 monkeypatch):
    from tagada.inspector import AppSession

    monkeypatch.setenv("TAGADA_SESSION_DIR", str(tmp_path / "sessions"))
    path, _, _ = img_shard
    s1 = AppSession()
    s1.start_load_dataset(str(path), "feat", "euclidean", None)
    _wait_idle(s1)
    payload = s1.session_payload("x")
    payload["n_points"] = 999          # simulate a dataset that changed
    s2 = AppSession()
    s2.start_restore_session(payload)
    _wait_idle(s2)
    assert s2.status["error"] and "changed" in s2.status["error"]


# ------------------------------------------ link evidence + sheet explorer

def _fixture_state(img_shard, **kw):
    path, lat, lon = img_shard
    pc = tg.load_webdataset_multi(str(path), progress=False)["feat"]
    return build_state(pc, lat, lon, rho=300.0, eps=1.0, min_patch_size=5,
                       with_diagrams=False, min_overlap=3, **kw)


def _ring_state(split=False, vanish=False, min_support=10):
    """Moebius-like state: 4 patches on a ring, 2 sheets each, swapped across
    edge (3, 0) (monodromy). `split`: comp 0 of P1 splits toward P2;
    `vanish`: sheet 1's images shared across (0, 1) stay unclustered in P1."""
    from types import SimpleNamespace

    import networkx as nx

    from tagada.fibergraph import build_mapper_graph

    nxt = iter(range(10 ** 6))
    comp = {(p, s): [next(nxt) for _ in range(20)]
            for p in range(4) for s in range(2)}
    dust = {p: [] for p in range(4)}
    for p, q in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        for s in range(2):
            pts = [next(nxt) for _ in range(15)]
            comp[(p, 0 if split and (p, q) == (1, 2) else s)] += pts
            if vanish and (p, q) == (0, 1) and s == 1:
                dust[q] += pts
            else:
                comp[(q, 1 - s if (p, q) == (3, 0) else s)] += pts
    clusters = {p: [np.array(sorted(comp[(p, s)])) for s in range(2)]
                for p in range(4)}
    patches = [np.array(sorted(set(np.concatenate(clusters[p]).tolist())
                               | set(dust[p]))) for p in range(4)]
    n = int(max(a.max() for a in patches)) + 1
    lat, lon = np.zeros(n), np.zeros(n)
    centers = [int(clusters[p][0][0]) for p in range(4)]
    for p, (la, lo) in enumerate([(45, 0), (45, 10), (35, 10), (35, 0)]):
        lat[centers[p]], lon[centers[p]] = la, lo
    cover = SimpleNamespace(patches=patches, centers=np.array(centers),
                            kind="voronoi")
    mapper = SimpleNamespace(cover=cover, clusters=clusters,
                             min_cluster_size=1)
    nerve = nx.cycle_graph(4)
    return SimpleNamespace(
        cover=cover, nerve=nerve, mapper=mapper,
        counts={p: 2 for p in range(4)}, lat=lat, lon=lon,
        keys=np.array([f"k{i}" for i in range(n)]), rep_name="ring",
        rho=500.0, eps=1.0, gain=1.5, edge_jaccard=None, edge_overlap=None,
        edge_dists=None,
        mgraph=build_mapper_graph(mapper, nerve, min_support=min_support))


def test_mgraph_built_with_state_and_explore(img_shard):
    from tagada.fibergraph import build_mapper_graph
    from tagada.inspector import _exploration, _map_figure, _mgraph

    st = _fixture_state(img_shard)
    assert st.mgraph is not None and _mgraph(st) is st.mgraph
    nerve_edges = {(min(i, j), max(i, j)) for i, j in st.nerve.edges()}
    assert set(st.mgraph.edges) == nerve_edges
    assert st.mgraph.min_support == 10
    st.mgraph = build_mapper_graph(st.mapper, st.nerve, min_support=1)
    start = next(n for n, lks in st.mgraph.adj.items() if lks)
    ex = _exploration(st, start, 3, False)
    assert ex.depth[start] == 0 and all(d <= 3 for d in ex.depth.values())
    assert len(ex.depth) > 1
    assert _exploration(st, start, 3, False) is ex          # memoized
    # "link evidence" map mode: edges colored by the supported fraction,
    # with a colorbar; the trace-0/1 placeholders stay first
    fig = _map_figure(st, "evidence")
    assert fig.data[0].name == "frontier" and fig.data[1].name == "pic-marker"
    assert any(t.marker.showscale
               and t.marker.colorbar.title.text == "supported<br>links"
               for t in fig.data
               if t.mode == "markers" and t.marker.colorscale is not None)
    assert any(t.mode == "lines" and t.line.width == 3 for t in fig.data)


def test_edge_view_evidence(img_shard, tmp_path):
    import plotly

    from tagada.fibergraph import build_mapper_graph
    from tagada.inspector import _edge_view, _link_evidence

    st = _fixture_state(img_shard)
    (i, j), links = next((e, ls) for e, ls in st.mgraph.edges.items() if ls)
    lk = links[0]
    assert _link_evidence(lk) == (f"shared {lk.shared} · only here "
                                  f"{lk.excl_a} · only there {lk.excl_b}")

    def view(*args):
        return json.dumps(_edge_view(st, *args),
                          cls=plotly.utils.PlotlyJSONEncoder,
                          ensure_ascii=False)

    for g in (build_mapper_graph(st.mapper, st.nerve, min_support=10 ** 6),
              build_mapper_graph(st.mapper, st.nerve, min_support=1)):
        st.mgraph = g
        ls = g.edges[(i, j)]
        txt = view(j, i)                # either click order -> same view
        assert txt == view(i, j)
        n_sup = sum(x.supported for x in ls)
        assert f"supported links {n_sup}/{len(ls)}" in txt
        assert f"Edge {i} – {j}" in txt and "Jaccard" in txt
        assert "∩/min" in txt
        for x in ls:                    # all links, each with its evidence
            assert _link_evidence(x) in txt
        assert txt.count('"children": "boundary-only"') == len(ls) - n_sup
        # one button per component (pattern-matching ids must be unique)
        ids = [json.dumps(c, sort_keys=True)
               for c in _find_props(json.loads(txt), "id")
               if isinstance(c, dict) and c.get("type") == "comp"]
        assert ids and len(ids) == len(set(ids))
    # through the app: an edge-midpoint click renders the evidence view
    store = ImageStore(str(img_shard[0]), cache_dir=tmp_path / "thumbs")
    app = create_app(st, store)
    resp = _dash_call(app, "components.children",
                      {"map.clickData": {"points": [
                          {"customdata": ["edge", i, j]}]}})
    out = json.dumps(resp["response"], ensure_ascii=False)
    assert "supported links" in out and "only here" in out
    resp = _dash_call(app, "components.children",
                      {"map.clickData": {"points": [
                          {"customdata": ["patch", i]}]}})
    assert "supported)" in json.dumps(resp["response"], ensure_ascii=False)


def test_explorer_builders_on_monodromy_ring():
    """Explorer builders on the monodromy ring (text, overlay, fiber graph)."""
    import dash

    from tagada.inspector import (_OV_N, _conflict_rows, _conflict_text,
                                  _explore_spec, _explore_summary,
                                  _exploration, _fg_positions,
                                  _fiber_graph_figure, _map_overlay_update,
                                  _map_payload, _map_token, _map_with_overlay,
                                  _overlay_key, _overlay_traces,
                                  _sorted_conflicts)

    st = _ring_state()
    ex = _exploration(st, (0, 0), 4, True)
    assert len(ex.depth) == 8                       # both sheets reached
    confs = _sorted_conflicts(ex)
    assert confs and confs[0]["kind"] == "monodromy"
    txt = _conflict_text(confs[0])
    assert txt.startswith(f"monodromy at patch {confs[0]['patch']}: comp ")
    assert " → " in txt and txt.endswith("(supported links)")
    spec = _explore_spec(st, (0, 0), 4, True)
    summ = _explore_summary(ex, spec)
    assert "reached 4 patches / 8 components" in summ
    assert f"{len(ex.links)} total" in summ and "monodromy" in summ
    assert len(_conflict_rows(ex, 0)) >= 2

    # map overlay: exactly _OV_N traces, hover-transparent
    tr = _overlay_traces(st, ex)
    assert len(tr) == _OV_N and all(t["hoverinfo"] == "skip" for t in tr)
    assert tr[3]["name"] == "explore-loop" and not tr[3]["lat"]
    assert "#d62728" in tr[5]["marker"]["color"]    # monodromy rings
    assert tr[6]["marker"]["color"][0] == 0         # start patch: depth 0
    tr_hl = _overlay_traces(st, ex, hl=0)
    loop = confs[0]["loop"]
    assert sum(v is not None for v in tr_hl[3]["lat"]) == 2 * (len(loop) - 1)

    # fiber graph: one column per patch, every component clickable
    pos, delta = _fg_positions(st, ex)
    assert delta > 0 and len(pos) == 8
    assert pos[(1, 1)][0] == pos[(1, 0)][0]
    assert pos[(1, 1)][1] - pos[(1, 0)][1] == pytest.approx(delta)
    fig = _fiber_graph_figure(st, ex, hl=0, selected=(2, 1))
    assert fig.data[0].name == "selected"
    assert list(fig.data[0].x) == [pos[(2, 1)][0]]
    cds = {tuple(c) for t in fig.data if t.customdata is not None
           for c in t.customdata}
    assert cds == set(pos)
    loop_tr = next(t for t in fig.data if t.name == "highlighted loop")
    assert loop_tr.x and loop_tr.showlegend
    start = next(t for t in fig.data if t.name == "start")
    assert [list(c) for c in start.customdata] == [[0, 0]]
    reached = next(t for t in fig.data
                   if t.name and t.name.startswith("reached"))
    assert 3 in list(reached.marker.line.width)     # conflict rings
    assert not next(t for t in _fiber_graph_figure(st, ex).data
                    if t.name == "highlighted loop").x

    # base map + overlay: a new figure, the per-(state, mode) cache stays clean
    base = _map_payload(st, "plain")
    n_base = len(base["data"])
    full = _map_with_overlay(st, "plain", spec)
    assert len(full["data"]) == n_base + _OV_N
    assert full["data"][0]["name"] == "frontier"
    assert _map_payload(st, "plain") is base and len(base["data"]) == n_base
    assert _map_with_overlay(st, "plain", None) is base
    stale = dict(spec, uid=-1)
    assert _overlay_key(st, stale) is None
    assert _map_with_overlay(st, "plain", stale) is base

    # in-place updates (dash.Patch) driven by the client's map token
    tok0 = _map_token(st, "plain")
    p, tok1 = _map_overlay_update(st, tok0, spec, "plain")
    ops = p.to_plotly_json()["operations"]
    assert [o["operation"] for o in ops] == ["Extend"]
    assert ops[0]["location"] == ["data"]
    assert len(ops[0]["params"]["value"]) == _OV_N
    assert tok1 == _map_token(st, "plain", _overlay_key(st, spec))
    assert _map_overlay_update(st, tok1, spec, "plain")[0] is dash.no_update
    p, tok2 = _map_overlay_update(st, tok1, dict(spec, hl=0), "plain")
    ops = p.to_plotly_json()["operations"]
    assert [o["operation"] for o in ops] == ["Assign"] * _OV_N
    assert [o["location"] for o in ops] == [["data", n_base + t]
                                            for t in range(_OV_N)]
    p, tok3 = _map_overlay_update(st, tok2, None, "plain")
    ops = p.to_plotly_json()["operations"]
    assert [o["operation"] for o in ops] == ["Delete"] * _OV_N
    assert all(o["location"] == ["data", n_base] for o in ops)
    assert tok3 == tok0
    # the client shows another state: full figure in the radio's mode
    fig2, tok4 = _map_overlay_update(st, "999:plain", spec, "jaccard")
    assert isinstance(fig2, dict)
    assert tok4.startswith(tok0.split(":")[0] + ":jaccard|")


def test_explorer_callbacks(img_shard, tmp_path):
    """Explorer callbacks: spec, overlay patch, fiber-graph selection, drop."""
    from tagada.fibergraph import build_mapper_graph
    from tagada.inspector import _exploration, _map_token, _state_uid

    st = _fixture_state(img_shard)
    st.mgraph = build_mapper_graph(st.mapper, st.nerve, min_support=1)
    start = next(n for n, lks in st.mgraph.adj.items() if lks)
    sel = {"patch": start[0], "ci": start[1], "other": -1}
    store = ImageStore(str(img_shard[0]), cache_dir=tmp_path / "thumbs")
    app = create_app(st, store)
    resp = _dash_call(app, "explore-store.data",
                      {"explore-btn.n_clicks": 1, "sel_comp.data": sel,
                       "explore-depth.value": 25, "explore-sup.value": ["sup"]},
                      changed=["explore-btn.n_clicks"], via="explore-btn")
    spec = resp["response"]["explore-store"]["data"]
    assert spec["uid"] == _state_uid(st) and spec["start"] == list(start)
    assert spec["depth"] == 10 and spec["sup"] and spec["hl"] is None
    assert resp["response"]["explore-ctl"]["style"]["display"] == "block"

    tok = _map_token(st, "plain")
    r = _dash_call(app, "explore-panel.style",
                   {"explore-store.data": spec, "map-token.data": tok,
                    "mapmode.value": "plain", "sel_comp.data": sel})["response"]
    assert r["explore-panel"]["style"]["display"] == "block"
    assert r["map"]["figure"]["operations"][0]["operation"] == "Extend"
    assert "|" in r["map-token"]["data"]
    assert "reached" in json.dumps(r["explore-summary"]["children"])
    fg = r["fibergraph"]["figure"]
    assert fg["data"][0]["name"] == "selected" and fg["data"][0]["x"]
    # mode switch while exploring: full map with the overlay
    r = _dash_call(app, "viz-header.children",
                   {"mapmode.value": "jaccard", "map-token.data": tok,
                    "explore-store.data": spec}, via="mapmode")["response"]
    assert r["map-token"]["data"].split("|")[0].endswith(":jaccard")
    assert r["map"]["figure"]["data"][-1]["name"] == "explore-depth"
    stale = _dash_call(app, "viz-header.children",
                       {"mapmode.value": "plain", "map-token.data": tok,
                        "explore-store.data": dict(spec, uid=-5)},
                       via="mapmode")["response"]
    assert stale["explore-store"]["data"] is None

    # fiber-graph click = component selection (patch-view semantics)
    other = sorted({lk.other(start) for lk in st.mgraph.adj[start]})[0]
    r = _dash_call(app, "sel_comp.data",
                   {"fibergraph.clickData": {"points": [
                       {"customdata": list(other)}]}},
                   changed=["fibergraph.clickData"], via="fibergraph")
    assert r["response"]["sel_comp"]["data"] == {
        "patch": other[0], "ci": other[1], "other": -1}
    sel2 = {"patch": other[0], "ci": other[1], "other": -1}
    # selecting inside the explored region keeps the exploration ...
    r = _dash_call(app, "explore-store.data",
                   {"sel_comp.data": sel2, "explore-store.data": spec},
                   changed=["sel_comp.data"], via="explore-btn")
    assert "explore-store" not in r["response"]
    assert f"P{other[0]}" in json.dumps(r["response"]["explore-from"])
    # ... the fiber graph's selection ring moves in place
    r = _dash_call(app, "fibergraph.figure",
                   {"sel_comp.data": sel2, "explore-store.data": spec},
                   via="sel_comp")["response"]
    assert [o["location"] for o in r["fibergraph"]["figure"]["operations"]] \
        == [["data", 0, "x"], ["data", 0, "y"]]
    # ... selecting outside of it drops it
    ex = _exploration(st, start, 10, True)
    far = next((p for p in st.mapper.clusters
                if p not in ex.by_patch and st.mapper.clusters[p]), None)
    if far is not None:
        r = _dash_call(app, "explore-store.data",
                       {"sel_comp.data": {"patch": far, "ci": 0, "other": -1},
                        "explore-store.data": spec},
                       changed=["sel_comp.data"], via="explore-btn")
        assert r["response"]["explore-store"]["data"] is None
    r = _dash_call(app, "explore-store.data",
                   {"explore-clear.n_clicks": 1, "explore-store.data": spec,
                    "sel_comp.data": sel},
                   changed=["explore-clear.n_clicks"], via="explore-btn")
    assert r["response"]["explore-store"]["data"] is None
    # cleared: overlay traces deleted in place, panel hidden
    r = _dash_call(app, "explore-panel.style",
                   {"explore-store.data": None,
                    "map-token.data": _map_token(st, "plain", "x"),
                    "mapmode.value": "plain"})["response"]
    assert {o["operation"] for o in r["map"]["figure"]["operations"]} \
        == {"Delete"}
    assert r["explore-panel"]["style"]["display"] == "none"


def test_conflict_button_highlights_loop():
    from tagada.inspector import _explore_spec

    st = _ring_state()
    app = create_app(st, None)
    spec = _explore_spec(st, (0, 0), 4, True)
    pid = next(d["id"] for k in app.callback_map if "explore-ctl.style" in k
               for d in app.callback_map[k]["inputs"] if "conflict" in d["id"])
    item = {"id": {"type": "conflict", "k": 0}, "property": "n_clicks",
            "value": 1}
    changed = ['{"k":0,"type":"conflict"}.n_clicks']
    r = _dash_call(app, "explore-store.data", {"explore-store.data": spec},
                   changed=changed, via="explore-btn", lists={pid: [item]})
    hl = r["response"]["explore-store"]["data"]
    assert hl["hl"] == 0
    r = _dash_call(app, "explore-store.data", {"explore-store.data": hl},
                   changed=changed, via="explore-btn",
                   lists={pid: [dict(item, value=2)]})
    assert r["response"]["explore-store"]["data"]["hl"] is None   # toggled
    # a re-rendered button (no click) does nothing
    r = _dash_call(app, "explore-store.data", {"explore-store.data": spec},
                   changed=changed, via="explore-btn",
                   lists={pid: [dict(item, value=None)]})
    assert "explore-store" not in r.get("response", {})
    # the rendered conflicts list + fiber graph carry the highlight
    r = _dash_call(app, "explore-panel.style",
                   {"explore-store.data": hl, "mapmode.value": "plain",
                    "map-token.data": "0:plain"})["response"]
    rows = json.dumps(r["explore-conflicts"]["children"], ensure_ascii=False)
    assert "hide loop" in rows and "monodromy at patch" in rows
    assert any(t.get("name") == "highlighted loop" and t["x"]
               for t in r["fibergraph"]["figure"]["data"])
    assert r["map"]["figure"]["data"][-4]["name"] == "explore-loop"


def test_session_without_mgraph_restores(img_shard, tmp_path, monkeypatch):
    """Sessions without the Mapper graph or collar restore with defaults."""
    import joblib

    from tagada.inspector import (AppSession, _edge_view, _exploration,
                                  _mgraph, _session_gain, read_session,
                                  session_path)

    monkeypatch.setenv("TAGADA_SESSION_DIR", str(tmp_path / "sessions"))
    path, _, _ = img_shard
    s1 = AppSession()
    s1.start_load_dataset(str(path), "feat", "euclidean", None)
    _wait_idle(s1)
    s1.start_load_scales(300.0, 1.0, l1_dtm=False, backend="numpy", mps=5,
                         min_overlap=3, with_diagrams=False)
    _wait_idle(s1)
    assert s1.status["error"] is None, s1.status["error"]
    assert s1.state.mgraph is not None
    s1.save_session("new")
    assert read_session("new")["state"].mgraph is not None   # pickled with it
    payload = s1.session_payload("old")
    del payload["state"].__dict__["mgraph"]      # a state without the field
    payload["load_params"].pop("gain")           # ... and without the collar
    joblib.dump(payload, session_path("old"), compress=3)
    assert _session_gain(read_session("old")) is None
    s2 = AppSession()
    assert s2.start_restore_session("old")
    _wait_idle(s2)
    assert s2.status["error"] is None, s2.status["error"]
    assert "mgraph" not in s2.state.__dict__ and s2.state.mgraph is None
    g = _mgraph(s2.state)
    assert len(g.links) == len(s1.state.mgraph.links)
    i, j = next(iter(g.edges))
    assert _edge_view(s2.state, i, j)
    assert _exploration(s2.state, next(iter(g.adj)), 2, False).depth
    # a payload without a built state: rebuilt from load_params (no gain)
    payload2 = s1.session_payload("old2")
    payload2["state"] = None
    payload2["load_params"].pop("gain")
    s3 = AppSession()
    s3.start_restore_session(payload2)
    _wait_idle(s3)
    assert s3.status["error"] is None, s3.status["error"]
    assert s3.state.mgraph is not None and s3.state.gain == s1.state.gain


def test_collar_gain_threading(img_shard, tmp_path, monkeypatch):
    """The collar (gain) reaches scans, grid updates, state and sessions."""
    from tagada.inspector import AppSession, _session_gain, create_shell_app

    monkeypatch.setenv("TAGADA_SESSION_DIR", str(tmp_path / "sessions"))
    path, _, _ = img_shard
    s1 = AppSession()
    s1.start_load_dataset(str(path), "feat", "euclidean", None)
    _wait_idle(s1)
    s1.start_search("manual", refine=False, l1_dtm=False, backend="numpy",
                    cover_kind="voronoi", k=5)
    _wait_idle(s1)
    assert s1.status["error"] is None, s1.status["error"]
    assert s1._sctx["gain"] is None              # empty = cover default
    assert all(c["gain"] == pytest.approx(1.5)
               for c in s1.scan["cells"].values())
    s1.start_search("manual", refine=False, l1_dtm=False, backend="numpy",
                    cover_kind="voronoi", k=5, gain="1.3")
    _wait_idle(s1)
    assert s1.status["error"] is None, s1.status["error"]
    assert s1._sctx["gain"] == pytest.approx(1.3)
    assert s1.collar == pytest.approx(1.3)       # latest input, for sessions
    assert all(c["gain"] == pytest.approx(1.3)
               for c in s1.scan["cells"].values())
    s1.pending_ext = {"eps_high"}
    s1.start_manual_apply()
    _wait_idle(s1)
    assert s1.status["error"] is None, s1.status["error"]
    assert all(c["gain"] == pytest.approx(1.3)
               for c in s1.scan["cells"].values())
    s1.start_load_scales(300.0, 1.0, l1_dtm=False, backend="numpy", mps=5,
                         min_overlap=3, with_diagrams=False,
                         cover_kind="voronoi", gain=1.3)
    _wait_idle(s1)
    assert s1.status["error"] is None, s1.status["error"]
    assert s1.state.gain == pytest.approx(1.3)
    assert s1.load_params["gain"] == pytest.approx(1.3)
    s1.save_session("collar")
    s2 = AppSession()
    s2.start_restore_session("collar")
    _wait_idle(s2)
    assert s2.status["error"] is None, s2.status["error"]
    assert s2._sctx["gain"] == pytest.approx(1.3)
    assert s2.load_params["gain"] == pytest.approx(1.3)
    assert s2.state.gain == pytest.approx(1.3)
    # invalid collar: reported as an error
    s2.start_search("manual", refine=False, l1_dtm=False, backend="numpy",
                    cover_kind="voronoi", k=5, gain=0.9)
    _wait_idle(s2)
    assert "gain must be > 1" in (s2.status["error"] or "")
    # the restore callback refills the collar input
    app = create_shell_app()
    resp = _dash_call(app, "gain.value", {"sess-restore.n_clicks": 1,
                                          "sess-list.value": "collar"},
                      changed=["sess-restore.n_clicks"])
    assert resp["response"]["gain"]["value"] == pytest.approx(1.3)
    _wait_idle(app._tagada_session)
    assert app._tagada_session.state.gain == pytest.approx(1.3)
    assert app._tagada_session.collar == pytest.approx(1.3)
    # the refill follows the latest search/load: a load at the default
    # collar after the 1.3 search -> empty input on restore
    s1.start_load_scales(300.0, 1.0, l1_dtm=False, backend="numpy", mps=5,
                         min_overlap=3, with_diagrams=False,
                         cover_kind="voronoi")
    _wait_idle(s1)
    assert s1.collar is None and s1._sctx["gain"] == pytest.approx(1.3)
    assert _session_gain(s1.session_payload("x")) is None
    # payloads without "collar": the load's gain, else the search's
    assert _session_gain({"load_params": {"gain": 1.2},
                          "search": {"sctx": {"gain": 1.4}}}) == 1.2
    assert _session_gain({"load_params": {"gain": None},
                          "search": {"sctx": {"gain": 1.4}}}) == 1.4
    assert _session_gain({"load_params": None, "search": {"sctx": None}}) \
        is None


# ------------------------------------------------ structure-breaking events

def _view_json(obj) -> str:
    import plotly

    return json.dumps(obj, cls=plotly.utils.PlotlyJSONEncoder,
                      ensure_ascii=False)


def test_break_events_memo(img_shard):
    """Events are memoized per state, not pickled, rebuilt without mgraph."""
    from tagada.inspector import (_breaking_rows, _events, _state_cache,
                                  _strip_state)

    st = _fixture_state(img_shard)
    assert "events" in _state_cache(st)            # warmed by build_state
    ev = _events(st)
    assert _events(st) is ev
    assert set(ev) == {(p, c) for p, cs in st.mapper.clusters.items()
                       for c in range(len(cs))}
    assert _breaking_rows(st, True) is _breaking_rows(st, True)
    old = _strip_state(st)                         # what a session pickles
    assert "_cache" not in old.__dict__
    old.mgraph = None                              # a state without the graph
    ev2 = _events(old)
    assert ev2 is not ev and ev2 == ev and old.mgraph is not None


def test_break_rows_and_patch_view():
    from tagada.inspector import (_BREAK_COLOR, _BREAK_GRAY, _break_row_text,
                                  _breaking_rows, _breaks_list,
                                  _breaks_summary, _patch_view)

    st = _ring_state(split=True, vanish=True)
    rows = _breaking_rows(st, True)
    assert [_break_row_text(r) for r in rows] == [
        "P1 · comp 0 (65 images): splits → P2 (comps 0, 1)",
        "P0 · comp 1 (50 images): vanishes → P1",
        "P2 · comp 0 (50 images): merges → P1 (into comp 0)",
        "P2 · comp 1 (50 images): merges → P1 (into comp 0)"]
    summ = _breaks_summary(st, True)
    assert "4 of 8 components" in summ
    assert "1 splits · 2 merges · 1 vanishes" in summ
    # one select + one explore button per row, in rank order
    ids = [c for c in _find_props(json.loads(_view_json(_breaks_list(st))),
                                  "id") if isinstance(c, dict)]
    assert [(c["type"], c["patch"], c["ci"]) for c in ids] == [
        (t, *r["node"]) for r in rows for t in ("brk", "brk-x")]
    # patch view: profile on breaking components only, supported = bold
    # in the kind's color
    txt = _view_json(_patch_view(st, 1))
    assert "splits → P2 (comps 0, 1)" in txt and "bold" in txt
    assert _BREAK_COLOR["splits"] in txt and txt.count("→") == 1
    assert "supported)" in txt                     # link counts kept
    # unsupported breaks: gray in the patch view, listed only unfiltered
    st2 = _ring_state(min_support=10 ** 6)
    assert _breaking_rows(st2, True) == []
    assert len(_breaking_rows(st2, False)) == 8
    txt2 = _view_json(_patch_view(st2, 0))
    assert "vanishes → P1" in txt2 and _BREAK_GRAY in txt2
    assert "bold" not in txt2
    assert "No component" in _view_json(_breaks_list(st2, True))
    assert "vanishes → P3" in _view_json(_breaks_list(st2, False))


def test_breaks_map_mode():
    from tagada.inspector import (_BREAK_ZERO, _map_figure, _map_payload,
                                  _mapmode_options)

    st = _ring_state(split=True, vanish=True)
    assert "breaks" in [o["value"] for o in _mapmode_options(st)]
    fig = _map_figure(st, "breaks")
    assert fig.data[0].name == "frontier" and fig.data[1].name == "pic-marker"
    lines = [t for t in fig.data if t.mode == "lines" and t.text]
    zero = [t for t in lines if t.line.color == _BREAK_ZERO]
    assert len(zero) == 1
    assert {tx for tx in zero[0].text if tx} == {
        "edge 0–3: breaking events = 0", "edge 2–3: breaking events = 0"}
    colored = [t for t in lines if t.line.width == 3]
    assert {tx for t in colored for tx in t.text if tx} == {
        "edge 0–1: breaking events = 1", "edge 1–2: breaking events = 3"}
    assert len({t.line.color for t in colored}) == 2   # 3 breaks: darker
    bar = next(t for t in fig.data if t.mode == "markers"
               and t.marker.showscale and t.marker.colorbar.title.text
               == "breaking<br>events")
    assert bar.marker.cmin == 1 and bar.marker.cmax == 3
    # last traces stay the clickable midpoints and patch markers
    assert fig.data[-1].customdata[0][0] == "patch"
    assert fig.data[-2].customdata[0][0] == "edge"
    assert _map_payload(st, "breaks") is _map_payload(st, "breaks")


def test_breaks_callbacks():
    """Breaks list built once per filter; rows select or start the explorer."""
    from tagada.inspector import _breaks_token, _map_token

    st = _ring_state(split=True, vanish=True)
    app = create_app(st, None)
    tok = _map_token(st, "plain")
    r = _dash_call(app, "breaks-list.children",
                   {"map-token.data": tok,
                    "breaks-sup.value": ["sup"]})["response"]
    shown = r["breaks-token"]["data"]
    assert shown == _breaks_token(st, ["sup"])
    assert "4 of 8 components" in r["breaks-summary"]["children"]
    out = _view_json(r["breaks-list"]["children"])
    assert "splits → P2 (comps 0, 1)" in out and '"brk-x"' in out
    again = _dash_call(app, "breaks-list.children",
                       {"map-token.data": tok + "|overlay",
                        "breaks-sup.value": ["sup"],
                        "breaks-token.data": shown})
    assert "breaks-list" not in again.get("response", {})
    r = _dash_call(app, "breaks-list.children",
                   {"map-token.data": tok, "breaks-sup.value": [],
                    "breaks-token.data": shown})["response"]
    assert r["breaks-token"]["data"] == _breaks_token(st, [])

    def pid(kind):
        return next(d["id"] for k in app.callback_map
                    if k.startswith("..sel_comp.data")
                    for d in app.callback_map[k]["inputs"]
                    if f'"type":"{kind}"' in d["id"])

    def click(kind, node, value=1):
        cid = {"type": kind, "patch": node[0], "ci": node[1]}
        return ({pid(kind): [{"id": cid, "property": "n_clicks",
                              "value": value}]},
                [json.dumps(cid, sort_keys=True, separators=(",", ":"))
                 + ".n_clicks"])

    lists, changed = click("brk", (2, 1))
    r = _dash_call(app, "sel_comp.data", {}, changed=changed, lists=lists)
    assert r["response"]["sel_comp"]["data"] == {"patch": 2, "ci": 1,
                                                 "other": -1}
    assert r["response"]["page"]["data"] == 0
    r = _dash_call(app, "components.children", {}, changed=changed,
                   lists=lists, via=pid("brk"))
    assert "Patch 2 — 2 component(s)" in _view_json(r["response"])
    lists0, _ = click("brk", (2, 1), value=None)   # re-rendered, no click
    r = _dash_call(app, "sel_comp.data", {}, changed=changed, lists=lists0)
    assert "sel_comp" not in r.get("response", {})
    # explore: selection carrying a nonce -> on_explore_spec starts from it
    lists, changed = click("brk-x", (1, 0), value=2)
    sel = _dash_call(app, "sel_comp.data", {}, changed=changed,
                     lists=lists)["response"]["sel_comp"]["data"]
    assert sel == {"patch": 1, "ci": 0, "other": -1, "explore": 2}
    r = _dash_call(app, "explore-store.data",
                   {"sel_comp.data": sel, "explore-depth.value": 4,
                    "explore-sup.value": ["sup"]},
                   changed=["sel_comp.data"], via="explore-btn")["response"]
    spec = r["explore-store"]["data"]
    assert spec["start"] == [1, 0] and spec["depth"] == 4 and spec["sup"]
    assert r["explore-ctl"]["style"]["display"] == "block"
