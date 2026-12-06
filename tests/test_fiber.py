"""Fiber-bundle detection on synthetic bundles with known answers:

- trivial bundle (cylinder = S¹ × interval)   -> L1+L2+L3 pass, no monodromy
- connected double cover S¹ -> S¹ (z ↦ z²)     -> L1 pass, π₀-monodromy = swap
- fold / pitchfork (fiber count changes)       -> L1 fail (Reeb singularity)
"""

import numpy as np
import pytest

import tagada as tg


def cylinder(nth=50, nh=20, height=8.0, seed=0):
    rng = np.random.default_rng(seed)
    th = np.repeat(rng.uniform(0, 2 * np.pi, nth), nh)
    u = np.tile(np.linspace(0, height, nh), nth) + rng.normal(0, 0.03, nth * nh)
    A = np.column_stack([np.cos(th), np.sin(th), u])
    B = np.column_stack([np.cos(th), np.sin(th)])
    return tg.ComparePointClouds(tg.PointCloud(A, name="A"), tg.PointCloud(B, name="B"))


def double_cover(n=1600, seed=0):
    # A = circle param psi; base phi = 2 psi (mod 2pi) -> two antipodal sheets
    rng = np.random.default_rng(seed)
    psi = rng.uniform(0, 2 * np.pi, n)
    A = np.column_stack([np.cos(psi), np.sin(psi)])
    B = np.column_stack([np.cos(2 * psi), np.sin(2 * psi)])
    return tg.ComparePointClouds(tg.PointCloud(A), tg.PointCloud(B))


def fold(n=1500, gap=0.6, seed=0):
    # base = x in [-1,1]; left half one strand, right half two strands (pitchfork)
    rng = np.random.default_rng(seed)
    tl = rng.uniform(-1.0, -0.05, n // 3)
    A_l = np.column_stack([tl, np.zeros_like(tl)])
    tr = rng.uniform(0.05, 1.0, n // 3)
    A_up = np.column_stack([tr, np.full_like(tr, gap)])
    A_dn = np.column_stack([tr, np.full_like(tr, -gap)])
    A = np.vstack([A_l, A_up, A_dn]) + rng.normal(0, 0.01, (len(tl) + 2 * len(tr), 2))
    B = np.concatenate([tl, tr, tr])[:, None]
    return tg.ComparePointClouds(tg.PointCloud(A), tg.PointCloud(B))


# --------------------------------------------------------------- trivial bundle

def test_cylinder_is_a_bundle():
    cmp = cylinder()
    res = cmp.fiber_bundle_test(rho=0.28, eps=0.6, eps_star=0.6, q_max=1,
                                min_patch_size=20, levels=(1, 2, 3, 4), n_boot=4)
    s = res.summary()
    assert s["fiber_components"] == 1
    assert res.l1_pass and res.l2_pass and res.l3_pass
    assert not res.has_pi0_monodromy
    assert s["constant_rank"] is True
    assert "no obstruction" in res.verdict()


def test_level2_backends_and_net_delta():
    cmp = cylinder()
    # dtm-net with a small cap: subsamples patches, records the net radius,
    # and still certifies the (trivial) bundle
    res = cmp.fiber_bundle_test(rho=0.28, eps=0.6, eps_star=0.6, q_max=1,
                                min_patch_size=20, levels=(1, 2),
                                l2_backend="dtm-net", l2_max_patch=100, n_boot=6)
    assert res.level2["backend"] == "dtm-net"
    assert res.level2["net_delta_max"] > 0  # patches larger than m
    assert res.level2["m"] <= 100
    assert res.l2_pass
    # sparse backend runs and is compared in log-scale internally
    res_sp = cmp.fiber_bundle_test(rho=0.28, eps=0.6, q_max=1,
                                   min_patch_size=20, levels=(1, 2),
                                   l2_backend="sparse", l2_max_patch=100, n_boot=6)
    assert res_sp.level2["backend"] == "sparse"
    assert np.isfinite(res_sp.level2["s2"])


def test_degenerating_fiber_fails_level2():
    """Level 2 rejects a cylinder whose fiber collapses on one side."""
    rng = np.random.default_rng(0)
    nth, nh = 50, 20
    th = np.repeat(rng.uniform(0, 2 * np.pi, nth), nh)
    u = np.tile(np.linspace(0, 8, nh), nth) + rng.normal(0, 0.03, nth * nh)
    B = np.column_stack([np.cos(th), np.sin(th)])
    u_bad = u * (1 + np.cos(th)) / 2  # extent -> 0 near th = pi
    A_bad = np.column_stack([np.cos(th), np.sin(th), u_bad])
    cmp_bad = tg.ComparePointClouds(tg.PointCloud(A_bad), tg.PointCloud(B))
    res = cmp_bad.fiber_bundle_test(rho=0.28, eps=0.6, eps_star=0.6, q_max=1,
                                    min_patch_size=20, levels=(1, 2),
                                    l2_backend="dtm-net", n_boot=6)
    assert res.l2_pass is False
    assert "stratified fibration" in res.verdict() or not res.l1_pass


def test_global_weights_weighted_rips_matches_dtm_on_full_set():
    # with weights computed on the same set, the weighted Rips equals the
    # dense DTM filtration
    from tagada.filtration import FiltrationSpec, compute_diagrams, dtm_weights

    pts = cylinder(nth=20, nh=8).a.points
    from sklearn.metrics import pairwise_distances

    dm = pairwise_distances(pts)
    spec = FiltrationSpec(max_dim=1)
    w = dtm_weights(dm, k=8, q=2.0)
    d1 = compute_diagrams(dm, spec, weights=w)
    d2 = compute_diagrams(dm, spec.with_(kind="dtm", dtm_k=8))
    for q in (0, 1):
        assert d1.bottleneck(d2, q) < 1e-9


def test_calibration_reports_scales():
    cmp = cylinder()
    cal = cmp.calibrate_fiber_scales()
    assert np.isfinite(cal["base_drift_slope"])
    assert len(cal["rho_grid"]) == 4 and len(cal["eps_grid"]) == 12


# --------------------------------------------------------------- double cover

def test_double_cover_has_pi0_monodromy():
    cmp = double_cover()
    res = cmp.fiber_bundle_test(rho=0.3, eps=0.35, q_max=0, min_patch_size=40,
                                levels=(1,))
    # two fiber sheets over every patch
    assert res.summary()["fiber_components"] == 2
    assert res.l1_pass  # constant count + covering condition hold
    # ...but the covering is nontrivial: some loop swaps the two sheets
    assert res.has_pi0_monodromy
    swaps = [m for m in res.monodromy if not m["identity"]]
    assert swaps and any(
        any(k != v for k, v in m["permutation"].items()) for m in swaps)


# --------------------------------------------------------------- non-bundle

def test_fold_is_not_a_bundle():
    cmp = fold()
    res = cmp.fiber_bundle_test(rho=0.12, eps=0.3, q_max=0, min_patch_size=25,
                                levels=(1,))
    # fiber-component count is NOT constant (1 on the left, 2 on the right)
    counts = list(res.counts.values())
    assert len(set(counts)) > 1
    assert not res.l1_pass
    assert "Reeb" in res.verdict() or "L1 FAIL" in res.verdict()


# --------------------------------------------------------------- scan + report

def test_scan_and_report(tmp_path):
    cmp = cylinder(nth=32, nh=14)
    scan = cmp.fiber_bundle_scan(rhos=[0.25, 0.32], epss=[0.5, 0.7, 1.0],
                                 min_patch_size=18, levels=(1,))
    assert scan["s1"].shape == (2, 3)
    assert np.isfinite(scan["s1"]).any()
    out = cmp.fiber_bundle_report(
        rho=0.3, eps=0.6, eps_star=0.6, path=str(tmp_path / "fiber.html"),
        scan=scan, q_max=1, min_patch_size=18, levels=(1, 2, 3), n_boot=3)
    html = (tmp_path / "fiber.html").read_text(encoding="utf-8")
    assert "Fiber-bundle detection report" in html
    assert "Verdict" in html and "nerve" in html.lower()
    assert "docs/method.md" in html
    assert "How to read this report" not in html
    # L3 table exposes per-patch fiber-component counts (header lives inside
    # plotly JSON, hence unicode-escaped in the raw HTML)
    assert ("π₀ Pᵢ / π₀ Pⱼ" in html) or ("\\u03c0\\u2080 P\\u1d62" in html)
    from pathlib import Path

    guide = (Path(__file__).parent.parent / "docs" / "method.md"
             ).read_text(encoding="utf-8")
    assert "## Levels" in guide and "## Summary fields" in guide
    assert out.summary()["verdict"]


def test_level3_dense_patch_budget():
    """Level 3 on near-complete patches shrinks to the simplex/edge budget or skips."""
    import time

    rng = np.random.default_rng(0)
    n, d = 1200, 64
    A = rng.normal(size=(n, d))                      # concentrated distances
    B = rng.uniform(-1, 1, (n, 2))                   # smooth 2d base
    cmp = tg.ComparePointClouds(tg.PointCloud(A), tg.PointCloud(B))
    dA = cmp.a.distance_matrix()
    eps_star = float(np.quantile(dA[np.triu_indices(n, 1)], 0.5))  # ~50% edges
    t0 = time.time()
    res = cmp.fiber_bundle_test(rho=0.5, eps=eps_star, eps_star=eps_star,
                                q_max=1, min_patch_size=50, levels=(1, 3),
                                l3_max_patch=250, l3_method="legacy")
    elapsed = time.time() - t0
    l3 = res.level3
    assert elapsed < 300  # finishes instead of exhausting memory
    for e in l3["edges"]:
        if not e["skipped"]:
            assert e["n_eff"] <= 250
            assert e["edge_density"] > 0.2  # the dense regime is reached
    # the budget visibly reduced the effective patch on dense edges
    assert any(e["n_eff"] < 250 for e in l3["edges"])
    assert l3["n_tested"] + l3["n_skipped_dense"] == len(l3["edges"])

    # flat default method under a tight exact edge budget: the dense edges
    # are subsampled (nested, shared overlap) until the count fits
    t0 = time.time()
    res = cmp.fiber_bundle_test(rho=0.5, eps=eps_star, eps_star=eps_star,
                                q_max=1, min_patch_size=50, levels=(1, 3),
                                l3_max_edges=20_000)
    assert time.time() - t0 < 300
    l3 = res.level3
    assert l3["method"] == "flat" and l3["max_edges"] == 20_000
    for e in l3["edges"]:
        assert e["skipped"] or e["n_edges"] <= 20_000
    assert any(not e["whole"] for e in l3["edges"])
    assert l3["n_tested"] + l3["n_skipped_dense"] == len(l3["edges"])


def test_fiber_drift_maps(tmp_path):
    """Drift maps show 2 vs 1 fiber components and larger distances across the seam."""
    import plotly.graph_objects as go

    rng = np.random.default_rng(0)
    n = 2000
    lon = rng.uniform(0, 60, n)
    lat = rng.uniform(40, 60, n)
    two = lon < 30
    comp = np.where(two, rng.integers(0, 2, n) * 5.0, 2.5)  # 2 clusters vs 1
    rep = tg.PointCloud(np.column_stack([comp, np.zeros(n)])
                        + rng.normal(0, 0.2, (n, 2)))

    res, figs = tg.geo.fiber_drift_maps(
        rep, lat, lon, rho_km=400.0, eps=1.0, q_max=0, min_patch_size=30,
        html_path=str(tmp_path / "drift.html"), seed=0)
    assert isinstance(figs["components"], go.Figure)
    assert isinstance(figs["drift"], go.Figure)
    assert (tmp_path / "drift.html").exists()

    # component counts reflect the two regions (pure patches only:
    # patch radius 800km ~ 11 deg lon at this latitude)
    cen_lon = {i: float(lon[res["cover"].centers[i]]) for i in res["counts"]}
    counts_a = [res["counts"][i] for i, lo in cen_lon.items() if lo < 18]
    counts_b = [res["counts"][i] for i, lo in cen_lon.items() if lo > 42]
    assert counts_a and counts_b
    assert max(counts_a, key=counts_a.count) == 2
    assert max(counts_b, key=counts_b.count) == 1

    # drift: cross-boundary edges >> within-region edges
    within, cross = [], []
    for (i, j), v in res["edge_dists"].items():
        if not np.isfinite(v):   # untestable (diagram-less patch) edges
            continue
        li, lj = cen_lon[i], cen_lon[j]
        if (li < 18 and lj < 18) or (li > 42 and lj > 42):
            within.append(v)
        elif min(li, lj) < 18 and max(li, lj) > 42:
            cross.append(v)
    assert within
    if cross:  # long edges may not exist depending on the nerve; if they do:
        assert np.median(cross) > 3 * np.median(within)
    # boundary-adjacent pairs always exist: compare mixed-zone edges instead
    mixed = [v for (i, j), v in res["edge_dists"].items()
             if np.isfinite(v) and (cen_lon[i] < 30) != (cen_lon[j] < 30)]
    assert mixed and np.median(mixed) > 2 * np.median(within)

    # component IoU (pi0 Jaccard): 1.0 inside pure regions, < 1 across the seam
    jac = res["edge_jaccard"]
    j_within = [jac[e] for e in jac
                if (cen_lon[e[0]] < 18 and cen_lon[e[1]] < 18)
                or (cen_lon[e[0]] > 42 and cen_lon[e[1]] > 42)]
    assert j_within and np.median(j_within) == 1.0
    # sub-1 Jaccard exists and localizes to the boundary zone (an endpoint in
    # or an edge across the transition band around lon=30)
    j_low = {e: v for e, v in jac.items() if v < 1.0}
    assert j_low
    assert all(
        any(15 < cen_lon[p] < 45 for p in e) or
        (cen_lon[e[0]] < 30) != (cen_lon[e[1]] < 30)
        for e in j_low)
    assert "jaccard" in figs

    # overlap coefficient (∩/min): always >= Jaccard; equals 1 on the seam
    # edges where the smaller side's components are included in the larger's
    # (count-gap edges that Jaccard penalizes)
    ovl = res["edge_overlap"]
    assert set(ovl) == set(jac)
    assert all(ovl[e] >= jac[e] - 1e-12 for e in jac
               if np.isfinite(ovl[e]) and np.isfinite(jac[e]))
    assert any(ovl[e] == 1.0 for e in j_low)  # inclusion-type seam edges
    assert "overlap" in figs



def _fake_scan(A=4, B=6):
    rng = np.random.default_rng(0)
    rhos = np.geomspace(1, 8, A)
    epss = np.geomspace(0.1, 3.0, B)
    S1 = 5 + rng.uniform(0, 3, (A, B))
    cells = {}
    for a in range(A):
        for b in range(B):
            count = 2 if (1 <= a <= 3 and 1 <= b <= 3) else 3 + a + b
            if 1 <= a <= 3 and 1 <= b <= 3:
                S1[a, b] = 0.1 * rng.uniform()      # stable plateau block
            if b == B - 1:
                count = 1                            # merge-degenerate column
            cells[(a, b)] = {"fiber_components": count, "delta_B": 0.001,
                             "n_valid": 10, "n_patches": 10}
    return {"rhos": rhos, "epss": epss, "s1": S1, "cells": cells}


def test_detect_plateau_finds_block_and_masks_degenerate():
    from tagada.fiber import detect_plateau

    det = detect_plateau(_fake_scan(), tau=0.5)
    assert det["best"] is not None
    assert set(det["best"]) == {(a, b) for a in (1, 2, 3) for b in (1, 2, 3)}
    assert det["best_cell"] == (2, 2)               # most interior
    assert det["mask"][:, -1].all()                 # merged column excluded
    assert det["k_min"] == 4


def test_detect_plateau_none_when_unstable():
    from tagada.fiber import detect_plateau

    scan = _fake_scan()
    for c in scan["cells"].values():                # all counts distinct-ish
        c["fiber_components"] = 1 + hash(str(c)) % 7
    scan["cells"] = {k: dict(v, fiber_components=3 + (k[0] * 7 + k[1]) % 5)
                     for k, v in scan["cells"].items()}
    det = detect_plateau(scan, tau=0.5)
    assert det["best"] is None and det["rho_star"] is None
    # best-effort fallback: an unmasked, defined cell is still proposed,
    # explicitly flagged non-robust
    assert det["robust"] is False
    c = det["best_effort_cell"]
    assert c is not None and not det["mask"][c]
    assert det["rho_eff"] is not None and det["eps_eff"] is not None
    # fragility selection: best-effort cell first, then unmasked neighbors only
    from tagada.fiber import fragility_cells

    sel = fragility_cells(det, 3)
    assert sel and sel[0] == c and len(sel) <= 3
    assert all(not det["mask"][cell] for cell in sel)
    assert all(abs(x[0] - c[0]) + abs(x[1] - c[1]) == 1 for x in sel[1:])


def test_plateau_search_extends_down_and_multicell():
    """An all-degenerate grid makes plateau_search extend eps down to the true plateau."""
    from tagada.fiber import plateau_cells, plateau_search

    def scan_fn(rhos, epss):
        A, B = len(rhos), len(epss)
        S1 = np.zeros((A, B))
        S1L = np.zeros((A, B))
        cells = {}
        for a in range(A):
            for b in range(B):
                good = 0.2 <= epss[b] < 0.5           # the true stable band
                count = 2 if good else 1              # >=0.5: everything merges
                cells[(a, b)] = {"fiber_components": count, "delta_B": 1e-4,
                                 "n_valid": 10, "n_patches": 10,
                                 "s1_local": 0.0 if good else 0.0}
        return {"rhos": np.asarray(rhos, float), "epss": np.asarray(epss, float),
                "s1": S1, "s1_local": S1L, "cells": cells}

    scan, det, hist = plateau_search(scan_fn, [1.0, 2.0, 3.0],
                                     [0.6, 0.9, 1.4, 2.0],  # all degenerate
                                     refine=False, verbose=False)
    assert len(hist) >= 2                             # extension happened
    assert det["best"] is not None
    assert 0.2 <= det["eps_star"] < 0.5               # found the true band
    cells3 = plateau_cells(det, 3)
    assert len(cells3) == 3 and len(set(cells3)) == 3
    # interior tie-break: equally good cells -> smallest rho (index 0-ish rows)
    assert det["best_cell"][0] <= 1


def test_plateau_history_and_process_viz():
    """plateau_search history per pass and the plateau grid/process figures."""
    from tagada.fiber import plateau_search
    from tagada.viz import _CAND_COLOR, plot_plateau_grid, plot_plateau_process

    def scan_fn(rhos, epss):
        A, B = len(rhos), len(epss)
        cells = {}
        for a in range(A):
            for b in range(B):
                good = 0.2 <= epss[b] < 0.5
                cells[(a, b)] = {"fiber_components": 2 if good else 1,
                                 "delta_B": 1e-4, "n_valid": 10,
                                 "n_patches": 10, "s1_local": 0.0}
        return {"rhos": np.asarray(rhos, float), "epss": np.asarray(epss, float),
                "s1": np.zeros((A, B)), "s1_local": np.zeros((A, B)),
                "cells": cells}

    scan, det, hist = plateau_search(scan_fn, [1.0, 2.0, 3.0],
                                     [0.6, 0.9, 1.4, 2.0],  # all merge-degenerate
                                     refine=True, verbose=False)
    assert hist[0]["stage"] == "initial scan"
    assert hist[1]["stage"].startswith("extend ε down")
    assert hist[-1]["stage"].startswith("refine")
    assert all(h["scan"] is not None and h["det"] is not None for h in hist)
    assert det["best"] is not None and 0.2 <= det["eps_star"] < 0.5

    # pass 1: everything masked, uniform counts -> 7 hatch strokes per cell
    # (offsets on a 0.25 lattice, so hatching is continuous across adjacent
    # cells and corners are covered), no candidate/border
    f0 = plot_plateau_grid(hist[0]["scan"], hist[0]["det"])
    hatch = [s for s in f0.layout.shapes if s.line.color == "#d62728"]
    assert len(hatch) == 7 * 12 and len(f0.layout.shapes) == 7 * 12
    # continuity: the global set of stroke intercepts (y-x rounded) of two
    # eps-adjacent cells must overlap on the shared 0.25 lattice
    ints = {round((s.y0 - s.x0) * 4) for s in hatch}
    assert all(i in ints for i in range(min(ints) + 1, max(ints)))
    # a found pass has a magenta candidate contour AND dashed borders where
    # the modal count changes between eps-neighbors, drawn on top (after)
    f1 = plot_plateau_grid(hist[1]["scan"], hist[1]["det"])
    sh = list(f1.layout.shapes)
    i_mag = max(i for i, s in enumerate(sh) if s.line.color == _CAND_COLOR)
    borders = [(i, s) for i, s in enumerate(sh)
               if s.line.color in ("black", "white")]
    assert borders and all(s.x0 == s.x1 and s.line.dash == "dash"
                           for _, s in borders)
    assert min(i for i, _ in borders) > i_mag  # borders above the contour
    # legend entries; the stat definition is the legend title (no annotation)
    names = {t.name for t in f1.data}
    assert {"degenerate cell (hatched)", "|π₀| histogram shift (> τ_hist)",
            "plateau candidate", "winning plateau"} <= names
    # definition is textwrap'd at render time — compare the unwrapped text,
    # and no line may exceed the legend width
    from tagada.viz import _LEGEND_WRAP

    unwrapped = f1.layout.legend.title.text.replace("<br>", " ")
    assert "median over patches" in unwrapped
    assert all(len(ln) <= _LEGEND_WRAP
               for ln in f1.layout.legend.title.text.split("<br>"))
    assert not f1.layout.annotations
    html = plot_plateau_process(hist)
    assert "initial scan" in html and "refine" in html
    # loaded scales differing from the best cell -> black star
    bc = tuple(hist[1]["det"]["best_cell"] or (9, 9))
    cc = (0, 0) if bc != (0, 0) else (0, 1)
    f2 = plot_plateau_grid(hist[1]["scan"], hist[1]["det"], current_cell=cc)
    assert any(t.name == "loaded (your choice)" for t in f2.data)
    # same cell as the best star -> no duplicate black star
    f3 = plot_plateau_grid(hist[1]["scan"], hist[1]["det"], current_cell=bc)
    assert not any(t.name == "loaded (your choice)" for t in f3.data)
    # manual-plateau affordances: click->cell customdata; selected cells as
    # blue rects with a legend key
    f4 = plot_plateau_grid(hist[1]["scan"], hist[1]["det"],
                           selected_cells={(0, 0), (1, 1)})
    assert f4.data[0].customdata is not None
    a, b, rho, eps = f4.data[0].customdata[1][2]
    assert (a, b) == (1, 2) and rho == hist[1]["scan"]["rhos"][1]
    rects = [s for s in f4.layout.shapes if s.type == "rect"]
    assert len(rects) == 2
    assert any(t.name == "selected cell(s)" for t in f4.data)


def test_detect_plateau_parallel_reseeds_equal_serial():
    """Thread-parallel tau reseed calibration equals the serial loop."""
    from tagada.fiber import detect_plateau

    rhos, epss = [1.0, 2.0, 3.0], [0.2, 0.3, 0.4, 0.6]
    cells = {}
    for a in range(3):
        for b in range(4):
            cells[(a, b)] = {"fiber_components": 2, "delta_B": 1e-4,
                             "n_valid": 50, "n_patches": 50,
                             "s1_local": 0.01 * a, "n_nerve_edges": 40}
    scan = {"rhos": np.asarray(rhos), "epss": np.asarray(epss),
            "s1": np.zeros((3, 4)),
            "s1_local": np.array([[0.01 * a] * 4 for a in range(3)]),
            "cells": cells}

    def rescan(rho, eps, seed):  # deterministic, thread-safe
        return 0.01 * rho + 1e-4 * (seed % 7)

    d1 = detect_plateau(scan, rescan=rescan, n_jobs=1)
    d4 = detect_plateau(scan, rescan=rescan, n_jobs=4)
    assert d1["reseeds"] == d4["reseeds"]          # same values, same order
    assert d1["tau_rows"] == d4["tau_rows"]
    assert d1["tau"] == d4["tau"] and d1["best"] == d4["best"]


def test_detect_plateau_splits_stacked_bands():
    """Two eps bands with equal modal count but different |pi0| histograms split."""
    from tagada.fiber import detect_plateau

    rhos, epss = [1.0, 2.0, 3.0], [0.15, 0.2, 0.4, 0.6]
    cells = {}
    for a in range(3):
        for b in range(4):
            h = {2: 1.0} if epss[b] < 0.3 else {2: 0.76, 3: 0.24}
            cells[(a, b)] = {"fiber_components": 2, "delta_B": 1e-4,
                             "n_valid": 400, "n_patches": 400,
                             "s1_local": 0.0, "pi0_hist": h}
    scan = {"rhos": np.asarray(rhos), "epss": np.asarray(epss),
            "s1": np.zeros((3, 4)), "s1_local": np.zeros((3, 4)), "cells": cells}
    det = detect_plateau(scan, tau=0.5)
    assert len(det["components"]) == 2
    for comp in det["components"]:
        assert len({epss[b] < 0.3 for _, b in comp}) == 1  # no band mixing
    assert det["tau_hist"] < 0.24  # the split is above tolerance by design


def test_plateau_search_extends_up_when_empty():
    """Empty cells (weighted pi0, count 0) are masked and the search extends eps up."""
    from tagada.fiber import detect_plateau, plateau_search

    def scan_fn(rhos, epss):
        A, B = len(rhos), len(epss)
        cells = {}
        for a in range(A):
            for b in range(B):
                e = epss[b]
                count = 0 if e < 0.5 else (2 if e < 1.0 else 1)
                cells[(a, b)] = {"fiber_components": count, "delta_B": 1e-4,
                                 "n_valid": 10, "n_patches": 10, "s1_local": 0.0}
        return {"rhos": np.asarray(rhos, float), "epss": np.asarray(epss, float),
                "s1": np.zeros((A, B)), "s1_local": np.zeros((A, B)),
                "cells": cells}

    # empty cells are masked, never a plateau
    det0 = detect_plateau(scan_fn([1.0, 2.0, 3.0], [0.1, 0.2, 0.3, 0.4]), tau=0.5)
    assert det0["best"] is None and det0["best_effort_cell"] is None
    assert det0["mask"].all()
    # extension goes UP and lands in the true 0.5..1.0 band
    scan, det, hist = plateau_search(scan_fn, [1.0, 2.0, 3.0],
                                     [0.1, 0.2, 0.3, 0.4],
                                     refine=False, verbose=False)
    assert len(hist) >= 2
    assert det["best"] is not None
    assert 0.5 <= det["eps_star"] < 1.0


def test_row_major_scan_equivalence():
    """The row-major L1 scan equals independent per-cell scans and reports progress."""
    from sklearn.metrics import pairwise_distances

    from tagada.fiber import fiber_bundle_scan

    rng = np.random.default_rng(1)
    n = 400
    region = rng.integers(0, 2, n)
    pts = rng.normal(0, 0.05, (n, 2))
    pts[:, 0] += region * 5.0                       # 2 clusters in region 1
    pts[region == 0] *= 0.2                         # 1 tight blob in region 0
    dA = pairwise_distances(pts)
    base = rng.uniform(0, 1, (n, 2)) + region[:, None] * 3.0
    dB = pairwise_distances(base)
    rhos, epss = [0.8, 1.4], [0.3, 0.8, 2.0]
    msgs = []
    row = fiber_bundle_scan(dA, dB, None, rhos, epss, q_max=0,
                            min_patch_size=20, levels=(1,),
                            l1_max_patch=150, progress=msgs.append)
    cell = fiber_bundle_scan(dA, dB, None, rhos, epss, q_max=0,
                             min_patch_size=20, levels=(1,),
                             l1_max_patch=150, row_major=False)
    np.testing.assert_array_equal(row["s1"], cell["s1"])
    np.testing.assert_array_equal(row["s1_local"], cell["s1_local"])
    for k in row["cells"]:
        rs, cs = row["cells"][k], cell["cells"][k]
        for f in ("fiber_components", "pi0_hist", "s1", "s1_local",
                  "min_overlap", "n_valid", "n_nerve_edges", "delta_B"):
            assert rs[f] == cs[f], (k, f, rs[f], cs[f])
    assert msgs and any("ρ-row" in m and "patch" in m for m in msgs)
    rowv = fiber_bundle_scan(dA, dB, None, rhos, epss, q_max=0,
                             min_patch_size=20, levels=(1,), l1_max_patch=150,
                             cover_kind="voronoi")
    cellv = fiber_bundle_scan(dA, dB, None, rhos, epss, q_max=0,
                              min_patch_size=20, levels=(1,), l1_max_patch=150,
                              cover_kind="voronoi", row_major=False)
    np.testing.assert_array_equal(rowv["s1_local"], cellv["s1_local"])
    assert all(rowv["cells"][k]["cover"] == "voronoi" for k in rowv["cells"])


def test_voronoi_cover_and_nested_collapse():
    """Voronoi covers never nest; nested ball patches are merged by collapse_nested."""
    from sklearn.metrics import pairwise_distances

    from tagada.fiber import BaseCover, _overlap_counts

    rng = np.random.default_rng(0)
    pts = np.vstack([rng.uniform(0, 10, (200, 2)),            # sparse plain
                     rng.normal([5.0, 5.0], 0.05, (300, 2))])  # dense town
    dB = pairwise_distances(pts)

    vor = BaseCover.fit(dB, 1.0, kind="voronoi", min_patch_size=10)
    assert vor.kind == "voronoi" and vor.gain == 1.5 and vor.collar == 0.5
    mult = np.zeros(len(pts), int)
    for patch in vor.patches:
        mult[patch] += 1
    assert mult.min() >= 1 and mult.max() <= 6          # bounded multiplicity
    sizes = vor.sizes
    for (i, j), c in _overlap_counts(vor.patches).items():
        assert c < 0.9 * min(sizes[i], sizes[j])           # no nesting
    assert vor.n_collapsed == 0
    assert vor.nerve(3).number_of_edges() > 0               # collars connect

    raw = BaseCover.fit(dB, 1.0, kind="ball", min_patch_size=10,
                        collapse_nested=False)
    rs = raw.sizes
    nested = [(i, j) for (i, j), c in _overlap_counts(raw.patches).items()
              if c >= 0.9 * min(rs[i], rs[j])]
    assert nested, "ball cover should nest on this data"
    ball = BaseCover.fit(dB, 1.0, kind="ball", min_patch_size=10)
    assert ball.kind == "ball" and ball.gain == 2.0
    assert ball.n_collapsed > 0 and len(ball.patches) < len(raw.patches)
    bs = ball.sizes
    for (i, j), c in _overlap_counts(ball.patches).items():
        assert c < 0.9 * min(bs[i], bs[j])
    # every point still covered after the merges
    assert len(np.unique(np.concatenate(ball.patches))) == len(pts)


def test_collapse_nested_manual():
    from tagada.fiber import BaseCover

    cov = BaseCover(rho=1.0, centers=[0, 1, 2],
                    patches=[np.arange(100), np.arange(10, 60),
                             np.arange(90, 150)])
    removed = cov.collapse_nested(0.9)
    assert removed == 1 and cov.n_collapsed == 1
    assert len(cov.patches) == 2 and cov.centers == [0, 2]
    assert np.array_equal(cov.patches[0], np.arange(100))  # union == A


def test_calibrate_k_rows():
    from tagada.fiber import calibrate_k_rows, knn_radius_km

    rng = np.random.default_rng(0)
    lat = rng.uniform(40, 50, 3000)
    lon = rng.uniform(0, 10, 3000)
    r10, r40, r160 = (knn_radius_km(lat, lon, k) for k in (10, 40, 160))
    assert 0 < r10 < r40 < r160                      # grows with k
    assert r40 / r10 == pytest.approx(2.0, rel=0.25)  # ~sqrt(4) in 2-D
    rows = calibrate_k_rows(lat, lon, 10, n_rows=3)
    assert len(rows) == 3 and rows == sorted(rows)
    # H-scale ceiling drops the rows whose drift would exceed eps_hi
    clipped = calibrate_k_rows(lat, lon, 10, n_rows=3, delta_B=1e-3,
                               eps_hi=1e-3 * (rows[1] + rows[2]) / 2 / 0.8)
    assert len(clipped) == 2
    assert calibrate_k_rows(lat, lon, 10, n_rows=3, delta_B=1.0,
                            eps_hi=1e-9) == rows[:1]


def test_l1_max_patch_cap():
    """l1_max_patch subsamples large patches deterministically and keeps the counts."""
    from sklearn.metrics import pairwise_distances

    from tagada.fiber import BaseCover, MapperFiberGraph

    rng = np.random.default_rng(0)
    pts = np.vstack([rng.normal(0, 0.05, (1500, 2)),
                     rng.normal(0, 0.05, (1500, 2)) + [5.0, 0.0]])
    dA = pairwise_distances(pts)
    dB = np.zeros((3000, 3000))            # a single all-containing patch
    cover = BaseCover.fit(dB, 1.0, min_patch_size=10)
    capped = MapperFiberGraph(dA, cover, eps=1.0, min_cluster_size=3,
                              l1_max_patch=800)
    exact = MapperFiberGraph(dA, cover, eps=1.0, min_cluster_size=3,
                             l1_max_patch=None)
    i = cover.valid[0]
    assert len(capped.clusters[i]) == len(exact.clusters[i]) == 2
    assert sum(len(c) for c in capped.clusters[i]) <= 800
    assert sum(len(c) for c in exact.clusters[i]) == 3000
    # deterministic: same seed -> identical subsample -> identical clusters
    again = MapperFiberGraph(dA, cover, eps=1.0, min_cluster_size=3,
                             l1_max_patch=800)
    for c1, c2 in zip(capped.clusters[i], again.clusters[i]):
        assert np.array_equal(c1, c2)
    # cap above the patch size: exact path (identical to uncapped)
    nocap = MapperFiberGraph(dA, cover, eps=1.0, min_cluster_size=3,
                             l1_max_patch=10_000)
    for c1, c2 in zip(nocap.clusters[i], exact.clusters[i]):
        assert np.array_equal(c1, c2)


def test_pi0_clusters_weighted():
    """Weighted pi0 drops high-weight outliers at scale eps and keeps the clusters."""
    from sklearn.metrics import pairwise_distances

    from tagada.fiber import pi0_clusters

    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.05, (30, 2))
    b = rng.normal(5, 0.05, (30, 2)) + np.array([5.0, 0.0])
    outlier = np.array([[2.5, 2.5]])
    pts = np.vstack([a, b, outlier])
    dm = pairwise_distances(pts)
    # unweighted at eps=1: outlier is an isolated singleton (needs min_size)
    plain = pi0_clusters(dm, eps=1.0, min_size=1)
    assert len(plain) == 3
    # weighted: outlier has huge weight -> never enters; clusters intact
    w = np.full(61, 0.1)
    w[60] = 5.0
    weighted = pi0_clusters(dm, eps=1.0, min_size=1, weights=w)
    assert len(weighted) == 2
    assert sorted(len(c) for c in weighted) == [30, 30]
    # weight exceeding eps on a whole cluster removes it (later entry);
    # outlier keeps its high weight and stays excluded too
    w2 = w.copy()
    w2[:30] = 2.0
    weighted2 = pi0_clusters(dm, eps=1.0, min_size=1, weights=w2)
    assert len(weighted2) == 1 and len(weighted2[0]) == 30


def test_fiber_nerve_figure():
    import plotly.graph_objects as go

    cmp = cylinder(nth=32, nh=14)
    res = cmp.fiber_bundle_test(rho=0.3, eps=0.6, min_patch_size=18, levels=(1,))
    assert isinstance(res.plot_nerve(), go.Figure)


# ------------------------------------------------- fast paths vs references
# Every fast path is checked against a reference implementation.

def _same_clusters(a, b):
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def _random_patch(rng, trial):
    from sklearn.metrics import pairwise_distances

    m = int(rng.integers(2, 220))
    k = int(rng.integers(1, 5))
    pts = rng.normal(size=(m, 3)) + rng.integers(0, k, m)[:, None] * 3.0
    if trial % 5 == 0:           # duplicate points: zero distances, ties
        pts[: m // 3] = pts[0]
    if trial % 7 == 0:           # quantized coordinates: many exact ties
        pts = np.round(pts, 1)
    d = pairwise_distances(pts)
    if trial % 4 == 1:
        d = d.astype(np.float32)  # float32 blocks (fast MetricDist path)
    w = None
    if trial % 2:
        w = np.abs(rng.normal(0.3, 0.3, m))
    return m, d, w


@pytest.mark.parametrize("use_numba", [True, False])
def test_mst_pi0_equals_reference(monkeypatch, use_numba):
    """The MST + union-find sweep equals `pi0_clusters` at every eps, in cluster order."""
    from tagada import fiber
    from tagada.fiber import _patch_mst, _patch_sweep, pi0_clusters

    monkeypatch.setattr(fiber, "_USE_NUMBA", use_numba)
    rng = np.random.default_rng(0)
    n_checked = 0
    for trial in range(30):
        m, d, w = _random_patch(rng, trial)
        q = np.quantile(d, [0.0, 0.02, 0.1, 0.3, 0.7, 1.0])
        epss = [0.0] + [float(x) for x in q] + [np.float64(q[2]), np.float32(q[3])]
        if w is not None:
            epss += [float(np.median(w)), float(w.max())]
        for ms in (1, 3):
            edges = _patch_mst(d.copy(), w, overwrite=True)
            assert len(edges[0]) <= m - 1
            got = _patch_sweep(m, edges, epss, ms, w)
            for e, g in zip(epss, got):
                ref = pi0_clusters(d, e, min_size=ms, weights=w)
                assert _same_clusters(ref, g), (trial, e, ms)
                n_checked += 1
    assert n_checked > 400


def test_mapper_and_row_scan_match_reference(tmp_path):
    """MapperFiberGraph equals pi0_clusters per patch; parallel scans match serial."""
    from sklearn.metrics import pairwise_distances

    from tagada.fiber import (BaseCover, MapperFiberGraph, _cap_indices,
                              fiber_bundle_scan, pi0_clusters)

    rng = np.random.default_rng(3)
    n = 900
    region = rng.integers(0, 2, n)
    pts = rng.normal(0, 0.05, (n, 2))
    pts[:, 0] += region * 5.0 * rng.integers(0, 2, n)
    dA = pairwise_distances(pts)
    dB = pairwise_distances(rng.uniform(0, 1, (n, 2)) + region[:, None] * 0.8)
    w = np.abs(rng.normal(0.05, 0.03, n))
    cover = BaseCover.fit(dB, 0.3, min_patch_size=15, kind="voronoi")
    for weights in (None, w):
        mapper = MapperFiberGraph(dA, cover, 0.12, 3, gweights=weights,
                                  l1_max_patch=120, seed=2)
        for i in cover.valid:
            gi = _cap_indices(cover.patches[i], 120, 2, i)
            ref = [gi[c] for c in pi0_clusters(
                dA[np.ix_(gi, gi)], 0.12, 3,
                None if weights is None else weights[gi])]
            assert _same_clusters(ref, mapper.clusters[int(i)])
        par = MapperFiberGraph(dA, cover, 0.12, 3, gweights=weights,
                               l1_max_patch=120, seed=2, n_jobs=3)
        assert par.clusters.keys() == mapper.clusters.keys()
        assert all(_same_clusters(par.clusters[i], mapper.clusters[i])
                   for i in mapper.clusters)
    kw = dict(q_max=0, min_patch_size=15, levels=(1,), l1_max_patch=120,
              l1_weights=w)
    rhos, epss = [0.2, 0.35], [0.03, 0.08, 0.2, 0.6]
    seq = fiber_bundle_scan(dA, dB, None, rhos, epss, n_jobs=1, **kw)
    thr = fiber_bundle_scan(dA, dB, None, rhos, epss, n_jobs=4, **kw)
    prc = fiber_bundle_scan(dA, dB, None, rhos, epss, n_jobs=2,
                            l1_prefer=None, **kw)
    for other in (thr, prc):
        np.testing.assert_array_equal(seq["s1"], other["s1"])
        np.testing.assert_array_equal(seq["s1_local"], other["s1_local"])
        assert seq["cells"] == other["cells"]


def _latlon_sets(rng):
    out = []
    n = 1500
    out.append(np.column_stack([np.degrees(np.arcsin(rng.uniform(-1, 1, n))),
                                rng.uniform(-180, 180, n)]))       # global
    lat = np.r_[rng.uniform(40, 55, n // 2), rng.normal(48.8, 0.2, n // 2)]
    lon = np.r_[rng.uniform(-5, 15, n // 2), rng.normal(2.3, 0.2, n // 2)]
    out.append(np.column_stack([lat, lon]))                          # city
    dup = out[1].copy()
    dup[:300] = dup[0]                                               # duplicates
    out.append(dup)
    return out


def test_tree_cover_identical_to_row_path(monkeypatch):
    """The KD-tree cover gives the provider-row path's centers, dmin and patches."""
    from tagada import fiber
    from tagada._dist import DenseDist, HaversineDist
    from tagada.fiber import BaseCover, _fps_net, _local_radii

    rng = np.random.default_rng(1)
    for ll in _latlon_sets(rng):
        prov = HaversineDist(ll)
        dense = DenseDist(prov.block(np.arange(prov.n)))
        off = dense.dm[np.triu_indices(prov.n, 1)]
        ls = _local_radii(prov, 30)
        for rho in np.quantile(off, [0.01, 0.06, 0.25]):
            for seed in (0, 5):
                c_t, d_t = _fps_net(prov, rho, seed, return_dmin=True)
                c_r, d_r = _fps_net(dense, rho, seed, return_dmin=True)
                assert c_t == c_r and np.array_equal(d_t, d_r)
                for kind in ("ball", "voronoi"):
                    a = BaseCover.fit(prov, rho, kind=kind, seed=seed,
                                      min_patch_size=5)
                    monkeypatch.setattr(fiber, "_COVER_TREE", False)
                    b = BaseCover.fit(prov, rho, kind=kind, seed=seed,
                                      min_patch_size=5)
                    monkeypatch.setattr(fiber, "_COVER_TREE", True)
                    assert a.centers == b.centers
                    assert a.n_collapsed == b.n_collapsed
                    assert all(np.array_equal(p, q)
                               for p, q in zip(a.patches, b.patches))
        c_t, d_t = _fps_net(prov, None, 0, local_scale=ls, return_dmin=True)
        c_r, d_r = _fps_net(dense, None, 0, local_scale=ls, return_dmin=True)
        assert c_t == c_r and np.array_equal(d_t, d_r)
        assert (d_t <= ls).all()                 # every point within r_k(x)


def _ref_nerve(cover, min_overlap):
    """Reference nerve built with the Python overlap counter."""
    import networkx as nx

    from tagada.fiber import _overlap_counts

    g = nx.Graph()
    valid = set(int(v) for v in cover.valid)
    g.add_nodes_from(valid)
    alive = [i in valid for i in range(len(cover.patches))]
    for (i, j), ov in _overlap_counts(cover.patches, alive).items():
        if ov >= min_overlap:
            g.add_edge(i, j, overlap=ov)
    return g


def test_sparse_overlaps_nerve_and_collapse_match_reference():
    """Sparse overlap counts and the nerve match the reference, in node/edge order."""
    from tagada._dist import HaversineDist
    from tagada.fiber import BaseCover, _overlap_counts, _sparse_overlaps

    rng = np.random.default_rng(2)
    for trial in range(25):
        N, C = int(rng.integers(50, 1500)), int(rng.integers(1, 40))
        patches = [np.sort(rng.choice(N, int(rng.integers(0, N // 2 + 1)),
                                      replace=False)) for _ in range(C)]
        t = _sparse_overlaps(patches)
        got = {(int(i), int(j)): int(c) for i, j, c in zip(t["I"], t["J"], t["cnt"])}
        assert got == _overlap_counts(patches)
        cov = BaseCover(rho=1.0, patches=list(patches), centers=list(range(C)),
                        min_patch_size=10)
        for mo in (1, 10, 50):  # adjacency order matters: networkx cycle bases
            g, r = cov.nerve(mo), _ref_nerve(cov, mo)
            assert list(g.nodes()) == list(r.nodes())
            assert list(g.edges(data=True)) == list(r.edges(data=True))
            assert all(list(g[u]) == list(r[u]) for u in r)
    for ll in _latlon_sets(rng)[1:]:
        for kind in ("ball", "voronoi"):
            cov = BaseCover.fit(HaversineDist(ll), 60.0, kind=kind,
                                min_patch_size=10)
            for mo in (1, 10, 40):
                g, r = cov.nerve(mo), _ref_nerve(cov, mo)
                assert list(g.edges(data=True)) == list(r.edges(data=True))
                assert all(list(g[u]) == list(r[u]) for u in r)


def test_match_edge_and_monodromy_match_reference():
    """Vectorized edge matching, pi0 match counts and monodromy equal the references."""
    import networkx as nx

    cases = [(fold(), dict(rho=0.12, eps=0.3, min_patch_size=25)),
             (double_cover(), dict(rho=0.3, eps=0.35, min_patch_size=40)),
             (fold(), dict(rho=0.12, eps=0.012, min_patch_size=25))]
    kinds = set()
    for cmp, kw in cases:
        res = cmp.fiber_bundle_test(q_max=0, levels=(1,), **kw)
        mp = res.mapper
        for i, j in res.nerve.edges():
            for a, b in ((i, j), (j, i)):
                assert mp._match_edge(a, b) == mp._match_edge_ref(a, b)
                kinds.add(mp._match_edge(a, b)[2])
                # reference match count (networkx on per-point dicts)
                ci = {int(x): c for c, arr in enumerate(mp.clusters[a]) for x in arr}
                cj = {int(x): c for c, arr in enumerate(mp.clusters[b]) for x in arr}
                g = nx.Graph()
                g.add_edges_from((("i", ci[x]), ("j", cj[x])) for x in set(ci) & set(cj))
                n_ref = len(nx.max_weight_matching(g, maxcardinality=True))
                assert mp._pi0_match_count(a, b) == (
                    n_ref, len(mp.clusters[a]), len(mp.clusters[b]))
        assert mp.pi0_monodromy(res.nerve) == res.monodromy
    assert {"ok", "merge", "split"} <= kinds


def test_l1_cache_and_delta_B():
    """l1_cache reuses covers/MSTs with identical results; delta_B skips base_drift."""
    from sklearn.metrics import pairwise_distances

    from tagada.fiber import _L1_CACHE, base_drift, fiber_bundle_scan, l1_cache

    rng = np.random.default_rng(4)
    n = 700
    region = rng.integers(0, 2, n)
    pts = rng.normal(0, 0.05, (n, 2))
    pts[:, 0] += region * 5.0 * rng.integers(0, 2, n)
    dA = pairwise_distances(pts)
    dB = pairwise_distances(rng.uniform(0, 1, (n, 2)) + region[:, None] * 0.8)
    kw = dict(q_max=0, min_patch_size=15, levels=(1,), l1_max_patch=100)
    rhos, e1, e2 = [0.2, 0.35], [0.05, 0.2, 0.6], [0.02, 0.05, 0.2, 0.6, 1.5]
    ref1 = fiber_bundle_scan(dA, dB, None, rhos, e1, **kw)
    ref2 = fiber_bundle_scan(dA, dB, None, rhos, e2, **kw)
    with l1_cache():
        h0 = _L1_CACHE.hits
        s1 = fiber_bundle_scan(dA, dB, None, rhos, e1, **kw)
        s2 = fiber_bundle_scan(dA, dB, None, rhos, e2, **kw)
        assert _L1_CACHE.hits - h0 >= 2 * len(rhos)   # cover + edges per row
    assert not _L1_CACHE.data
    for r, s in ((ref1, s1), (ref2, s2)):
        np.testing.assert_array_equal(r["s1_local"], s["s1_local"])
        assert r["cells"] == s["cells"]
    from tagada.fiber import fiber_bundle_test

    a = fiber_bundle_test(dA, dB, None, 0.3, 0.2, levels=(1,), min_patch_size=15)
    b = fiber_bundle_test(dA, dB, None, 0.3, 0.2, levels=(1,), min_patch_size=15,
                          delta_B=base_drift(dA, dB))
    assert a.summary() == b.summary()
    c = fiber_bundle_test(dA, dB, None, 0.3, 0.2, levels=(1,), min_patch_size=15,
                          delta_B=0.123)
    assert c.delta_B == 0.123 and c.s1_local == a.s1_local
    # haversine providers are content-keyed: a provider rebuilt per call (as
    # ComparePointClouds does) still hits the cover cache
    from tagada._dist import HaversineDist
    from tagada.fiber import BaseCover

    ll = np.column_stack([rng.uniform(40, 50, 600), rng.uniform(0, 10, 600)])
    with l1_cache():
        c1 = BaseCover.fit(HaversineDist(ll), 80.0, kind="voronoi")
        h0 = _L1_CACHE.hits
        c2 = BaseCover.fit(HaversineDist(ll.copy()), 80.0, kind="voronoi")
        assert _L1_CACHE.hits == h0 + 1
        c2.patches.pop()                          # hits are private copies
        c3 = BaseCover.fit(HaversineDist(ll), 80.0, kind="voronoi")
        assert len(c3.patches) == len(c1.patches)


def test_base_drift_pairs_only_matches_full_block():
    """base_drift on mutual pairs equals the full-block formula (lazy: ~1e-12)."""
    from tagada._dist import HaversineDist, MetricDist
    from tagada.fiber import _base_drift, base_drift

    rng = np.random.default_rng(5)
    n = 800
    ll = np.column_stack([rng.uniform(40, 50, n), rng.uniform(0, 10, n)])
    feat = rng.normal(size=(n, 16)) + ll[:, :1] * 0.1
    pA, pB = MetricDist(feat, "euclidean"), HaversineDist(ll)
    dA, dB = pA.block(np.arange(n)), pB.block(np.arange(n))

    def full_block(dA, dB, k=10):          # reference: full dB block
        knn = np.argpartition(dA, k, axis=1)[:, : k + 1]
        nb = [set(r) for r in knn]
        mut = sorted((i, j) for i in range(len(dA)) for j in nb[i]
                     if i < j and i in nb[j])
        idx = np.array(mut)
        x, y = dB[idx[:, 0], idx[:, 1]], dA[idx[:, 0], idx[:, 1]]
        x, y = x[y > 0], y[y > 0]
        return float(np.dot(x, y) / max(np.dot(x, x), 1e-30))

    ref = full_block(dA, dB)
    assert base_drift(dA, dB) == ref                       # dense: exact
    assert _base_drift(pA, pB, 10, 10000, 0) == pytest.approx(ref, rel=1e-11)


def test_density_normalized_cover_balances_cells():
    """fit(k=K) gives balanced cell sizes in dense and sparse areas, unlike a rho-net."""
    from tagada._dist import HaversineDist
    from tagada.fiber import BaseCover, _fps_net

    rng = np.random.default_rng(0)
    lat = [rng.uniform(40, 52, 3000)]
    lon = [rng.uniform(-5, 15, 3000)]
    for _ in range(6):                       # six cities
        la, lo = rng.uniform(42, 50), rng.uniform(-3, 13)
        lat.append(rng.normal(la, 0.6, 1000))
        lon.append(rng.normal(lo, 0.6, 1000))
    prov = HaversineDist(np.column_stack([np.concatenate(lat),
                                          np.concatenate(lon)]))
    ck = BaseCover.fit(prov, None, k=60, kind="voronoi", min_patch_size=10)
    assert ck.k == 60 and len(ck.center_radius) == len(ck.centers)
    assert np.allclose(ck.collars, 0.5 * np.asarray(ck.center_radius))
    assert np.isfinite(ck.rho) and ck.rho > 0
    # uniform net with (about) the same number of centers
    lo, hi = 1.0, 500.0
    for _ in range(25):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if len(_fps_net(prov, mid)) > len(ck.centers) else (lo, mid)
    cu = BaseCover.fit(prov, mid, kind="voronoi", min_patch_size=10)
    assert abs(len(cu.centers) - len(ck.centers)) <= 0.05 * len(ck.centers)

    def spread(c):
        s = c.sizes[c.valid]
        return np.quantile(s, 0.9) / np.quantile(s, 0.1)

    assert spread(ck) < 2.5
    assert spread(cu) > 3 * spread(ck)
    # ball kind: radii scale with the local radius too, still covering
    cb = BaseCover.fit(prov, None, k=60, kind="ball", min_patch_size=10)
    assert len(np.unique(np.concatenate(cb.patches))) == prov.n


def test_pmap_progress_threads():
    from tagada._parallel import pmap, pmap_progress

    seen = []
    out = pmap_progress(4, pow, [(k, 2) for k in range(9)],
                        cb=lambda d, n: seen.append((d, n)), prefer="threads")
    assert out == [k ** 2 for k in range(9)] and seen[-1] == (9, 9)
    assert pmap(3, pow, [(k, 3) for k in range(5)], prefer="threads") == \
        [k ** 3 for k in range(5)]
