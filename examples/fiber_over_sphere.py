"""Test whether each representation of a webdataset is a fiber bundle over the
sphere (base = geolocation on S^2, total space = features) and write one HTML
report per representation.

  uv run python examples/fiber_over_sphere.py "path/to/shards/*.tar" --out reports
"""

import argparse
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import tagada as tg


@contextmanager
def phase(label):
    """Print the wall time of a pipeline phase."""
    t0 = time.perf_counter()
    yield
    print(f"  [time] {label}: {time.perf_counter() - t0:.1f} s", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("shards")
    p.add_argument("--out", default="reports")
    p.add_argument("--reps", nargs="*", default=None, help="default: all found")
    p.add_argument("--lat", default="latitude")
    p.add_argument("--lon", default="longitude")
    p.add_argument("--rho-quantile", type=float, default=0.05,
                   help="sphere cover radius as a quantile of great-circle distances")
    p.add_argument("--eps-quantile", type=float, default=0.2,
                   help="fiber clustering scale as a quantile of feature distances")
    p.add_argument("--min-patch-size", type=int, default=50)
    p.add_argument("--q-max", type=int, default=1)
    p.add_argument("--n-boot", type=int, default=6)
    p.add_argument("--levels", type=int, nargs="*", default=[1, 2, 3],
                   help="which test levels to run (e.g. --levels 1 for the cheap scan)")
    p.add_argument("--l2-backend", default="dtm-net",
                   choices=["dtm-net", "sparse", "dtm-dense"],
                   help="Level-2 fiber-diagram backend (dtm-net = global DTM "
                        "weights + FPS net, Buchet-Chazal-Oudot-Sheehy-style)")
    p.add_argument("--l2-max-patch", type=int, default=200)
    p.add_argument("--l3-max-patch", type=int, default=200)
    p.add_argument("--n-jobs", type=int, default=0,
                   help="workers (0 = auto: min(4, cores/2); results identical)")
    p.add_argument("--limit", type=int, default=None,
                   help="load only the first N samples")
    p.add_argument("--n-eps", type=int, default=10,
                   help="eps values in the Level-0 scan grid (log-spaced)")
    p.add_argument("--l1-dtm", action="store_true",
                   help="weighted (global-DTM) pi0 for fiber components: "
                        "density-aware dust filtering (weights computed once "
                        "per representation, GPU via --knn-backend torch)")
    p.add_argument("--auto-plateau", action="store_true",
                   help="detect the plateau automatically (reseed-calibrated "
                        "tolerance) and run the full test at its interior cell")
    p.add_argument("--refine", action="store_true",
                   help="with --auto-plateau: rescan a finer grid inside the "
                        "best candidate before choosing (rho*, eps*)")
    p.add_argument("--plateau-cells", type=int, default=1,
                   help="with --auto-plateau: also run the full test at this "
                        "many cells — well-separated plateau cells when a "
                        "plateau exists (agreement check), or unmasked grid "
                        "neighbors of the best-effort cell when not "
                        "(fragility check); reports suffixed _cell<i>")
    p.add_argument("--metric", nargs="*", default=[],
                   help="feature metric: a single name applied to all reps "
                        "('cosine') and/or per-rep overrides ('street_clip=cosine'). "
                        "Use cosine for CLIP-style unit-normalized embeddings.")
    p.add_argument("--lazy", default="auto", choices=["auto", "true", "false"],
                   help="on-demand distances (no NxN matrix); auto switches on "
                        "above 20k points")
    p.add_argument("--cover", default="voronoi", choices=["voronoi", "ball"],
                   help="base cover: collared Voronoi cells (no nested patches) "
                        "or Ball-Mapper balls")
    p.add_argument("--k", type=int, default=200,
                   help="points per patch: rho rows = k-NN radii for k, 2k, 4k "
                        "(0 = geographic quantile rows)")
    p.add_argument("--knn-backend", default="auto", choices=["numpy", "torch", "auto"],
                   help="backend for the global DTM k-NN pass (torch uses CUDA "
                        "when available; float32)")
    args = p.parse_args(argv)
    lazy = {"auto": "auto", "true": True, "false": False}[args.lazy]

    if not args.n_jobs:
        args.n_jobs = max(1, min(4, (os.cpu_count() or 2) // 2))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    with phase("load"):
        clouds = tg.load_webdataset_multi(args.shards, rep_names=args.reps,
                                          limit=args.limit)
    # metric choice (e.g. cosine for CLIP-likes): global name and/or rep=metric
    for spec_ in args.metric:
        if "=" in spec_:
            rep_name, met = spec_.split("=", 1)
            if rep_name in clouds:
                clouds[rep_name].metric = met
                clouds[rep_name]._dm_cache.clear()
        else:
            for pc in clouds.values():
                pc.metric = spec_
                pc._dm_cache.clear()
    md = next(iter(clouds.values())).metadata
    lat = md[args.lat].to_numpy(float)
    lon = md[args.lon].to_numpy(float)
    sphere = tg.PointCloud.from_latlon(lat, lon, name="sphere")
    print(f"loaded {len(lat)} samples, dim {next(iter(clouds.values())).points.shape[1]}"
          f" (n_jobs={args.n_jobs}, cover={args.cover}, k={args.k})")

    from tagada.fiber import l1_cache

    for name, A in clouds.items():
        print(f"\n=== {name} (metric: {A.metric}) ===")
        t_rep = time.perf_counter()
        with l1_cache():  # covers / MSTs / base drift / DTM weights reused
            _run_rep(args, name, A, sphere, lat, lon, out, lazy)
        print(f"  [time] {name} total: {time.perf_counter() - t_rep:.1f} s")
    print(f"\n[time] all: {time.perf_counter() - t_all:.1f} s")


def _run_rep(args, name, A, sphere, lat, lon, out, lazy):
    cmp = tg.ComparePointClouds(A, sphere)
    l1w = None
    if args.l1_dtm:
        from tagada._dist import MetricDist
        from tagada.fiber import global_dtm_weights_cached

        prov = (MetricDist(A.points, A.metric)
                if isinstance(A.metric, str) and A.metric != "precomputed"
                else A.distance_matrix())
        with phase("global DTM weights (L1)"):
            # one k-NN pass, shared with the Level-2 weights (same scope)
            l1w = global_dtm_weights_cached(prov, k=8, q=2.0,
                                            backend=args.knn_backend)
        print(f"  l1-dtm: global weights q10/q50/q90 = "
              f"{np.quantile(l1w, 0.1):.4g}/{np.quantile(l1w, 0.5):.4g}/"
              f"{np.quantile(l1w, 0.9):.4g}")
    # Level-0 grids: rho around a low base quantile; eps log-spaced between
    # the base drift delta_B (below it, patches are thinner than the drift)
    # and a high feature quantile (above it, everything merges)
    with phase("calibration"):
        cal = cmp.calibrate_fiber_scales(
            rho_quantiles=(args.rho_quantile, 2 * args.rho_quantile,
                           3 * args.rho_quantile),
            n_eps=args.n_eps, eps_quantile=args.eps_quantile, lazy=lazy)
    rho_grid, eps_grid = cal["rho_grid"], cal["eps_grid"]
    eps = cal["eps_default"]
    if args.k:
        # points-per-patch ladder k, 2k, 4k, clipped by the H-scale ceiling
        from tagada.fiber import calibrate_k_rows

        rho_grid = calibrate_k_rows(lat, lon, args.k, n_rows=3,
                                    delta_B=cal["base_drift_slope"],
                                    eps_hi=eps_grid[-1])
        print(f"  L0: rho rows from k={args.k} points/patch: "
              f"{[round(r) for r in rho_grid]} km ({args.cover} cover)")
    rho = rho_grid[0]
    print(f"  L0: drift slope={cal['base_drift_slope']:.4g}  "
          f"eps grid (log, delta_B..q60): "
          f"[{eps_grid[0]:.3g} .. {eps_grid[-1]:.3g}] x{len(eps_grid)}")

    det = hist = None
    if not args.auto_plateau:
        # with --auto-plateau the search's first pass is this grid
        with phase("scan"):
            scan = cmp.fiber_bundle_scan(
                rho_grid, eps_grid, q_max=0,
                min_patch_size=args.min_patch_size, levels=(1,),
                n_jobs=args.n_jobs, lazy=lazy, l1_weights=l1w,
                cover_kind=args.cover)
    if args.auto_plateau:
        from tagada.fiber import plateau_search

        def rescan(r, e, s):
            # s1_local never uses the base drift: skip it in reseeds
            return cmp.fiber_bundle_test(rho=r, eps=e, levels=(1,),
                                         min_patch_size=args.min_patch_size,
                                         seed=s, lazy=lazy,
                                         l1_weights=l1w, cover_kind=args.cover,
                                         delta_B=float("nan"),
                                         link_evidence=False).s1_local

        def scan_fn(rg, eg):
            return cmp.fiber_bundle_scan(rg, eg, q_max=0,
                                         min_patch_size=args.min_patch_size,
                                         levels=(1,), n_jobs=args.n_jobs,
                                         lazy=lazy, l1_weights=l1w, cover_kind=args.cover)

        eps_floor = (cal["base_drift_slope"] * min(rho_grid)
                     if np.isfinite(cal["base_drift_slope"]) else None)
        if l1w is not None:
            # weighted pi0: below the weight scale the sublevel graph is
            # empty by construction — no point extending eps down there
            eps_floor = max(eps_floor or 0.0, float(np.quantile(l1w, 0.25)))
        with phase("plateau search"):
            scan, det, hist = plateau_search(
                scan_fn, rho_grid, eps_grid, rescan=rescan,
                refine=args.refine, eps_floor=eps_floor,
                n_jobs=args.n_jobs)
        if det["best"]:
            rho, eps = det["rho_star"], det["eps_star"]
            print(f"  auto-plateau: {len(det['best'])} cells "
                  f"(tau={det['tau']:.3g}, {len(hist)} scan pass(es))"
                  f" -> rho*={rho:.3g}, eps*={eps:.3g}")
        elif det.get("best_effort_cell") is not None:
            rho, eps = det["rho_eff"], det["eps_eff"]
            print(f"  auto-plateau: NO plateau after {len(hist)} scan pass(es)"
                  f" — using BEST-EFFORT scales rho={rho:.3g}, eps={eps:.3g}"
                  " (most stable unmasked cell; verdict is NON-robust:"
                  " no plateau backs it)")
        else:
            print(f"  auto-plateau: NO plateau after {len(hist)} scan pass(es)"
                  " and every cell degenerate — scales kept at defaults;"
                  " verdict should be read as 'unanswerable at this sampling'")
    with phase(f"full test, levels {tuple(args.levels)}"):
        res = cmp.fiber_bundle_test(
            rho=rho, eps=eps, eps_star=eps, q_max=args.q_max,
            min_patch_size=args.min_patch_size, levels=tuple(args.levels),
            n_boot=args.n_boot, l2_backend=args.l2_backend,
            l2_max_patch=args.l2_max_patch, l3_max_patch=args.l3_max_patch,
            n_jobs=args.n_jobs, lazy=lazy, knn_backend=args.knn_backend,
            l1_weights=l1w, cover_kind=args.cover)
    s = res.summary()
    l2 = res.level2 or {}
    print(f"  patches={s['n_valid']}  fiber_components={s['fiber_components']}  "
          f"eps={eps:.2f}")
    print(f"  L1 s1={s['s1']:.1f} pass={s['l1_pass']} | "
          f"L2[{l2.get('backend', '-')}] inter={l2.get('inter', float('nan')):.3f} "
          f"floor={l2.get('floor', float('nan')):.3f} s2={s['s2']} pass={s['l2_pass']} "
          f"net_delta_max={l2.get('net_delta_max', float('nan')):.3g} | "
          f"L3 s3={s['s3']} pass={s['l3_pass']}")
    print(f"  VERDICT: {s['verdict']}")
    path = out / f"fiber_{name}.html"
    tg.viz.fiber_report(res, str(path), scan=scan, det=det, history=hist,
                        title=f"{name} features over the sphere — fiber-bundle test")
    print(f"  report: {path}")

    # scale-robustness cross-validation: verdict agreement at separated
    # plateau cells when a plateau exists, or the FRAGILITY check (grid
    # neighbors of the best-effort cell) when it does not
    if (det is not None and args.plateau_cells > 1
            and det.get("best_effort_cell") is not None):
        from tagada.fiber import fragility_cells, plateau_cells

        robust = bool(det.get("robust"))
        sel = (plateau_cells(det, args.plateau_cells) if robust
               else fragility_cells(det, args.plateau_cells))
        label = ("plateau agreement" if robust
                 else "fragility (NO plateau — neighbor movement)")
        flags = [(res.l1_pass, res.l2_pass, res.l3_pass)]
        for ci, (a_i, b_i) in enumerate(sel):
            if ci == 0:
                continue  # interior cell = the main run above
            r_c = float(scan["rhos"][a_i])
            e_c = float(scan["epss"][b_i])
            res_c = cmp.fiber_bundle_test(
                rho=r_c, eps=e_c, eps_star=e_c, q_max=args.q_max,
                min_patch_size=args.min_patch_size, levels=tuple(args.levels),
                n_boot=args.n_boot, l2_backend=args.l2_backend,
                l2_max_patch=args.l2_max_patch, l3_max_patch=args.l3_max_patch,
                n_jobs=args.n_jobs, lazy=lazy, knn_backend=args.knn_backend,
                l1_weights=l1w, cover_kind=args.cover)
            tg.viz.fiber_report(
                res_c, str(out / f"fiber_{name}_cell{ci}.html"),
                title=f"{name} — plateau cell {ci} (ρ={r_c:.3g}, ε={e_c:.3g})")
            flags.append((res_c.l1_pass, res_c.l2_pass, res_c.l3_pass))
            print(f"  cell {ci} (rho={r_c:.3g}, eps={e_c:.3g}): "
                  f"L1/L2/L3 pass = {flags[-1]}")
        stable = len(set(flags)) == 1
        print(f"  {label}: {'STABLE' if stable else 'verdict MOVES'} "
              f"({len(flags)} cells)")

    # geolocation-specific drift maps (soft diagnostics, not the strict test)
    drift_path = out / f"fiberdrift_{name}.html"
    with phase("drift maps"):
        dres, _ = tg.geo.fiber_drift_maps(
            A, lat, lon, rho_km=rho, eps=eps, q_max=args.q_max,
            min_patch_size=args.min_patch_size, l2_backend=args.l2_backend,
            l2_max_patch=args.l2_max_patch, n_jobs=args.n_jobs,
            lazy=lazy, knn_backend=args.knn_backend, l1_weights=l1w,
            cover_kind=args.cover, html_path=str(drift_path),
            title=f"{name} — fiber drift over the sphere")
    dq = dres["drift_quantiles"]
    print(f"  drift maps: {drift_path}  (edge diagram-distance "
          f"q10/q50/q90 = {dq.get(0.1, 0):.3g}/{dq.get(0.5, 0):.3g}/{dq.get(0.9, 0):.3g})")


if __name__ == "__main__":
    main()
