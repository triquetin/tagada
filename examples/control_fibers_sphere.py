"""Control experiment: synthetic CLIP-like fibers with known regional structure.

512-d unit-normalized features (cosine metric) whose fiber is a mixture of
clusters with 2, 3 and 2 components in three longitude bands (seams at lon -30
and lon 60). The strict test should report a stratified structure and the drift
maps should show both seams. Writes control_fiber.html and control_fiberdrift.html.

  uv run python examples/control_fibers_sphere.py --out reports
"""

import argparse
from pathlib import Path

import numpy as np

import tagada as tg

D = 512


def make_control(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    lat = rng.uniform(-55, 65, n)
    lon = rng.uniform(-170, 170, n)
    region = np.where(lon < -30, 0, np.where(lon < 60, 1, 2))

    c = rng.normal(size=(4, D))
    c /= np.linalg.norm(c, axis=1, keepdims=True)          # cluster directions
    weights = {0: [0.5, 0.5, 0.0, 0.0],                     # AMERICAS
               1: [0.4, 0.3, 0.3, 0.0],                     # EUR-AFR
               2: [0.5, 0.0, 0.0, 0.5]}                     # ASIA
    # angular spread sigma (radians-ish): noise is sigma * a unit direction, so
    # concentration is dimension-independent (raw N(0, sigma^2 I_512) noise has
    # norm sigma*sqrt(512) and would swamp the cluster direction)
    sigma = {(0, 1): 0.10, (1, 1): 0.50}                    # c1: tight -> sparse
    X = np.empty((n, D))
    cl = np.empty(n, dtype=int)
    for i in range(n):
        r = region[i]
        k = rng.choice(4, p=weights[r])
        cl[i] = k
        s = sigma.get((r, k), 0.25)
        g = rng.normal(size=D)
        v = c[k] + s * g / np.linalg.norm(g)
        X[i] = v / np.linalg.norm(v)                        # back on the sphere
    return X, lat, lon, region, cl


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="reports")
    p.add_argument("--n", type=int, default=6000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--q-max", type=int, default=1)
    p.add_argument("--min-patch-size", type=int, default=40)
    p.add_argument("--auto-plateau", action="store_true")
    p.add_argument("--l1-dtm", action="store_true",
                   help="weighted (global-DTM) pi0: density-aware dust filtering")
    p.add_argument("--refine", action="store_true", help="rescan a finer grid inside the plateau")
    p.add_argument("--cover", default="ball", choices=["ball", "voronoi"],
                   help="base cover: Ball-Mapper balls or collared Voronoi cells")
    p.add_argument("--rho-km", type=float, default=800.0,
                   help="cover radius; gain-2 patches must fit INSIDE the "
                        "~120-degree regions or counts show region unions")
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X, lat, lon, region, cl = make_control(args.n, args.seed)
    rep = tg.PointCloud(X, metadata={"lat": lat, "lon": lon, "region": region},
                        metric="cosine", name="control512")
    sphere = tg.PointCloud.from_latlon(lat, lon, name="sphere")
    cmp = tg.ComparePointClouds(rep, sphere)

    dA = rep.distance_matrix()
    offA = dA[np.triu_indices(len(rep), k=1)]
    dB = sphere.distance_matrix()
    offB = dB[np.triu_indices(len(rep), k=1)]
    # eps between the within-cluster scale (<= ~0.5 for the sparsest cluster)
    # and the ~1.0 inter-cluster cosine-distance gap
    eps = 0.6
    rho = args.rho_km
    print(f"n={len(rep)}  metric=cosine  rho={rho:.0f} km  eps={eps:.3f} "
          f"(within-cluster <= ~0.5, inter-cluster ~1.0)")

    # grid includes the degenerate merge regime (eps >= ~1.0 = inter-cluster
    # gap) so the plateau detector's mask is exercised
    eps_grid = [0.3, 0.45, 0.6, 0.75, 1.05, 1.3]
    rho_grid = [0.75 * rho, rho, 1.5 * rho]
    scan = cmp.fiber_bundle_scan(rho_grid, eps_grid, q_max=0,
                                 min_patch_size=args.min_patch_size, levels=(1,),
                                 n_jobs=args.n_jobs, cover_kind=args.cover)
    l1w = None
    if args.l1_dtm:
        from tagada._dist import global_dtm_weights

        l1w = global_dtm_weights(rep.distance_matrix(), k=8, q=2.0)
        print(f"l1-dtm: global weights q10/q50/q90 = "
              f"{np.quantile(l1w, 0.1):.3f}/{np.quantile(l1w, 0.5):.3f}/"
              f"{np.quantile(l1w, 0.9):.3f}")
    det = hist = None
    if args.auto_plateau:
        from tagada.fiber import plateau_search

        def rescan(r, e, s):
            return cmp.fiber_bundle_test(rho=r, eps=e, levels=(1,),
                                         min_patch_size=args.min_patch_size,
                                         seed=s, l1_weights=l1w, cover_kind=args.cover).s1_local

        def scan_fn(rg, eg):
            return cmp.fiber_bundle_scan(rg, eg, q_max=0,
                                         min_patch_size=args.min_patch_size,
                                         levels=(1,), n_jobs=args.n_jobs,
                                         l1_weights=l1w, cover_kind=args.cover)

        scan, det, hist = plateau_search(scan_fn, rho_grid, eps_grid,
                                         rescan=rescan, refine=args.refine)
        if det["best"]:
            rho, eps = det["rho_star"], det["eps_star"]
            print(f"auto-plateau: {len(det['best'])} cells (tau={det['tau']:.3g}) "
                  f"-> rho*={rho:.0f} km, eps*={eps:.3g}  "
                  f"(truth: eps in [~0.3, <1.0], any rho <= ~1200 km)")
        elif det.get("best_effort_cell") is not None:
            rho, eps = det["rho_eff"], det["eps_eff"]
            print(f"auto-plateau: NO plateau — best-effort (non-robust) scales "
                  f"rho={rho:.0f} km, eps={eps:.3g}")
        else:
            print("auto-plateau: NO candidate — unexpected for the control!")
    res = cmp.fiber_bundle_test(rho=rho, eps=eps, eps_star=eps, q_max=args.q_max,
                                min_patch_size=args.min_patch_size,
                                levels=(1, 2, 3), n_boot=6, n_jobs=args.n_jobs,
                                l1_weights=l1w, cover_kind=args.cover)
    s = res.summary()
    print(f"L1 s1={s['s1']:.1f} pass={s['l1_pass']} | s2={s['s2']} "
          f"pass={s['l2_pass']} | s3={s['s3']} pass={s['l3_pass']}")
    print("VERDICT:", s["verdict"])
    tg.viz.fiber_report(res, str(out / "control_fiber.html"), scan=scan, det=det,
                        history=hist,
                        title="CONTROL — 512-d fibers on the 511-sphere "
                              "(known regional structure)")

    dres, _ = tg.geo.fiber_drift_maps(
        rep, lat, lon, rho_km=rho, eps=eps, q_max=args.q_max,
        min_patch_size=args.min_patch_size, n_jobs=args.n_jobs, l1_weights=l1w,
        cover_kind=args.cover,
        html_path=str(out / "control_fiberdrift.html"),
        title="CONTROL — fiber drift (truth: seams at lon -30 and +60)")
    print("drift quantiles:", {k: round(v, 4)
                               for k, v in dres["drift_quantiles"].items()})
    counts = dres["counts"]
    cen_lon = {i: float(lon[dres["cover"].centers[i]]) for i in counts}
    for name_, lo_, hi_ in (("AMERICAS", -180, -40), ("EUR-AFR", -20, 50),
                            ("ASIA", 70, 180)):
        vals = [counts[i] for i, lo in cen_lon.items() if lo_ < lo < hi_]
        if vals:
            print(f"  {name_}: modal fiber components = "
                  f"{max(set(vals), key=vals.count)} (patches: {len(vals)})")
    print(f"reports: {out / 'control_fiber.html'}, {out / 'control_fiberdrift.html'}")


if __name__ == "__main__":
    main()
