"""osv5m_vlm dataset conventions and the ``osv5m-report`` CLI.

Samples are ``<id>.json`` (metadata with latitude/longitude) plus one
``<id>.<model>.npy`` per model; a "control" representation
(`tagada.geo.control_representation`) is added by default. Example::

    osv5m-report shards/*.tar --out report_dir --reps clip dinov2 --limit 20000
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .geo import control_representation, geo_report
from .io import discover_representations, load_webdataset_multi
from .pointcloud import PointCloud

LAT_FIELDS = ("latitude", "lat")
LON_FIELDS = ("longitude", "lon", "lng")


def find_coordinate_fields(columns) -> tuple[str, str]:
    lat = next((f for f in LAT_FIELDS if f in columns), None)
    lon = next((f for f in LON_FIELDS if f in columns), None)
    if lat is None or lon is None:
        raise KeyError(
            f"could not find coordinate fields in metadata columns {list(columns)}; "
            f"expected one of {LAT_FIELDS} and one of {LON_FIELDS}"
        )
    return lat, lon


def load(
    shards,
    reps=None,
    limit: int | None = None,
    with_control: bool = True,
    control_extra_dims: int = 13,
    seed: int = 0,
    pool: str | None = "mean",
    dtype="float32",
    progress: bool = True,
    dist_backend: str = "sklearn",
):
    """Load an osv5m_vlm webdataset.

    Returns (clouds, lat, lon): {name: PointCloud}, including "control" unless
    disabled, and the coordinates from the json metadata. Token-level entries
    (T, d) are pooled by `pool` and stored as `dtype`.
    """
    clouds = load_webdataset_multi(
        shards, rep_names=reps, limit=limit, pool=pool,
        dtype=np.dtype(dtype), progress=progress, dist_backend=dist_backend,
    )
    md = next(iter(clouds.values())).metadata
    lat_f, lon_f = find_coordinate_fields(md.columns)
    lat = md[lat_f].to_numpy(dtype=float)
    lon = md[lon_f].to_numpy(dtype=float)
    if with_control:
        clouds["control"] = PointCloud(
            control_representation(lat, lon, n_extra=control_extra_dims, seed=seed),
            metadata=md, name="control", dist_backend=dist_backend,
        )
    return clouds, lat, lon


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="osv5m-report",
        description="Representation-analysis report for an osv5m_vlm webdataset.",
    )
    p.add_argument("shards", nargs="+", help="webdataset tar shard path(s) or URL(s)")
    p.add_argument("--reps", nargs="*", default=None,
                   help="representation names (default: discover from the first sample)")
    p.add_argument("--list", action="store_true",
                   help="list representation names found in the shards and exit")
    p.add_argument("--limit", type=int, default=20000,
                   help="max samples to read from the shards (default 20000)")
    p.add_argument("--out", default="osv5m_report", help="output directory")
    p.add_argument("--n", type=int, default=4000,
                   help="common analysis subsample size (default 4000)")
    p.add_argument("--rtd-batch", type=int, default=300,
                   help="points per RTD cross-barcode (cross-matrix is 2x this; "
                        "VR cost grows steeply, default 300)")
    p.add_argument("--rtd-trials", type=int, default=8)
    p.add_argument("--rtd-dims", type=int, nargs="*", default=[1],
                   help="homology dimensions summed in RTD (default: 1)")
    p.add_argument("--filtration", default="dtm-sparse",
                   choices=["full", "sparse", "dtm", "dtm-sparse"],
                   help="filtration for RTD/diagrams (default dtm-sparse: full VR "
                        "is intractable on high-dim features)")
    p.add_argument("--sparse", type=float, default=0.5,
                   help="sparse-Rips approximation epsilon (larger = faster/coarser)")
    p.add_argument("--max-edge-length", type=float, default=0.0,
                   help="optionally truncate the filtration at this value on the "
                        "quantile-normalized scale (~1.0 = 0.9-quantile) for extra "
                        "speed/denoising; 0 (default) disables — sparse Rips is "
                        "already tractable without it")
    p.add_argument("--pca-dim", type=int, default=0,
                   help="UNSUPERVISED PCA reduction to this many dims (0 = off, "
                        "default). Warning: keeps highest-variance dirs, which are "
                        "usually NOT the geographic ones; prefer a supervised probe.")
    p.add_argument("--geo-align", default="probe",
                   choices=["none", "probe", "pls", "cca"],
                   help="supervised geo-aligned track added alongside the raw one: "
                        "probe (Ridge->xyz, 3-d decoded location), pls/cca (k-d). "
                        "Reports decodability R²/km + RTD on the aligned subspace, "
                        "where RTD actually separates representations (default probe)")
    p.add_argument("--geo-align-k", type=int, default=16,
                   help="components for --geo-align pls/cca (ignored by probe)")
    p.add_argument("--gw-n", type=int, default=1000,
                   help="points for Gromov-Wasserstein (0 disables)")
    p.add_argument("--embed", default="umap", choices=["umap", "pca", "tsne", "mds"],
                   help="embedding used in the figures")
    p.add_argument("--no-control", action="store_true",
                   help="do not add the coordinate-reconstructing control representation")
    p.add_argument("--control-extra-dims", type=int, default=13)
    p.add_argument("--pool", default="mean", choices=["mean", "first", "last", "max", "none"],
                   help="how to reduce token-level (T, d) entries to one vector "
                        "(default mean; 'none' flattens — memory hazard)")
    p.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    p.add_argument("--dist-backend", default="sklearn", choices=["sklearn", "torch", "auto"],
                   help="distance-matrix backend; 'torch'/'auto' use the GPU when "
                        "available (falls back to sklearn otherwise)")
    p.add_argument("--n-jobs", type=int, default=1,
                   help="parallel workers for RTD trials (joblib; 1 = sequential)")
    p.add_argument("--no-resume", action="store_true",
                   help="recompute every representation even if a checkpoint exists")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    if args.list:
        print("\n".join(discover_representations(args.shards)))
        return 0

    print(f"loading up to {args.limit} samples from {len(args.shards)} shard(s)...")
    clouds, lat, lon = load(
        args.shards, reps=args.reps, limit=args.limit,
        with_control=not args.no_control,
        control_extra_dims=args.control_extra_dims, seed=args.seed,
        pool=None if args.pool == "none" else args.pool, dtype=args.dtype,
        dist_backend=args.dist_backend,
    )
    for name, pc in clouds.items():
        mb = pc.points.nbytes / 1e6
        print(f"  {name:20s} {pc.points.shape} {pc.points.dtype} ({mb:.0f} MB)")

    from .filtration import FiltrationSpec

    spec = FiltrationSpec(
        kind=args.filtration, max_dim=max(1, max(args.rtd_dims)),
        sparse=args.sparse,
        max_edge_length=args.max_edge_length if args.max_edge_length > 0 else None,
    )
    results = geo_report(
        clouds, lat, lon, args.out,
        n=args.n, rtd_batch=args.rtd_batch, rtd_trials=args.rtd_trials,
        rtd_dims=tuple(args.rtd_dims), gw_n=args.gw_n, spec=spec,
        pca_dim=args.pca_dim if args.pca_dim > 0 else None,
        geo_align_method=None if args.geo_align == "none" else args.geo_align,
        geo_align_k=args.geo_align_k, n_jobs=args.n_jobs,
        embed_method=args.embed, seed=args.seed, resume=not args.no_resume,
        title="osv5m_vlm — representations vs coordinates",
        extra_settings={"shards": [str(s) for s in args.shards],
                        "dataset": "osv5m_vlm"},
    )
    for name, r in results["representations"].items():
        rmin = (r["vs_coordinates"]["rtd"]["min"] or {})
        ga = r.get("geo_aligned") or {}
        dec = ga.get("decodability") or {}
        armin = (ga.get("rtd", {}).get("min") or {})
        print(f"  {name:22s} raw_rtd_min={rmin.get('sym', float('nan')):7.3f}  "
              f"decod_R2={dec.get('r2', float('nan')):6.3f} "
              f"km_med={dec.get('km_median', float('nan')):7.0f}  "
              f"aligned_rtd_min={armin.get('sym', float('nan')):7.3f}")
    if results["errors"]:
        print(f"  (metric errors: {len(results['errors'])} — see report.json)")
    print(f"report: {args.out}/report.html  scores: {args.out}/scores.csv, report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
