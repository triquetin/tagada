"""Geolocation-specific analysis of representations against lat/lon coordinates.

Provides great-circle RDMs, Moran's I, a synthetic control representation,
geography-aligned projections, fiber drift maps and `geo_report`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .pointcloud import EARTH_RADIUS_KM, haversine_matrix  # re-export


def great_circle_rdm(lat, lon, radius: float = EARTH_RADIUS_KM) -> np.ndarray:
    """Great-circle distance matrix (km) from latitude/longitude in degrees."""
    latlon = np.column_stack([np.asarray(lat, float), np.asarray(lon, float)])
    return haversine_matrix(latlon, radius)


def morans_i(
    values: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    k: int = 8,
    radius: float = EARTH_RADIUS_KM,
) -> float:
    """Moran's I of `values` over geolocated points, with row-standardized kNN weights.

    ~ +1: spatially smooth feature, ~ 0: no spatial structure, < 0: dispersed
    (the statistic De Sabbata et al. 2025 use for geographic SAE features).
    """
    v = np.asarray(values, dtype=np.float64)
    n = v.size
    dm = great_circle_rdm(lat, lon, radius)
    np.fill_diagonal(dm, np.inf)
    k = min(k, n - 1)
    nn = np.argpartition(dm, k, axis=1)[:, :k]
    w = np.zeros((n, n))
    rows = np.repeat(np.arange(n), k)
    w[rows, nn.ravel()] = 1.0 / k  # row-standardized
    z = v - v.mean()
    denom = float(z @ z)
    if denom == 0:
        return 0.0
    return float(n / w.sum() * (z @ w @ z) / denom)


# --- control representation ---

def control_representation(
    lat, lon, n_extra: int = 13, noise_weight: float = 1.0, seed: int = 0
) -> np.ndarray:
    """Build a synthetic representation that encodes the coordinates in 3 of its dimensions.

    The first 3 dimensions are the unit-sphere embedding of (lat, lon); the other
    `n_extra` are Gaussian noise at matched scale (times `noise_weight`). A
    sensitivity control: how much is each measure diluted by irrelevant directions?
    """
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    xyz = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    rng = np.random.default_rng(seed)
    scale = noise_weight * float(xyz.std())
    extra = rng.normal(0.0, scale, (len(la), n_extra))
    return np.hstack([xyz, extra])


# --- geography-aligned subspace ---

def sphere_xyz(lat, lon) -> np.ndarray:
    """Unit-sphere embedding of (lat, lon) in degrees (the natural decoding target)."""
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def _great_circle(lat1, lon1, lat2, lon2, radius: float = EARTH_RADIUS_KM) -> np.ndarray:
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * radius * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def geo_decodability(X, lat, lon, alpha: float = 1.0, cv: int = 5, seed: int = 0) -> dict:
    """Cross-validated linear-probe decodability of location from X.

    Ridge-regresses the unit-sphere xyz on X with k-fold CV and returns R² and
    the median/mean great-circle error (km) of the decoded location.
    """
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold

    X = np.asarray(X, float)
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    Y = sphere_xyz(lat, lon)
    preds = np.zeros_like(Y)
    for tr, te in KFold(n_splits=cv, shuffle=True, random_state=seed).split(X):
        preds[te] = Ridge(alpha=alpha).fit(X[tr], Y[tr]).predict(X[te])
    r2 = 1.0 - ((Y - preds) ** 2).sum() / max(((Y - Y.mean(0)) ** 2).sum(), 1e-30)
    pn = preds / np.clip(np.linalg.norm(preds, axis=1, keepdims=True), 1e-9, None)
    plat = np.degrees(np.arcsin(np.clip(pn[:, 2], -1, 1)))
    plon = np.degrees(np.arctan2(pn[:, 1], pn[:, 0]))
    d = _great_circle(lat, lon, plat, plon)
    return {"r2": float(r2), "km_median": float(np.median(d)), "km_mean": float(np.mean(d))}


def geo_align(X, lat, lon, method: str = "probe", k: int = 3, alpha: float = 1.0):
    """Project X onto its geography-aligned subspace (supervised, target = sphere xyz).

    method: "probe" (Ridge X -> xyz, the 3-d decoded location; `k` ignored),
    "pls" (`k` components of maximal covariance with location) or "cca"
    (min(k, 3) components). PCA is not offered: the geographic signal is
    usually low-variance, so PCA keeps the wrong directions.
    """
    X = np.asarray(X, float)
    Y = sphere_xyz(lat, lon)
    if method == "probe":
        from sklearn.linear_model import Ridge

        return Ridge(alpha=alpha).fit(X, Y).predict(X)
    if method == "pls":
        from sklearn.cross_decomposition import PLSRegression

        return PLSRegression(n_components=k).fit(X, Y).transform(X)
    if method == "cca":
        from sklearn.cross_decomposition import CCA

        return CCA(n_components=min(k, 3)).fit(X, Y).transform(X)
    raise ValueError(f"unknown geo_align method {method!r}")


# --- fiber drift over the map ---

def fiber_drift_maps(
    rep,
    lat,
    lon,
    rho_km: float,
    eps: float,
    gain: float | None = None,
    cover_kind: str = "ball",
    min_patch_size: int = 30,
    q_max: int = 1,
    l2_backend: str = "dtm-net",
    l2_max_patch: int = 250,
    min_overlap: int | None = None,
    min_cluster_size: int | None = None,
    seed: int = 0,
    n_jobs: int = 1,
    html_path: str | None = None,
    title: str = "Fiber drift over the sphere",
    lazy: bool | str = "auto",
    knn_backend: str = "auto",
    l1_weights=None,
):
    """Map soft fiber drift diagnostics over the sphere (a companion to the strict tests).

    Covers the sphere with balls of radius `rho_km` and draws world maps of the
    fiber component count pi_0 per patch (scale `eps`), of the fiber-diagram
    distance along nerve edges (the drift field), and of the pi_0 Jaccard and
    overlap coefficient on overlaps. `rep` is the representation PointCloud
    (rows aligned with lat/lon). Returns (results, figs); writes a standalone
    HTML if `html_path` is given.
    """
    import numpy as _np

    from . import viz
    from ._dist import HaversineDist, MetricDist, global_dtm_weights
    from .fiber import (BaseCover, MapperFiberGraph, common_patch_size,
                        fiberwise_diagrams)
    from .filtration import FiltrationSpec
    from .homology import edge_bottlenecks

    lat = _np.asarray(lat, float)
    lon = _np.asarray(lon, float)
    use_lazy = lazy is True or (lazy == "auto" and len(rep) > 20000)
    if use_lazy and isinstance(rep.metric, str) and rep.metric != "precomputed":
        dA = MetricDist(rep.points, rep.metric)
        dB = HaversineDist(_np.column_stack([lat, lon]))
    else:
        dA = rep.distance_matrix()
        dB = great_circle_rdm(lat, lon)
    cover = BaseCover.fit(dB, rho_km, gain=gain, min_patch_size=min_patch_size,
                          seed=seed, kind=cover_kind)
    gain = cover.gain
    mapper = MapperFiberGraph(dA, cover, eps,
                              min_cluster_size=min_cluster_size
                              or max(min_patch_size // 10, 3),
                              gweights=l1_weights, seed=seed)
    counts = mapper.cluster_counts()
    if min_overlap is None:
        from .fiber import _mode

        # ~10 shared points per fiber component; also prunes weakly supported long edges
        min_overlap = max(min_patch_size // 5,
                          10 * (_mode(list(counts.values())) or 1))
    nerve = cover.nerve(min_overlap)

    spec = FiltrationSpec(max_dim=q_max)
    from .fiber import global_dtm_weights_cached

    gweights = (global_dtm_weights_cached(dA, spec.dtm_k, spec.dtm_q,
                                          knn_backend)
                if l2_backend == "dtm-net" else None)
    m = common_patch_size(cover, l2_max_patch)
    diags, deltas, skipped = fiberwise_diagrams(
        dA, cover, spec, n_jobs=n_jobs, l2_backend=l2_backend,
        gweights=gweights, m=m, seed=seed)
    dims = tuple(range(q_max + 1))
    log = l2_backend == "sparse"
    # NaN for edges touching a skipped (too small) patch: drawn gray, so both
    # maps show the same nerve
    edge_dists = edge_bottlenecks(diags, nerve.edges(), dims, log, n_jobs)
    edge_jaccard, edge_overlap = {}, {}
    for i, j in nerve.edges():
        if i not in mapper.clusters or j not in mapper.clusters:
            continue
        n, n1, n2 = mapper._pi0_match_count(i, j)
        e = (int(i), int(j))
        edge_jaccard[e] = (float(n / (n1 + n2 - n)) if n1 + n2 - n > 0
                           else float("nan"))
        edge_overlap[e] = (float(n / min(n1, n2)) if min(n1, n2) > 0
                           else float("nan"))

    figs = {
        "components": viz.plot_fiber_component_map(
            cover, counts, lat, lon,
            title=f"Fiber components per patch (ε={eps:.3g})"),
        "drift": viz.plot_fiber_drift_map(
            cover, nerve, edge_dists, lat, lon,
            title="Fiber drift (diagram distance)"),
        "jaccard": viz.plot_fiber_drift_map(
            cover, nerve, edge_jaccard, lat, lon, colorscale="RdYlGn",
            vmin=0.0, vmax=1.0, values_label="π₀ Jaccard<br>(1 = same components)",
            title="π₀ Jaccard on overlaps"),
        "overlap": viz.plot_fiber_drift_map(
            cover, nerve, edge_overlap, lat, lon, colorscale="RdYlGn",
            vmin=0.0, vmax=1.0,
            values_label="π₀ overlap ∩/min<br>(1 = smaller side included)",
            title="π₀ overlap coefficient on overlaps"),
    }
    results = {
        "cover": cover, "nerve": nerve, "counts": counts,
        "edge_dists": edge_dists, "edge_jaccard": edge_jaccard,
        "edge_overlap": edge_overlap,
        "m": m, "min_overlap": int(min_overlap), "skipped_small": skipped,
        "cover_kind": cover.kind, "n_collapsed": int(cover.n_collapsed),
        "drift_quantiles": {q: float(_np.nanquantile(list(edge_dists.values()), q))
                            for q in (0.1, 0.5, 0.9)}
        if any(_np.isfinite(v) for v in edge_dists.values()) else {},
    }
    if html_path is not None:
        viz.report([("Fiber components per patch", figs["components"]),
                    ("Fiber drift along the nerve (diagram distance — "
                     "geometry-aware, absolute scale)", figs["drift"]),
                    ("Component IoU on overlaps (π₀ Jaccard — scale-free, "
                     "1 = components identified across the overlap)",
                     figs["jaccard"]),
                    ("Component overlap coefficient (∩/min — 1 = smaller "
                     "side's components all identified in the larger; "
                     "insensitive to component-count gaps)",
                     figs["overlap"])],
                   html_path, title=title)
    return results, figs


# --- geo report ---

def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        elif isinstance(v, (list, tuple)) and all(np.isscalar(x) for x in v):
            for i, x in enumerate(v):
                out[f"{key}[{i}]"] = x
        elif np.isscalar(v) or v is None:
            out[key] = v
    return out


def geo_report(
    clouds: dict,
    lat,
    lon,
    out_dir: str | Path,
    n: int = 4000,
    rtd_batch: int = 300,
    rtd_trials: int = 8,
    rtd_dims: tuple = (1,),
    gw_n: int = 1000,
    spec=None,
    pca_dim: int | None = None,
    geo_align_method: str | None = "probe",
    geo_align_k: int = 16,
    embed_method: str = "umap",
    seed: int = 0,
    title: str = "representations vs coordinates",
    extra_settings: dict | None = None,
    verbose: bool = True,
    resume: bool = True,
    n_jobs: int = 1,
) -> dict:
    """Build a geolocation report for several representations of the same samples.

    For each {name: PointCloud} in `clouds` (rows aligned with `lat`/`lon`), on
    one common subsample of size `n`: intrinsic-dimension panel, Moran's I of
    the first 3 PCA components, CKA/RSA/Procrustes/Gromov-Wasserstein against
    the great-circle geometry, RTD in both directions and modes (averaged over
    `rtd_trials` batches of `rtd_batch`), the same on a supervised geo-aligned
    projection, and embedding, diagram and cross-barcode figures. The default
    filtration is ``dtm-sparse`` (`spec` overrides it); `pca_dim` optionally
    PCA-reduces each representation first.

    Writes report.html, report.json and scores.csv to `out_dir` and returns the
    results dict. Each representation is checkpointed under
    ``out_dir/checkpoints``; with `resume=True` existing checkpoints are reused.
    """
    import time

    from . import viz
    from .compare import ComparePointClouds
    from .filtration import FiltrationSpec
    from .geometry import intrinsic_dim
    from .pointcloud import PointCloud

    out_path = Path(out_dir)
    ckpt_dir = out_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    N = len(lat)
    for name, pc in clouds.items():
        if len(pc) != N:
            raise ValueError(f"cloud {name!r} has {len(pc)} rows, coordinates have {N}")

    rng = np.random.default_rng(seed)
    n_used = min(n, N)
    idx = rng.choice(N, size=n_used, replace=False) if n_used < N else np.arange(N)
    lat_s, lon_s = lat[idx], lon[idx]
    geo_pc = PointCloud.from_latlon(lat_s, lon_s, name="coordinates")
    # sparse Rips bounds the simplex count at every scale, so no edge truncation
    # is needed (truncation can clip discriminative large-scale bars)
    spec = spec or FiltrationSpec(
        kind="dtm-sparse", max_dim=max(1, max(rtd_dims)), sparse=0.5)
    b_used = int(min(rtd_batch, n_used))

    # one common batch for the cross-barcode *figures* (scalars use rtd_trials batches)
    fig_bidx = rng.choice(n_used, size=b_used, replace=False)
    geo_fig = geo_pc.take(fig_bidx)

    settings = {
        "n_total": int(N), "n_used": int(n_used), "seed": seed,
        "rtd_batch": b_used, "rtd_trials": rtd_trials,
        "rtd_dims": list(rtd_dims), "gw_n": int(min(gw_n, n_used)),
        "pca_dim": pca_dim,
        "geo_align_method": geo_align_method, "geo_align_k": geo_align_k,
        "filtration": {"kind": spec.kind, "max_dim": spec.max_dim,
                       "sparse": spec.sparse, "dtm_k": spec.dtm_k,
                       "dtm_q": spec.dtm_q,
                       "max_edge_length": spec.max_edge_length},
        **(extra_settings or {}),
    }
    coord_fig = viz.plot_geo(
        PointCloud(np.zeros((n_used, 1)),
                   metadata={"lat": lat_s, "lon": lon_s}, name="coordinates"),
        color="lat")

    def _compute(name: str, pc) -> dict:
        """Compute scores, errors and plotly-json figures for one representation."""
        import plotly.io as pio

        errors: dict = {}

        def guard(metric_name, fn):
            try:
                return fn()
            except Exception as e:
                errors[metric_name] = f"{type(e).__name__}: {e}"
                return None

        sub = pc.take(idx)
        raw_points = sub.points  # pre-PCA, for the supervised geo-aligned track
        r: dict = {"n": int(len(sub)), "dim": int(sub.dim)}
        # optional unsupervised PCA: it keeps the highest-variance directions,
        # which can discard the geographic signal
        if pca_dim is not None and sub.dim > pca_dim:
            from sklearn.decomposition import PCA

            _p = PCA(n_components=pca_dim, random_state=seed).fit(sub.points)
            sub = PointCloud(_p.transform(sub.points), metadata=sub.metadata,
                             name=name)
            r["pca_reduced_to"] = int(pca_dim)
            r["pca_variance_kept"] = round(float(_p.explained_variance_ratio_.sum()), 4)
        cmp = ComparePointClouds(sub, geo_pc)
        r["intrinsic_dim"] = guard("intrinsic_dim",
                                   lambda: intrinsic_dim(sub.points, method="all"))
        pca3 = guard("pca3", lambda: sub.embed("pca", n_components=min(3, sub.dim)))
        if pca3 is not None:
            r["morans_i_pca"] = [round(morans_i(pca3[:, k], lat_s, lon_s), 4)
                                 for k in range(pca3.shape[1])]

        vs: dict = {}
        vs["cka_linear"] = guard("cka_linear", lambda: cmp.cka("linear"))
        vs["cka_debiased"] = guard("cka_debiased", lambda: cmp.cka("linear", debiased=True))
        vs["rsa_spearman"] = guard("rsa_spearman", lambda: cmp.rsa("spearman"))
        vs["procrustes_distance"] = guard("procrustes",
                                          lambda: cmp.procrustes()["distance"])

        def _gw():
            m = min(gw_n, n_used)
            g = np.random.default_rng(seed)  # per-rep deterministic, resume-safe
            gidx = g.choice(n_used, size=m, replace=False) if m < n_used else np.arange(n_used)
            return ComparePointClouds(sub.take(gidx), geo_pc.take(gidx)).gromov_wasserstein()

        vs["gromov_wasserstein"] = guard("gromov_wasserstein", _gw) if gw_n else None
        vs["rtd"] = {}
        for mode in ("min", "max"):
            det = guard(f"rtd_{mode}", lambda m=mode: cmp.rtd(
                dims=rtd_dims, mode=m, symmetric=True, spec=spec,
                batch=rtd_batch, trials=rtd_trials, seed=seed, return_details=True,
                n_jobs=n_jobs))
            vs["rtd"][mode] = ({"ab": det["rtd_ab"], "ba": det["rtd_ba"], "sym": det["rtd"]}
                               if det else None)
        r["vs_coordinates"] = vs

        # --- supervised geography-aligned track (probe/PLS/CCA) ---
        # decodability measures how much geographic information is linearly
        # present; the aligned RTD/diagrams check its shape (projection is
        # signal-selective, so read them as a shape check, not an amount)
        apc = None
        if geo_align_method:
            def _aligned():
                proj = geo_align(raw_points, lat_s, lon_s,
                                 method=geo_align_method, k=geo_align_k)
                ap = PointCloud(np.asarray(proj, float), name=f"{name}|geo")
                acmp = ComparePointClouds(ap, geo_pc)
                a: dict = {
                    "method": geo_align_method,
                    "k": int(ap.dim),
                    "decodability": geo_decodability(raw_points, lat_s, lon_s, seed=seed),
                    "rsa_spearman": acmp.rsa("spearman"),
                    "intrinsic_dim": intrinsic_dim(ap.points, method="twonn"),
                    "rtd": {},
                }
                for mode in ("min", "max"):
                    det = acmp.rtd(dims=rtd_dims, mode=mode, symmetric=True, spec=spec,
                                   batch=rtd_batch, trials=rtd_trials, seed=seed,
                                   return_details=True, n_jobs=n_jobs)
                    a["rtd"][mode] = {"ab": det["rtd_ab"], "ba": det["rtd_ba"],
                                      "sym": det["rtd"]}
                return ap, a

            got = guard("geo_aligned", _aligned)
            if got is not None:
                apc, r["geo_aligned"] = got

        figs: list = []
        emb = guard("embedding_fig", lambda: viz.plot_embedding(
            sub, method=embed_method, color=lat_s,
            title=f"{embed_method} · {name} (color = lat)"))
        emb2 = guard("embedding_fig_lon", lambda: viz.plot_embedding(
            sub, method=embed_method, color=lon_s,
            title=f"{embed_method} · {name} (color = lon)"))
        sub_fig = sub.take(fig_bidx)
        dg_rep = guard("diagrams", lambda: sub_fig.diagrams(spec))
        dg_geo = guard("diagrams_geo", lambda: geo_fig.diagrams(spec))
        if emb is not None:
            figs.append((f"{name} — embedding (lat)", emb))
        if emb2 is not None:
            figs.append((f"{name} — embedding (lon)", emb2))
        if dg_rep is not None and dg_geo is not None:
            figs.append((f"{name} — persistence diagram vs coordinates",
                         viz.plot_diagram(dg_rep, dg_geo, names=[name, "coordinates"])))
        cmp_fig = ComparePointClouds(sub_fig, geo_fig)
        rtd_bars: dict = {}
        for mode in ("min", "max"):
            for direction, short in (("AB", "rep→coord"), ("BA", "coord→rep")):
                bar = guard(f"xbarcode_{mode}_{direction}",
                            lambda m=mode, d=direction: cmp_fig.cross_barcode(d, mode=m, spec=spec))
                if bar is not None:
                    rtd_bars[f"{mode} {short}"] = bar
        if rtd_bars:
            figs.append((f"{name} — R-Cross-Barcode views (min/max × directions)",
                         viz.plot_rtd_views(rtd_bars, title=f"{name}: RTD filtrations")))

        # aligned-track figures
        if apc is not None:
            aemb = guard("aligned_embedding_fig", lambda: viz.plot_embedding(
                apc, method="pca", color=lat_s,
                title=f"[geo-aligned] {name} (color = lat)"))
            if aemb is not None:
                figs.append((f"{name} — [geo-aligned] projection (color = lat)", aemb))
            apc_fig = apc.take(fig_bidx)
            adg = guard("aligned_diagram", lambda: apc_fig.diagrams(spec))
            if adg is not None and dg_geo is not None:
                figs.append((f"{name} — [geo-aligned] persistence diagram vs coordinates",
                             viz.plot_diagram(adg, dg_geo, names=[f"{name}|geo", "coordinates"])))
            acmp_fig = ComparePointClouds(apc_fig, geo_fig)
            a_bars: dict = {}
            for mode in ("min", "max"):
                for direction, short in (("AB", "rep→coord"), ("BA", "coord→rep")):
                    bar = guard(f"aligned_xbarcode_{mode}_{direction}",
                                lambda m=mode, d=direction: acmp_fig.cross_barcode(
                                    d, mode=m, spec=spec))
                    if bar is not None:
                        a_bars[f"{mode} {short}"] = bar
            if a_bars:
                figs.append((f"{name} — [geo-aligned] R-Cross-Barcode views",
                             viz.plot_rtd_views(a_bars, title=f"{name}|geo: RTD filtrations")))

        def _ser(t, f):
            return {"title": t, "html": f} if isinstance(f, str) else {"title": t, "fig": pio.to_json(f)}

        return {"scores": r, "errors": errors,
                "figures": [_ser(t, f) for t, f in figs]}

    def _assemble(done: dict):
        """Rewrite report.html/json/csv from the representations done so far."""
        import pandas as pd
        import plotly.graph_objects as go
        import plotly.io as pio

        results = {"settings": settings, "representations": {}, "errors": {}}
        figures = [("Coordinates", coord_fig)]
        for name in clouds:
            if name not in done:
                continue
            data = done[name]
            results["representations"][name] = data["scores"]
            for k, v in data.get("errors", {}).items():
                results["errors"][f"{name}.{k}"] = v
            for item in data.get("figures", []):
                figures.append((item["title"],
                                item["html"] if "html" in item
                                else pio.from_json(item["fig"])))

        rows = []
        for name, r in results["representations"].items():
            flat = _flatten(r)
            flat["representation"] = name
            rows.append(flat)
        if rows:
            df = pd.DataFrame(rows).set_index("representation")
            df.to_csv(out_path / "scores.csv")
            table_cols = [c for c in [
                "n", "dim",
                "geo_aligned.decodability.r2", "geo_aligned.decodability.km_median",
                "vs_coordinates.cka_linear", "vs_coordinates.rsa_spearman",
                "vs_coordinates.procrustes_distance",
                "vs_coordinates.rtd.min.sym",
                "geo_aligned.rsa_spearman", "geo_aligned.rtd.min.sym",
                "geo_aligned.rtd.max.sym", "intrinsic_dim.twonn",
            ] if c in df.columns]
            tbl = go.Figure(go.Table(
                header=dict(values=["representation"] + table_cols),
                cells=dict(values=[df.index.tolist()] + [
                    [f"{v:.4g}" if isinstance(v, float) else v for v in df[c]]
                    for c in table_cols])))
            tbl.update_layout(height=80 + 30 * len(df), margin=dict(l=10, r=10, t=10, b=10))
            figures.insert(0, ("Summary", tbl))
        with open(out_path / "report.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=float)
        viz.report(figures, str(out_path / "report.html"), title=title)
        return results

    done: dict = {}
    for i, (name, pc) in enumerate(clouds.items(), 1):
        ckpt = ckpt_dir / f"{name}.json"
        if resume and ckpt.exists():
            try:
                done[name] = json.loads(ckpt.read_text(encoding="utf-8"))
                if verbose:
                    print(f"[geo_report] ({i}/{len(clouds)}) {name}: resumed from checkpoint",
                          flush=True)
                _assemble(done)
                continue
            except Exception as e:
                if verbose:
                    print(f"[geo_report] {name}: bad checkpoint ({e}); recomputing", flush=True)
        if verbose:
            print(f"[geo_report] ({i}/{len(clouds)}) {name}: metrics on n={n_used} "
                  f"(rtd {b_used} x {rtd_trials}, gw {settings['gw_n']})...", flush=True)
        t0 = time.time()
        data = _compute(name, pc)
        data["elapsed_s"] = round(time.time() - t0, 1)
        tmp = ckpt.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, default=float), encoding="utf-8")
        tmp.replace(ckpt)  # atomic: a killed write never corrupts the checkpoint
        done[name] = data
        if verbose:
            errs = f", {len(data['errors'])} errors" if data["errors"] else ""
            print(f"[geo_report] {name}: done in {data['elapsed_s']}s{errs}", flush=True)
        _assemble(done)

    return _assemble(done)
