"""End-to-end demo: compare synthetic representations with geolocations.

model_good linearly embeds the position on the sphere, model_bad destroys the
latitude. Computes intrinsic dimension, DTM persistence diagrams, RTD against
the great-circle geometry and the similarity panel, and writes an HTML report.

  uv run python examples/demo_geo.py
"""

import numpy as np

import tagada as tg

rng = np.random.default_rng(0)

# --- fake geolocated dataset: clusters around a few "cities" ---------------
cities = np.array([
    [48.85, 2.35], [40.71, -74.0], [35.68, 139.7], [-33.87, 151.2],
    [55.75, 37.62], [-1.29, 36.82], [19.43, -99.13], [1.35, 103.82],
])
n_per, n = 50, 50 * len(cities)
lat = np.clip(np.repeat(cities[:, 0], n_per) + rng.normal(0, 3, n), -89, 89)
lon = np.repeat(cities[:, 1], n_per) + rng.normal(0, 3, n)
city = np.repeat([f"city{i}" for i in range(len(cities))], n_per)

# --- two "models" -----------------------------------------------------------
la, lo = np.radians(lat), np.radians(lon)
xyz = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
proj = rng.normal(size=(3, 64)) / np.sqrt(3)

meta = {"lat": lat, "lon": lon, "city": city}
good = tg.PointCloud(xyz @ proj + rng.normal(0, 0.02, (n, 64)), metadata=meta,
                     name="model_good")
xyz_bad = xyz.copy()
xyz_bad[:, 2] = rng.permutation(xyz_bad[:, 2])  # destroy latitude structure
bad = tg.PointCloud(xyz_bad @ proj + rng.normal(0, 0.02, (n, 64)), metadata=meta,
                    name="model_bad")
geo = good.geo()  # great-circle metric cloud from lat/lon metadata

# --- scalar diagnostics -------------------------------------------------------
print("intrinsic dim (panel), model_good:", good.intrinsic_dim(method="all"))
print("Moran's I of rep-PC1 over the map:",
      f"{tg.geo.morans_i(good.embed('pca', 2)[:, 0], lat, lon):.3f}")

spec = tg.FiltrationSpec(kind="dtm", max_dim=1, dtm_k=8)
for pc in (good, bad):
    cmp = tg.ComparePointClouds(pc, geo)
    scores = cmp.all_scores(rtd_kw=dict(batch=200, trials=3, spec=spec))
    print(f"\n{pc.name} vs Earth geometry:")
    for k, v in scores.items():
        print(f"  {k:22s} {v: .4f}")

# --- report --------------------------------------------------------------------
dg_good = good.diagrams(spec)
dg_bad = bad.diagrams(spec)
dg_geo = geo.diagrams(spec)
cmp_good = tg.ComparePointClouds(good, geo)
cmp_bad = tg.ComparePointClouds(bad, geo)

out = tg.viz.report([
    ("Geolocations", good.plot_geo(color="lat")),
    ("UMAP of model_good (color = latitude)", good.plot(method="umap", color="lat")),
    ("UMAP of model_bad (color = latitude)", bad.plot(method="umap", color="lat")),
    ("Persistence diagrams (DTM filtration)",
     tg.viz.plot_diagram(dg_good, dg_bad, dg_geo, names=["good", "bad", "earth"])),
    ("Barcode, model_good", dg_good.plot_barcode()),
    ("Landscape H1, model_good", dg_good.plot_landscape(1)),
    ("Betti curves, model_good", dg_good.plot_betti_curves()),
    ("R-Cross-Barcodes: model_good vs Earth", cmp_good.plot_cross_barcodes(spec=spec)),
    ("R-Cross-Barcodes: model_bad vs Earth", cmp_bad.plot_cross_barcodes(spec=spec)),
], "examples/report.html", title="tagada demo — representations vs geolocations")
print(f"\nreport written to {out}")
