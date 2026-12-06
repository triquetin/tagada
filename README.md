# tagada

Topological and geometric analysis of model representations, built around one
question: **do a model's features form a fiber bundle over a known variable**
(for example, where a photo was taken)? And where they don't, **which feature
clusters split, merge or vanish** from one region to the next?

- **Fiber-bundle test** over a base space: Mapper components, fiberwise
  persistence, overlap inclusions, scale-plateau detection (`tagada.fiber`).
- **Structure-breaking components** with the evidence behind every link
  (`tagada.fibergraph`).
- **Interactive explorer**: map → fiber components → images
  (`examples/fiber_inspector.py`).
- **Representation comparison**: RTD, CKA, RSA, Procrustes, CCA,
  Gromov–Wasserstein, persistence diagrams, intrinsic dimension.
- Large inputs: lazy distances, memory-mapped data, optional GPU k-NN. A full
  run on 2·10⁵ images takes minutes on a laptop GPU.

Method: [docs/method.md](docs/method.md).

## Install

```bash
pip install -e ".[app,data]"        # core + explorer + webdataset loading
```

Extras: `app` (dash, pillow), `data` (webdataset), `gpu` (torch),
`extras` (umap-learn, POT, scikit-dimension, kepler-mapper), `all`.

## Quick start

Synthetic control with a known answer (two to three clusters per region,
changing at known longitudes):

```bash
python examples/control_fibers_sphere.py --auto-plateau --l1-dtm --cover voronoi --rho-km 1500
```

Your data: WebDataset shards where each sample has `<key>.json` (with
`latitude`, `longitude`), `<key>.<representation>.npy` and `<key>.jpg`.

```bash
python examples/fiber_over_sphere.py "shards/*.tar" --metric cosine --l1-dtm --auto-plateau
python examples/fiber_inspector.py "shards/*.tar"
```

From Python:

```python
import tagada as tg
from tagada.fibergraph import breaking_components, build_mapper_graph, component_events

feats = tg.PointCloud(X, metric="cosine")          # (n, d) features
base = tg.PointCloud.from_latlon(lat, lon)         # where each sample was taken
res = tg.ComparePointClouds(feats, base).fiber_bundle_test(
    rho=1500, eps=0.25, levels=(1, 2), cover_kind="voronoi")
print(res.verdict())

g = build_mapper_graph(res.mapper, res.nerve)
for row in breaking_components(component_events(g, res.mapper, res.nerve), g.sizes)[:10]:
    print(row["node"], [(e.kind, e.toward) for e in row["breaks"]])
```

## License

MIT
