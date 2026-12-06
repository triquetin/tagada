# Method

Input: features `A` (n × d, any metric) and a base `B` (n points, e.g.
lat/lon with the great-circle metric). Sample `i` is `A[i]` over `B[i]`.
Question: is `A → B` locally a product `U × F`, and if not, where and how does
it break?

## Cover

`BaseCover.fit(dB, rho, kind=...)` builds a net of centers in `B`.

- `voronoi` (default in the examples): each center keeps its Voronoi cell plus a
  collar of width `(gain − 1)·rho`, with `gain = 1.5`. Overlaps are thin bands
  along the cell borders.
- `ball`: balls of radius `rho`.
- `k=`: density-normalized net, so each patch holds about `k` points.

The nerve links two patches that share at least `min_overlap` points.

## Levels

| level | per patch / per overlap | statistic | pass |
|---|---|---|---|
| L0 | scale plateau in (rho, eps) | `detect_plateau` | a stable region exists |
| L1 | fiber components = single linkage at `eps` (Mapper π₀) | `s1`, `s1_local` | same count everywhere, bijective overlaps |
| L2 | fiber persistence diagrams | `s2` = inter-patch spread / bootstrap floor | `s2 ≤ 1.5` |
| L3 | relative homology of each overlap inclusion (mapping cone) | `s3` = edges with a rank defect | `s3 = 0` |
| L4 | local PCA frames: rank, orientation | `constant_rank`, `orientation_reversing` | optional |

Every verdict is scale-indexed. "No obstruction" at one `(rho, eps)` is not a
proof.

## Scale selection

`calibrate_fiber_scales` proposes grids for `rho` and `eps` and a base-drift
slope `delta_B` (spread in `A` caused by moving in `B`). The drift must stay
small next to `eps` (`delta_B·rho < eps`). `plateau_search` scans the grid.
`detect_plateau` drops degenerate cells (everything merged, drift too large,
too few valid patches). It then links neighbouring cells that have the same
modal component count and the same `s1_local` within the reseed noise. The
interior of the largest linked region gives `(rho*, eps*)`. On real data there
is often no plateau; the best-scoring cell is reported.

## Links and structure-breaking components

Two components of adjacent patches are linked when they share points.

A link built only from shared points is weak evidence. A component that lives
inside the overlap band matches its neighbour almost by construction.
`build_mapper_graph` therefore records, for each link, the points each side
has **outside** the other patch. A link is *supported* when both sides have at
least `min_support` such points (default `max(10, min_cluster_size)`).

`component_events` looks at each component and each adjacent patch, and
counts only partners that reach that patch's own territory. The component then:

| event | meaning |
|---|---|
| `continues` | one partner, which has no other partner back |
| `splits` | two or more partners |
| `merges` | one partner, which also continues other components of this patch |
| `vanishes` | under 25% (`vanish_below`) of its overlap points land in a reaching partner |
| `untested` | fewer than `min_overlap` points in the overlap |

`breaking_components` ranks the components with at least one split, merge or
vanish. These clusters exist in one region and not in the next, so they are the
interesting ones for geolocation. `explore` walks the link graph from one
component and reports conflicts: *monodromy* (a loop of bijections that
returns to another component) or *branching* (caused by a split or merge).

## Summary fields

| field | meaning |
|---|---|
| `fiber_components`, `pi0_hist` | modal component count; fraction of patches per count |
| `s1` | variance of counts + overlaps that merge or split |
| `s1_local` | median gap to neighbours + rate of merge/split overlaps |
| `s2`, `s3` | L2 and L3 statistics (see table above) |
| `delta_B` | base-drift slope |
| `supported_links` | fraction of links that are supported |
| `median_min_exclusive` | median over links of the weaker side's own points |
| `monodromy_sheets` | supported bijection chains that return to another component (`_all`: with every link) |
| `breaking_components` | components with a supported split, merge or vanish |
