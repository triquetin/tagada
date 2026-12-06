"""The Mapper graph of the fiber test, with the evidence behind every link.

Nodes are fiber components ``(patch, component)``; components of adjacent
patches are linked when they share images, and a link is ``supported`` when
each side has >= ``min_support`` images outside the other patch. `explore`
classifies loops as monodromy (all links bijective) or branching, and
`component_events` labels structure-breaking events.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Link:
    i: int          # patch of the first component
    a: int          # its component index
    j: int          # patch of the second component
    b: int
    shared: int     # images in both components
    excl_a: int     # images of (i, a) outside patch j
    excl_b: int     # images of (j, b) outside patch i
    kind: str       # "bijection" | "split" | "merge" | "split+merge"
    supported: bool

    def other(self, node):
        return (self.j, self.b) if node == (self.i, self.a) else (self.i, self.a)


@dataclass
class MapperGraph:
    links: list
    adj: dict                       # node -> [Link]
    edges: dict                     # (i, j) -> [Link]
    min_support: int
    sizes: dict = field(default_factory=dict)   # node -> component size

    def edge_summary(self, i, j) -> dict:
        ls = self.edges.get((min(i, j), max(i, j)), [])
        return {"links": len(ls),
                "supported": sum(lk.supported for lk in ls),
                "bijective": sum(lk.kind == "bijection" for lk in ls)}

    def supported_fraction(self) -> dict:
        """Return per nerve edge the fraction of supported links (NaN if none)."""
        out = {}
        for e, ls in self.edges.items():
            out[e] = (sum(lk.supported for lk in ls) / len(ls)) if ls else np.nan
        return out


def build_mapper_graph(mapper, nerve, min_support: int | None = None):
    """Build all shared-image links between components of nerve-adjacent patches.

    `min_support` (default max(10, mapper.min_cluster_size)) is the number of
    exclusive images each side needs for a supported link. Counts are over the
    clustered points (a subsample for patches above `l1_max_patch`)."""
    if min_support is None:
        min_support = max(10, int(getattr(mapper, "min_cluster_size", 1) or 1))
    patches = mapper.cover.patches
    clusters = mapper.clusters
    links, adj, edges, sizes = [], {}, {}, {}
    for p, comps in clusters.items():
        for c, arr in enumerate(comps):
            sizes[(int(p), c)] = int(len(arr))
            adj.setdefault((int(p), c), [])
    for i, j in nerve.edges():
        i, j = (int(i), int(j)) if i < j else (int(j), int(i))
        ci, cj = clusters.get(i, []), clusters.get(j, [])
        if not ci or not cj:
            edges[(i, j)] = []
            continue
        Pi, Pj = patches[i], patches[j]
        excl_i = [int(np.count_nonzero(~np.isin(A, Pj, assume_unique=True)))
                  for A in ci]
        excl_j = [int(np.count_nonzero(~np.isin(B, Pi, assume_unique=True)))
                  for B in cj]
        raw = []
        for a, A in enumerate(ci):
            for b, B in enumerate(cj):
                sh = int(np.intersect1d(A, B, assume_unique=True).size)
                if sh:
                    raw.append((a, b, sh))
        deg_a = {a: sum(1 for x, _, _ in raw if x == a) for a, _, _ in raw}
        deg_b = {b: sum(1 for _, y, _ in raw if y == b) for _, b, _ in raw}
        here = []
        for a, b, sh in raw:
            sp, mg = deg_a[a] > 1, deg_b[b] > 1
            kind = ("split+merge" if sp and mg else "split" if sp
                    else "merge" if mg else "bijection")
            lk = Link(i, a, j, b, sh, excl_i[a], excl_j[b], kind,
                      excl_i[a] >= min_support and excl_j[b] >= min_support)
            here.append(lk)
            adj[(i, a)].append(lk)
            adj[(j, b)].append(lk)
        edges[(i, j)] = here
        links.extend(here)
    return MapperGraph(links=links, adj=adj, edges=edges,
                       min_support=int(min_support), sizes=sizes)


@dataclass
class Exploration:
    start: tuple
    depth: dict          # node -> BFS depth
    parent: dict         # node -> (previous node, Link) | None
    links: list          # links traversed by the walk (tree + closing links)
    by_patch: dict       # patch -> sorted reached components
    conflicts: list      # one per (patch, component pair): see `explore`
    cycles: list = field(default_factory=list)  # conflicts grouped by base loop

    def path(self, node) -> list:
        """Nodes from the start to `node` along the BFS tree."""
        out = []
        while node is not None:
            out.append(node)
            prev = self.parent.get(node)
            node = prev[0] if prev else None
        return out[::-1]

    def path_links(self, node) -> list:
        out = []
        while self.parent.get(node):
            prev, lk = self.parent[node]
            out.append(lk)
            node = prev
        return out[::-1]


def explore(graph: MapperGraph, start, depth: int = 3,
            supported_only: bool = False) -> Exploration:
    """Walk the component graph breadth-first from `start` = (patch, component).

    The walk stops after `depth` links. Patches reached at two or more
    components are conflicts: monodromy if every link on the closing loop is a
    bijection, else branching."""
    start = (int(start[0]), int(start[1]))
    dep = {start: 0}
    parent = {start: None}
    seen_links, seen, order = [], set(), deque([start])
    while order:
        u = order.popleft()
        if dep[u] >= depth:
            continue
        for lk in graph.adj.get(u, []):
            if supported_only and not lk.supported:
                continue
            v = lk.other(u)
            if lk in seen:
                continue
            if v not in dep:
                dep[v] = dep[u] + 1
                parent[v] = (u, lk)
                order.append(v)
            seen.add(lk)                    # tree or loop-closing link
            seen_links.append(lk)
    by_patch: dict = {}
    for p, c in dep:
        by_patch.setdefault(p, []).append(c)
    for p in by_patch:
        by_patch[p].sort()
    ex = Exploration(start=start, depth=dep, parent=parent, links=seen_links,
                     by_patch=by_patch, conflicts=[])
    for p, comps in by_patch.items():
        if len(comps) < 2:
            continue
        for x in range(len(comps)):
            for y in range(x + 1, len(comps)):
                n1, n2 = (p, comps[x]), (p, comps[y])
                l1, l2 = ex.path_links(n1), ex.path_links(n2)
                p1, p2 = ex.path(n1), ex.path(n2)
                k = 0                               # drop the common prefix
                while k < min(len(p1), len(p2)) and p1[k] == p2[k]:
                    k += 1
                loop_links = l1[k - 1:] + l2[k - 1:]
                bij = all(lk.kind == "bijection" for lk in loop_links)
                nodes = p1[k - 1:] + list(reversed(p2[k - 1:]))
                loop = ([q for q, _ in p1[k - 1:]] +
                        [q for q, _ in reversed(p2[k - 1:-1])])
                ex.conflicts.append({
                    "patch": p, "comps": (comps[x], comps[y]),
                    "kind": "monodromy" if bij else "branching",
                    "supported": all(lk.supported for lk in loop_links),
                    "loop": loop, "links": loop_links, "nodes": nodes,
                    "edges": frozenset((min(lk.i, lk.j), max(lk.i, lk.j))
                                       for lk in loop_links)})
    ex.cycles = _group_cycles(ex.conflicts)
    return ex


def _group_cycles(conflicts) -> list:
    """Merge conflicts sharing a base loop (one swap shows at each patch of it)."""
    groups: dict = {}
    for c in conflicts:
        key = (c["kind"], c["edges"])
        g = groups.get(key)
        if g is None or len(c["loop"]) < len(g["loop"]):
            seen_at = g["seen_at"] if g else set()
            g = dict(c)
            g["seen_at"] = seen_at
            groups[key] = g
        g["seen_at"].add(c["patch"])
        g["supported"] = g["supported"] and c["supported"]
    out = []
    for g in groups.values():
        g["seen_at"] = sorted(g["seen_at"])
        out.append(g)
    return out


def sheets(graph: MapperGraph, supported_only: bool = True):
    """Count sheets: connected chains of bijective links with >= 2 components.

    A sheet holding two components of the same patch is a monodromy. Returns
    (number of sheets, number of monodromy sheets)."""
    import networkx as nx

    h = nx.Graph()
    h.add_nodes_from(graph.adj)
    for lk in graph.links:
        if lk.kind == "bijection" and (lk.supported or not supported_only):
            h.add_edge((lk.i, lk.a), (lk.j, lk.b))
    comps = [c for c in nx.connected_components(h) if len(c) > 1]
    mono = sum(1 for c in comps if len({p for p, _ in c}) < len(c))
    return len(comps), mono


def link_summary(graph: MapperGraph, mapper=None, nerve=None) -> dict:
    """Summarize the evidence of a Mapper graph for the test summary.

    Reports the fraction of supported links, the number of breaking components,
    and monodromy sheets with supported links only vs all links."""
    n = len(graph.links)
    if not n:
        return {"links": 0, "breaking_components": 0,
                "supported_links": float("nan"),
                "median_min_exclusive": float("nan"),
                "monodromy_sheets": 0, "monodromy_sheets_all": 0}
    _, mono_s = sheets(graph, supported_only=True)
    _, mono_a = sheets(graph, supported_only=False)
    n_break = (len(breaking_components(component_events(graph, mapper,
                                                         nerve)))
               if mapper is not None and nerve is not None else None)
    return {"links": n, "breaking_components": n_break,
            "supported_links": float(np.mean([lk.supported
                                              for lk in graph.links])),
            "median_min_exclusive": float(np.median(
                [min(lk.excl_a, lk.excl_b) for lk in graph.links])),
            "monodromy_sheets": int(mono_s),
            "monodromy_sheets_all": int(mono_a)}


# --- structure-breaking events ---

@dataclass(frozen=True)
class Event:
    """What happens to component `node` toward the adjacent patch `toward`."""
    node: tuple          # (patch, component)
    toward: int          # adjacent patch
    kind: str            # continues | splits | merges | vanishes | untested
    n_overlap: int       # component images the adjacent patch also clustered
    covered: float       # fraction of them inside some component over there
    supported: bool      # the event rests on each side's own (exclusive) images
    partners: tuple      # linked components of the adjacent patch


BREAKS = ("splits", "merges", "vanishes")


def _sampled(mapper, p):
    """Return the points of patch p that were clustered (capped sample or patch)."""
    ctx = mapper.__dict__.get("_row_ctx") or {}
    gi = (ctx.get("gi") or {}).get(p)
    return gi if gi is not None else mapper.cover.patches[p]


def component_events(graph: MapperGraph, mapper, nerve, min_overlap: int = 10,
                     vanish_below: float = 0.25) -> dict:
    """Classify each component's event toward every adjacent patch.

    Only partners that reach the adjacent patch's own territory (at least
    `graph.min_support` images outside this patch) count.

    - continues: one partner, one-to-one;
    - splits: >= 2 partners;
    - merges: its partner also absorbs another component of this patch;
    - vanishes: less than `vanish_below` of its overlap images belong to a
      partner;
    - untested: fewer than `min_overlap` of its images in the overlap.

    `supported`: the component has >= `graph.min_support` images outside
    the adjacent patch."""
    patches = mapper.cover.patches
    ms = graph.min_support
    out: dict = {}

    def own(lk, node):                 # partner's images outside node's patch
        return lk.excl_b if (lk.i, lk.a) == node else lk.excl_a

    for p, comps in mapper.clusters.items():
        p = int(p)
        for a, A in enumerate(comps):
            node = (p, a)
            evs = []
            for q in nerve.neighbors(p):
                q = int(q)
                n_ov = int(np.intersect1d(A, _sampled(mapper, q),
                                          assume_unique=True).size)
                lks = [lk for lk in graph.adj.get(node, [])
                       if (lk.j if lk.i == p else lk.i) == q]
                reach = [lk for lk in lks if own(lk, node) >= ms]
                partners = tuple(sorted(lk.other(node)[1] for lk in reach))
                covered = (sum(lk.shared for lk in reach) / n_ov) if n_ov else 0.0
                excl = int(np.count_nonzero(
                    ~np.isin(A, patches[q], assume_unique=True)))
                sup_self = excl >= ms
                if n_ov < min_overlap:
                    kind, sup = "untested", False
                elif covered < vanish_below:
                    kind, sup = "vanishes", sup_self
                elif len(reach) >= 2:
                    kind, sup = "splits", sup_self
                else:
                    b = reach[0].other(node)
                    back = [x for x in graph.adj.get(b, [])
                            if x.other(b)[0] == p and own(x, b) >= ms]
                    kind = "merges" if len(back) >= 2 else "continues"
                    sup = sup_self
                evs.append(Event(node, q, kind, n_ov, float(covered), sup,
                                 partners))
            out[node] = evs
    return out


def breaking_components(events: dict, sizes: dict | None = None,
                        supported_only: bool = True) -> list:
    """List components that split, merge or vanish toward some adjacent patch.

    Sorted by number of breaks, then by size."""
    rows = []
    for node, evs in events.items():
        br = [e for e in evs if e.kind in BREAKS
              and (e.supported or not supported_only)]
        if not br:
            continue
        rows.append({"node": node, "breaks": br,
                     "size": (sizes or {}).get(node, 0),
                     **{k: sum(e.kind == k for e in br) for k in BREAKS}})
    rows.sort(key=lambda r: (-len(r["breaks"]), -r["size"], r["node"]))
    return rows


def edge_breaks(events: dict, supported_only: bool = True) -> dict:
    """Per nerve edge (i < j): number of break events across it."""
    out: dict = {}
    for evs in events.values():
        for e in evs:
            if e.kind in BREAKS and (e.supported or not supported_only):
                key = (min(e.node[0], e.toward), max(e.node[0], e.toward))
                out[key] = out.get(key, 0) + 1
    return out
