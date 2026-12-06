"""Mapper-graph evidence and component exploration (monodromy vs branching)."""

from types import SimpleNamespace

import networkx as nx
import numpy as np

from tagada.fibergraph import build_mapper_graph, explore


def _ring(swap: bool, split_edge=None, core=20, shared=15, vanish_edge=None):
    """Four patches on the cycle 0-1-2-3-0, two sheets each, sharing images on edges."""
    nxt = iter(range(10 ** 6))
    comp = {(p, s): [] for p in range(4) for s in range(2)}
    dust = {p: [] for p in range(4)}
    for p in range(4):
        for s in range(2):
            comp[(p, s)] += [next(nxt) for _ in range(core)]
    for p, q in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        for s in range(2):
            pts = [next(nxt) for _ in range(shared)]
            sp = s
            if split_edge == (p, q):
                sp = 0                # sheet 0 of p also takes sheet 1's images
            comp[(p, sp)] += pts
            sq = 1 - s if (swap and (p, q) == (3, 0)) else s  # Moebius-like swap
            if vanish_edge == (p, q) and s == 1:
                dust[q] += pts        # clustered in p, unclustered in q
            else:
                comp[(q, sq)] += pts
    clusters = {p: [np.array(sorted(comp[(p, s)])) for s in range(2)]
                for p in range(4)}
    patches = [np.array(sorted(set(np.concatenate(clusters[p]).tolist())
                               | set(dust[p]))) for p in range(4)]
    mapper = SimpleNamespace(cover=SimpleNamespace(patches=patches),
                             clusters=clusters, min_cluster_size=1)
    nerve = nx.cycle_graph(4)
    return mapper, nerve


def test_trivial_double_cover_has_no_conflict():
    mapper, nerve = _ring(swap=False)
    g = build_mapper_graph(mapper, nerve, min_support=10)
    assert len(g.links) == 8                          # 2 sheets x 4 edges
    assert all(lk.kind == "bijection" and lk.supported for lk in g.links)
    ex = explore(g, (0, 0), depth=4)
    assert ex.by_patch == {0: [0], 1: [0], 2: [0], 3: [0]}
    assert ex.conflicts == []


def test_moebius_swap_is_monodromy():
    mapper, nerve = _ring(swap=True)
    g = build_mapper_graph(mapper, nerve, min_support=10)
    ex = explore(g, (0, 0), depth=4)
    # going around the ring, sheet 0 comes back to patch 2 / 0 as sheet 1
    assert any(len(c) == 2 for c in ex.by_patch.values())
    kinds = {c["kind"] for c in ex.conflicts}
    assert kinds == {"monodromy"}
    c = ex.conflicts[0]
    assert c["loop"][0] == c["loop"][-1]              # a closed base walk
    assert set(c["loop"]) == {0, 1, 2, 3}             # around the ring
    assert c["supported"]


def test_split_is_branching_not_monodromy():
    mapper, nerve = _ring(swap=False, split_edge=(1, 2))
    g = build_mapper_graph(mapper, nerve, min_support=10)
    kinds = {lk.kind for lk in g.edges[(1, 2)]}
    assert "split" in kinds
    ex = explore(g, (1, 0), depth=4)
    assert ex.conflicts and {c["kind"] for c in ex.conflicts} == {"branching"}


def test_boundary_only_component_is_unsupported():
    """A component made only of shared images gives an unsupported link."""
    mapper, nerve = _ring(swap=False, core=0, shared=15)
    g = build_mapper_graph(mapper, nerve, min_support=16)
    # each component's exclusive part = its images on its OTHER edge (15)
    assert not any(lk.supported for lk in g.links)
    frac = g.supported_fraction()
    assert all(v == 0.0 for v in frac.values())
    ex = explore(g, (0, 0), depth=4, supported_only=True)
    assert ex.by_patch == {0: [0]}                    # nothing to walk on
    g2 = build_mapper_graph(mapper, nerve, min_support=10)
    assert all(lk.supported for lk in g2.links)


def test_on_a_real_mapper():
    """Runs on an actual MapperFiberGraph + nerve (shape of the outputs)."""
    from sklearn.metrics import pairwise_distances

    from tagada.fiber import BaseCover, MapperFiberGraph

    rng = np.random.default_rng(0)
    n = 600
    base = rng.uniform(0, 4, (n, 2))
    feats = rng.normal(0, 0.05, (n, 2)) + (rng.integers(0, 2, n) * 3.0)[:, None]
    cover = BaseCover.fit(pairwise_distances(base), 1.0, kind="voronoi",
                          min_patch_size=20)
    mapper = MapperFiberGraph(pairwise_distances(feats), cover, eps=0.5,
                              min_cluster_size=3)
    nerve = cover.nerve(10)
    g = build_mapper_graph(mapper, nerve)
    assert g.links and g.min_support == 10
    start = next(iter(g.adj))
    ex = explore(g, start, depth=3)
    assert ex.depth[start] == 0 and all(d <= 3 for d in ex.depth.values())
    for c in ex.conflicts:
        assert c["kind"] in ("monodromy", "branching")


def test_sheets_and_link_summary():
    from tagada.fibergraph import link_summary, sheets

    g = build_mapper_graph(*_ring(swap=True), min_support=10)
    assert sheets(g) == (1, 1)        # one sheet, through both components
    g0 = build_mapper_graph(*_ring(swap=False), min_support=10)
    assert sheets(g0) == (2, 0)       # two separate sheets, no monodromy
    s = link_summary(g)
    assert s["links"] == 8 and s["supported_links"] == 1.0
    assert s["monodromy_sheets"] == 1 and s["monodromy_sheets_all"] == 1
    gb = build_mapper_graph(*_ring(swap=True, core=0), min_support=16)
    sb = link_summary(gb)
    assert sb["supported_links"] == 0.0
    assert sb["monodromy_sheets"] == 0 and sb["monodromy_sheets_all"] == 1


def test_one_swap_is_one_cycle():
    """A single sheet swap conflicts at every patch of its loop but forms one cycle."""
    g = build_mapper_graph(*_ring(swap=True), min_support=10)
    ex = explore(g, (0, 0), depth=4)
    assert len(ex.conflicts) >= 3
    assert len(ex.cycles) == 1
    cyc = ex.cycles[0]
    assert cyc["kind"] == "monodromy" and len(cyc["seen_at"]) == len(ex.conflicts)
    assert {(lk.i, lk.j) for lk in cyc["links"]} == {(0, 1), (1, 2), (2, 3), (0, 3)}
    assert cyc["nodes"][0] == cyc["nodes"][-1] or cyc["loop"][0] == cyc["loop"][-1]


def test_component_events_split_merge_vanish():
    from tagada.fibergraph import (breaking_components, component_events,
                                   edge_breaks, link_summary)

    m, nerve = _ring(swap=False)
    ev = component_events(build_mapper_graph(m, nerve, min_support=10), m, nerve)
    assert {e.kind for evs in ev.values() for e in evs} == {"continues"}

    m, nerve = _ring(swap=False, split_edge=(1, 2))
    g = build_mapper_graph(m, nerve, min_support=10)
    ev = component_events(g, m, nerve)
    to2 = {e.toward: e for e in ev[(1, 0)]}
    assert to2[2].kind == "splits" and to2[2].partners == (0, 1)
    assert to2[2].supported
    assert {e.toward: e.kind for e in ev[(2, 0)]}[1] == "merges"
    rows = breaking_components(ev, g.sizes)
    assert rows[0]["node"] in {(1, 0), (2, 0), (2, 1)}
    assert edge_breaks(ev) == {(1, 2): 3}      # one split + two merges
    s = link_summary(g, m, nerve)
    assert s["breaking_components"] == 3

    m, nerve = _ring(swap=False, vanish_edge=(0, 1))
    g = build_mapper_graph(m, nerve, min_support=10)
    ev = component_events(g, m, nerve)
    e = {x.toward: x for x in ev[(0, 1)]}[1]
    assert e.kind == "vanishes" and e.covered == 0.0 and e.supported
    assert e.n_overlap == 15 and e.partners == ()

    m, nerve = _ring(swap=False, shared=5)          # too few to judge
    ev = component_events(build_mapper_graph(m, nerve, min_support=10), m,
                          nerve, min_overlap=10)
    assert {e.kind for evs in ev.values() for e in evs} == {"untested"}
