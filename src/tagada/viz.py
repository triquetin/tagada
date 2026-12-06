"""Interactive (plotly) visualization of diagrams, embeddings and maps.

Plot functions return a `plotly.graph_objects.Figure` (tabbed panels return
HTML); `report(...)` bundles several figures into one standalone HTML file.
"""

from __future__ import annotations

import textwrap
from typing import Iterable, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

_DIM_COLORS = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A", "#19D3F3"]


def _dims_of(dg, dims):
    return list(dims) if dims is not None else dg.dims


def _finite_max(dgs) -> float:
    m = 0.0
    for dg in dgs:
        for d in dg.dims:
            f = dg.finite(d)
            if f.size:
                m = max(m, float(f[:, 1].max()))
    return m if m > 0 else 1.0


# --- diagrams ---

def plot_diagram(*diagrams, dims: Iterable[int] | None = None,
                 names: Sequence[str] | None = None, title: str | None = None) -> go.Figure:
    """Plot persistence diagram(s), one symbol per Diagrams and one color per dimension.

    Infinite bars are drawn at the top edge with open symbols."""
    fig = go.Figure()
    mmax = _finite_max(diagrams) * 1.05
    symbols = ["circle", "diamond", "square", "cross"]
    for j, dg in enumerate(diagrams):
        label = (names[j] if names else None) or dg.name or (f"D{j}" if len(diagrams) > 1 else None)
        for d in _dims_of(dg, dims):
            pts = dg[d]
            if pts.size == 0:
                continue
            isinf = np.isinf(pts[:, 1])
            death_plot = np.where(isinf, mmax, pts[:, 1])
            pers = pts[:, 1] - pts[:, 0]
            name = f"H{d}" + (f" · {label}" if label else "")
            fig.add_trace(go.Scatter(
                x=pts[:, 0], y=death_plot, mode="markers", name=name,
                marker=dict(color=_DIM_COLORS[d % len(_DIM_COLORS)],
                            symbol=[symbols[j % len(symbols)] + ("-open" if i else "")
                                    for i in isinf],
                            size=8, line=dict(width=1, color="white")),
                customdata=np.column_stack([pts[:, 1], pers]),
                hovertemplate=("birth=%{x:.4g}<br>death=%{customdata[0]:.4g}"
                               "<br>persistence=%{customdata[1]:.4g}<extra>" + name + "</extra>"),
            ))
    fig.add_trace(go.Scatter(x=[0, mmax], y=[0, mmax], mode="lines", showlegend=False,
                             line=dict(color="gray", dash="dash", width=1), hoverinfo="skip"))
    fig.update_layout(title=title or "Persistence diagram", xaxis_title="birth",
                      yaxis_title="death", width=650, height=600,
                      yaxis=dict(scaleanchor="x", scaleratio=1))
    return fig


def plot_barcode(dg, dims: Iterable[int] | None = None, title: str | None = None,
                 max_bars: int = 500) -> go.Figure:
    """Plot a barcode, one segment per bar, colored by dimension (longest bars first)."""
    fig = go.Figure()
    mmax = _finite_max([dg]) * 1.05
    y = 0
    for d in _dims_of(dg, dims):
        pts = dg[d]
        if pts.size == 0:
            continue
        pers = np.where(np.isinf(pts[:, 1]), np.inf, pts[:, 1] - pts[:, 0])
        order = np.argsort(-pers)[:max_bars]
        xs, ys = [], []
        for i in order:
            b, dth = pts[i, 0], pts[i, 1]
            xs += [b, mmax if np.isinf(dth) else dth, None]
            ys += [y, y, None]
            y += 1
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=f"H{d}",
                                 line=dict(color=_DIM_COLORS[d % len(_DIM_COLORS)], width=2),
                                 hoverinfo="x+name"))
        y += 2
    fig.update_layout(title=title or (f"Barcode · {dg.name}" if dg.name else "Barcode"),
                      xaxis_title="filtration value", yaxis=dict(visible=False),
                      width=750, height=max(300, min(20 * y, 900)))
    return fig


def plot_landscape(dg, dim: int = 1, num_landscapes: int = 5, resolution: int = 300,
                   title: str | None = None) -> go.Figure:
    grid, vals = dg.landscape(dim, num_landscapes=num_landscapes, resolution=resolution)
    fig = go.Figure()
    for k in range(vals.shape[0]):
        fig.add_trace(go.Scatter(x=grid, y=vals[k], mode="lines", name=f"λ{k + 1}"))
    fig.update_layout(title=title or f"Persistence landscape H{dim}",
                      xaxis_title="filtration value", yaxis_title="landscape",
                      width=750, height=420)
    return fig


def plot_betti_curves(dg, dims: Iterable[int] | None = None, resolution: int = 400,
                      title: str | None = None) -> go.Figure:
    fig = go.Figure()
    for d in _dims_of(dg, dims):
        grid, betti = dg.betti_curve(d, resolution=resolution)
        fig.add_trace(go.Scatter(x=grid, y=betti, mode="lines", name=f"β{d}",
                                 line=dict(color=_DIM_COLORS[d % len(_DIM_COLORS)], shape="hv")))
    fig.update_layout(title=title or "Betti curves", xaxis_title="filtration value",
                      yaxis_title="Betti number", width=750, height=420)
    return fig


def plot_image(dg, dim: int = 1, resolution=(40, 40), title: str | None = None) -> go.Figure:
    img = dg.image(dim, resolution=resolution)
    fig = go.Figure(go.Heatmap(z=img, colorscale="Viridis"))
    fig.update_layout(title=title or f"Persistence image H{dim}",
                      xaxis_title="birth", yaxis_title="persistence",
                      width=520, height=470)
    return fig


def plot_cross_barcodes(cmp, mode: str = "min", spec=None, norm="quantile",
                        dims: Iterable[int] | None = None, backend: str = "auto") -> go.Figure:
    """Both directions of the R-Cross-Barcode side by side (asymmetry at a glance)."""
    bar_ab = cmp.cross_barcode("AB", mode=mode, spec=spec, norm=norm, backend=backend)
    bar_ba = cmp.cross_barcode("BA", mode=mode, spec=spec, norm=norm, backend=backend)
    na = cmp.a.name or "A"
    nb = cmp.b.name or "B"
    f1 = plot_barcode(bar_ab, dims=dims)
    f2 = plot_barcode(bar_ba, dims=dims)
    fig = make_subplots(rows=1, cols=2, subplot_titles=[f"{na} vs {nb}", f"{nb} vs {na}"])
    for tr in f1.data:
        fig.add_trace(tr, row=1, col=1)
    for tr in f2.data:
        tr.showlegend = False
        fig.add_trace(tr, row=1, col=2)
    fig.update_layout(title=f"R-Cross-Barcodes (mode={mode})", width=1100, height=500)
    fig.update_yaxes(visible=False)
    return fig


# --- embeddings & maps ---

def plot_embedding(pc, method: str = "umap", color=None, dim: int = 2,
                   hover_cols: Sequence[str] | None = None, title: str | None = None,
                   coords: np.ndarray | None = None, **embed_kw) -> go.Figure:
    """Scatter a 2D/3D embedding of the cloud, colored by a metadata column or an array.

    Metadata columns appear on hover; `coords` gives a precomputed embedding."""
    emb = coords if coords is not None else pc.embed(method=method, n_components=dim, **embed_kw)
    md = pc.metadata
    cvals, cbar = None, None
    if isinstance(color, str):
        cvals, cbar = md[color], color
    elif color is not None:
        cvals = np.asarray(color)
    hd, ht = None, ""
    if md is not None:
        cols = list(hover_cols) if hover_cols else [c for c in md.columns][:8]
        hd = md[cols].to_numpy()
        ht = "<br>".join(f"{c}=%{{customdata[{i}]}}" for i, c in enumerate(cols))
    marker = dict(size=5 if dim == 2 else 3, opacity=0.85)
    if cvals is not None:
        marker.update(color=np.asarray(cvals), colorscale="Viridis", showscale=True,
                      colorbar=dict(title=cbar))
    # SVG below 10k points: each WebGL trace takes a browser GL context (capped
    # per page), and exceeding the cap silently blanks earlier plots
    cls = go.Scatter3d if dim == 3 else (go.Scattergl if len(emb) > 10000 else go.Scatter)
    kw = dict(x=emb[:, 0], y=emb[:, 1], mode="markers", marker=marker,
              customdata=hd, hovertemplate=(ht + "<extra></extra>") if ht else None)
    if dim == 3:
        kw["z"] = emb[:, 2]
    fig = go.Figure(cls(**kw))
    fig.update_layout(title=title or f"{method} embedding · {pc.name or ''}",
                      width=750, height=650)
    return fig


def plot_geo(pc, lat: str = "lat", lon: str = "lon", color=None,
             hover_cols: Sequence[str] | None = None, title: str | None = None) -> go.Figure:
    """Interactive world map of the cloud's geolocated metadata."""
    md = pc.metadata
    if md is None:
        raise ValueError("no metadata attached")
    cvals = md[color] if isinstance(color, str) else color
    cols = list(hover_cols) if hover_cols else [c for c in md.columns][:8]
    hd = md[cols].to_numpy()
    ht = "<br>".join(f"{c}=%{{customdata[{i}]}}" for i, c in enumerate(cols))
    marker = dict(size=7)
    if cvals is not None:
        marker.update(color=np.asarray(cvals), colorscale="Viridis", showscale=True,
                      colorbar=dict(title=color if isinstance(color, str) else None))
    fig = go.Figure(go.Scattermap(
        lat=md[lat], lon=md[lon], mode="markers", marker=marker,
        customdata=hd, hovertemplate=ht + "<extra></extra>"))
    fig.update_layout(map_style="open-street-map", title=title or (pc.name or "geo"),
                      width=900, height=600, margin=dict(l=0, r=0, t=40, b=0))
    return fig


# --- tabbed panels ---

def _fig_html(content) -> str:
    """Render a plotly Figure to an embeddable div (or pass through an HTML str)."""
    import plotly.io as pio

    if isinstance(content, str):
        return content
    return pio.to_html(content, full_html=False, include_plotlyjs=False,
                       config={"responsive": True})


def tabs(items, title: str | None = None) -> str:
    """Build a self-contained tabbed HTML panel from (label, Figure-or-HTML) items.

    Embed it in a report as a (section, html) item."""
    import uuid

    pid = "tab" + uuid.uuid4().hex[:8]
    btns, panes = [], []
    for i, (label, content) in enumerate(items):
        act = " active" if i == 0 else ""
        disp = "block" if i == 0 else "none"
        btns.append(f'<button class="tbtn{act}" id="{pid}_b{i}" '
                    f'onclick="{pid}_show({i})">{label}</button>')
        panes.append(f'<div class="tpane" id="{pid}_p{i}" '
                     f'style="display:{disp}">{_fig_html(content)}</div>')
    js = (f"<script>function {pid}_show(k){{for(var i=0;i<{len(items)};i++){{"
          f"document.getElementById('{pid}_p'+i).style.display=(i==k?'block':'none');"
          f"document.getElementById('{pid}_b'+i).className='tbtn'+(i==k?' active':'');}}"
          "window.dispatchEvent(new Event('resize'));}</script>")
    ttl = f"<h3>{title}</h3>" if title else ""
    return (f'<div class="tabs">{ttl}<div class="tbar">{"".join(btns)}</div>'
            f'{"".join(panes)}{js}</div>')


def _grid4(labels, make_traces, title: str, height: int = 640):
    """2x2 subplot grid; make_traces(i) yields traces for panel i."""
    fig = make_subplots(rows=2, cols=2, subplot_titles=labels,
                        vertical_spacing=0.12, horizontal_spacing=0.08)
    for i in range(len(labels)):
        for tr in make_traces(i):
            fig.add_trace(tr, row=i // 2 + 1, col=i % 2 + 1)
    fig.update_layout(title=title, height=height, width=900, showlegend=False)
    return fig


def plot_rtd_views(bars: dict, dim: int = 1, title: str | None = None) -> str:
    """Build a tabbed HTML view of up to four R-Cross-Barcodes `bars` = {label: Diagrams}.

    Tabs: diagram, barcode, landscape, Betti curve and persistence image."""
    labels = list(bars)
    dgs = list(bars.values())

    diag = plot_diagram(*dgs, names=labels, dims=[dim])
    diag.update_layout(title=f"Persistence diagrams (H{dim})")

    barc = _grid4(labels, lambda i: list(plot_barcode(dgs[i], dims=[dim]).data),
                  f"Barcodes (H{dim})")

    def _land(i):
        grid, vals = dgs[i].landscape(dim, num_landscapes=4)
        return [go.Scatter(x=grid, y=vals[k], mode="lines", name=f"λ{k + 1}")
                for k in range(vals.shape[0])]

    land = _grid4(labels, _land, f"Persistence landscapes (H{dim})")

    betti = go.Figure()
    for i, lab in enumerate(labels):
        g, b = dgs[i].betti_curve(dim)
        betti.add_trace(go.Scatter(x=g, y=b, mode="lines", name=lab,
                                   line=dict(shape="hv")))
    betti.update_layout(title=f"Betti curves (H{dim})", xaxis_title="filtration value",
                        yaxis_title=f"β{dim}", width=760, height=440)

    img = make_subplots(rows=2, cols=2, subplot_titles=labels,
                        vertical_spacing=0.12, horizontal_spacing=0.08)
    for i in range(len(labels)):
        img.add_trace(go.Heatmap(z=dgs[i].image(dim, resolution=(30, 30)),
                                 colorscale="Viridis", showscale=False),
                      row=i // 2 + 1, col=i % 2 + 1)
    img.update_layout(title=f"Persistence images (H{dim})", height=680, width=760)

    return tabs([("Diagram", diag), ("Barcode", barc), ("Landscape", land),
                 ("Betti curve", betti), ("Image", img)], title=title)


# --- report ---

_TAB_CSS = (
    ".tabs{margin:10px 0 30px} .tbar{display:flex;gap:4px;flex-wrap:wrap;"
    "border-bottom:2px solid #636EFA;margin-bottom:6px} .tbtn{padding:6px 14px;"
    "border:none;background:#e9e9ee;cursor:pointer;border-radius:6px 6px 0 0;"
    "font-size:14px;color:#333} .tbtn.active{background:#636EFA;color:#fff} "
    ".tabs h3{margin:0 0 4px} "
    "details.guide{background:#f6f7fb;border-left:4px solid #636EFA;"
    "border-radius:6px;padding:10px 18px;margin:8px 0 24px;line-height:1.55;"
    "max-width:1100px} details.guide summary{cursor:pointer;font-size:15px;"
    "padding:4px 0} details.guide p{margin:10px 0} details.guide code{"
    "background:#e9e9ee;padding:1px 5px;border-radius:4px}"
)


def report(items, path: str, title: str = "tagada report") -> str:
    """Write several figures into one standalone, offline HTML page.

    `items`: iterable of figures/HTML-strings or (section_title, figure|html)
    pairs. HTML strings (e.g. from :func:`tabs`) are embedded verbatim. The
    plotly runtime is inlined once, so the page needs no network. Returns path.
    """
    import plotly.io as pio
    from plotly.offline import get_plotlyjs

    parts = [
        "<html><head><meta charset='utf-8'>",
        f"<title>{title}</title>",
        "<style>body{font-family:system-ui,sans-serif;max-width:1200px;margin:auto;"
        "padding:20px} h1{border-bottom:2px solid #636EFA} h2{color:#444;margin-top:40px}"
        f"{_TAB_CSS}</style>",
        f"<script>{get_plotlyjs()}</script>",
        "</head><body>",
        f"<h1>{title}</h1>",
    ]
    for item in items:
        sec, fig = item if isinstance(item, (tuple, list)) else (None, item)
        if sec:
            parts.append(f"<h2>{sec}</h2>")
        parts.append(fig if isinstance(fig, str)
                     else pio.to_html(fig, full_html=False, include_plotlyjs=False,
                                      config={"responsive": True}))
    parts.append("</body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    return path


# --- fiber-bundle viz ---

def plot_fiber_nerve(result, layout: str = "spring", title: str | None = None) -> go.Figure:
    """Plot the base-cover nerve, colored by fiber-component count (T1a); T1b violations in red."""
    import networkx as nx

    nerve = result.nerve
    counts = result.counts
    pos = (nx.spring_layout(nerve, seed=0) if layout == "spring"
           else nx.kamada_kawai_layout(nerve))
    viol = {tuple(sorted(e["edge"])): e for e in result.covering}

    ex_ok, ey_ok, ex_bad, ey_bad = [], [], [], []
    for a, b in nerve.edges():
        e = viol.get(tuple(sorted((a, b))), {})
        xs = [pos[a][0], pos[b][0], None]
        ys = [pos[a][1], pos[b][1], None]
        if e.get("violation"):
            ex_bad += xs
            ey_bad += ys
        else:
            ex_ok += xs
            ey_ok += ys
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ex_ok, y=ey_ok, mode="lines", hoverinfo="skip",
                             line=dict(color="#bbb", width=1), name="covering ok"))
    if ex_bad:
        fig.add_trace(go.Scatter(x=ex_bad, y=ey_bad, mode="lines", hoverinfo="skip",
                                 line=dict(color="#EF553B", width=2.5),
                                 name="T1b violation (merge/split)"))
    nx_, ny_, ncol, ntext = [], [], [], []
    for i in nerve.nodes():
        nx_.append(pos[i][0])
        ny_.append(pos[i][1])
        ncol.append(counts.get(i, 0))
        ntext.append(f"patch {i}<br>{counts.get(i, 0)} fiber comp.<br>"
                     f"{len(result.cover.patches[i])} pts")
    fig.add_trace(go.Scatter(
        x=nx_, y=ny_, mode="markers", name="patch",
        marker=dict(size=13, color=ncol, colorscale="Viridis", showscale=True,
                    colorbar=dict(title="π₀(F)"), line=dict(width=1, color="white")),
        text=ntext, hovertemplate="%{text}<extra></extra>"))
    fig.update_layout(title=title or "Base-cover nerve (color = fiber-component count)",
                      xaxis=dict(visible=False), yaxis=dict(visible=False),
                      width=720, height=560)
    return fig


def plot_fiber_plateau(scan: dict, stat: str = "s1", title: str | None = None) -> go.Figure:
    """Plot the (ρ, ε) heatmap of a scan statistic (s1/s2/s3).

    A connected stable region is evidence that the bundle question is well-posed
    at that scale."""
    z = scan[stat]
    fig = go.Figure(go.Heatmap(
        z=z, x=[f"{e:.3g}" for e in scan["epss"]],
        y=[f"{r:.3g}" for r in scan["rhos"]], colorscale="Viridis_r",
        colorbar=dict(title=stat),
        hovertemplate="ε=%{x}<br>ρ=%{y}<br>" + stat + "=%{z}<extra></extra>"))
    fig.update_layout(title=title or f"Plateau scan: {stat} (lower = more bundle-like)",
                      xaxis_title="ε (fiber scale)", yaxis_title="ρ (cover radius)",
                      width=680, height=520)
    return fig


_CAND_COLOR = "#ff00ff"  # absent from Viridis: visible on yellow AND purple
_LEGEND_WRAP = 40        # chars per line of the in-legend stat definition


def plot_plateau_grid(scan: dict, det: dict, title: str | None = None,
                      current_cell: tuple | None = None,
                      selected_cells=None) -> go.Figure:
    """Plot one plateau-detection pass on a single (ρ, ε) grid.

    The heatmap is the stability statistic; degenerate cells are hatched red,
    plateau candidates outlined in magenta (thick = winner), dashed borders mark
    π₀ histogram shifts between ε-neighbors, and a star marks the selected cell
    (red = plateau-backed, orange = best-effort)."""
    xs = [f"{e:.3g}" for e in scan["epss"]]
    ys = [f"{r:.3g}" for r in scan["rhos"]]
    stat = det.get("stat", "s1")
    mask = det["mask"]
    reasons = det["mask_reasons"]
    cells = scan.get("cells", {})
    comp_of = {}
    for k, comp in enumerate(det.get("components", [])):
        for ab in comp:
            comp_of[tuple(ab)] = k
    text = [[(f"|π₀| mode = {cells.get((a, b), {}).get('fiber_components', '?')}"
              + (f"<br>DEGENERATE: {reasons[a, b]}" if mask[a, b] else "")
              + (f"<br>candidate #{comp_of[(a, b)]}" if (a, b) in comp_of else ""))
             for b in range(len(xs))] for a in range(len(ys))]
    # customdata lets an app map a click back to the cell and its raw scales
    cdata = [[[a, b, float(scan["rhos"][a]), float(scan["epss"][b])]
              for b in range(len(xs))] for a in range(len(ys))]
    fig = go.Figure(go.Heatmap(
        z=scan[stat], x=xs, y=ys, colorscale="Viridis_r",
        colorbar=dict(title=stat), text=text, customdata=cdata,
        hovertemplate="ε=%{x} ρ=%{y}<br>" + stat +
                      "=%{z:.3g}<br>%{text}<extra></extra>"))

    # red hatching over degenerate cells (category i sits at coordinate i); offsets
    # on a 0.25 lattice divide the cell width, so adjacent cells' diagonals join
    shapes = []
    n_masked = int(mask.sum())
    for a in range(len(ys)):
        for b in range(len(xs)):
            if mask[a, b]:
                for c in (-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75):
                    shapes.append(dict(
                        type="line",
                        x0=b - 0.5 + max(0.0, -c), y0=a - 0.5 + max(0.0, c),
                        x1=b + 0.5 - max(0.0, c), y1=a + 0.5 - max(0.0, -c),
                        line=dict(color="#d62728", width=2), opacity=0.9))

    # magenta contour around each candidate component (thick = winner)
    best_set = {tuple(ab) for ab in (det.get("best") or [])}
    for comp in det.get("components", []):
        cs = {tuple(ab) for ab in comp}
        w = 5 if best_set and cs == best_set else 2.5
        for (a, b) in cs:
            for da, db, x0, y0, x1, y1 in (
                    (-1, 0, b - .5, a - .5, b + .5, a - .5),
                    (1, 0, b - .5, a + .5, b + .5, a + .5),
                    (0, -1, b - .5, a - .5, b - .5, a + .5),
                    (0, 1, b + .5, a - .5, b + .5, a + .5)):
                if (a + da, b + db) not in cs:
                    shapes.append(dict(type="line", x0=x0, y0=y0, x1=x1, y1=y1,
                                       line=dict(color=_CAND_COLOR, width=w)))

    # dashed black/white border where ε-adjacent π₀ histograms differ beyond the
    # detector's TV tolerance (a plateau cannot extend across it); drawn on top
    # and dashed so a coinciding magenta contour stays visible
    from .fiber import _pi0_tv
    tau_hist = float(det.get("tau_hist", 0.08))
    n_borders = 0
    for a in range(len(ys)):
        for b in range(len(xs) - 1):
            c1, c2 = cells.get((a, b)), cells.get((a, b + 1))
            if not c1 or not c2:
                continue
            h1, h2 = c1.get("pi0_hist"), c2.get("pi0_hist")
            if h1 and h2:
                differ = _pi0_tv(h1, h2) > tau_hist
            else:
                differ = c1.get("fiber_components") != c2.get("fiber_components")
            if differ:
                n_borders += 1
                for color, w in (("black", 3.0), ("white", 1.2)):
                    shapes.append(dict(type="line", x0=b + 0.5, y0=a - 0.5,
                                       x1=b + 0.5, y1=a + 0.5,
                                       line=dict(color=color, width=w,
                                                 dash="dash")))

    # selected cells (manual plateau): blue filled outline, topmost
    for (a, b) in (selected_cells or ()):
        shapes.append(dict(type="rect", x0=b - 0.5, y0=a - 0.5,
                           x1=b + 0.5, y1=a + 0.5,
                           line=dict(color="#00bfff", width=3),
                           fillcolor="rgba(0,191,255,0.15)"))

    # legend (dummy line traces; drawn to the right of the colorbar)
    def _key(name, **line):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines",
                                 line=line, name=name, showlegend=True))

    if selected_cells:
        _key("selected cell(s)", color="#00bfff", width=3)
    if n_masked:
        _key("degenerate cell (hatched)", color="#d62728", width=2)
    if n_borders:
        _key("|π₀| histogram shift (> τ_hist)", color="black", width=3,
             dash="dash")
    if det.get("components"):
        _key("plateau candidate", color=_CAND_COLOR, width=2.5)
    if best_set:
        _key("winning plateau", color=_CAND_COLOR, width=5)

    star = det.get("best_cell")
    star_color, star_name = "red", "selected (ρ*, ε*)"
    if star is None and det.get("best_effort_cell") is not None:
        star = det["best_effort_cell"]
        star_color, star_name = "orange", "BEST-EFFORT (no plateau)"
    if star is not None:
        a, b = star
        fig.add_trace(go.Scatter(x=[xs[b]], y=[ys[a]], mode="markers",
                                 marker=dict(symbol="star", size=18,
                                             color=star_color,
                                             line=dict(color="white", width=1)),
                                 name=star_name, showlegend=True))
    # manually chosen scales differing from the detector's pick: black star
    if current_cell is not None and tuple(current_cell) != (tuple(star)
                                                            if star else None):
        a, b = current_cell
        fig.add_trace(go.Scatter(x=[xs[b]], y=[ys[a]], mode="markers",
                                 marker=dict(symbol="star", size=15,
                                             color="black",
                                             line=dict(color="white", width=1)),
                                 name="loaded (your choice)", showlegend=True))
    stat_note = ("s1_local = median over patches of the mean ||π₀| gap| to "
                 "nerve neighbours + fraction of overlaps where fiber "
                 "components merge or split (T1b); 0 = locally consistent"
                 if stat == "s1_local" else
                 f"{stat} = var of patch |π₀| + number of overlaps where "
                 "fiber components merge or split (T1b)")
    # plotly never auto-wraps text; wrap programmatically to the legend width
    stat_note = "<br>".join(textwrap.wrap(stat_note, width=_LEGEND_WRAP,
                                          break_long_words=False))
    fig.update_layout(
        shapes=shapes,
        title=title or f"{stat} (τ = {det['tau']:.3g}, k_min = {det['k_min']})",
        showlegend=True,
        legend=dict(x=1.18, y=1.0, xanchor="left",
                    bgcolor="rgba(255,255,255,0.85)",
                    bordercolor="#cccccc", borderwidth=1,
                    title=dict(text=stat_note,
                               font=dict(size=10, color="#555"))),
        xaxis_title="ε (fiber scale)", yaxis_title="ρ (cover radius)",
        width=960, height=540)
    return fig


def plot_plateau_detection(scan: dict, det: dict) -> go.Figure:
    """Plot the final automatic plateau detection as one combined grid."""
    return plot_plateau_grid(scan, det)


def plot_plateau_process(history: list) -> str:
    """Show the whole plateau search as HTML tabs, one grid per pass.

    Passes without a recorded scan and detection are skipped."""
    steps = []
    for i, h in enumerate(history):
        if h.get("scan") is None or h.get("det") is None:
            continue
        stage = h.get("stage", f"pass {i + 1}")
        steps.append((f"{i + 1} · {stage}",
                      plot_plateau_grid(h["scan"], h["det"],
                                        title=f"pass {i + 1}: {stage} "
                                              f"(τ = {h['det']['tau']:.3g})")))
    return tabs(steps)


def plot_patch_diagram_mds(result, title: str | None = None) -> go.Figure:
    """Plot an MDS of the inter-patch fiber-diagram distances (Level 2).

    A bundle shows a tight blob, a drifting fiber a filament."""
    from sklearn.manifold import MDS

    lv2 = result.level2
    if lv2 is None or "dist_matrix" not in lv2:
        return go.Figure().update_layout(title="Level 2 not computed")
    D = lv2["dist_matrix"]
    emb = MDS(n_components=2, dissimilarity="precomputed", random_state=0,
              normalized_stress="auto").fit_transform(D)
    ids = lv2["ids"]
    dtm = [lv2["dist_to_medoid"][i] for i in ids]
    fig = go.Figure(go.Scatter(
        x=emb[:, 0], y=emb[:, 1], mode="markers",
        marker=dict(size=10, color=dtm, colorscale="Inferno", showscale=True,
                    colorbar=dict(title="bottleneck<br>to medoid")),
        text=[f"patch {i}" for i in ids], hovertemplate="%{text}<extra></extra>"))
    fig.update_layout(title=title or "Fiber-diagram MDS (tight blob ⇒ constant fiber)",
                      xaxis_title="MDS-1", yaxis_title="MDS-2", width=640, height=520)
    return fig


def _table(header, rows, widths=None):
    return go.Figure(go.Table(
        columnwidth=widths,
        header=dict(values=header, fill_color="#636EFA",
                    font=dict(color="white")),
        cells=dict(values=list(map(list, zip(*rows))) if rows else
                   [[] for _ in header]))).update_layout(
        margin=dict(l=6, r=6, t=6, b=6),
        height=min(80 + 26 * max(len(rows), 1), 640))


def _wrap_lon(lo1: float, lo2: float):
    """Shift one longitude by 360 when an edge crosses the antimeridian."""
    if abs(lo1 - lo2) > 180:
        if lo1 < lo2:
            lo1 += 360
        else:
            lo2 += 360
    return lo1, lo2


def plot_fiber_component_map(cover, counts: dict, lat, lon,
                             title: str | None = None) -> go.Figure:
    """Map the base cover: one marker per patch center, colored by pi_0(F), sized by population."""
    ids = sorted(counts)
    la = [float(lat[cover.centers[i]]) for i in ids]
    lo = [float(lon[cover.centers[i]]) for i in ids]
    c = [counts[i] for i in ids]
    sz = np.array([len(cover.patches[i]) for i in ids], dtype=float)
    size = 12 + 16 * np.sqrt(sz / max(sz.max(), 1))
    text = [f"patch {i}<br>π₀(F) = {counts[i]}<br>{int(n)} pts"
            for i, n in zip(ids, sz)]
    fig = go.Figure(go.Scattermap(
        lat=la, lon=lo, mode="markers",
        marker=dict(size=size, color=c, colorscale="Viridis", showscale=True,
                    colorbar=dict(title="π₀(F)", dtick=1), opacity=0.9),
        text=text, hovertemplate="%{text}<extra></extra>"))
    fig.update_layout(map_style="open-street-map",
                      title=title or "Fiber components per patch",
                      width=950, height=620, margin=dict(l=0, r=0, t=40, b=0))
    return fig


def plot_fiber_drift_map(cover, nerve, edge_dists: dict, lat, lon,
                         colorscale: str = "RdYlGn_r",
                         vmin: float | None = None, vmax: float | None = None,
                         values_label: str = "fiber diagram<br>distance",
                         title: str | None = None) -> go.Figure:
    """Map the fiber drift field: nerve edges colored by the distance between fiber diagrams.

    With the default colorscale, locally constant fibers form green regions and
    strata boundaries show up as red seams."""
    import plotly.express as px

    fig = go.Figure()
    ids = sorted({i for e in edge_dists for i in e} | set(nerve.nodes()))
    cla = {i: float(lat[cover.centers[i]]) for i in ids}
    clo = {i: float(lon[cover.centers[i]]) for i in ids}

    vals = np.array(list(edge_dists.values()), dtype=float)
    if vmin is None:
        vmin = float(np.nanmin(vals)) if vals.size else 0.0
    if vmax is None:
        vmax = float(np.nanmax(vals)) if vals.size else 1.0
    span = max(vmax - vmin, 1e-12)
    # one trace per color bin (per-edge traces do not scale in the browser);
    # NaN (untestable) edges are gray
    label = values_label.replace("<br>", " ")

    def _seg_trace(items, color, width, opacity):
        las, los, txt = [], [], []
        for (i, j), v in items:
            lo1, lo2 = _wrap_lon(clo[i], clo[j])
            t = (f"patches {i}–{j}<br>{label} = {v:.4g}" if np.isfinite(v)
                 else f"patches {i}–{j}<br>no fiber diagram (patch < 2m)")
            las += [cla[i], cla[j], None]
            los += [lo1, lo2, None]
            txt += [t, t, ""]
        fig.add_trace(go.Scattermap(
            lat=las, lon=los, mode="lines", line=dict(color=color, width=width),
            opacity=opacity, showlegend=False, hoverinfo="text", text=txt))

    nan_items = [(e, v) for e, v in edge_dists.items() if not np.isfinite(v)]
    if nan_items:
        _seg_trace(nan_items, "#bbbbbb", 1, 0.6)
    finite_items = sorted(((e, v) for e, v in edge_dists.items() if np.isfinite(v)),
                          key=lambda kv: kv[1])
    nbins = 9
    for b in range(nbins):
        items = [(e, v) for e, v in finite_items
                 if min(int(np.clip((v - vmin) / span, 0, 1) * nbins), nbins - 1) == b]
        if items:
            color = px.colors.sample_colorscale(colorscale, [(b + 0.5) / nbins])[0]
            _seg_trace(items, color, 3, 0.85)
    # patch centers (context) + an invisible marker carrying the colorbar
    fig.add_trace(go.Scattermap(
        lat=[cla[i] for i in ids], lon=[clo[i] for i in ids], mode="markers",
        marker=dict(size=7, color="#444"), showlegend=False,
        text=[f"patch {i} ({len(cover.patches[i])} pts)" for i in ids],
        hovertemplate="%{text}<extra></extra>"))
    if vals.size:
        fig.add_trace(go.Scattermap(
            lat=[cla[ids[0]]], lon=[clo[ids[0]]], mode="markers", showlegend=False,
            marker=dict(size=0.001, opacity=0, color=[vmin], cmin=vmin, cmax=vmax,
                        colorscale=colorscale, showscale=True,
                        colorbar=dict(title=values_label)),
            hoverinfo="skip"))
    fig.update_layout(map_style="open-street-map",
                      title=title or "Fiber drift along the nerve",
                      width=950, height=620, margin=dict(l=0, r=0, t=40, b=0))
    return fig


def fiber_report(result, path: str, scan: dict | None = None, det: dict | None = None,
                 history: list | None = None,
                 title: str = "Fiber-bundle detection report") -> str:
    """Assemble a navigable HTML report for a fiber-bundle test (all levels).

    `scan`, `det` and `history` add the Level-0 plateau panels when given."""
    s = result.summary()

    def fmt(v):
        return f"{v:.4g}" if isinstance(v, float) else str(v)

    summary_rows = [[k, fmt(v)] for k, v in s.items() if k != "verdict"]
    summary_tbl = _table(["field", "value"], summary_rows, widths=[1, 2])
    verdict_tbl = _table(["verdict (scale-indexed)"], [[s["verdict"]]])
    guide_note = ('<p style="color:#666;font-size:13px;margin:4px 0 18px">'
                  "Method and summary fields: <code>docs/method.md</code>. "
                  "All verdicts are scale-indexed; skipped-dense Level-3 edges "
                  "are untestable, not passes.</p>")

    items = [
        ("Verdict", verdict_tbl),
        (None, guide_note),
        ("Summary (Levels 0–4)", summary_tbl),
        ("Level 1 — base-cover nerve (T1a colour, T1b red edges)",
         plot_fiber_nerve(result)),
    ]
    if scan is not None:
        views = [("s1 (π₀)", plot_fiber_plateau(scan, "s1"))]
        if np.isfinite(scan.get("s2", np.array([np.nan]))).any():
            views.append(("s2 (fiber PH)", plot_fiber_plateau(scan, "s2")))
        if np.isfinite(scan.get("s3", np.array([np.nan]))).any():
            views.append(("s3 (overlaps)", plot_fiber_plateau(scan, "s3")))
        items.append(("Level 0 — (ρ, ε) plateau scan", tabs(views)))
    if scan is not None and det is not None:
        items.append(("Level 0 — automatic plateau detection",
                      plot_plateau_detection(scan, det)))
    if history:
        renderable = [h for h in history
                      if h.get("scan") is not None and h.get("det") is not None]
        if len(renderable) > 1:  # a single pass is already the panel above
            items.append(("Level 0 — plateau search process "
                          "(one grid per pass: extensions and refinement)",
                          plot_plateau_process(history)))

    # π0 monodromy
    if result.monodromy:
        mrows = [[str(m["cycle"]), "identity" if m["identity"] else str(m["permutation"])]
                 for m in result.monodromy]
        items.append(("Level 1 — π₀ monodromy (non-identity = nontrivial covering)",
                      _table(["nerve cycle", "permutation of π₀(F)"], mrows)))

    if result.level2 is not None:
        items.append(("Level 2 — fiber-diagram MDS", plot_patch_diagram_mds(result)))

    if result.level3 is not None:
        l3 = result.level3
        edges_sorted = sorted(l3["edges"],
                              key=lambda e: (bool(e.get("skipped")), -e["defect"]))
        counts = result.counts
        e_rows = [[str(e["edge"]),
                   f"{counts.get(e['edge'][0], '–')} / {counts.get(e['edge'][1], '–')}",
                   str(e["rel_betti_i"]), str(e["rel_betti_j"]),
                   e["defect"], e["n_overlap"], e.get("n_eff", "–"),
                   e.get("edge_density", "–"),
                   "SKIPPED (too dense)" if e.get("skipped") else "tested"]
                  for e in edges_sorted[:60]]
        items.append((f"Level 3 — overlap rank defects (s3={l3['s3']} defective / "
                      f"{l3.get('n_tested', '?')} tested / "
                      f"{l3.get('n_skipped_dense', 0)} skipped-dense edges)",
                      _table(["edge", "π₀ Pᵢ / π₀ Pⱼ", "rel.Betti Kᵢ", "rel.Betti Kⱼ",
                              "defect", "overlap", "n_eff", "edge density", "status"],
                             e_rows)))

    if result.level4 is not None:
        l4 = result.level4
        r4 = [["constant local rank", str(l4["constant_rank"])],
              ["orientation-reversing loops", str(len(l4["orientation_reversing"]))]]
        items.append(("Level 4 — linear structure", _table(["field", "value"], r4)))

    return report(items, path, title=title)
