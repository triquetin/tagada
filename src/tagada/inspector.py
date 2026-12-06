"""Interactive fiber-component inspector (local Dash app).

A map of the base-cover patches: click a patch to list its fiber components,
an edge to compare both patches' components link by link, a component to
browse its images. A component explorer walks the Mapper link graph and a
panel ranks the structure-breaking components. Launch with
``python examples/fiber_inspector.py "shards/*.tar"``.
Sessions are saved as ``.tgsession`` files under ``TAGADA_SESSION_DIR``, else
``TAGADA_CACHE_DIR/sessions``, else ``~/.tagada/sessions``.
"""

from __future__ import annotations

import base64
import hashlib
import io
import itertools
import os
import re
import tarfile
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._dist import DenseDist

PAGE = 24
_PALETTE = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
            "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52"]
# image URLs carry the store's content token -> safe to cache "forever"
_IMG_MAX_AGE = 365 * 24 * 3600
_SAFE_KEY = re.compile(r"[A-Za-z0-9_\-][A-Za-z0-9_.\-]*")
_UIDS = itertools.count(1)
_UNSET = object()


def _atomic_write(path: Path, write) -> bool:
    """Call write(tmp) then rename it over `path`: readers never see a partial
    file."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
        return True
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass
        return path.exists()


class ImageStore:
    """Lazy image access into local webdataset shards, with a thumbnail cache.

    Each image member's (shard, offset, size) is indexed once and persisted in
    `_tar_index.json` (a shard is rescanned when its mtime/size changes).
    `token` fingerprints the shards; image URLs carry it, so the browser can
    cache responses as immutable."""

    IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")
    INDEX_FILE = "_tar_index.json"
    INDEX_VERSION = 1
    MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
            ".webp": "image/webp"}

    def __init__(self, shards, cache_dir: str | Path | None = None,
                 thumb: int = 224, progress=None):
        from .io import _expand_shards

        self.shards = _expand_shards(shards)
        self.thumb = thumb
        root = (Path(cache_dir) if cache_dir
                else Path(self.shards[0]).parent / ".tagada_thumbs")
        root.mkdir(parents=True, exist_ok=True)
        self.cache = root
        self.member_of: dict[str, tuple[str, str]] = {}  # key -> (shard, member)
        self._loc: dict[str, tuple[int, int, int]] = {}  # key -> (shard#, offset, size)
        self.token = self._index(progress)

    def __len__(self) -> int:
        return len(self.member_of)

    def __contains__(self, key) -> bool:
        return key in self._loc

    # -- index ---------------------------------------------------------------
    @classmethod
    def _scan_shard(cls, sh) -> list:
        """Image members of a shard: [key, member, offset or -1, size] rows."""
        try:
            tf, seekable = tarfile.open(sh, "r:"), True   # offsets = file offsets
        except tarfile.ReadError:
            tf, seekable = tarfile.open(sh, "r:*"), False  # compressed tar
        out = []
        with tf:
            for ti in tf:
                if not ti.isfile():
                    continue
                base, _, ext = ti.name.partition(".")
                if ("." + ext).lower() in cls.IMG_EXT:
                    ok = seekable and not ti.issparse()
                    out.append([base, ti.name,
                                int(ti.offset_data) if ok else -1, int(ti.size)])
        return out

    def _index(self, progress=None) -> str:
        import json

        path = self.cache / self.INDEX_FILE
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            entries = (saved.get("shards")
                       if saved.get("version") == self.INDEX_VERSION else None)
        except (OSError, ValueError, AttributeError):
            entries = None
        entries = entries if isinstance(entries, dict) else {}
        dirty, sigs, mine = False, [], set()
        for si, sh in enumerate(self.shards):
            ap = str(Path(sh).resolve())
            mine.add(ap)
            stt = os.stat(sh)
            sig = [int(stt.st_mtime_ns), int(stt.st_size)]
            ent = entries.get(ap)
            if not isinstance(ent, dict) or ent.get("sig") != sig:
                if progress:
                    progress(si + 1, len(self.shards))
                ent = {"sig": sig, "members": self._scan_shard(sh)}
                entries[ap] = ent
                dirty = True
            sigs.append([ap, sig])
            for key, name, off, size in ent["members"]:
                self.member_of[key] = (sh, name)
                self._loc[key] = (si, int(off), int(size))
        stale = [p for p in entries if p not in mine and not os.path.exists(p)]
        for p in stale:
            del entries[p]
        if dirty or stale:
            payload = json.dumps({"version": self.INDEX_VERSION,
                                  "shards": entries})
            _atomic_write(path, lambda t: t.write_text(payload, encoding="utf-8"))
        return hashlib.sha1(json.dumps(sigs).encode()).hexdigest()[:12]

    def _read(self, key: str) -> bytes:
        """Raw member bytes by seek+read (tarfile fallback if not seekable)."""
        si, off, size = self._loc[key]
        sh = self.shards[si]
        if off >= 0:
            with open(sh, "rb") as f:
                f.seek(off)
                data = f.read(size)
            if len(data) == size:
                return data
        with tarfile.open(sh) as tf:
            return tf.extractfile(self.member_of[key][1]).read()

    # -- thumbnails / full images ----------------------------------------------
    def _thumb_file(self, key: str) -> Path:
        name = (key if _SAFE_KEY.fullmatch(key)
                else hashlib.sha1(key.encode()).hexdigest())
        return self.cache / f"{name}.jpg"

    def thumbnail_path(self, key: str) -> Path | None:
        if key not in self._loc:
            return None
        p = self._thumb_file(key)
        if not p.exists():
            from PIL import Image

            img = Image.open(io.BytesIO(self._read(key)))
            img.draft("RGB", (self.thumb, self.thumb))  # JPEG: DCT-scaled decode
            img = img.convert("RGB")
            img.thumbnail((self.thumb, self.thumb))
            _atomic_write(p, lambda t: img.save(t, "JPEG", quality=85))
        return p

    def thumbnail_bytes(self, key: str) -> bytes | None:
        p = self.thumbnail_path(key)
        return None if p is None else p.read_bytes()

    def thumbnail_b64(self, key: str) -> str | None:
        data = self.thumbnail_bytes(key)
        if data is None:
            return None
        return "data:image/jpeg;base64," + base64.b64encode(data).decode()

    def full_image(self, key: str, max_px: int = 1600):
        """Return (bytes, mime) of the original image, None for unknown keys.

        Images larger than max_px are downscaled and re-encoded as JPEG."""
        if key not in self._loc:
            return None
        from PIL import Image

        data = self._read(key)
        img = Image.open(io.BytesIO(data))
        if max(img.size) > max_px:
            img = img.convert("RGB")
            img.thumbnail((max_px, max_px))
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=90)
            return buf.getvalue(), "image/jpeg"
        ext = Path(self.member_of[key][1]).suffix.lower()
        return data, self.MIME.get(ext, "image/jpeg")

    def full_b64(self, key: str, max_px: int = 1600) -> str | None:
        """Original image as a data URL (downscaled to max_px if larger)."""
        res = self.full_image(key, max_px)
        if res is None:
            return None
        data, mime = res
        return f"data:{mime};base64," + base64.b64encode(data).decode()


def detect_reps(shards) -> list[str]:
    """List the representation names of a webdataset.

    Names come from the first shard's members `<key>.<rep>.npy`."""
    from .io import _expand_shards

    expanded = _expand_shards(shards)
    if not expanded:
        return []
    reps = set()
    with tarfile.open(expanded[0]) as tf:
        for name in tf.getnames():
            if name.endswith(".npy"):
                middle = name.partition(".")[2][:-len(".npy")]
                if middle:
                    reps.add(middle)
    return sorted(reps)


@dataclass
class InspectorState:
    cover: object
    nerve: object
    mapper: object
    counts: dict
    lat: np.ndarray
    lon: np.ndarray
    keys: np.ndarray            # metadata "key" per point (image id)
    rep_name: str
    rho: float
    eps: float
    gain: float = 2.0
    edge_jaccard: dict | None = None
    edge_overlap: dict | None = None
    edge_dists: dict | None = None
    # fibergraph.MapperGraph; may be None on older pickled states: use _mgraph
    mgraph: object | None = None


def _state_uid(st) -> int:
    """Process-unique id of a state object (unlike id(), never reused)."""
    uid = st.__dict__.get("_uid")
    return uid if uid is not None else st.__dict__.setdefault("_uid", next(_UIDS))


def _state_cache(st) -> dict:
    """Per-state memo: it dies with its state, so entries are never stale."""
    return st.__dict__.setdefault("_cache", {})


class _F32DenseDist(DenseDist):
    """DenseDist over a float32 matrix without the float64 copy: entries are
    upcast per access (exact, so values are identical) at half the memory."""

    def __init__(self, dm: np.ndarray):
        self.dm = dm

    def row(self, i: int) -> np.ndarray:
        return self.dm[i].astype(np.float64)

    def block(self, idx, idx2=None) -> np.ndarray:
        return super().block(idx, idx2).astype(np.float64)

    def pairs(self, ii, jj) -> np.ndarray:
        return super().pairs(ii, jj).astype(np.float64)


def _dense_provider(dm: np.ndarray):
    dm = np.asarray(dm)
    return _F32DenseDist(dm) if dm.dtype == np.float32 else DenseDist(dm)


def _default_providers(rep_pc, lat, lon, lazy: bool | str = "auto"):
    """(dA, dB) providers: lazy above 20k points (or lazy=True), else dense,
    wrapped once so downstream as_provider() calls never copy the matrix."""
    from ._dist import HaversineDist, MetricDist
    from .geo import great_circle_rdm

    use_lazy = lazy is True or (lazy == "auto" and len(rep_pc) > 20000)
    if (use_lazy and isinstance(rep_pc.metric, str)
            and rep_pc.metric != "precomputed"):
        return (MetricDist(rep_pc.points, rep_pc.metric),
                HaversineDist(np.column_stack([lat, lon])))
    return (_dense_provider(rep_pc.distance_matrix()),
            DenseDist(great_circle_rdm(lat, lon)))


def _cache_put(cache: dict, key, value, limit: int = 24):
    """Insert into a caller-owned memo, dropping the oldest entries."""
    cache[key] = value
    while len(cache) > limit:
        del cache[next(iter(cache))]


def build_state(rep_pc, lat, lon, rho: float, eps: float,
                min_patch_size: int = 40, gain: float | None = None,
                l1_weights=None, lazy: bool | str = "auto",
                with_diagrams: bool = True, l2_backend: str = "dtm-net",
                l2_max_patch: int = 250, knn_backend: str = "auto",
                seed: int = 0, min_overlap: int | None = None,
                n_jobs: int = 1, progress=None,
                cover_kind: str = "ball", providers=None,
                cache: dict | None = None) -> InspectorState:
    """Build the level-1 state (cover + Mapper + nerve) at the chosen scales.

    `with_diagrams` adds the per-edge fiber-diagram distances (level 2).
    `providers` = (dA, dB) reuses the caller's distance providers; `cache` (a
    caller-owned dict, one per dataset) memoizes covers and diagrams across
    calls. Results are identical with or without either."""
    from .fiber import BaseCover, MapperFiberGraph, _mode

    note = progress or (lambda s: None)
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    if providers is not None:
        dA, dB = providers
    else:
        dA, dB = _default_providers(rep_pc, lat, lon, lazy)
    ck = ("cover", float(rho), None if gain is None else float(gain),
          int(min_patch_size), int(seed), cover_kind)
    cover = cache.get(ck) if cache is not None else None
    if cover is None:
        note("fitting the base cover ...")
        cover = BaseCover.fit(dB, rho, gain=gain, min_patch_size=min_patch_size,
                              seed=seed, kind=cover_kind)
        if cache is not None:
            _cache_put(cache, ck, cover)
    gain = cover.gain
    note(f"cover: {len(cover.patches)} patches ({cover.kind}, "
         f"{cover.n_collapsed} nested collapsed)")
    mapper = MapperFiberGraph(dA, cover, eps,
                              min_cluster_size=max(min_patch_size // 10, 3),
                              gweights=l1_weights, seed=seed,
                              progress=lambda k, n: note(f"π₀: patch {k}/{n}"))
    counts = mapper.cluster_counts()
    if min_overlap is None:
        min_overlap = max(min_patch_size // 5,
                          10 * (_mode(list(counts.values())) or 1))
    nerve = cover.nerve(min_overlap)
    keys = (rep_pc.metadata["key"].to_numpy()
            if rep_pc.metadata is not None and "key" in rep_pc.metadata
            else np.array([str(i) for i in range(len(rep_pc))]))
    edge_jaccard, edge_overlap = {}, {}
    edges = [(int(i), int(j)) for i, j in nerve.edges()]
    for k, (i, j) in enumerate(edges):
        if k % 25 == 0:
            note(f"π₀ matching: edge {k + 1}/{len(edges)}")
        n, n1, n2 = mapper._pi0_match_count(i, j)
        edge_jaccard[(i, j)] = (float(n / (n1 + n2 - n)) if n1 + n2 - n > 0
                                else float("nan"))
        edge_overlap[(i, j)] = (float(n / min(n1, n2)) if min(n1, n2) > 0
                                else float("nan"))
    edge_dists = None
    if with_diagrams:
        from ._dist import global_dtm_weights
        from .fiber import common_patch_size, fiberwise_diagrams
        from .filtration import FiltrationSpec
        from .homology import edge_bottlenecks

        spec = FiltrationSpec(max_dim=1)
        gw = None
        if l2_backend == "dtm-net":
            if l1_weights is not None:
                gw = l1_weights
            else:
                gk = ("gw", knn_backend)
                gw = cache.get(gk) if cache is not None else None
                if gw is None:
                    note("global DTM weights ...")
                    gw = global_dtm_weights(dA, k=8, q=2.0, backend=knn_backend)
                    if cache is not None:
                        _cache_put(cache, gk, gw)
        m = common_patch_size(cover, l2_max_patch)
        dk = ("diags", ck, l2_backend, m, int(seed),
              None if gw is None else id(gw))
        ent = cache.get(dk) if cache is not None else None
        if ent is not None and ent[0] is not gw:   # id() reused by new weights
            ent = None
        if ent is None:
            diags, _, _ = fiberwise_diagrams(dA, cover, spec, n_jobs=n_jobs,
                                             l2_backend=l2_backend,
                                             gweights=gw, m=m, seed=seed,
                                             progress=lambda s: note("L2 " + s))
            ent = (gw, diags, {})
            if cache is not None:
                _cache_put(cache, dk, ent)
        else:
            note("L2 diagrams reused (same cover and L2 settings)")
        _, diags, known = ent
        todo = [e for e in edges if e not in known]
        if todo:
            note(f"bottleneck distances: {len(todo)} edges "
                 f"({len(edges) - len(todo)} reused) ...")
            known.update(edge_bottlenecks(diags, todo, (0, 1),
                                          l2_backend == "sparse", n_jobs))
        edge_dists = {e: known[e] for e in edges}
    from .fibergraph import build_mapper_graph

    note("Mapper graph: link evidence ...")
    mgraph = build_mapper_graph(mapper, nerve)
    st = InspectorState(cover=cover, nerve=nerve, mapper=mapper, counts=counts,
                        lat=lat, lon=lon, keys=keys,
                        rep_name=rep_pc.name or "rep", rho=rho, eps=eps,
                        gain=gain, edge_jaccard=edge_jaccard,
                        edge_overlap=edge_overlap, edge_dists=edge_dists,
                        mgraph=mgraph)
    note("Mapper graph: structure-breaking events ...")
    _events(st)   # warm the state memo (patch view, breaks list, map mode)
    return st


def _geo_circle(lat0: float, lon0: float, radius_km: float, n: int = 72):
    """Geodesic circle of radius_km as n (lat, lon) points, longitudes kept
    continuous (mirrored client-side by assets/map_frontier.js)."""
    d = radius_km / 6371.0088
    la0, lo0 = np.radians(lat0), np.radians(lon0)
    th = np.linspace(0.0, 2.0 * np.pi, n)
    la = np.arcsin(np.sin(la0) * np.cos(d)
                   + np.cos(la0) * np.sin(d) * np.cos(th))
    dlon = np.arctan2(np.sin(th) * np.sin(d) * np.cos(la0),
                      np.cos(d) - np.sin(la0) * np.sin(la))
    return list(np.degrees(la)), list(lon0 + np.degrees(dlon))


def _merc_mid_lat(la1: float, la2: float) -> float:
    """Latitude of the Web-Mercator midpoint, where the drawn edge passes."""
    y1, y2 = (np.log(np.tan(np.pi / 4 + np.radians(la) / 2)) for la in (la1, la2))
    return float(np.degrees(2 * np.arctan(np.exp((y1 + y2) / 2)) - np.pi / 2))


def _edge_overlap_count(st: InspectorState, i: int, j: int) -> int:
    """Images shared by patches i and j (from the nerve edge, else counted)."""
    try:
        ov = st.nerve.edges[i, j].get("overlap")
    except (KeyError, AttributeError, TypeError):
        ov = None
    if ov is None:
        ov = len(np.intersect1d(st.cover.patches[i], st.cover.patches[j]))
    return int(ov)


def _map_figure(st: InspectorState, mode: str = "plain"):
    """Map figure: π₀-colored patches, clickable edge midpoints and edges
    colored per `mode`; patch customdata is read by assets/map_frontier.js."""
    import plotly.express as px
    import plotly.graph_objects as go

    from .viz import _wrap_lon

    cla = {i: float(st.lat[st.cover.centers[i]]) for i in st.nerve.nodes()}
    clo = {i: float(st.lon[st.cover.centers[i]]) for i in st.nerve.nodes()}
    fig = go.Figure()
    # trace 0 (always): frontier placeholder, filled in place on hover
    # (map_frontier.js restyle / dash.Patch index 0)
    fig.add_trace(go.Scattermap(lat=[], lon=[], mode="lines",
                                line=dict(color="#222222", width=2),
                                hoverinfo="skip", showlegend=False,
                                name="frontier"))
    # trace 1 (always): picture-location marker, restyled by gallery_hover.js
    fig.add_trace(go.Scattermap(lat=[], lon=[], mode="markers",
                                marker=dict(size=18, color="#ff2d00",
                                            opacity=0.9),
                                hoverinfo="skip", showlegend=False,
                                name="pic-marker"))
    mid_la, mid_lo, mid_cd, mid_tx = [], [], [], []
    for i, j in st.nerve.edges():
        lo1, lo2 = _wrap_lon(clo[i], clo[j])
        mid_la.append(_merc_mid_lat(cla[i], cla[j]))
        mid_lo.append((lo1 + lo2) / 2)
        mid_cd.append(["edge", int(i), int(j)])
        mid_tx.append(f"edge {i}–{j}: {_edge_overlap_count(st, i, j)} images "
                      "in overlap (click: compare components)")

    def seg_trace(items, color, width, label=None):
        las, los, txt = [], [], []
        for (i, j), v in items:
            lo1, lo2 = _wrap_lon(clo[i], clo[j])
            las += [cla[i], cla[j], None]
            los += [lo1, lo2, None]
            t = (f"edge {i}–{j}" + (f": {label} = {v:.4g}"
                                    if label and np.isfinite(v) else ""))
            txt += [t, t, ""]
        fig.add_trace(go.Scattermap(lat=las, lon=los, mode="lines",
                                    line=dict(color=color, width=width),
                                    hoverinfo="text", text=txt,
                                    showlegend=False))

    # floor: values below it are drawn light gray (not on the colorscale)
    floor, cbar_title, cbar_extra = None, None, {}
    if mode == "jaccard" and st.edge_jaccard:
        vals, cscale, vmin, vmax, label = (st.edge_jaccard, "RdYlGn", 0.0, 1.0,
                                           "π₀ Jaccard")
    elif mode == "overlap" and st.edge_overlap:
        vals, cscale, vmin, vmax, label = (st.edge_overlap, "RdYlGn", 0.0, 1.0,
                                           "π₀ overlap<br>∩/min")
    elif mode == "drift" and st.edge_dists:
        fin = [v for v in st.edge_dists.values() if np.isfinite(v)]
        vals, cscale, label = st.edge_dists, "RdYlGn_r", "diagram distance"
        vmin = float(min(fin)) if fin else 0.0
        vmax = float(max(fin)) if fin else 1.0
    elif mode == "evidence":
        # fraction of the edge's links that are supported (gray = no link)
        vals, cscale, vmin, vmax, label = (_mgraph(st).supported_fraction(),
                                           "RdYlGn", 0.0, 1.0,
                                           "supported<br>links")
    elif mode == "breaks":
        # supported split / merge / vanish events across the edge
        vals = _edge_break_counts(st)
        cscale, label, cbar_title = (_BREAK_SCALE, "breaking events",
                                     "breaking<br>events")
        vmin = floor = 1.0
        vmax = max(max(vals.values(), default=0.0), 2.0)
        cbar_extra = {"dtick": 1} if vmax <= 12 else {}
    else:
        vals = None
    if vals is None:
        seg_trace([(e, np.nan) for e in st.nerve.edges()], "#bbb", 1)
    else:
        nan_items = [(e, v) for e, v in vals.items() if not np.isfinite(v)]
        if nan_items:
            seg_trace(nan_items, "#bbbbbb", 1)
        if floor is not None:
            low = [(e, v) for e, v in vals.items()
                   if np.isfinite(v) and v < floor]
            if low:
                seg_trace(low, _BREAK_ZERO, 1.5, label)
        finite = sorted(((e, v) for e, v in vals.items() if np.isfinite(v)
                         and (floor is None or v >= floor)),
                        key=lambda kv: kv[1])
        span = max(vmax - vmin, 1e-12)
        nbins = 9
        for b in range(nbins):
            items = [(e, v) for e, v in finite
                     if min(int(np.clip((v - vmin) / span, 0, 1) * nbins),
                            nbins - 1) == b]
            if items:
                seg_trace(items,
                          px.colors.sample_colorscale(cscale,
                                                      [(b + 0.5) / nbins])[0],
                          3, label)
        if finite:
            fig.add_trace(go.Scattermap(
                lat=[mid_la[0]], lon=[mid_lo[0]], mode="markers",
                marker=dict(size=0.001, opacity=0, color=[vmin], cmin=vmin,
                            cmax=vmax, colorscale=cscale, showscale=True,
                            colorbar=dict(title=cbar_title or label, x=-0.02,
                                          **cbar_extra)),
                hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scattermap(
        lat=mid_la, lon=mid_lo, mode="markers",
        marker=dict(size=8, symbol="circle", color="#888"),
        customdata=mid_cd, text=mid_tx,
        hovertemplate="%{text}<extra></extra>", showlegend=False))
    ids = sorted(st.counts)
    kind = getattr(st.cover, "kind", "ball")
    radius = float(st.gain * st.rho) if kind == "ball" else None
    fig.add_trace(go.Scattermap(
        lat=[cla[i] for i in ids], lon=[clo[i] for i in ids], mode="markers",
        marker=dict(size=14, color=[st.counts[i] for i in ids],
                    colorscale="Viridis", showscale=True,
                    colorbar=dict(title="π₀(F)")),
        customdata=[["patch", int(i), cla[i], clo[i], radius, kind]
                    for i in ids],
        text=[f"patch {i}: {st.counts[i]} comp., "
              f"{len(st.cover.patches[i])} pts (click)" for i in ids],
        hovertemplate="%{text}<extra></extra>", showlegend=False))
    fig.update_layout(map_style="open-street-map", height=560,
                      margin=dict(l=0, r=0, t=10, b=0),
                      title=None, clickmode="event", uirevision="keep")
    return fig


def _map_payload(st: InspectorState, mode: str = "plain") -> dict:
    """JSON-ready map figure, built once per (state, mode) and memoized."""
    mode = mode or "plain"
    memo = _state_cache(st)
    fig = memo.get(("map", mode))
    if fig is None:
        fig = _map_figure(st, mode).to_plotly_json()
        memo[("map", mode)] = fig
    return fig


def _map_token(st, mode, overlay: str | None = None) -> str:
    """Token of what the map shows: '<state uid>:<mode>[|<overlay key>]'
    (uid 0 = placeholder map)."""
    tok = f"{_state_uid(st) if st is not None else 0}:{mode or 'plain'}"
    return tok + (f"|{overlay}" if overlay else "")


def _parse_map_token(tok) -> tuple:
    """(uid str, mode, overlay key | None) of a map token."""
    if not isinstance(tok, str):
        return "", "plain", None
    uid, _, rest = tok.partition(":")
    mode, _, ov = rest.partition("|")
    return uid, mode or "plain", ov or None


def _mapmode_options(st):
    return [{"label": "plain edges", "value": "plain"},
            {"label": "π₀ Jaccard", "value": "jaccard"},
            {"label": "π₀ overlap (∩/min)", "value": "overlap"},
            {"label": "diagram distance", "value": "drift",
             "disabled": st is None or st.edge_dists is None},
            {"label": "link evidence", "value": "evidence",
             "title": "fraction of the edge's component links that are "
                      "supported: both components keep enough images outside "
                      "the other patch (red = links resting on the shared "
                      "boundary band only; gray = no link)"},
            {"label": "structure breaks", "value": "breaks",
             "title": "number of supported break events across the edge: a "
                      "component that splits, merges or vanishes toward the "
                      "adjacent patch (gray = none)"}]


def _viz_header(st) -> str:
    if not st:
        return ""
    kind = getattr(st.cover, "kind", "ball")
    return (f"{st.rep_name} (ρ={st.rho:.3g}, ε={st.eps:.3g}, {kind} cover, "
            f"gain {st.gain:g})")


def _map_outputs(st, mode):
    """(figure, header, mapmode options) for a state (None = placeholder)."""
    fig = _map_payload(st, mode) if st is not None else _placeholder_map()
    return fig, _viz_header(st), _mapmode_options(st)


def _patch_member_points(st: InspectorState, i: int, cap: int = 2500):
    """(lats, lons) of patch i's members, deterministically subsampled to
    `cap`: the hover frontier of Voronoi cells."""
    memo = _state_cache(st)
    idx = memo.get(("members", int(i)))
    if idx is None:
        idx = np.asarray(st.cover.patches[int(i)])
        if len(idx) > cap:
            idx = np.random.default_rng(int(i)).choice(idx, cap, replace=False)
        memo[("members", int(i))] = idx
    return [float(v) for v in st.lat[idx]], [float(v) for v in st.lon[idx]]


def _comp_button(patch: int, ci: int, size: int, color: str, label=None,
                 other: int = -1):
    """Component button; `other` = opposite patch of an edge view, -1 = none
    (pattern-matching ids need the same keys on every button)."""
    from dash import html

    return html.Button(
        label or f"component {ci} ({size} pts)",
        id={"type": "comp", "patch": int(patch), "ci": int(ci),
            "other": int(other)},
        style={"display": "block", "margin": "3px", "padding": "6px 10px",
               "borderLeft": f"10px solid {color}", "cursor": "pointer",
               "width": "95%", "textAlign": "left"})


# ------------------------------------------- link evidence + sheet explorer
# A link is supported when both components keep >= min_support images
# outside the other patch; otherwise it is boundary-only. A conflict is a
# patch reached at two components: monodromy if every link on the loop is a
# bijection (sheet swap), branching if a split/merge lies on it.

_LINK_CLASSES = ("boundary", "bijection", "branch")
_LINK_COLOR = {"boundary": "#bdbdbd", "bijection": "#2ca02c",
               "branch": "#ff7f0e"}
_LINK_NAME = {"boundary": "boundary-only link (unsupported)",
              "bijection": "supported bijection",
              "branch": "supported split / merge"}
_CONFLICT_COLOR = {"monodromy": "#d62728", "branching": "#ff7f0e"}
_LOOP_COLOR = "#ff00ff"
_DEPTH_SCALE = [[0.0, "#08306b"], [0.5, "#2171b5"], [1.0, "#9ecae1"]]
_OV_N = 7                 # overlay traces appended after the base map traces
_MAX_CONFLICT_ROWS = 40
_EXPLORE_MAX_DEPTH = 10
_HIDE = {"display": "none"}
_EXPLORE_CTL_STYLE = {"display": "block", "padding": "6px 8px",
                      "marginBottom": "6px", "background": "#f6f8fa",
                      "border": "1px solid #ddd", "borderRadius": "6px"}
_EXPLORE_PANEL_STYLE = {"display": "block", "border": "1px solid #ddd",
                        "borderRadius": "6px", "padding": "6px 10px",
                        "marginTop": "10px"}
_BADGE = {"borderRadius": "8px", "padding": "1px 7px", "fontSize": "11px",
          "marginLeft": "6px", "whiteSpace": "nowrap"}


def _mgraph(st):
    """The state's fibergraph.MapperGraph, built lazily if it is missing."""
    g = getattr(st, "mgraph", None)
    if g is None:
        from .fibergraph import build_mapper_graph

        g = build_mapper_graph(st.mapper, st.nerve)
        st.mgraph = g
    return g


# ------------------------------------------------------- structure breaks
# Event of a component toward an adjacent patch (fibergraph.component_events):
# continues, splits, merges, vanishes or untested; the breaks are splits,
# merges and vanishes.

_BREAK_COLOR = {"splits": "#d95f02", "merges": "#7570b3",
                "vanishes": "#e7298a"}
_BREAK_GRAY = "#9e9e9e"           # unsupported break
_BREAK_ZERO = "#cccccc"           # map edge without any break
_BREAK_SCALE = [[0.0, "#fecc5c"], [0.5, "#f03b20"], [1.0, "#800026"]]
_MAX_BREAK_ROWS = 50
_BREAKS_PANEL_STYLE = {"border": "1px solid #ddd", "borderRadius": "6px",
                       "padding": "6px 10px", "marginTop": "10px"}


def _events(st) -> dict:
    """fibergraph.component_events of the state, computed once (state memo)."""
    memo = _state_cache(st)
    ev = memo.get("events")
    if ev is None:
        from .fibergraph import component_events

        ev = component_events(_mgraph(st), st.mapper, st.nerve)
        memo["events"] = ev
    return ev


def _breaking_rows(st, supported_only: bool = True) -> list:
    """Ranked fibergraph.breaking_components of the state (memoized)."""
    key = ("breaking", bool(supported_only))
    memo = _state_cache(st)
    rows = memo.get(key)
    if rows is None:
        from .fibergraph import breaking_components

        sizes = {(int(p), c): len(a) for p, cs in st.mapper.clusters.items()
                 for c, a in enumerate(cs)}
        rows = breaking_components(_events(st), sizes, bool(supported_only))
        memo[key] = rows
    return rows


def _edge_break_counts(st) -> dict:
    """Supported break events per nerve edge (i < j), zeros included."""
    from .fibergraph import edge_breaks

    eb = edge_breaks(_events(st), supported_only=True)
    out = {}
    for i, j in st.nerve.edges():
        e = (min(int(i), int(j)), max(int(i), int(j)))
        out[e] = float(eb.get(e, 0))
    return out


def _sorted_breaks(evs) -> list:
    from .fibergraph import BREAKS

    return sorted((e for e in evs if e.kind in BREAKS),
                  key=lambda e: (BREAKS.index(e.kind), e.toward))


def _break_text(e) -> str:
    """Break label, e.g. 'splits → P15 (comps 0, 2)' or 'vanishes → P20'."""
    s = f"{e.kind} → P{e.toward}"
    if e.kind == "splits" and e.partners:
        s += " (comps " + ", ".join(str(c) for c in e.partners) + ")"
    elif e.kind == "merges" and e.partners:
        s += f" (into comp {e.partners[0]})"
    return s


def _break_tip(e) -> str:
    return (f"{e.n_overlap} of its images are clustered in P{e.toward}, "
            f"{e.covered:.0%} of them in components reaching P{e.toward}'s "
            "own territory" + ("" if e.supported else
                               " · unsupported: too few images of its own"))


def _break_row_text(row) -> str:
    """Row text, e.g. 'P12 · comp 1 (84 images): splits → P15 (comps 0, 2)'."""
    p, c = row["node"]
    return (f"P{p} · comp {c} ({row['size']} images): "
            + " · ".join(_break_text(e) for e in _sorted_breaks(row["breaks"])))


def _break_chips(evs) -> list:
    """Break events as spans: supported in bold kind color, others gray."""
    from dash import html

    out = []
    for e in _sorted_breaks(evs):
        if out:
            out.append(" · ")
        out.append(html.Span(_break_text(e), title=_break_tip(e), style=(
            {"fontWeight": "bold", "color": _BREAK_COLOR[e.kind]}
            if e.supported else {"color": _BREAK_GRAY})))
    return out


def _breaks_summary(st, supported_only: bool = True) -> str:
    from .fibergraph import BREAKS

    rows = _breaking_rows(st, supported_only)
    n = sum(len(cs) for cs in st.mapper.clusters.values())
    tot = {k: sum(r[k] for r in rows) for k in BREAKS}
    return (f"— {len(rows)} of {n} components ("
            + ("supported" if supported_only else "all") + " events: "
            + " · ".join(f"{tot[k]} {k}" for k in BREAKS) + ")"
            + (f", top {_MAX_BREAK_ROWS} listed"
               if len(rows) > _MAX_BREAK_ROWS else ""))


def _breaks_list(st, supported_only: bool = True) -> list:
    """Ranked breaking components: one select button per row plus 'explore'."""
    from dash import html

    rows = _breaking_rows(st, supported_only)
    if not rows:
        return [html.P("No component splits, merges or vanishes"
                       + (" with supported events." if supported_only
                          else "."), style={"color": "#2ca02c"})]
    out = []
    for r in rows[:_MAX_BREAK_ROWS]:
        p, c = (int(v) for v in r["node"])
        out.append(html.Div([
            html.Button(
                [html.B(f"P{p} · comp {c}"), f" ({r['size']} images): ",
                 *_break_chips(r["breaks"])],
                id={"type": "brk", "patch": p, "ci": c},
                title="show its images (and its patch's components)",
                style={"flex": "1", "textAlign": "left", "cursor": "pointer",
                       "padding": "3px 8px",
                       "borderLeft": f"8px solid {_PALETTE[c % len(_PALETTE)]}"}),
            html.Button("explore", id={"type": "brk-x", "patch": p, "ci": c},
                        title="start the sheet explorer from this component",
                        style={"fontSize": "11px", "padding": "1px 6px"}),
        ], style={"display": "flex", "gap": "6px", "marginBottom": "3px"}))
    if len(rows) > _MAX_BREAK_ROWS:
        out.append(html.Div(f"… {len(rows) - _MAX_BREAK_ROWS} more",
                            style={"color": "#888"}))
    return out


def _breaks_token(st, sup) -> str:
    """What the breaks list shows: '<state uid>:<supported only 0|1>'."""
    return (f"{_state_uid(st) if st is not None else 0}:"
            f"{int('sup' in (sup or []))}")


def _link_class(lk) -> str:
    """'boundary' (unsupported), 'bijection' or 'branch' (split/merge)."""
    if not lk.supported:
        return "boundary"
    return "bijection" if lk.kind == "bijection" else "branch"


def _link_evidence(lk) -> str:
    """Evidence text: 'here' = patch lk.i (the lower id), 'there' = lk.j."""
    return (f"shared {lk.shared} · only here {lk.excl_a} · "
            f"only there {lk.excl_b}")


def _node_ok(st, patch, ci) -> bool:
    """(patch, ci) names a fiber component of this state."""
    try:
        return 0 <= int(ci) < len(st.mapper.clusters.get(int(patch), []))
    except (TypeError, ValueError, AttributeError):
        return False


def _spec_ok(st, spec) -> bool:
    """An explorer spec (the explore-store data) belongs to this state."""
    if st is None or not isinstance(spec, dict):
        return False
    start = spec.get("start") or [None, None]
    return (spec.get("uid") == _state_uid(st)
            and _node_ok(st, start[0], start[1]))


def _clamp_depth(depth) -> int:
    try:
        d = int(depth)
    except (TypeError, ValueError):
        return 3
    return int(min(max(d, 1), _EXPLORE_MAX_DEPTH))


def _explore_spec(st, start, depth=3, supported_only=True, hl=None) -> dict:
    """The JSON spec of an exploration (what explore-store holds)."""
    return {"uid": _state_uid(st), "start": [int(start[0]), int(start[1])],
            "depth": _clamp_depth(depth), "sup": bool(supported_only),
            "hl": hl}


def _exploration(st, start, depth: int = 3, supported_only: bool = True):
    """fibergraph.explore from `start` = (patch, comp), memoized per state."""
    from .fibergraph import explore

    key = (int(start[0]), int(start[1]), _clamp_depth(depth),
           bool(supported_only))
    memo = _state_cache(st).setdefault("explorations", {})
    ex = memo.get(key)
    if ex is None:
        ex = explore(_mgraph(st), key[:2], depth=key[2],
                     supported_only=key[3])
        _cache_put(memo, key, ex, limit=16)
    return ex


def _spec_exploration(st, spec):
    return _exploration(st, spec["start"], spec["depth"], spec["sup"])


def _overlay_key(st, spec) -> str | None:
    """Overlay part of the map token ('p.c.depth.sup.hl'), None if none."""
    if not _spec_ok(st, spec):
        return None
    hl = spec.get("hl")
    return (f"{spec['start'][0]}.{spec['start'][1]}.{spec['depth']}."
            f"{int(bool(spec['sup']))}.{'-' if hl is None else int(hl)}")


def _sorted_conflicts(ex) -> list:
    """Distinct conflict loops in display order ('hl' indexes it): monodromy,
    then supported, then shorter loops first."""
    cycles = getattr(ex, "cycles", None) or ex.conflicts
    return sorted(cycles,
                  key=lambda c: (c["kind"] != "monodromy", not c["supported"],
                                 len(c["loop"]), c["patch"],
                                 tuple(c["comps"])))


def _conflict_links(ex, conflict) -> list:
    """Links of a conflict's loop: both BFS-tree paths past their fork."""
    if conflict.get("links") is not None:
        return list(conflict["links"])
    p = conflict["patch"]
    n1, n2 = (p, conflict["comps"][0]), (p, conflict["comps"][1])
    p1, p2 = ex.path(n1), ex.path(n2)
    k = 0
    while k < min(len(p1), len(p2)) and p1[k] == p2[k]:
        k += 1
    l1, l2 = ex.path_links(n1), ex.path_links(n2)
    return l1[k - 1:] + l2[k - 1:] if k else l1 + l2


def _conflict_text(conflict) -> str:
    c1, c2 = conflict["comps"]
    loop = " → ".join(str(q) for q in conflict["loop"])
    others = len(conflict.get("seen_at", [conflict["patch"]])) - 1
    also = (f" — the same loop shows at {others} other patch(es)"
            if others > 0 else "")
    return (f"{conflict['kind']} at patch {conflict['patch']}: comp {c1} / "
            f"comp {c2} around {loop}{also} ("
            + ("supported links" if conflict["supported"]
               else "includes boundary-only links") + ")")


def _explore_summary(ex, spec=None) -> str:
    """Summary line: reach, links walked, conflicts by kind."""
    n_l = len(ex.links)
    n_s = sum(1 for lk in ex.links if lk.supported)
    loops = getattr(ex, "cycles", None) or ex.conflicts
    mono = [c for c in loops if c["kind"] == "monodromy"]
    n_br = sum(1 for c in loops if c["kind"] == "branching")
    head = ""
    if spec:
        head = (f"Sheet of P{spec['start'][0]} · comp {spec['start'][1]} "
                f"(depth ≤ {spec['depth']}, "
                + ("supported links only" if spec["sup"] else "all links")
                + "): ")
    return (head + f"reached {len(ex.by_patch)} patches / {len(ex.depth)} "
            f"components · links walked: {n_s} supported / {n_l} total · "
            f"conflict loops: {len(mono)} monodromy "
            f"({sum(1 for c in mono if c['supported'])} on supported links), "
            f"{n_br} branching")


def _center(st, p) -> tuple:
    c = st.cover.centers[int(p)]
    return float(st.lat[c]), float(st.lon[c])


def _overlay_traces(st, ex, hl=None) -> list:
    """Explorer map overlay: exactly _OV_N trace dicts, appended after the base
    traces (trace 0/1 placeholders keep their index). hoverinfo 'skip' lets
    clicks and hover reach the patch markers below."""
    import plotly.graph_objects as go

    from .viz import _wrap_lon

    def segs(pairs):
        las, los = [], []
        for i, j in pairs:
            (la1, lo1), (la2, lo2) = _center(st, i), _center(st, j)
            w1, w2 = _wrap_lon(lo1, lo2)
            las += [la1, la2, None]
            los += [w1, w2, None]
        return las, los

    by_cls = {k: set() for k in _LINK_CLASSES}
    for lk in ex.links:
        by_cls[_link_class(lk)].add((min(lk.i, lk.j), max(lk.i, lk.j)))
    traces = []
    for cls in _LINK_CLASSES:
        la, lo = segs(sorted(by_cls[cls]))
        traces.append(go.Scattermap(
            lat=la, lon=lo, mode="lines", name=f"explore-{cls}",
            line=dict(color=_LINK_COLOR[cls],
                      width=3 if cls == "boundary" else 4),
            hoverinfo="skip", showlegend=False))
    confs = _sorted_conflicts(ex)
    loop = (confs[hl]["loop"] if hl is not None and 0 <= int(hl) < len(confs)
            else [])
    la, lo = segs(zip(loop[:-1], loop[1:]))
    traces.append(go.Scattermap(lat=la, lon=lo, mode="lines",
                                name="explore-loop", opacity=0.85,
                                line=dict(color=_LOOP_COLOR, width=7),
                                hoverinfo="skip", showlegend=False))
    la0, lo0 = _center(st, ex.start[0])
    traces.append(go.Scattermap(lat=[la0], lon=[lo0], mode="markers",
                                name="explore-start",
                                marker=dict(size=34, color="#000000",
                                            opacity=0.85),
                                hoverinfo="skip", showlegend=False))
    patches = sorted(ex.by_patch)
    kind = {}
    for c in ex.conflicts:
        if kind.get(c["patch"]) != "monodromy":
            kind[c["patch"]] = c["kind"]
    cen = [_center(st, p) for p in patches]
    traces.append(go.Scattermap(
        lat=[c[0] for c in cen], lon=[c[1] for c in cen], mode="markers",
        name="explore-rings",
        marker=dict(size=[26 if p in kind else 20 for p in patches],
                    color=[_CONFLICT_COLOR.get(kind.get(p), "#ffffff")
                           for p in patches]),
        hoverinfo="skip", showlegend=False))
    pdepth = [min(ex.depth[(p, c)] for c in ex.by_patch[p]) for p in patches]
    traces.append(go.Scattermap(
        lat=[c[0] for c in cen], lon=[c[1] for c in cen], mode="markers",
        name="explore-depth",
        marker=dict(size=14, color=pdepth, cmin=0,
                    cmax=max(max(pdepth, default=0), 1),
                    colorscale=_DEPTH_SCALE, showscale=True,
                    colorbar=dict(title="BFS<br>depth", x=0.99,
                                  xanchor="right", y=0.02, yanchor="bottom",
                                  len=0.4, thickness=12,
                                  bgcolor="rgba(255,255,255,0.8)")),
        hoverinfo="skip", showlegend=False))
    assert len(traces) == _OV_N
    return [t.to_plotly_json() for t in traces]


def _map_with_overlay(st, mode, spec=None) -> dict:
    """Base map plus the overlay of `spec`, as a new dict (the cached base
    stays overlay-free)."""
    base = _map_payload(st, mode)
    if not _spec_ok(st, spec):
        return base
    ex = _spec_exploration(st, spec)
    return {**base, "data": list(base["data"])
            + _overlay_traces(st, ex, spec.get("hl"))}


def _map_overlay_update(st, token, spec, mode):
    """(figure update, map token) bringing the client map to `spec`: the
    overlay is patched in place, a map of another state is resent whole."""
    import dash
    from dash import Patch

    ov = _overlay_key(st, spec)
    uid, cur_mode, cur_ov = _parse_map_token(token)
    if uid != str(_state_uid(st)):
        m = mode or "plain"
        return _map_with_overlay(st, m, spec), _map_token(st, m, ov)
    new_tok = _map_token(st, cur_mode, ov)
    if new_tok == token:
        return dash.no_update, dash.no_update
    n_base = len(_map_payload(st, cur_mode)["data"])
    p = Patch()
    if ov is None:
        for _ in range(_OV_N):
            del p["data"][n_base]
    else:
        traces = _overlay_traces(st, _spec_exploration(st, spec),
                                 spec.get("hl"))
        if cur_ov:
            for t, tr in enumerate(traces):
                p["data"][n_base + t] = tr
        else:
            p["data"].extend(traces)
    return p, new_tok


def _fg_positions(st, ex):
    """Fiber-graph layout ({node: (x, y)}, delta): patch centers (longitude
    unwrapped around the start), components stacked upward every delta."""
    cached = ex.__dict__.get("_fg_pos")
    if cached is not None and cached[0] is st.mapper:
        return cached[1], cached[2]
    patches = sorted(ex.by_patch)
    _, lo0 = _center(st, ex.start[0])
    xy = {}
    for p in patches:
        la, lo = _center(st, p)
        xy[p] = (lo0 + ((lo - lo0 + 180.0) % 360.0) - 180.0, la)
    ncomp = {p: max(len(st.mapper.clusters.get(p, [])), 1) for p in patches}
    nmax = max(ncomp.values(), default=1)
    pts = np.array([xy[p] for p in patches], float).reshape(-1, 2)
    if len(pts) > 1:
        from scipy.spatial import cKDTree

        d, _ = cKDTree(pts).query(pts, k=2)
        nn = float(np.median(d[:, 1]))
        ext = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
    else:
        nn, ext = 1.0, 1.0
    scale = max(ext, nn, 1e-3)
    if not np.isfinite(nn) or nn <= 0:
        nn = scale / 10
    delta = float(np.clip(0.6 * nn / max(nmax - 1, 1),
                          0.01 * scale, 0.15 * scale))
    pos = {(p, c): (xy[p][0], xy[p][1] + c * delta)
           for p in patches for c in range(ncomp[p])}
    ex.__dict__["_fg_pos"] = (st.mapper, pos, delta)
    return pos, delta


def _fiber_graph_figure(st, ex, hl=None, selected=None):
    """Fiber graph: each reached patch's components as a column at its
    location, walked links between them, conflicts ringed. Trace 0 is always
    the selection ring (patched in place)."""
    import plotly.graph_objects as go

    pos, delta = _fg_positions(st, ex)
    patches = sorted(ex.by_patch)
    sizes = {n: len(st.mapper.clusters[n[0]][n[1]]) for n in pos}
    fig = go.Figure()
    sx, sy = (([pos[selected][0]], [pos[selected][1]])
              if selected in pos else ([], []))
    fig.add_trace(go.Scatter(x=sx, y=sy, mode="markers", name="selected",
                             marker=dict(size=26, symbol="circle-open",
                                         color="#00bfff",
                                         line=dict(width=3, color="#00bfff")),
                             hoverinfo="skip", showlegend=False))
    xs, ys = [], []
    for p in patches:
        n = max(len(st.mapper.clusters.get(p, [])), 1)
        x0, y0 = pos[(p, 0)]
        xs += [x0, x0, None]
        ys += [y0 - 0.3 * delta, y0 + (n - 1 + 0.3) * delta, None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines",
                             name="fiber of a patch (its components)",
                             line=dict(color="#e3e3e3", width=8),
                             hoverinfo="skip"))
    for cls in _LINK_CLASSES:
        xs, ys = [], []
        for lk in ex.links:
            if _link_class(lk) == cls:
                (x1, y1), (x2, y2) = pos[(lk.i, lk.a)], pos[(lk.j, lk.b)]
                xs += [x1, x2, None]
                ys += [y1, y2, None]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines", name=_LINK_NAME[cls],
            line=dict(color=_LINK_COLOR[cls],
                      width=1.5 if cls == "boundary" else 2.5),
            hoverinfo="skip", showlegend=bool(xs)))
    confs = _sorted_conflicts(ex)
    xs, ys = [], []
    if hl is not None and 0 <= int(hl) < len(confs):
        for lk in _conflict_links(ex, confs[int(hl)]):
            (x1, y1), (x2, y2) = pos[(lk.i, lk.a)], pos[(lk.j, lk.b)]
            xs += [x1, x2, None]
            ys += [y1, y2, None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", opacity=0.55,
                             name="highlighted loop",
                             line=dict(color=_LOOP_COLOR, width=7),
                             hoverinfo="skip", showlegend=bool(xs)))

    def node_text(n, extra=""):
        return (f"P{n[0]} · comp {n[1]} ({sizes[n]} imgs){extra}"
                "<br>click: show its images")

    un = [n for n in sorted(pos) if n not in ex.depth]
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in un], y=[pos[n][1] for n in un],
        mode="markers", name="component not reached",
        marker=dict(size=9, symbol="circle-open", color="#999999",
                    line=dict(width=1.5, color="#999999")),
        customdata=[[n[0], n[1]] for n in un],
        text=[node_text(n, " · not reached") for n in un],
        hovertemplate="%{text}<extra></extra>", showlegend=bool(un)))
    ckind = {}
    for c in ex.conflicts:
        for ci in c["comps"]:
            node = (c["patch"], ci)
            if ckind.get(node) != "monodromy":
                ckind[node] = c["kind"]
    rn = sorted(ex.depth)
    dmax = max(ex.depth.values(), default=0)
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in rn], y=[pos[n][1] for n in rn],
        mode="markers", name="reached component (color = BFS depth)",
        marker=dict(size=12, color=[ex.depth[n] for n in rn], cmin=0,
                    cmax=max(dmax, 1), colorscale=_DEPTH_SCALE,
                    showscale=True,
                    colorbar=dict(title="depth", thickness=12, len=0.6),
                    line=dict(width=[3 if n in ckind else 0.5 for n in rn],
                              color=[_CONFLICT_COLOR.get(ckind.get(n),
                                                         "#ffffff")
                                     for n in rn])),
        customdata=[[n[0], n[1]] for n in rn],
        text=[node_text(n, f" · depth {ex.depth[n]}"
                        + (f" · {ckind[n]} conflict" if n in ckind else ""))
              for n in rn],
        hovertemplate="%{text}<extra></extra>"))
    for k in ("monodromy", "branching"):
        if k in ckind.values():   # legend keys for the conflict rings
            fig.add_trace(go.Scatter(
                x=[None], y=[None], mode="markers", name=f"{k} conflict",
                marker=dict(size=12, color="#ffffff",
                            line=dict(width=3, color=_CONFLICT_COLOR[k]))))
    s = ex.start
    fig.add_trace(go.Scatter(
        x=[pos[s][0]], y=[pos[s][1]], mode="markers", name="start",
        marker=dict(size=20, symbol="star", color="#ffd700",
                    line=dict(width=1.5, color="#000000")),
        customdata=[[s[0], s[1]]], text=[node_text(s, " · START")],
        hovertemplate="%{text}<extra></extra>"))
    if len(patches) <= 80:
        fig.add_trace(go.Scatter(
            x=[pos[(p, 0)][0] for p in patches],
            y=[pos[(p, 0)][1] - 0.75 * delta for p in patches],
            mode="text", text=[f"P{p}" for p in patches],
            textfont=dict(size=9, color="#777777"), hoverinfo="skip",
            showlegend=False))
    fig.update_layout(
        height=460, margin=dict(l=55, r=10, t=10, b=45),
        plot_bgcolor="white", hovermode="closest", clickmode="event",
        uirevision=f"{s[0]}.{s[1]}.{len(ex.depth)}.{len(ex.links)}",
        legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0,
                    font=dict(size=10)),
        xaxis=dict(title="longitude", gridcolor="#eeeeee", zeroline=False),
        yaxis=dict(title="latitude (components stacked upward)",
                   gridcolor="#eeeeee", zeroline=False))
    return fig


def _empty_fiber_graph() -> dict:
    return {"data": [], "layout": {"height": 460,
                                   "xaxis": {"visible": False},
                                   "yaxis": {"visible": False}}}


def _conflict_rows(ex, hl=None) -> list:
    """One row per conflict, with a button highlighting its loop."""
    from dash import html

    confs = _sorted_conflicts(ex)
    if not confs:
        return [html.P("No conflict: every reached patch was reached at a "
                       "single component — the sheet is consistent up to "
                       "this depth.", style={"color": "#2ca02c"})]
    out = [html.Div(f"{len(confs)} conflict(s) — a patch reached at two "
                    "components. monodromy: every link on the loop is a "
                    "bijection, so following the component around the loop "
                    "returns it as ANOTHER component of the same patch (a "
                    "sheet swap); branching: a split/merge on the way "
                    "(Reeb-type, not monodromy).",
                    style={"color": "#555", "marginBottom": "6px"})]
    for k, c in enumerate(confs[:_MAX_CONFLICT_ROWS]):
        on = hl is not None and int(hl) == k
        out.append(html.Div([
            html.Button("hide loop" if on else "show loop",
                        id={"type": "conflict", "k": k},
                        style={"fontSize": "11px", "padding": "1px 6px",
                               "background": _LOOP_COLOR if on else "",
                               "color": "white" if on else ""}),
            html.Span(_conflict_text(c),
                      style={"color": _CONFLICT_COLOR[c["kind"]],
                             "fontWeight": "bold" if on else "normal"})],
            style={"display": "flex", "gap": "6px", "alignItems": "center",
                   "marginBottom": "3px"}))
    if len(confs) > _MAX_CONFLICT_ROWS:
        out.append(html.Div(f"… {len(confs) - _MAX_CONFLICT_ROWS} more "
                            "(lower the depth to focus)",
                            style={"color": "#888"}))
    return out


def _explore_summary_children(ex, spec) -> list:
    from dash import html

    return [html.B(_explore_summary(ex, spec)),
            html.Div("Fiber graph: each reached patch at its location, its "
                     "components stacked upward as a column (gray bar); lines "
                     "= links walked (green supported bijection, gray "
                     "boundary-only, orange split/merge); ★ = start; ringed "
                     "dots = conflicts. Click a component to show its images.",
                     style={"color": "#666", "fontSize": "12px"})]


def _components_intro():
    from dash import html

    return html.P("Click a patch (colored) or an edge midpoint (gray) on the "
                  "map.")


def _patch_view(st, i: int) -> list:
    """Patch pane: one button per component, with link counts and breaks."""
    from dash import html

    i = int(i)
    comps = st.mapper.clusters.get(i, [])
    g = _mgraph(st)
    ev = _events(st)
    out = [html.H4(f"Patch {i} — {len(comps)} component(s)")]
    for k, arr in enumerate(comps):
        lks = g.adj.get((i, k), [])
        ns = sum(1 for lk in lks if lk.supported)
        label = (f"component {k} ({len(arr)} pts · {len(lks)} links, "
                 f"{ns} supported)")
        chips = _break_chips(ev.get((i, k), []))
        if chips:
            label = [label, html.Span(chips, style={
                "display": "block", "fontSize": "11px", "marginTop": "2px"})]
        out.append(_comp_button(i, k, len(arr), _PALETTE[k % len(_PALETTE)],
                                label))
    if comps:
        out.append(html.P("Select a component, then 'explore sheet' (above) "
                          "walks the component graph from it.",
                          style={"color": "#888", "fontSize": "12px"}))
    return out


def _edge_view(st, i: int, j: int) -> list:
    """Edge pane: one row per link with its evidence and badges, then the
    unlinked components; one button per component (pattern ids are unique)."""
    from dash import html

    i, j = sorted((int(i), int(j)))
    g = _mgraph(st)
    links = sorted(g.edges.get((i, j), []), key=lambda lk: (lk.a, lk.b))
    summ = g.edge_summary(i, j)
    matching, viol, kind = st.mapper._match_edge(i, j)
    ci = st.mapper.clusters.get(i, [])
    cj = st.mapper.clusters.get(j, [])
    inv = {b: a for a, b in matching.items()}
    rows = [
        html.H4(f"Edge {i} – {j}  "
                f"({'T1b ' + kind if viol else 'covering ok'}, "
                f"Jaccard {st.mapper.pi0_jaccard(i, j):.2f}, "
                f"∩/min {st.mapper.pi0_overlap_coeff(i, j):.2f}, "
                f"{_edge_overlap_count(st, i, j)} images in overlap, "
                f"supported links {summ['supported']}/{summ['links']})"),
        html.P(f"One row per link (two components sharing images). 'only "
               f"here' = images of the P{i} component outside patch {j}, "
               f"'only there' = images of the P{j} component outside patch "
               f"{i}. A link is supported when both sides have ≥ "
               f"{g.min_support} such images; otherwise it rests on the "
               "shared boundary band only (boundary-only: largely the SAME "
               "images clustered twice).",
               style={"color": "#666", "fontSize": "12px",
                      "marginTop": "0"})]
    shown = set()

    def comp(patch, c, other, color, arrs):
        label = f"P{patch} · comp {c} ({len(arrs[c])} pts)"
        if (patch, c) in shown:     # one button per component (unique ids)
            return html.Div(label + "  ↑", title="same component as above",
                            style={"margin": "3px", "padding": "6px 10px",
                                   "borderLeft": f"10px solid {color}",
                                   "color": "#777", "background": "#f4f4f4",
                                   "width": "95%", "boxSizing": "border-box"})
        shown.add((patch, c))
        return _comp_button(patch, c, len(arrs[c]), color, label, other=other)

    tip = (f"only here: images of P{i}'s component outside patch {j}; only "
           f"there: images of P{j}'s component outside patch {i}")
    for lk in links:
        ca = _PALETTE[lk.a % len(_PALETTE)]
        cb = (_PALETTE[inv[lk.b] % len(_PALETTE)] if lk.b in inv
              else "#999999")
        badges = [html.Span(lk.kind, style={
            **_BADGE, "background": ("#e8f5e9" if lk.kind == "bijection"
                                     else "#fff3e0"),
            "color": "#2e7d32" if lk.kind == "bijection" else "#b35900"})]
        if matching.get(lk.a) == lk.b:
            badges.append(html.Span("T1b-matched", style={
                **_BADGE, "background": "#eef", "color": "#336"}))
        if not lk.supported:
            badges.append(html.Span("boundary-only", title=(
                f"fewer than {g.min_support} images of at least one side lie "
                "outside the other patch: the link rests on the shared "
                "boundary band only"), style={
                **_BADGE, "background": "#ffd8a8", "color": "#a33a00",
                "fontWeight": "bold"}))
        rows.append(html.Div([
            html.Div([html.Div(comp(i, lk.a, j, ca, ci), style={"flex": "1"}),
                      html.Div(comp(j, lk.b, i, cb, cj), style={"flex": "1"})],
                     style={"display": "flex", "gap": "8px"}),
            html.Div([html.Span(_link_evidence(lk), title=tip)] + badges,
                     style={"fontSize": "12px", "color": "#444",
                            "margin": "0 0 8px 16px"})]))
    linked_a = {lk.a for lk in links}
    linked_b = {lk.b for lk in links}
    none = html.Span("— no shared images", style={"color": "#999"})
    for a in range(len(ci)):
        if a not in linked_a:
            rows.append(html.Div(
                [html.Div(comp(i, a, j, _PALETTE[a % len(_PALETTE)], ci),
                          style={"flex": "1"}),
                 html.Div(none, style={"flex": "1"})],
                style={"display": "flex", "gap": "8px"}))
    for b in range(len(cj)):
        if b not in linked_b:
            rows.append(html.Div(
                [html.Div(none, style={"flex": "1"}),
                 html.Div(comp(j, b, i, "#999999", cj), style={"flex": "1"})],
                style={"display": "flex", "gap": "8px"}))
    return rows


def _demote_edge_touching(det: dict):
    """Demote a plateau touching a manual window's edge to best-effort.

    Such a candidate is right-censored. Returns (det, demoted)."""
    if det.get("best") is not None and any(det["touches_edge"].values()):
        det = dict(det)
        det["best"] = None
        det["best_cell"] = None
        det["robust"] = False
        return det, True
    return det, False


def _overlap_flags(st: InspectorState, arr, other: int) -> np.ndarray:
    """Mask of the `arr` members also in patch `other` (bound-checked: `other
    in patches` would compare arrays elementwise)."""
    if 0 <= int(other) < len(st.cover.patches):
        return np.isin(arr, st.cover.patches[int(other)])
    return np.zeros(len(arr), dtype=bool)


def _placeholder_map():
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_annotation(text="No visualization loaded — set parameters in the "
                            "Parameters tab and press Load.",
                       xref="paper", yref="paper", x=0.5, y=0.5,
                       showarrow=False, font=dict(size=14, color="#888"))
    fig.update_layout(height=560, xaxis=dict(visible=False),
                      yaxis=dict(visible=False))
    return fig


def _viz_components(st: InspectorState | None):
    """The Fibers Visualization tab contents (works before any state exists)."""
    from dash import dcc, html

    return [
        html.Div(id="viz-header", children=_viz_header(st)),
        dcc.RadioItems(
            id="mapmode", options=_mapmode_options(st),
            value="plain", inline=True,
            style={"marginBottom": "6px"},
            inputStyle={"marginLeft": "14px", "marginRight": "4px"}),
        html.Div([
            html.Div([dcc.Graph(id="map", figure=(_map_payload(st) if st
                                                  else _placeholder_map()))],
                     style={"flex": "3", "minWidth": "480px"}),
            html.Div([
                # sheet explorer controls: shown once a component is selected
                html.Div(id="explore-ctl", style=_HIDE, children=[
                    html.Div([html.B("Sheet explorer"), html.Span(
                        id="explore-from", style={"marginLeft": "6px"})]),
                    html.Div([
                        html.Span("depth", title=(
                            "maximum number of links walked from the selected "
                            f"component (1-{_EXPLORE_MAX_DEPTH})")),
                        dcc.Input(id="explore-depth", type="number", min=1,
                                  max=_EXPLORE_MAX_DEPTH, step=1, value=3,
                                  style={"width": "56px"}),
                        html.Div(dcc.Checklist(
                            id="explore-sup",
                            options=[{"label": "supported links only",
                                      "value": "sup"}],
                            value=["sup"], inline=True,
                            inputStyle={"marginRight": "4px"}),
                            title=("walk only links whose two components "
                                   "both keep enough images OUTSIDE the "
                                   "other patch — a boundary-only link can "
                                   "be the same images clustered twice")),
                        html.Button("explore sheet", id="explore-btn",
                                    title=("breadth-first walk of the Mapper "
                                           "component graph from the selected "
                                           "component; a patch reached at two "
                                           "components is a conflict: "
                                           "monodromy (bijective loop: sheet "
                                           "swap) or branching (split/merge "
                                           "on the way)")),
                        html.Button("clear", id="explore-clear",
                                    title="remove the exploration overlay"),
                    ], style={"display": "flex", "gap": "8px",
                              "alignItems": "center", "flexWrap": "wrap",
                              "marginTop": "4px"}),
                ]),
                html.Div(id="components", children=_components_intro(),
                         style={"padding": "8px", "overflowY": "auto",
                                "maxHeight": "560px"}),
            ], style={"flex": "2", "minWidth": "0"}),
        ], style={"display": "flex", "gap": "10px"}),
        # ranked structure-breaking components (collapsible)
        html.Details(id="breaks-panel", open=True, style=_BREAKS_PANEL_STYLE,
                     children=[
            html.Summary([html.B("Structure-breaking components"),
                          html.Span(id="breaks-summary",
                                    style={"marginLeft": "6px",
                                           "color": "#555"})],
                         style={"cursor": "pointer", "fontSize": "13px"}),
            html.Div([
                dcc.Checklist(id="breaks-sup",
                              options=[{"label": "supported breaks only",
                                        "value": "sup"}],
                              value=["sup"], inline=True,
                              inputStyle={"marginRight": "4px"}),
                html.Span("toward an adjacent patch, a component splits (≥ 2 "
                          "components there), merges (its component there "
                          "also absorbs another one of its patch) or "
                          "vanishes (does not continue past the boundary). "
                          "Supported = it has enough images of its own. "
                          "Click a row to show its images.",
                          style={"color": "#666", "fontSize": "12px"}),
            ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap",
                      "alignItems": "center", "margin": "4px 0"}),
            html.Div(id="breaks-list",
                     style={"maxHeight": "260px", "overflowY": "auto",
                            "fontSize": "12px"}),
        ]),
        # sheet explorer results: summary, fiber graph, conflicts
        html.Div(id="explore-panel", style=_HIDE, children=[
            html.Div(id="explore-summary",
                     style={"fontSize": "13px", "margin": "4px 0 6px"}),
            html.Div([
                html.Div(dcc.Graph(id="fibergraph",
                                   figure=_empty_fiber_graph(),
                                   config={"displaylogo": False}),
                         style={"flex": "3", "minWidth": "420px"}),
                html.Div(id="explore-conflicts",
                         style={"flex": "2", "maxHeight": "460px",
                                "overflowY": "auto", "fontSize": "12px"}),
            ], style={"display": "flex", "gap": "10px"}),
        ]),
        html.Div(id="gallery", style={"display": "flex", "flexWrap": "wrap",
                                      "gap": "6px", "marginTop": "10px"}),
        html.Div([html.Button("◀ prev", id="prev"), html.Span(id="pageinfo"),
                  html.Button("next ▶", id="next"),
                  dcc.Checklist(id="hide-overlap",
                                options=[{"label": "hide overlap images",
                                          "value": "hide"}],
                                value=[], inline=True,
                                inputStyle={"marginRight": "4px"})],
                 style={"marginTop": "6px", "display": "flex", "gap": "12px",
                        "alignItems": "center"}),
        dcc.Store(id="sel_comp"), dcc.Store(id="page", data=0),
        # what the map currently shows ('<state uid>:<mode>[|<overlay>]'):
        # the map is only (re)sent / patched when this differs
        dcc.Store(id="map-token", data=_map_token(st, "plain")),
        # the sheet exploration shown ({uid, start, depth, sup, hl} | None)
        dcc.Store(id="explore-store"),
        # what the breaks list shows (_breaks_token)
        dcc.Store(id="breaks-token"),
        # Voronoi hover requests from assets/map_frontier.js
        dcc.Store(id="hover-req"),
        # zoom overlay: click a thumbnail to enlarge, click anywhere to close
        html.Div(id="zoom-wrap", n_clicks=0, style={"display": "none"}),
    ]


def _img_url(app, kind: str, key: str, token: str) -> str:
    from urllib.parse import quote

    return (app.get_relative_path(f"/{kind}/{quote(str(key), safe='')}")
            + f"?v={token}")


def _register_image_routes(app, get_store):
    """Serve GET <prefix>thumb/<key> and <prefix>full/<key> from the store.

    Unknown keys get a 404; responses are immutable (URLs carry the token)."""
    from flask import Response, abort

    prefix = app.config.routes_pathname_prefix or "/"

    def send(data, mime):
        resp = Response(data, mimetype=mime)
        resp.headers["Cache-Control"] = (f"public, max-age={_IMG_MAX_AGE}, "
                                         "immutable")
        return resp

    def thumb(key):
        store = get_store()
        if store is None or key not in store.member_of:
            abort(404)
        try:
            data = store.thumbnail_bytes(key)
        except Exception:  # corrupt member: one broken thumbnail, not a 500
            data = None
        if data is None:
            abort(404)
        return send(data, "image/jpeg")

    def full(key):
        store = get_store()
        if store is None or key not in store.member_of:
            abort(404)
        try:
            res = store.full_image(key)
        except Exception:
            res = None
        if res is None:
            abort(404)
        return send(*res)

    app.server.add_url_rule(f"{prefix}thumb/<path:key>", "tagada_thumb", thumb)
    app.server.add_url_rule(f"{prefix}full/<path:key>", "tagada_full", full)


def _register_viz_callbacks(app, get_st, get_store):
    """Viz-tab callbacks reading state through `get_st()` at request time, so
    the shell can rebuild the state without recreating the app."""
    import dash
    from dash import (ALL, ClientsideFunction, Input, Output, Patch, State,
                      ctx, html)

    _register_image_routes(app, get_store)

    @app.callback(Output("map", "figure"),
                  Output("viz-header", "children", allow_duplicate=True),
                  Output("mapmode", "options"),
                  Output("map-token", "data"),
                  Output("explore-store", "data", allow_duplicate=True),
                  Input("mapmode", "value"), State("map-token", "data"),
                  State("explore-store", "data"),
                  prevent_initial_call="initial_duplicate")
    def on_mode(mode, token, spec):
        # also fires when the tab mounts (dcc.Tabs mounts lazily): resend only
        # when the state, mode or overlay differ from what the map shows
        nu = dash.no_update
        st = get_st()
        ok = _spec_ok(st, spec)
        drop = None if (spec is not None and not ok) else nu  # stale spec
        tok = _map_token(st, mode, _overlay_key(st, spec) if ok else None)
        if tok == token:
            return nu, nu, nu, nu, drop
        if st is None:
            return (*_map_outputs(None, mode), tok, drop)
        return (_map_with_overlay(st, mode or "plain", spec if ok else None),
                _viz_header(st), _mapmode_options(st), tok, drop)

    @app.callback(Output("components", "children"), Input("map", "clickData"))
    def on_map_click(click):
        st = get_st()
        if not click or st is None:
            return dash.no_update
        cd = click["points"][0].get("customdata")
        if not cd:
            return dash.no_update
        if cd[0] == "patch":
            return _patch_view(st, int(cd[1]))
        if cd[0] == "edge":
            return _edge_view(st, int(cd[1]), int(cd[2]))
        return dash.no_update

    @app.callback(Output("sel_comp", "data"), Output("page", "data"),
                  Input({"type": "comp", "patch": ALL, "ci": ALL,
                         "other": ALL}, "n_clicks"),
                  Input({"type": "brk", "patch": ALL, "ci": ALL}, "n_clicks"),
                  Input({"type": "brk-x", "patch": ALL, "ci": ALL},
                        "n_clicks"),
                  Input("prev", "n_clicks"), Input("next", "n_clicks"),
                  Input("fibergraph", "clickData"),
                  State("sel_comp", "data"), State("page", "data"),
                  prevent_initial_call=True)
    def on_select(comp_clicks, _brk, _brk_x, prev, nxt, fg_click, sel, page):
        trig = ctx.triggered_id
        if isinstance(trig, dict) and trig.get("type") in ("brk", "brk-x"):
            # breaks-list row; 'explore' also asks on_explore_spec to start
            # from it (the click count as nonce)
            val = ctx.triggered[0].get("value") if ctx.triggered else None
            st = get_st()
            if not val or st is None or not _node_ok(st, trig["patch"],
                                                     trig["ci"]):
                return dash.no_update, dash.no_update
            out = {"patch": int(trig["patch"]), "ci": int(trig["ci"]),
                   "other": -1}
            if trig["type"] == "brk-x":
                out["explore"] = int(val)
            return out, 0
        if trig == "prev":
            return sel, max(0, (page or 0) - 1)
        if trig == "next":
            return sel, (page or 0) + 1
        if trig == "fibergraph":
            # fiber-graph dot: same as its patch-view button (no edge context)
            pts = (fg_click or {}).get("points") or [{}]
            cd = pts[0].get("customdata")
            st = get_st()
            if (st is not None and isinstance(cd, (list, tuple))
                    and len(cd) >= 2 and _node_ok(st, cd[0], cd[1])):
                return {"patch": int(cd[0]), "ci": int(cd[1]), "other": -1}, 0
            return dash.no_update, dash.no_update
        if isinstance(trig, dict) and any(c for c in comp_clicks if c):
            return {"patch": trig["patch"], "ci": trig["ci"],
                    "other": trig.get("other", -1)}, 0
        return dash.no_update, dash.no_update

    @app.callback(Output("explore-store", "data"),
                  Output("explore-ctl", "style"),
                  Output("explore-from", "children"),
                  Input("explore-btn", "n_clicks"),
                  Input("explore-clear", "n_clicks"),
                  Input({"type": "conflict", "k": ALL}, "n_clicks"),
                  Input("sel_comp", "data"),
                  State("explore-depth", "value"), State("explore-sup", "value"),
                  State("explore-store", "data"), prevent_initial_call=True)
    def on_explore_spec(_btn, _clear, _conf, sel, depth, sup, spec):
        """Set explore-store from the controls; the exploration is dropped by
        'clear' or when the selection leaves the explored region."""
        nu = dash.no_update
        st = get_st()
        trig = ctx.triggered_id
        has_sel = (st is not None and isinstance(sel, dict)
                   and _node_ok(st, sel.get("patch"), sel.get("ci")))
        ctl = _EXPLORE_CTL_STYLE if has_sel else _HIDE
        label = (f"from P{int(sel['patch'])} · comp {int(sel['ci'])} "
                 f"({len(st.mapper.clusters[int(sel['patch'])][int(sel['ci'])])}"
                 " images)" if has_sel else "")
        ok = _spec_ok(st, spec)
        if trig == "explore-btn":
            if not has_sel:
                return nu, ctl, label
            return (_explore_spec(st, (sel["patch"], sel["ci"]), depth,
                                  "sup" in (sup or [])), ctl, label)
        if trig == "explore-clear":
            return None, ctl, label
        if isinstance(trig, dict) and trig.get("type") == "conflict":
            # re-rendered conflict buttons "fire" with no click: ignore
            if not ctx.triggered or not ctx.triggered[0].get("value") or not ok:
                return nu, nu, nu
            k = int(trig["k"])
            return dict(spec, hl=None if spec.get("hl") == k else k), nu, nu
        # the selection changed
        if has_sel and sel.get("explore"):   # 'explore' on a breaks row
            return (_explore_spec(st, (sel["patch"], sel["ci"]), depth,
                                  "sup" in (sup or [])), ctl, label)
        if spec is not None and not ok:
            return None, ctl, label
        if ok and has_sel:
            ex = _spec_exploration(st, spec)
            if int(sel["patch"]) not in ex.by_patch:
                return None, ctl, label
        return nu, ctl, label

    @app.callback(Output("map", "figure", allow_duplicate=True),
                  Output("map-token", "data", allow_duplicate=True),
                  Output("explore-panel", "style"),
                  Output("explore-summary", "children"),
                  Output("explore-conflicts", "children"),
                  Output("fibergraph", "figure"),
                  Input("explore-store", "data"),
                  State("map-token", "data"), State("mapmode", "value"),
                  State("sel_comp", "data"), prevent_initial_call=True)
    def on_explore_render(spec, token, mode, sel):
        """Draw or remove the exploration (map overlay, summary, conflicts,
        fiber graph)."""
        nu = dash.no_update
        st = get_st()
        if st is None:
            return nu, nu, _HIDE, nu, nu, nu
        ok = _spec_ok(st, spec)
        fig, tok = _map_overlay_update(st, token, spec if ok else None, mode)
        if not ok:
            return fig, tok, _HIDE, [], [], _empty_fiber_graph()
        ex = _spec_exploration(st, spec)
        selected = ((int(sel["patch"]), int(sel["ci"]))
                    if isinstance(sel, dict)
                    and _node_ok(st, sel.get("patch"), sel.get("ci")) else None)
        return (fig, tok, _EXPLORE_PANEL_STYLE,
                _explore_summary_children(ex, spec),
                _conflict_rows(ex, spec.get("hl")),
                _fiber_graph_figure(st, ex, spec.get("hl"), selected))

    @app.callback(Output("fibergraph", "figure", allow_duplicate=True),
                  Input("sel_comp", "data"), State("explore-store", "data"),
                  prevent_initial_call=True)
    def on_fiber_graph_selection(sel, spec):
        """Move the fiber graph's selection ring (trace 0) in place."""
        st = get_st()
        if not _spec_ok(st, spec):
            return dash.no_update
        pos, _ = _fg_positions(st, _spec_exploration(st, spec))
        node = ((int(sel["patch"]), int(sel["ci"]))
                if isinstance(sel, dict) and _node_ok(st, sel.get("patch"),
                                                      sel.get("ci")) else None)
        p = Patch()
        p["data"][0]["x"] = [pos[node][0]] if node in pos else []
        p["data"][0]["y"] = [pos[node][1]] if node in pos else []
        return p

    @app.callback(Output("breaks-list", "children"),
                  Output("breaks-summary", "children"),
                  Output("breaks-token", "data"),
                  Input("map-token", "data"), Input("breaks-sup", "value"),
                  State("breaks-token", "data"))
    def on_breaks(_map_tok, sup, shown):
        """Rebuild the breaks list when the state or the filter changed."""
        nu = dash.no_update
        st = get_st()
        tok = _breaks_token(st, sup)
        if tok == shown:
            return nu, nu, nu
        if st is None:
            return ([html.P("Load a visualization first.",
                            style={"color": "#888"})], "", tok)
        so = "sup" in (sup or [])
        return _breaks_list(st, so), _breaks_summary(st, so), tok

    @app.callback(Output("components", "children", allow_duplicate=True),
                  Input({"type": "brk", "patch": ALL, "ci": ALL}, "n_clicks"),
                  Input({"type": "brk-x", "patch": ALL, "ci": ALL},
                        "n_clicks"),
                  prevent_initial_call=True)
    def on_break_patch(_brk, _brk_x):
        """A breaks-list row also shows its patch's components."""
        trig = ctx.triggered_id
        st = get_st()
        if (not isinstance(trig, dict) or not ctx.triggered
                or not ctx.triggered[0].get("value") or st is None
                or not _node_ok(st, trig["patch"], trig["ci"])):
            return dash.no_update
        return _patch_view(st, int(trig["patch"]))

    @app.callback(Output("gallery", "children"), Output("pageinfo", "children"),
                  Input("sel_comp", "data"), Input("page", "data"),
                  Input("hide-overlap", "value"))
    def gallery(sel, page, hide_ov):
        st, store = get_st(), get_store()
        if not sel or st is None or store is None:
            return [], ""
        if not _node_ok(st, sel.get("patch"), sel.get("ci")):
            return [], ""   # a selection made on a previous state
        arr = st.mapper.clusters[sel["patch"]][sel["ci"]]
        other = int(sel.get("other", -1))
        in_ov = _overlap_flags(st, arr, other)
        n_ov_comp = int(in_ov.sum())
        if hide_ov and other >= 0:
            keep = ~in_ov
            arr, in_ov = arr[keep], in_ov[keep]
        keys = [str(k) for k in st.keys[arr]]
        page = min(page or 0, max(0, (len(keys) - 1) // PAGE))
        lo = page * PAGE
        imgs = []
        for k, ov, gi in zip(keys[lo:lo + PAGE], in_ov[lo:lo + PAGE],
                             arr[lo:lo + PAGE]):
            if k not in store.member_of:
                continue
            # edge context: orange border = image inside the overlap, blue =
            # outside it
            style = {"width": "160px", "borderRadius": "4px",
                     "cursor": "zoom-in"}
            if other >= 0:
                style["border"] = ("3px solid #ff9900" if ov
                                   else "3px solid #00bfff")
            imgs.append(html.Div([
                # cacheable URL, not base64; assets/gallery_hover.js lazy-loads
                # data-src and shows data-lat/lon on the map while hovered
                html.Img(id={"type": "pic", "key": k}, n_clicks=0,
                         style=style,
                         **{"data-src": _img_url(app, "thumb", k, store.token),
                            "data-lat": f"{float(st.lat[gi]):.6f}",
                            "data-lon": f"{float(st.lon[gi]):.6f}"}),
                html.Div(k + (" · overlap" if other >= 0 and ov else ""),
                         style={"fontSize": "10px", "color": "#666",
                                "maxWidth": "160px", "overflow": "hidden"})]))
        info = (f"patch {sel['patch']} · component {sel['ci']} — "
                f"{len(keys)} images"
                + (f" shown ({n_ov_comp} in the ∩ with P{other}"
                   + (", hidden)" if hide_ov else ")")
                   if other >= 0 else "")
                + f", page {page + 1}/{max(1, -(-len(keys) // PAGE))}")
        return imgs, info

    # hover frontier: ball covers are drawn entirely in the browser
    # (assets/map_frontier.js); only Voronoi cells ask the server
    app.clientside_callback(
        ClientsideFunction(namespace="tagada", function_name="hoverFrontier"),
        Output("hover-req", "data"), Input("map", "hoverData"),
        prevent_initial_call=True)

    @app.callback(Output("map", "figure", allow_duplicate=True),
                  Input("hover-req", "data"), prevent_initial_call=True)
    def on_hover(req):
        """Fill trace 0 with the hovered patch's frontier (Voronoi: member
        points); {"patch": None} clears it."""
        st = get_st()
        if st is None or not isinstance(req, dict):
            return dash.no_update
        p = Patch()
        i = req.get("patch")
        if i is None or not 0 <= int(i) < len(st.cover.patches):
            p["data"][0]["lat"] = []
            p["data"][0]["lon"] = []
            return p
        i = int(i)
        if getattr(st.cover, "kind", "ball") == "ball":
            # normally drawn by the browser; a ball is a geodesic circle
            c = st.cover.centers[i]
            la, lo = _geo_circle(float(st.lat[c]), float(st.lon[c]),
                                 st.gain * st.rho)
            p["data"][0]["mode"] = "lines"
        else:
            la, lo = _patch_member_points(st, i)
            p["data"][0]["mode"] = "markers"
            p["data"][0]["marker"] = {"size": 5, "color": "#222222",
                                      "opacity": 0.45}
        p["data"][0]["lat"] = la
        p["data"][0]["lon"] = lo
        return p

    @app.callback(Output("zoom-wrap", "children"), Output("zoom-wrap", "style"),
                  Input({"type": "pic", "key": ALL}, "n_clicks"),
                  Input("zoom-wrap", "n_clicks"),
                  prevent_initial_call=True)
    def zoom(pic_clicks, wrap_clicks):
        hidden = ([], {"display": "none"})
        trig = ctx.triggered_id
        store = get_store()
        if trig == "zoom-wrap" or store is None:
            return hidden
        if not isinstance(trig, dict) or not any(c for c in (pic_clicks or [])
                                                 if c):
            return dash.no_update, dash.no_update
        key = trig["key"]
        if key not in store.member_of:
            return hidden
        return ([html.Img(src=_img_url(app, "full", key, store.token),
                          style={"maxWidth": "92vw", "maxHeight": "88vh",
                                 "borderRadius": "6px"}),
                 html.Div(key, style={"color": "#eee", "marginTop": "6px"})],
                {"display": "flex", "flexDirection": "column",
                 "alignItems": "center", "justifyContent": "center",
                 "position": "fixed", "inset": "0", "zIndex": "1000",
                 "background": "rgba(0,0,0,0.82)", "cursor": "zoom-out"})


def create_app(st: InspectorState, store: ImageStore):
    """Single-state app: the Fibers Visualization tab for a prebuilt state."""
    import dash
    from dash import html

    app = dash.Dash(__name__, title=f"tagada inspector — {st.rep_name}")
    app.layout = html.Div(
        [html.H3(f"Fiber inspector — {st.rep_name} "
                 f"(ρ={st.rho:.3g}, ε={st.eps:.3g})")] + _viz_components(st),
        style={"fontFamily": "system-ui, sans-serif", "margin": "12px"})
    _register_viz_callbacks(app, lambda: st, lambda: store)
    return app


# ---------------------------------------------------------------- shell app

SESSION_ENV = "TAGADA_SESSION_DIR"
_SESSION_EXT = ".tgsession"
_SESSION_FORMAT = ("tagada-inspector-session", 1)
_AUTOSAVE = "autosave"
_AUTOSAVE_AFTER = {"plateau search", "manual grid update", "load visualization"}


def session_dir() -> Path:
    """Where inspector sessions are saved: $TAGADA_SESSION_DIR, else
    $TAGADA_CACHE_DIR/sessions, else ~/.tagada/sessions (created if needed)."""
    import os

    from .io import CACHE_ENV

    if os.environ.get(SESSION_ENV):
        d = Path(os.environ[SESSION_ENV])
    elif os.environ.get(CACHE_ENV):
        d = Path(os.environ[CACHE_ENV]) / "sessions"
    else:
        d = Path.home() / ".tagada" / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_sessions() -> list:
    """Saved session names, most recently saved first."""
    files = sorted(session_dir().glob("*" + _SESSION_EXT),
                   key=lambda f: f.stat().st_mtime, reverse=True)
    return [f.stem for f in files]


def session_path(name_or_path) -> Path:
    """A session name -> its file in `session_dir()`; an existing path (or a
    *.tgsession path) is used as is."""
    raw = Path(str(name_or_path))
    if raw.suffix == _SESSION_EXT or raw.exists():
        return raw
    safe = "".join(c if (c.isalnum() or c in "-_.") else "_"
                   for c in str(name_or_path)).strip("._") or "session"
    return session_dir() / (safe + _SESSION_EXT)


def read_session(name_or_path) -> dict:
    """Load a saved session payload, checking its format version."""
    import joblib

    path = session_path(name_or_path)
    payload = joblib.load(path)
    fmt = tuple(payload.get("format", ())) if isinstance(payload, dict) else ()
    if fmt[:1] != _SESSION_FORMAT[:1]:
        raise ValueError(f"{path} is not a tagada inspector session")
    if fmt[1] > _SESSION_FORMAT[1]:
        raise ValueError(f"{path} was written by a newer tagada "
                         f"(format v{fmt[1]} > v{_SESSION_FORMAT[1]})")
    return payload


def _strip_state(st):
    """Copy of a state without its process-local uid and memo (a restored uid
    could collide with a live state's)."""
    import copy

    if st is None:
        return None
    out = copy.copy(st)
    d = dict(st.__dict__)
    d.pop("_uid", None)
    d.pop("_cache", None)
    out.__dict__ = d
    return out


def _norm_gain(gain):
    """Collar input -> float, or None (empty = the cover's default)."""
    if gain in (None, ""):
        return None
    return float(gain)


def _session_gain(payload):
    """Collar of a saved session: "collar", else the load's or the search's
    gain; None = the cover's default."""
    if "collar" in payload:
        return payload["collar"]
    lp = payload.get("load_params") or {}
    if lp.get("gain") is not None:
        return lp["gain"]
    sctx = (payload.get("search") or {}).get("sctx") or {}
    return sctx.get("gain")


def _check_gain(gain):
    if gain is not None and not gain > 1.0:
        raise ValueError(f"collar gain must be > 1 (got {gain:g}; empty = "
                         "the cover's default: Voronoi 1.5, ball 2.0)")


_GAIN_TIP = ("collar (gain); empty = the cover's default (Voronoi 1.5, ball "
             "2.0; a ball's radius is gain·rho). Voronoi collar = "
             "(gain-1)·rho. Thicker collars share more images with "
             "neighbours (weaker link evidence); thinner collars leave fewer "
             "adjacent patches with enough shared images (sparser nerve) "
             "— compensate with a larger k.")


class AppSession:
    """Server-side state of the shell app (single local user).

    Long jobs run in a worker thread; `status["version"]` bumps when displayed
    data change. Callbacks read fields via `snapshot()`, a consistent copy
    taken under the lock (Flask serves requests from several threads)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.status = {"busy": False, "msg": "ready", "error": None,
                       "version": 0}
        self.shards = None
        self.metric = "cosine"
        self.rep = None
        self.pc = None
        self.lat = self.lon = None
        self.store: ImageStore | None = None
        self.l1w = None
        self.l1w_key = None
        self.hist = None            # plateau passes (fiber.plateau_search style)
        self.scan = self.det = None
        self.mode = None            # "auto" | "manual" search that produced hist
        self.loaded = None          # (rho, eps) of the current visualization
        self.state: InspectorState | None = None
        self.selected_cells: set = set()   # manual-plateau cell toggles
        self.pending_ext: set = set()      # {"eps_low","eps_high","rho_low","rho_high"}
        # (n, rho, eps) to push into the inputs: versioned, re-sent until the
        # client reports n as seen (never cleared on read)
        self.autofill = None
        self._autofill_n = 0
        self.grid_serial = 0        # bumps when hist/scan/det/mode/loaded change
        self.hist_serial = 0        # bumps when a NEW history replaces the old one
        self._sel_touched: set = set()  # cells toggled since the last full grid
        self._grid_cache: dict = {}     # rendered grid figure dicts
        self._prov = None           # (pc, (dA, dB)): providers of the dataset
        self._quant = None          # (pc, (n, seed), (offA, offB))
        self._drift = None          # (pc, base-drift slope)
        self.l2_cache: dict = {}    # build_state memo (covers, diagrams), per dataset
        self._sctx = None           # last search context (jobs, mps, eps_floor)
        self.dataset_spec = None    # load_webdataset recipe (sessions)
        self.load_params = None     # build parameters of the current state
        self.collar = None          # latest search/load gain (None = default)

    def snapshot(self):
        """Consistent read-only view of the session fields callbacks use."""
        from types import SimpleNamespace

        with self.lock:
            return SimpleNamespace(
                status=dict(self.status),
                hist=list(self.hist) if self.hist is not None else None,
                scan=self.scan, det=self.det, mode=self.mode,
                loaded=self.loaded, state=self.state, pc=self.pc,
                selected=frozenset(self.selected_cells),
                pending=frozenset(self.pending_ext), autofill=self.autofill,
                grid_serial=self.grid_serial, hist_serial=self.hist_serial)

    @staticmethod
    def _fmt_status(st: dict) -> str:
        return st["msg"] + (f"  |  ERROR: {st['error']}" if st["error"] else "")

    def status_text(self) -> str:
        with self.lock:
            st = dict(self.status)
        return self._fmt_status(st)

    def set_status(self, msg=None, busy=None, error=None, bump=False):
        """Update the status; an `error` stays shown until `_run` clears it."""
        with self.lock:
            if msg is not None:
                self.status["msg"] = msg
            if busy is not None:
                self.status["busy"] = busy
            if error is not None:
                self.status["error"] = error
            if bump:
                self.status["version"] += 1

    def _set_autofill(self, rho, eps):
        """Queue (rho, eps) for the inputs; the caller holds the lock."""
        self._autofill_n += 1
        self.autofill = (self._autofill_n, float(rho), float(eps))

    def _run(self, label, fn):
        with self.lock:
            if self.status["busy"]:
                return False
            self.status.update(busy=True, msg=label, error=None)

        def wrap():
            try:
                fn()
                if label in _AUTOSAVE_AFTER:
                    try:  # never let a save failure fail the job
                        self.save_session(_AUTOSAVE)
                    except Exception as e:  # pragma: no cover
                        print(f"[tagada] autosave failed: {e}")
                self.set_status(msg="done: " + label, busy=False, bump=True)
            except Exception as e:  # surface in the UI, keep the app alive
                import traceback

                traceback.print_exc()
                self.set_status(msg="failed: " + label, busy=False,
                                error=f"{type(e).__name__}: {e}", bump=True)

        threading.Thread(target=wrap, daemon=True).start()
        return True

    # -- providers / grids ---------------------------------------------------
    def _providers(self):
        """(dA, dB) of the loaded dataset, built once, shared by all jobs."""
        with self.lock:
            pc, lat, lon, cached = self.pc, self.lat, self.lon, self._prov
        if cached is not None and cached[0] is pc:
            return cached[1]
        prov = _default_providers(pc, lat, lon)
        with self.lock:
            if self.pc is pc:
                self._prov = (pc, prov)
        return prov

    def _base_drift(self) -> float:
        """fiber.base_drift(dA, dB), computed once per dataset (independent of
        rho/eps) and passed to every scan as `delta_B`."""
        from .fiber import base_drift

        with self.lock:
            pc, cached = self.pc, self._drift
        if cached is not None and cached[0] is pc:
            return cached[1]
        dA, dB = self._providers()
        slope = float(base_drift(dA, dB))
        with self.lock:
            if self.pc is pc:
                self._drift = (pc, slope)
        return slope

    def _sample_quantiles(self, n=3000, seed=0):
        """Off-diagonal feature/base distances of a fixed random subsample
        (memoized per dataset)."""
        from sklearn.metrics import pairwise_distances

        from .geo import great_circle_rdm

        with self.lock:
            pc, lat, lon, cached = self.pc, self.lat, self.lon, self._quant
        if cached is not None and cached[0] is pc and cached[1] == (n, seed):
            return cached[2]
        rng = np.random.default_rng(seed)
        idx = (rng.choice(len(pc), n, replace=False)
               if len(pc) > n else np.arange(len(pc)))
        dAs = pairwise_distances(pc.points[idx], metric=pc.metric)
        dBs = great_circle_rdm(lat[idx], lon[idx])
        offA = dAs[np.triu_indices(len(idx), k=1)]
        offB = dBs[np.triu_indices(len(idx), k=1)]
        with self.lock:
            if self.pc is pc:
                self._quant = (pc, (n, seed), (offA, offB))
        return offA, offB

    def _ensure_weights(self, l1_dtm: bool, backend: str):
        if not l1_dtm:
            self.l1w = None
            self.l1w_key = None
            return
        key = (self.shards, self.rep, self.metric, backend)
        if self.l1w is None or self.l1w_key != key:
            from ._dist import global_dtm_weights

            self.set_status(msg=f"computing global DTM weights ({backend}) ...")
            self.l1w = global_dtm_weights(self._providers()[0], k=8, q=2.0,
                                          backend=backend)
            self.l1w_key = key

    @staticmethod
    def _default_jobs():
        """min(4, cores/2): joblib caps BLAS threads per worker, so more
        workers mostly cost memory, not speed."""
        return max(1, min(4, (os.cpu_count() or 2) // 2))

    def _make_rescan(self, mps, cover_kind="ball", gain=None):
        """Rescan closure for detect_plateau's reseed-calibrated τ.

        Each call is a full L1 test run after the scan, so it reports its own
        progress; `gain` must match the scan's."""
        from .fiber import fiber_bundle_test

        dA, dB = self._providers()
        count = {"n": 0}

        def rescan(rho, eps, seed):
            count["n"] += 1
            self.set_status(msg=f"calibrating τ: reseed L1 test #{count['n']}"
                                f" (ρ={rho:.3g}, ε={eps:.3g}) ...")
            # delta_B=NaN: only s1_local is used, skip the base-drift pass
            return fiber_bundle_test(dA, dB, None, rho, eps, gain=gain,
                                     levels=(1,),
                                     min_patch_size=mps, seed=seed,
                                     l1_weights=self.l1w,
                                     cover_kind=cover_kind,
                                     delta_B=float("nan")).s1_local

        return rescan

    # -- jobs ----------------------------------------------------------------
    def start_load_dataset(self, shards, rep, metric, limit,
                           dtype="float32"):
        return self._run("load dataset", lambda: self._load_dataset_sync(
            shards, rep, metric, limit, dtype))

    def _load_dataset_sync(self, shards, rep, metric, limit, dtype="float32"):
        import tagada as tg

        with self.lock:  # free the old dataset's matrices before loading
            self._prov = self._quant = self._drift = None
            self.l2_cache = {}
        self.set_status(msg=f"loading {rep} from shards ({dtype}) ...")
        clouds = tg.load_webdataset_multi(shards, rep_names=[rep],
                                          limit=limit or None,
                                          dtype=np.dtype(dtype),
                                          progress=False)
        pc = clouds[rep]
        pc.metric = metric
        pc._dm_cache.clear()
        md = pc.metadata
        with self.lock:
            self.shards, self.rep, self.metric = shards, rep, metric
            self.dataset_spec = {"shards": shards, "rep": rep,
                                 "metric": metric,
                                 "limit": int(limit) if limit else None,
                                 "dtype": str(dtype)}
            self.pc = pc
            self.lat = md["latitude"].to_numpy(float)
            self.lon = md["longitude"].to_numpy(float)
            self.l1w = self.l1w_key = None
            self.hist = self.scan = self.det = None
            self.state = None
            self.loaded = None
            self.load_params = None
            self.selected_cells = set()
            self.pending_ext = set()
            self._sel_touched = set()
            self._grid_cache = {}
            self.grid_serial += 1
            self.hist_serial += 1
        self.store = ImageStore(
            shards, progress=lambda k, n: self.set_status(
                msg=f"indexing image shard {k}/{n} ..."))
        self.set_status(msg=f"dataset ready: {len(pc)} points, "
                            f"{len(self.store)} images")

    # -- sessions --------------------------------------------------------------
    def session_payload(self, name: str) -> dict:
        """Session payload: dataset recipe (features reload from the memmap
        cache), DTM weights, search history, selection, scales and state."""
        import datetime

        with self.lock:
            if self.pc is None or self.dataset_spec is None:
                raise RuntimeError("no dataset loaded — nothing to save")
            return {
                "format": _SESSION_FORMAT,
                "name": str(name),
                "saved_at": datetime.datetime.now().isoformat(
                    timespec="seconds"),
                "dataset": dict(self.dataset_spec),
                "n_points": int(len(self.pc)),
                "l1w": self.l1w, "l1w_key": self.l1w_key,
                "drift": self._drift[1] if self._drift else None,
                "search": {
                    "hist": list(self.hist) if self.hist is not None else None,
                    "scan": self.scan, "det": self.det, "mode": self.mode,
                    "sctx": dict(self._sctx) if self._sctx else None,
                    "selected": set(self.selected_cells),
                    "pending": set(self.pending_ext)},
                "loaded": self.loaded,
                "load_params": (dict(self.load_params)
                                if self.load_params else None),
                "collar": self.collar,
                "state": _strip_state(self.state),
            }

    def save_session(self, name: str) -> Path:
        """Write the session (compressed, atomic) to `session_path(name)`."""
        import os

        import joblib

        payload = self.session_payload(name)
        path = session_path(name)
        tmp = path.with_name(path.name + ".tmp")
        joblib.dump(payload, tmp, compress=3)
        os.replace(tmp, path)
        return path

    def start_restore_session(self, session) -> bool:
        """Restore a saved session (name, path or already-read payload) in a
        job: reload the dataset if it differs, then the search and state."""
        def job():
            payload = (session if isinstance(session, dict)
                       else read_session(session))
            ds = payload["dataset"]
            with self.lock:
                same = self.pc is not None and self.dataset_spec == ds
            if not same:
                self._load_dataset_sync(**ds)
            with self.lock:
                n = len(self.pc)
            if n != payload["n_points"]:
                raise RuntimeError(
                    f"the dataset changed since the session was saved "
                    f"({payload['n_points']} -> {n} points)")
            srch = payload["search"]
            with self.lock:
                self.l1w, self.l1w_key = payload["l1w"], payload["l1w_key"]
                if payload.get("drift") is not None:
                    self._drift = (self.pc, payload["drift"])
                self.hist, self.scan = srch["hist"], srch["scan"]
                self.det, self.mode = srch["det"], srch["mode"]
                self._sctx = srch["sctx"]
                self.selected_cells = set(srch["selected"])
                self.pending_ext = set(srch["pending"])
                self._sel_touched = set()
                self._grid_cache = {}
                self.loaded = payload["loaded"]
                self.load_params = payload["load_params"]
                self.collar = _session_gain(payload)
                self.state = payload["state"]
                self.grid_serial += 1
                self.hist_serial += 1
                if self.loaded is not None:
                    self._set_autofill(*self.loaded)
            if (self.state is None and self.loaded is not None
                    and self.load_params):
                self._build_scales_sync(*self.loaded, **self.load_params)
            self.set_status(msg=f"session '{payload.get('name')}' restored "
                                f"(saved {payload.get('saved_at')})")

        return self._run("restore session", job)

    def start_search(self, mode, refine, l1_dtm, backend, n_jobs=None,
                     mps=50, cover_kind="ball", k=None, gain=None):
        """Start the plateau search job (auto, or a manual first pass).

        `gain`: Voronoi collar width (gain-1)·rho or ball radius gain·rho;
        None/empty = the cover's default (1.5 / 2.0)."""
        mps = int(mps) if mps else 50
        # empty -> k = 200; 0 -> geographic-quantile rows (q05/q10/q15 of dB)
        k = 200 if k in (None, "") else int(k)
        gain = _norm_gain(gain)

        def job():
            from .fiber import (detect_plateau, fiber_bundle_scan, l1_cache,
                                plateau_search)

            _check_gain(gain)
            with self.lock:
                self.collar = gain
            jobs = int(n_jobs) if n_jobs else self._default_jobs()
            self._ensure_weights(l1_dtm, backend)
            self.set_status(msg="calibrating scales ...")
            dA, dB = self._providers()
            # eps log-spaced from max(drift slope * max rho, q01) to q60 of
            # feature distances
            from .fiber import calibrate_k_rows

            offA, offB = self._sample_quantiles()
            slope = self._base_drift()
            eps_hi = float(np.quantile(offA, 0.6))
            if k:
                # points-per-patch ladder clipped by the H-scale ceiling; the
                # plateau detector only confirms stability inside it
                rho_grid = calibrate_k_rows(self.lat, self.lon, k, n_rows=3,
                                            delta_B=slope, eps_hi=eps_hi)
            else:
                rho_grid = [float(np.quantile(offB, q))
                            for q in (0.05, 0.10, 0.15)]
            lo = max(slope * max(rho_grid) if np.isfinite(slope) else 0.0,
                     float(np.quantile(offA, 0.01)))
            eps_grid = list(np.geomspace(max(lo, 1e-6), eps_hi, 10))
            eps_floor = (float(np.quantile(self.l1w, 0.25))
                         if self.l1w is not None else None)

            def scan_fn(rg, eg):
                label = f"scanning {len(rg)}x{len(eg)} grid"
                self.set_status(msg=label + " ...")
                return fiber_bundle_scan(
                    dA, dB, None, rg, eg, gain=gain, q_max=0,
                    min_patch_size=mps,
                    levels=(1,), n_jobs=jobs, l1_weights=self.l1w,
                    cover_kind=cover_kind, delta_B=slope,
                    progress=lambda s: self.set_status(msg=f"{label} ({s})"))

            rescan = self._make_rescan(mps, cover_kind, gain)
            if mode == "auto":
                scan, det, hist = plateau_search(
                    scan_fn, rho_grid, eps_grid, rescan=rescan,
                    refine=refine, eps_floor=eps_floor, verbose=False,
                    n_jobs=jobs)
            else:  # manual: one pass, extensions are driven from the grid
                with l1_cache():  # reseeds reuse the scan's covers/MSTs
                    scan = scan_fn(rho_grid, eps_grid)
                    det = detect_plateau(scan, rescan=rescan, n_jobs=jobs)
                hist = [{"stage": "initial scan", "rhos": rho_grid,
                         "epss": eps_grid, "found": det["best"] is not None,
                         "touches": dict(det["touches_edge"]),
                         "scan": scan, "det": det}]
            with self.lock:
                self.scan, self.det, self.hist, self.mode = scan, det, hist, mode
                self.selected_cells = set()
                self.pending_ext = set()
                self._sel_touched = set()
                self.grid_serial += 1
                self.hist_serial += 1
                self._sctx = {"jobs": jobs, "mps": mps, "eps_floor": eps_floor,
                              "cover_kind": cover_kind, "k": k, "gain": gain}
                if det.get("best_effort_cell") is not None:
                    self._set_autofill(det["rho_eff"], det["eps_eff"])
            n = len(det["best"] or [])
            ncol = sum(int(c.get("n_collapsed", 0))
                       for c in scan["cells"].values()) // max(len(scan["epss"]), 1)
            g_used = next((c.get("gain") for c in scan["cells"].values()),
                          gain)
            self.set_status(msg=f"search done ({cover_kind} cover"
                                + (f", gain {g_used:g}" if g_used else "")
                                + (f", {ncol} nested patches collapsed/row"
                                   if ncol else "") + "): "
                                + (f"plateau of {n} cells, rho*="
                                   f"{det['rho_star']:.3g}, eps*="
                                   f"{det['eps_star']:.3g}" if n else
                                   "no plateau (best-effort cell marked)"))

        return self._run("plateau search", job)

    def start_manual_apply(self, refine: bool = False):
        """Rescan the window set by the pending manual-plateau grid action.

        Selected cells (padded by half a step; else the whole grid) set the
        window, marked extensions stretch it and `refine` doubles the
        resolution. A candidate touching the window edge is demoted."""

        def job():
            from .fiber import detect_plateau, fiber_bundle_scan, l1_cache

            with self.lock:  # one consistent view of the selection
                ctx = dict(self._sctx or {})
                cur_scan = self.scan
                sel = sorted(self.selected_cells)
                ext = set(self.pending_ext)
            jobs, mps = ctx.get("jobs", 4), ctx.get("mps", 50)
            eps_floor = ctx.get("eps_floor")
            ck = ctx.get("cover_kind", "ball")
            gain = ctx.get("gain")      # absent in older sessions = default
            dA, dB = self._providers()
            cur_rhos = [float(r) for r in cur_scan["rhos"]]
            cur_epss = [float(e) for e in cur_scan["epss"]]
            step_r = ((cur_rhos[-1] / cur_rhos[0]) ** (1 / (len(cur_rhos) - 1))
                      if len(cur_rhos) > 1 else 1.5)
            step_e = ((cur_epss[-1] / cur_epss[0]) ** (1 / (len(cur_epss) - 1))
                      if len(cur_epss) > 1 else 1.5)
            parts = []
            if sel:  # truncate: the selected cells (padded) are the window
                rows = sorted({a for a, _ in sel})
                cols = sorted({b for _, b in sel})
                rlo = cur_rhos[rows[0]] / step_r ** 0.5
                rhi = cur_rhos[rows[-1]] * step_r ** 0.5
                elo = cur_epss[cols[0]] / step_e ** 0.5
                ehi = cur_epss[cols[-1]] * step_e ** 0.5
                kr, ke = len(rows), len(cols)
                parts.append(f"{len(sel)} cells")
            else:
                rlo, rhi = cur_rhos[0], cur_rhos[-1]
                elo, ehi = cur_epss[0], cur_epss[-1]
                kr, ke = len(cur_rhos), len(cur_epss)
            if ext:  # stretch the window + one cell's worth of nodes per side
                if "eps_low" in ext:
                    elo = max(elo / 2, eps_floor) if eps_floor else elo / 2
                    ke += 1
                if "eps_high" in ext:
                    ehi *= 2
                    ke += 1
                if "rho_low" in ext:
                    rlo *= 0.6
                    kr += 1
                if "rho_high" in ext:
                    rhi *= 1.5
                    kr += 1
                parts.append("extend " + ", ".join(sorted(ext)))
            if refine:  # split each cell in 2 per axis (4 sub-cells)
                kr, ke = 2 * kr, 2 * ke
                parts.append("refine")
            n_rho, n_eps = max(kr, 2), max(ke, 2)
            rhos = list(np.geomspace(rlo, max(rhi, rlo * 1.05), n_rho))
            epss = list(np.geomspace(elo, max(ehi, elo * 1.05), n_eps))
            stage = ("manual: " + " + ".join(parts)) if parts else "manual rescan"
            self.set_status(msg=stage + " ...")
            slope = self._base_drift()
            with l1_cache():  # reseeds reuse the scan's covers/MSTs
                scan = fiber_bundle_scan(
                    dA, dB, None, rhos, epss, gain=gain, q_max=0,
                    min_patch_size=mps,
                    levels=(1,), n_jobs=jobs, l1_weights=self.l1w,
                    cover_kind=ck, delta_B=slope,
                    progress=lambda s: self.set_status(msg=f"{stage} ({s})"))
                self.set_status(msg=stage + ": detecting plateau ...")
                det = detect_plateau(scan,
                                     rescan=self._make_rescan(mps, ck, gain),
                                     n_jobs=jobs)
            det, demoted = _demote_edge_touching(det)
            with self.lock:
                self.hist.append({"stage": stage, "rhos": rhos, "epss": epss,
                                  "found": det["best"] is not None,
                                  "touches": dict(det["touches_edge"]),
                                  "scan": scan, "det": det})
                self.scan, self.det = scan, det
                self.selected_cells = set()
                self.pending_ext = set()
                self._sel_touched = set()
                self.grid_serial += 1
                if det.get("best_effort_cell") is not None:
                    self._set_autofill(det["rho_eff"], det["eps_eff"])
            self.set_status(msg=stage + " done"
                            + (" — stable but touching the window edge: NOT "
                               "claimed as a plateau (extend to confirm)"
                               if demoted else ""))

        return self._run("manual grid update", job)

    def start_load_scales(self, rho, eps, l1_dtm, backend, mps=50,
                          min_overlap=None, with_diagrams=True, n_jobs=None,
                          cover_kind="ball", gain=None):
        """Start the job building the visualization state at (rho, eps)."""
        params = {"l1_dtm": bool(l1_dtm), "backend": backend,
                  "mps": int(mps) if mps else 50,
                  "min_overlap": int(min_overlap) if min_overlap else None,
                  "with_diagrams": bool(with_diagrams),
                  "n_jobs": int(n_jobs) if n_jobs else None,
                  "cover_kind": cover_kind, "gain": _norm_gain(gain)}

        def job():
            _check_gain(params["gain"])
            with self.lock:
                self.collar = params["gain"]
            self._build_scales_sync(rho, eps, **params)

        return self._run("load visualization", job)

    def _build_scales_sync(self, rho, eps, l1_dtm, backend, mps,
                           min_overlap, with_diagrams, n_jobs, cover_kind,
                           gain=None):
        # gain=None: the cover's default
        _check_gain(gain)
        jobs = n_jobs or self._default_jobs()
        self._ensure_weights(l1_dtm, backend)
        with self.lock:
            det = self.det
        r, e = rho, eps
        if r is None or e is None:
            if det is not None and det.get("best_effort_cell") is not None:
                r = r if r is not None else det["rho_eff"]
                e = e if e is not None else det["eps_eff"]
            else:
                offA, offB = self._sample_quantiles()
                r = r if r is not None else float(np.quantile(offB, 0.05))
                e = e if e is not None else float(np.quantile(offA, 0.2))
        label = (f"building state (rho={r:.3g}, eps={e:.3g}"
                 + (", +diagrams" if with_diagrams else "") + ")")
        self.set_status(msg=label + " ...")
        st = build_state(self.pc, self.lat, self.lon, float(r), float(e),
                         min_patch_size=mps, gain=gain, l1_weights=self.l1w,
                         min_overlap=min_overlap,
                         with_diagrams=with_diagrams,
                         knn_backend=backend, n_jobs=jobs,
                         cover_kind=cover_kind,
                         providers=self._providers(), cache=self.l2_cache,
                         progress=lambda s: self.set_status(
                             msg=f"{label}: {s}"))
        with self.lock:
            self.state = st
            self.loaded = (float(r), float(e))
            self.load_params = {"l1_dtm": l1_dtm, "backend": backend,
                                "mps": mps, "min_overlap": min_overlap,
                                "with_diagrams": with_diagrams,
                                "n_jobs": n_jobs, "cover_kind": cover_kind,
                                "gain": gain}
            self.grid_serial += 1   # the loaded-cell star moves
        self.set_status(msg=f"visualization ready (rho={r:.3g}, "
                            f"eps={e:.3g}, {cover_kind} gain {st.gain:g})")

    # -- grid rendering ------------------------------------------------------
    def current_cell(self, scan, loaded=_UNSET):
        """Nearest grid cell to the loaded (rho, eps), or None."""
        return _current_cell(scan, self.loaded if loaded is _UNSET else loaded)


def _current_cell(scan, loaded):
    """Nearest grid cell of `scan` to `loaded` = (rho, eps), or None."""
    if loaded is None or scan is None:
        return None
    r, e = loaded
    rhos, epss = np.asarray(scan["rhos"]), np.asarray(scan["epss"])
    # only mark when the loaded scales really sit on/near this grid
    if not (0.66 * rhos.min() < r < 1.5 * rhos.max()
            and 0.66 * epss.min() < e < 1.5 * epss.max()):
        return None
    a = int(np.argmin(np.abs(np.log(rhos) - np.log(r))))
    b = int(np.argmin(np.abs(np.log(epss) - np.log(e))))
    return (a, b)


# manual-plateau selection layer of the final grid (drawn as in
# viz.plot_plateau_grid: blue filled outline per cell + one legend key)
_SEL_LINE = {"color": "#00bfff", "width": 3}
_EXT_KEYS = ("eps_low", "eps_high", "rho_low", "rho_high")
_EXT_LABELS = {"eps_low": "← ε lower", "eps_high": "ε higher →",
               "rho_low": "+ smaller ρ", "rho_high": "+ larger ρ"}
_MANUAL_CTL_STYLE = {"display": "flex", "gap": "6px", "alignItems": "center",
                     "flexWrap": "wrap", "marginTop": "6px"}


def _ext_id(key: str) -> str:
    return "ext-" + key.replace("_", "-")


def _ext_style(active: bool) -> dict:
    return {"margin": "2px", "background": "#00bfff" if active else ""}


def _sel_info_text(n: int) -> str:
    return (f"{n} cell(s) selected — click cells on the final grid to toggle "
            "(last click autofills ρ/ε); mark grid extensions, then press "
            "search (or load) to apply:")


def _sel_rect(cell) -> dict:
    """Selection outline of a cell, also the value the selection Patch
    removes (dash matches list items by deep equality)."""
    a, b = int(cell[0]), int(cell[1])
    return {"type": "rect", "x0": b - 0.5, "y0": a - 0.5, "x1": b + 0.5,
            "y1": a + 0.5, "line": dict(_SEL_LINE),
            "fillcolor": "rgba(0,191,255,0.15)"}


def _sel_legend(visible: bool) -> dict:
    return {"type": "scatter", "x": [None], "y": [None], "mode": "lines",
            "line": dict(_SEL_LINE), "name": "selected cell(s)",
            "showlegend": bool(visible)}


def _final_grid_figure(base: dict, selected) -> dict:
    """Cached base grid plus the selection layer: a legend key always at
    data[1] and one rect per selected cell."""
    layout = dict(base.get("layout") or {})
    layout["shapes"] = (list(layout.get("shapes") or [])
                        + [_sel_rect(c) for c in sorted(selected)])
    data = list(base.get("data") or [])
    data.insert(1, _sel_legend(bool(selected)))
    return {**base, "data": data, "layout": layout}


def _selection_patch(selected, touched):
    """dash.Patch syncing the selection rects of the `touched` cells; being
    idempotent, a dropped response is repaired by the next toggle."""
    from dash import Patch

    p = Patch()
    shapes = p["layout"]["shapes"]
    for c in sorted(touched):
        shapes.remove(_sel_rect(c))
    for c in sorted(set(touched) & set(selected)):
        shapes.append(_sel_rect(c))
    p["data"][1]["showlegend"] = bool(selected)
    return p


def _grid_figures(sess: AppSession, snap):
    """(pass tabs, final-grid base figure | None), cached per (pass, loaded
    cell); the caller layers the selection on top."""
    from dash import dcc

    from .viz import plot_plateau_grid

    old, new = sess._grid_cache, {}
    tabs = []
    for i, h in enumerate(snap.hist or ()):
        if h.get("scan") is None or h.get("det") is None:
            continue
        cell = _current_cell(h["scan"], snap.loaded)
        key = ("pass", i, id(h), cell)
        ent = old.get(key)
        if ent is None or ent[0] is not h:
            fig = plot_plateau_grid(h["scan"], h["det"],
                                    title=f"pass {i + 1}: {h.get('stage', '')} "
                                          f"(τ = {h['det']['tau']:.3g})",
                                    current_cell=cell)
            ent = (h, fig.to_plotly_json())
        new[key] = ent
        tabs.append(dcc.Tab(label=f"{i + 1} · {h.get('stage', 'pass')}"[:42],
                            value=f"t{len(tabs)}",
                            children=[dcc.Graph(figure=ent[1])]))
    base = None
    if snap.scan is not None and snap.det is not None:
        cell = _current_cell(snap.scan, snap.loaded)
        key = ("final", id(snap.scan), id(snap.det), cell)
        ent = old.get(key)
        if ent is None or ent[0] is not snap.scan or ent[1] is not snap.det:
            ent = (snap.scan, snap.det,
                   plot_plateau_grid(snap.scan, snap.det,
                                     current_cell=cell).to_plotly_json())
        new[key] = ent
        base = ent[2]
    sess._grid_cache = new   # atomic swap: concurrent renders never clash
    return tabs, base


def _render_outputs(sess: AppSession, tab_value, grid_tok, map_tok, mapmode,
                    af_seen):
    """Body of the shell's render callback, one call per render-version bump.

    Returns, in order: grid tabs children/value, grid wrapper style, grid
    token; manual controls style, selection text, 4 extension button styles;
    map figure, header, mapmode options, map token; rho, eps, autofill-seen;
    explore-store, sel_comp, components pane (reset on a new state).
    Unchanged parts are dash.no_update."""
    import dash
    from dash import dcc

    nu = dash.no_update
    snap = sess.snapshot()
    # grids: rebuilt (from cached figure dicts) only when their data changed
    if (isinstance(grid_tok, dict) and grid_tok.get("serial") == snap.grid_serial
            and grid_tok.get("hist") == snap.hist_serial):
        grid_out = (nu, nu, nu, nu)
        sel = snap.selected
    else:
        tabs, base = _grid_figures(sess, snap)
        with sess.lock:  # selection layer read last: freshest view
            sel = frozenset(sess.selected_cells)
            sess._sel_touched = set()
        if base is not None:
            tabs.append(dcc.Tab(
                label="final (click cells)", value=f"t{len(tabs)}",
                children=[dcc.Graph(figure=_final_grid_figure(base, sel),
                                    id="mgrid")]))
        values = [t.value for t in tabs]
        new_pass = (not isinstance(grid_tok, dict)
                    or grid_tok.get("hist") != snap.hist_serial
                    or len(tabs) > int(grid_tok.get("n") or 0))
        value = (tab_value if not new_pass and tab_value in values
                 else (values[-1] if values else None))
        grid_out = (tabs, value, {"display": "block" if tabs else "none"},
                    {"serial": snap.grid_serial, "hist": snap.hist_serial,
                     "n": len(tabs)})
    manual = (snap.mode == "manual" and snap.scan is not None
              and snap.det is not None)
    ctl_out = ((_MANUAL_CTL_STYLE if manual else {"display": "none"}),
               _sel_info_text(len(sel)),
               *[_ext_style(k in snap.pending) for k in _EXT_KEYS])
    # map: only when the state changed, drawn in the mode the radio shows
    st = snap.state
    uid = str(_state_uid(st) if st is not None else 0)
    if isinstance(map_tok, str) and map_tok.split(":")[0] == uid:
        map_out = (nu, nu, nu, nu)
        reset_out = (nu, nu, nu)
    else:
        mode = mapmode or "plain"
        map_out = (*_map_outputs(st, mode), _map_token(st, mode))
        reset_out = (None, None, _components_intro())
    # autofill: re-sent until the client acknowledges its version, so a
    # dropped response cannot lose it and later edits survive other bumps
    af = snap.autofill
    if af is not None and af[0] != af_seen:
        af_out = (round(af[1], 6), round(af[2], 6), af[0])
    else:
        af_out = (nu, nu, nu)
    return (*grid_out, *ctl_out, *map_out, *af_out, *reset_out)


def create_shell_app(default_shards: str | None = None,
                     default_rep: str | None = None,
                     default_metric: str = "cosine",
                     default_limit: int | None = None):
    """The parameterless inspector: Parameters tab (dataset -> plateau
    research -> scale selection) + Fibers Visualization tab."""
    import dash
    from dash import Input, Output, State, ctx, dcc, html, set_props

    sess = AppSession()
    # mgrid (the final grid) is created dynamically inside the grid tabs
    app = dash.Dash(__name__, title="tagada inspector",
                    suppress_callback_exceptions=True)

    def section(title, children):
        return html.Div([html.H4(title)] + children,
                        style={"border": "1px solid #ddd",
                               "borderRadius": "6px",
                               "padding": "10px 14px", "marginBottom": "14px"})

    def tip(component, text):
        # placeholder-only inputs lose their name once filled: the wrapper's
        # native title shows it on hover
        return html.Div(component, title=text,
                        style={"display": "inline-block"})

    params_tab = [
        section("Dataset", [
            html.Div([
                dcc.Input(id="shards", value=default_shards or "",
                          placeholder="path/glob to webdataset shards (*.tar)",
                          style={"width": "46%"}),
                html.Button("detect features", id="detect-btn"),
                dcc.Dropdown(id="rep", options=(
                    [{"label": default_rep, "value": default_rep}]
                    if default_rep else []), value=default_rep,
                    placeholder="representation",
                    style={"width": "260px"}),
                dcc.Dropdown(id="metric",
                             options=["cosine", "euclidean"],
                             value=default_metric, clearable=False,
                             style={"width": "140px"}),
                tip(dcc.Dropdown(id="dtype",
                                 options=["float32", "float64"],
                                 value="float32", clearable=False,
                                 style={"width": "120px"}),
                    "feature precision (float32 halves memory; float64 only "
                    "for debugging precision questions)"),
                tip(dcc.Input(id="limit", type="number", value=default_limit,
                              placeholder="limit (points)",
                              style={"width": "120px"}),
                    "limit: load only the first N points (fast exploration "
                    "on big datasets; empty = all)"),
                html.Button("load dataset", id="dataset-btn"),
            ], style={"display": "flex", "gap": "8px", "flexWrap": "wrap",
                      "alignItems": "center"}),
            html.Div([
                tip(dcc.Input(id="sess-name", placeholder="session name",
                              style={"width": "180px"}),
                    "save the current session under this name: dataset, "
                    "plateau-search history, selection, loaded scales and "
                    "visualization ('autosave' is also written after every "
                    "search and load)"),
                html.Button("save session", id="sess-save"),
                tip(dcc.Dropdown(id="sess-list", options=[],
                                 placeholder="saved sessions",
                                 style={"width": "280px"}),
                    f"sessions saved in {session_dir()}"),
                html.Button("restore", id="sess-restore"),
            ], style={"display": "flex", "gap": "8px", "flexWrap": "wrap",
                      "alignItems": "center", "marginTop": "8px"}),
        ]),
        section("Plateau research", [
            html.Div([
                dcc.RadioItems(id="plateau-mode",
                               options=[{"label": "auto-plateau",
                                         "value": "auto"},
                                        {"label": "manual-plateau",
                                         "value": "manual"},
                                        {"label": "off", "value": "off"}],
                               value="auto", inline=True,
                               inputStyle={"marginLeft": "12px",
                                           "marginRight": "4px"}),
                dcc.Checklist(id="search-opts",
                              options=[{"label": "refine", "value": "refine"},
                                       {"label": "l1-dtm", "value": "l1dtm"},
                                       {"label": "torch backend",
                                        "value": "torch"}],
                              value=["refine", "l1dtm", "torch"], inline=True,
                              inputStyle={"marginLeft": "12px",
                                          "marginRight": "4px"}),
                tip(dcc.Dropdown(id="cover", options=["voronoi", "ball"],
                                 value="voronoi", clearable=False,
                                 style={"width": "120px"}),
                    "cover: voronoi = collared geodesic Voronoi cells (thin "
                    "boundary overlaps, no nesting — recommended); ball = "
                    "Ball-Mapper balls of radius gain·rho"),
                tip(dcc.Input(id="gain", type="number", min=1.0, step="any",
                              placeholder="collar (gain)",
                              style={"width": "110px"}),
                    _GAIN_TIP),
                tip(dcc.Input(id="kpp", type="number", min=0, value=200,
                              placeholder="k pts/patch (auto)",
                              style={"width": "130px"}),
                    "k points per patch: rho rows from a points-per-patch "
                    "ladder k, 2k, 4k (sample-size aware; clipped by the "
                    "base-drift ceiling); empty = 200; 0 = geographic-quantile "
                    "rows (very coarse)"),
                tip(dcc.Input(id="njobs", type="number", min=1,
                              placeholder="n jobs (auto)",
                              style={"width": "110px"}),
                    "n jobs: parallel workers for scans and diagrams "
                    "(empty = auto, min(4, cores/2); more workers = more "
                    "memory, rarely more speed)"),
                tip(dcc.Input(id="mps", type="number", min=1, value=50,
                              placeholder="min patch size",
                              style={"width": "120px"}),
                    "min patch size: patches with fewer points are dropped "
                    "from the cover (statistical floor per fiber)"),
                html.Button("search", id="search-btn"),
            ], style={"display": "flex", "gap": "10px", "flexWrap": "wrap",
                      "alignItems": "center"}),
            # static containers (filled by the render callback): the tabs'
            # value survives re-renders, and the manual controls exist for
            # set_props / States even before the first grid
            html.Div(id="grid-area", style={"marginTop": "8px"}, children=[
                html.Div(id="grid-wrap", style={"display": "none"},
                         children=dcc.Tabs(id="grid-tabs", children=[])),
                html.Div(id="manual-ctl", style={"display": "none"}, children=[
                    html.Span(_sel_info_text(0), id="sel-info",
                              style={"fontSize": "13px", "color": "#555"}),
                    *[html.Button(_EXT_LABELS[k], id=_ext_id(k),
                                  style=_ext_style(False)) for k in _EXT_KEYS],
                    html.Button("clear selection/extensions", id="clear-sel",
                                style={"margin": "2px"}),
                ]),
            ]),
        ]),
        section("Scale selection", [
            html.Div([
                tip(dcc.Input(id="rho-in", type="number", placeholder="rho",
                              style={"width": "140px"}),
                    "rho: base-cover patch radius in km (click a grid cell "
                    "to autofill)"),
                tip(dcc.Input(id="eps-in", type="number", placeholder="eps",
                              style={"width": "140px"}),
                    "eps: fiber scale — feature distance below which points "
                    "join the same component (click a grid cell to autofill)"),
                tip(dcc.Input(id="minov", type="number", min=1,
                              placeholder="min overlap (auto)",
                              style={"width": "140px"}),
                    "min overlap: shared points required for a nerve edge "
                    "(empty = auto: max(min_patch_size/5, 10x modal |π₀|))"),
                dcc.Checklist(id="load-opts",
                              options=[{"label": "diagram distances (L2, "
                                                 "slower)",
                                        "value": "diagrams"}],
                              value=["diagrams"], inline=True,
                              inputStyle={"marginRight": "4px"}),
                html.Button("load", id="load-btn"),
                html.Span("empty ρ/ε fall back to the search's best cell "
                          "(or quantile heuristics)",
                          style={"color": "#888", "fontSize": "12px"}),
            ], style={"display": "flex", "gap": "8px", "flexWrap": "wrap",
                      "alignItems": "center"}),
        ]),
        html.Div(id="status", style={"color": "#333", "fontStyle": "italic"}),
    ]

    app.layout = html.Div([
        html.H3("tagada fiber inspector"),
        dcc.Tabs([
            dcc.Tab(label="Parameters", children=params_tab),
            dcc.Tab(label="Fibers Visualization",
                    children=_viz_components(None)),
        ]),
        dcc.Interval(id="tick", interval=1000),
        # render pipeline: tick -> render-version -> on_render; the tokens
        # say what the client shows (sent back as State, updated atomically
        # with the outputs they describe)
        dcc.Store(id="render-version", data=0),
        dcc.Store(id="grid-token"),
        dcc.Store(id="autofill-seen"),
        html.Div(id="confirm-wrap", style={"display": "none"},
                 children=html.Div([
                     html.P(id="confirm-msg"),
                     html.Div([
                         html.Button("load visualization", id="btn-load-viz"),
                         html.Button("apply grid action", id="btn-apply-grid"),
                         html.Button("cancel", id="btn-cancel"),
                     ], style={"display": "flex", "gap": "10px"}),
                 ], style={"background": "white", "padding": "18px 22px",
                           "borderRadius": "8px", "maxWidth": "520px",
                           "boxShadow": "0 4px 24px rgba(0,0,0,0.3)"})),
    ], style={"fontFamily": "system-ui, sans-serif", "margin": "12px"})

    _register_viz_callbacks(app, lambda: sess.state, lambda: sess.store)

    @app.callback(Output("rep", "options"),
                  Output("status", "children", allow_duplicate=True),
                  Input("detect-btn", "n_clicks"), State("shards", "value"),
                  prevent_initial_call=True)
    def on_detect(_n, shards):
        # messages go through the session: the 1s ticker is the single status
        # renderer, anything returned directly would be overwritten by it
        if not shards:
            sess.set_status(msg="enter a shard path/glob first")
            return dash.no_update, dash.no_update
        try:
            reps = detect_reps(shards)
        except Exception as e:
            sess.set_status(msg=f"detect failed: {e}")
            return dash.no_update, dash.no_update
        sess.set_status(msg=(f"found {len(reps)} representation(s): "
                             + ", ".join(reps) if reps
                             else "no .npy features found in the first shard"))
        return reps, dash.no_update

    @app.callback(Output("sess-list", "options"),
                  Input("sess-save", "n_clicks"), State("sess-name", "value"))
    def on_session_save(n, name):
        # also runs once on page load (n is None): just list the sessions
        if n:
            name = (name or "").strip() or "session"
            try:
                path = sess.save_session(name)
                sess.set_status(msg=f"session saved: {path}")
            except Exception as e:
                sess.set_status(msg="session not saved",
                                error=f"{type(e).__name__}: {e}")
        return list_sessions()

    @app.callback(Output("shards", "value", allow_duplicate=True),
                  Output("rep", "options", allow_duplicate=True),
                  Output("rep", "value", allow_duplicate=True),
                  Output("metric", "value", allow_duplicate=True),
                  Output("limit", "value", allow_duplicate=True),
                  Output("dtype", "value", allow_duplicate=True),
                  Output("plateau-mode", "value", allow_duplicate=True),
                  Output("cover", "value", allow_duplicate=True),
                  Output("kpp", "value", allow_duplicate=True),
                  Output("mps", "value", allow_duplicate=True),
                  Output("gain", "value", allow_duplicate=True),
                  Input("sess-restore", "n_clicks"), State("sess-list", "value"),
                  prevent_initial_call=True)
    def on_session_restore(_n, name):
        keep = (dash.no_update,) * 11
        if not name:
            sess.set_status(msg="choose a saved session first")
            return keep
        try:
            payload = read_session(name)
        except Exception as e:
            sess.set_status(msg="cannot read session",
                            error=f"{type(e).__name__}: {e}")
            return keep
        if not sess.start_restore_session(payload):
            sess.set_status(msg="busy — wait for the current job")
            return keep
        ds = payload["dataset"]
        sctx = payload["search"].get("sctx") or {}
        mode = payload["search"].get("mode")
        return (ds["shards"], [ds["rep"]], ds["rep"], ds["metric"],
                ds.get("limit"), ds.get("dtype", "float32"),
                mode if mode in ("auto", "manual") else dash.no_update,
                sctx.get("cover_kind", dash.no_update),
                sctx.get("k", dash.no_update),
                sctx.get("mps", dash.no_update),
                _session_gain(payload))

    @app.callback(Output("status", "children", allow_duplicate=True),
                  Input("dataset-btn", "n_clicks"), State("shards", "value"),
                  State("rep", "value"), State("metric", "value"),
                  State("limit", "value"), State("dtype", "value"),
                  prevent_initial_call=True)
    def on_dataset(_n, shards, rep, metric, limit, dtype):
        if not shards or not rep:
            sess.set_status(msg="select shards and a representation first")
            return dash.no_update
        sess.start_load_dataset(shards, rep, metric or "cosine", limit,
                                dtype=dtype or "float32")
        return dash.no_update

    @app.callback(Output("status", "children", allow_duplicate=True),
                  Input("search-btn", "n_clicks"),
                  State("plateau-mode", "value"),
                  State("search-opts", "value"), State("njobs", "value"),
                  State("mps", "value"), State("cover", "value"),
                  State("kpp", "value"), State("gain", "value"),
                  prevent_initial_call=True)
    def on_search(_n, mode, opts, njobs, mps, cover, kpp, gain):
        snap = sess.snapshot()
        if snap.pc is None:
            sess.set_status(msg="load a dataset first")
            return dash.no_update
        if mode == "off":
            sess.set_status(msg="choose auto-plateau or manual-plateau "
                                "to search")
            return dash.no_update
        # manual mode with a pending grid action: "search" applies it instead
        # of restarting the calibrated scan
        if (mode == "manual" and snap.scan is not None
                and (snap.selected or snap.pending)):
            sess.start_manual_apply(refine="refine" in (opts or []))
            return dash.no_update
        opts = opts or []
        sess.start_search(mode, "refine" in opts, "l1dtm" in opts,
                          "torch" if "torch" in opts else "numpy",
                          n_jobs=njobs, mps=mps, cover_kind=cover or "ball",
                          k=kpp, gain=gain)
        return dash.no_update

    _OVERLAY = {"display": "flex", "position": "fixed", "inset": "0",
                "background": "rgba(0,0,0,0.45)", "alignItems": "center",
                "justifyContent": "center", "zIndex": "1200"}
    _HIDDEN = {"display": "none"}
    _BTN = {"display": "inline-block"}

    def _start_load(rho, eps, opts, mps=None, minov=None, lopts=None,
                    njobs=None, cover=None, gain=None):
        opts = opts or []
        sess.start_load_scales(rho, eps, "l1dtm" in opts,
                               "torch" if "torch" in opts else "numpy",
                               mps=mps, min_overlap=minov,
                               with_diagrams="diagrams" in (lopts or []),
                               n_jobs=njobs, cover_kind=cover or "ball",
                               gain=gain)

    @app.callback(Output("confirm-wrap", "style"),
                  Output("confirm-msg", "children"),
                  Output("btn-load-viz", "style"),
                  Output("btn-apply-grid", "style"),
                  Input("load-btn", "n_clicks"), State("rho-in", "value"),
                  State("eps-in", "value"), State("search-opts", "value"),
                  State("mps", "value"), State("minov", "value"),
                  State("load-opts", "value"), State("njobs", "value"),
                  State("cover", "value"), State("gain", "value"),
                  prevent_initial_call=True)
    def on_load(_n, rho, eps, opts, mps, minov, lopts, njobs, cover, gain):
        snap = sess.snapshot()
        if snap.pc is None:
            sess.set_status(msg="load a dataset first")
            return _HIDDEN, "", _HIDDEN, _HIDDEN
        # outside manual-plateau there is nothing to disambiguate: load now
        if snap.mode != "manual" or snap.scan is None:
            _start_load(rho, eps, opts, mps, minov, lopts, njobs, cover, gain)
            return _HIDDEN, "", _HIDDEN, _HIDDEN
        filled = rho is not None and eps is not None
        parts = []
        if snap.selected:
            parts.append(f"restrict the grid to the {len(snap.selected)}"
                         " selected cell(s)")
        if snap.pending:
            parts.append("extend it ("
                         + ", ".join(sorted(snap.pending)) + ")")
        if parts and "refine" in (opts or []):
            parts.append("refine")
        action = " + ".join(parts)
        if filled and action:
            return (_OVERLAY,
                    f"Load the visualization with rho={rho:g}, eps={eps:g} — "
                    f"or {action}?", _BTN, _BTN)
        if filled:
            return (_OVERLAY,
                    f"Load the visualization with rho={rho:g}, eps={eps:g}?",
                    _BTN, _HIDDEN)
        if action:
            return _OVERLAY, action.capitalize() + "?", _HIDDEN, _BTN
        return (_OVERLAY,
                "Nothing to do: fill BOTH rho and eps, or select cells / "
                "mark grid extensions first.", _HIDDEN, _HIDDEN)

    @app.callback(Output("confirm-wrap", "style", allow_duplicate=True),
                  Input("btn-cancel", "n_clicks"), prevent_initial_call=True)
    def on_cancel(_n):
        return _HIDDEN

    @app.callback(Output("confirm-wrap", "style", allow_duplicate=True),
                  Input("btn-load-viz", "n_clicks"), State("rho-in", "value"),
                  State("eps-in", "value"), State("search-opts", "value"),
                  State("mps", "value"), State("minov", "value"),
                  State("load-opts", "value"), State("njobs", "value"),
                  State("cover", "value"), State("gain", "value"),
                  prevent_initial_call=True)
    def on_confirm_load(_n, rho, eps, opts, mps, minov, lopts, njobs, cover,
                        gain):
        _start_load(rho, eps, opts, mps, minov, lopts, njobs, cover, gain)
        return _HIDDEN

    @app.callback(Output("confirm-wrap", "style", allow_duplicate=True),
                  Input("btn-apply-grid", "n_clicks"),
                  State("search-opts", "value"), prevent_initial_call=True)
    def on_apply_grid(_n, opts):
        sess.start_manual_apply(refine="refine" in (opts or []))
        return _HIDDEN

    @app.callback(Output("rho-in", "value", allow_duplicate=True),
                  Output("eps-in", "value", allow_duplicate=True),
                  Output("mgrid", "figure"),
                  Input("mgrid", "clickData"), prevent_initial_call=True)
    def on_grid_click(click):
        nu = dash.no_update
        with sess.lock:
            scan, mode = sess.scan, sess.mode
        if not click or scan is None:
            return nu, nu, nu
        p = click["points"][0]
        # dash does not serialize customdata for heatmap points: map the
        # category labels back to grid indices
        xs = [f"{e:.3g}" for e in scan["epss"]]
        ys = [f"{r:.3g}" for r in scan["rhos"]]
        try:
            b = xs.index(str(p.get("x")))
            a = ys.index(str(p.get("y")))
        except ValueError:
            return nu, nu, nu
        rho = float(scan["rhos"][a])
        eps = float(scan["epss"][b])
        fig = nu
        if mode == "manual":
            # in place (dash.Patch + set_props): no version bump, no re-render
            cell = (a, b)
            with sess.lock:
                if cell in sess.selected_cells:
                    sess.selected_cells.discard(cell)
                else:
                    sess.selected_cells.add(cell)
                sess._sel_touched.add(cell)
                sel = frozenset(sess.selected_cells)
                touched = frozenset(sess._sel_touched)
            fig = _selection_patch(sel, touched)
            set_props("sel-info", {"children": _sel_info_text(len(sel))})
            sess.set_status(msg=f"{len(sel)} cell(s) selected")
        return round(rho, 6), round(eps, 6), fig

    @app.callback(Output("status", "children", allow_duplicate=True),
                  *[Input(_ext_id(k), "n_clicks") for k in _EXT_KEYS],
                  Input("clear-sel", "n_clicks"), prevent_initial_call=True)
    def on_ext(*_):
        # a re-mounted button may "fire" with no click: ignore it
        if not ctx.triggered or not ctx.triggered[0].get("value"):
            return dash.no_update
        trig = ctx.triggered_id
        if trig == "clear-sel":
            with sess.lock:
                touched = set(sess._sel_touched) | set(sess.selected_cells)
                sess.selected_cells = set()
                sess.pending_ext = set()
                sess._sel_touched = touched
                has_grid = sess.scan is not None and sess.det is not None
            if has_grid and touched:
                set_props("mgrid", {"figure": _selection_patch(frozenset(),
                                                               touched)})
            msg = "selection/extensions cleared"
        else:
            key = str(trig).removeprefix("ext-").replace("-", "_")
            with sess.lock:
                if key in sess.pending_ext:
                    sess.pending_ext.discard(key)
                else:
                    sess.pending_ext.add(key)
            msg = None
        snap = sess.snapshot()
        for k in _EXT_KEYS:
            set_props(_ext_id(k), {"style": _ext_style(k in snap.pending)})
        set_props("sel-info", {"children": _sel_info_text(len(snap.selected))})
        sess.set_status(msg=msg or ("pending extensions: "
                                    + (", ".join(sorted(snap.pending))
                                       or "none")))
        return sess.status_text()

    @app.callback(Output("status", "children"),
                  Output("render-version", "data"),
                  Input("tick", "n_intervals"), State("render-version", "data"),
                  prevent_initial_call=True)
    def on_tick(_n, rendered):
        # cheap: status text + version bump only; the heavy outputs come from
        # on_render, so a rebuild slower than the tick is never superseded
        with sess.lock:
            st = dict(sess.status)
        bump = st["version"] if st["version"] != (rendered or 0) else dash.no_update
        return AppSession._fmt_status(st), bump

    @app.callback(Output("grid-tabs", "children"),
                  Output("grid-tabs", "value"),
                  Output("grid-wrap", "style"),
                  Output("grid-token", "data"),
                  Output("manual-ctl", "style"),
                  Output("sel-info", "children"),
                  *[Output(_ext_id(k), "style") for k in _EXT_KEYS],
                  Output("map", "figure", allow_duplicate=True),
                  Output("viz-header", "children"),
                  Output("mapmode", "options", allow_duplicate=True),
                  Output("map-token", "data", allow_duplicate=True),
                  Output("rho-in", "value"), Output("eps-in", "value"),
                  Output("autofill-seen", "data"),
                  Output("explore-store", "data", allow_duplicate=True),
                  Output("sel_comp", "data", allow_duplicate=True),
                  Output("components", "children", allow_duplicate=True),
                  Input("render-version", "data"),
                  State("grid-tabs", "value"), State("grid-token", "data"),
                  State("map-token", "data"), State("mapmode", "value"),
                  State("autofill-seen", "data"),
                  prevent_initial_call=True)
    def on_render(_version, tab_value, grid_tok, map_tok, mapmode, af_seen):
        return _render_outputs(sess, tab_value, grid_tok, map_tok, mapmode,
                               af_seen)

    app._tagada_session = sess  # test/debug handle
    return app
