"""Load representations and metadata into PointClouds.

Supports .npy arrays and directories, and WebDataset tar shards whose samples
carry representations (``.npy``/``.npz``/``.pth``) and a ``.json`` metadata
record. WebDataset features are cached as memmapped ``.npy`` files (location:
``cache_dir`` > ``$TAGADA_CACHE_DIR`` > ``<shard dir>/.tagada_cache``).
Cached metadata is a pandas pickle: only use cache directories you trust.
"""

from __future__ import annotations

import hashlib
import io as _io
import json
import os
import re
import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .pointcloud import PointCloud


def load_npy(path: str | Path, metadata: str | Path | pd.DataFrame | None = None,
             metric: str = "euclidean", name: str | None = None) -> PointCloud:
    """Load a PointCloud from a single (n, d) .npy array.

    ``metadata`` is a csv/parquet/json path or a DataFrame."""
    x = np.load(path)
    md = _load_metadata(metadata)
    return PointCloud(x, metadata=md, metric=metric, name=name or Path(path).stem)


def load_npy_dir(path: str | Path, pattern: str = "*.npy", metric: str = "euclidean",
                 name: str | None = None) -> PointCloud:
    """Stack every .npy file of a directory (sorted by name) into one cloud.

    File names are kept as metadata column "file"."""
    files = sorted(Path(path).glob(pattern))
    if not files:
        raise FileNotFoundError(f"no files matching {pattern} in {path}")
    rows = [np.load(f).reshape(-1) for f in files]
    md = pd.DataFrame({"file": [f.name for f in files]})
    return PointCloud(np.stack(rows), metadata=md, metric=metric,
                      name=name or Path(path).name)


def _load_metadata(metadata) -> pd.DataFrame | None:
    if metadata is None or isinstance(metadata, pd.DataFrame):
        return metadata
    p = Path(metadata)
    if p.suffix == ".csv":
        return pd.read_csv(p)
    if p.suffix in (".parquet", ".pq"):
        return pd.read_parquet(p)
    if p.suffix == ".json":
        return pd.read_json(p)
    raise ValueError(f"unsupported metadata format: {p.suffix}")


_NPY_HEADERS: dict[bytes, tuple] = {}  # raw .npy header -> (shape, fortran, dtype)


def _decode_npy(data: bytes) -> np.ndarray:
    """Decode .npy bytes like np.load, caching parsed headers shared across samples."""
    from numpy.lib import format as npf

    major = data[6] if data[:6] == npf.MAGIC_PREFIX else None
    if major == 1:
        start = 10 + int.from_bytes(data[8:10], "little")
    elif major == 2:
        start = 12 + int.from_bytes(data[8:12], "little")
    else:  # not .npy, or the rare utf-8 header version 3.0
        return np.load(_io.BytesIO(data))
    hdr = data[:start]
    info = _NPY_HEADERS.get(hdr)
    if info is None:
        fp = _io.BytesIO(hdr)
        npf.read_magic(fp)
        info = (npf.read_array_header_1_0(fp) if major == 1
                else npf.read_array_header_2_0(fp))
        if info[2].hasobject:
            return np.load(_io.BytesIO(data))
        if len(_NPY_HEADERS) > 256:  # e.g. variable token counts
            _NPY_HEADERS.clear()
        _NPY_HEADERS[hdr] = info
    shape, fortran, dtype = info
    count = int(np.prod(shape, dtype=np.int64))
    arr = np.frombuffer(data, dtype=dtype, count=count, offset=start).copy()
    if fortran:
        return arr.reshape(shape[::-1]).transpose()
    return arr.reshape(shape)


def _decode_rep(key: str, data: bytes) -> np.ndarray | None:
    if key.endswith("npy"):
        return _decode_npy(data)
    if key.endswith("npz"):
        z = np.load(_io.BytesIO(data))
        return z[z.files[0]]
    if key.endswith(("pth", "pt")):
        import torch  # optional dependency

        return torch.load(_io.BytesIO(data), map_location="cpu").numpy()
    return None


def _iter_tar_samples(path: str | Path, want=None):
    """Yield wds-style samples of a local shard; `want(ext)` filters members read."""
    import tarfile

    current_key, sample = None, {}
    with tarfile.open(path) as tf:
        k = 0
        while True:
            member = tf.next()
            if member is None:
                break
            k += 1
            if k % 4096 == 0:  # tarfile keeps every TarInfo: bound the list
                tf.members = []
            if not member.isfile():
                continue
            base, _, ext = member.name.partition(".")
            if base != current_key:
                if sample:
                    yield sample
                current_key, sample = base, {"__key__": base}
            if want is not None and not want(ext):
                continue
            sample[ext] = tf.extractfile(member).read()
    if sample:
        yield sample


def _expand_shards(urls) -> list[str]:
    """Normalize shard args to a list, expanding local glob patterns."""
    import glob as _glob

    if isinstance(urls, (str, Path)):
        urls = [urls]
    out: list[str] = []
    for u in urls:
        u = str(u)
        if "://" in u or u.startswith("pipe:"):
            out.append(u)
            continue
        matches = sorted(_glob.glob(u))
        if matches:
            out.extend(matches)
        elif any(c in u for c in "*?[") is False:
            out.append(u)  # a plain path that doesn't exist yet -> let it error later
        else:
            raise FileNotFoundError(f"no shards match pattern: {u}")
    return out


def _is_remote(u: str) -> bool:
    return "://" in u or u.startswith("pipe:")


def _iter_samples(urls, want=None):
    """Yield samples from local shards (tarfile) or remote/pipe URLs (webdataset)."""
    local = _expand_shards(urls)
    if all(not _is_remote(u) for u in local):
        for u in local:
            yield from _iter_tar_samples(u, want)
    else:
        import webdataset as wds

        yield from wds.WebDataset(local, shardshuffle=False)


REP_SUFFIXES = ("npy", "npz", "pth", "pt")


def _member_filter(names, meta_key: str | None, reps: bool = True):
    """Build `want(ext)` accepting the metadata entry and the entries of `names`."""
    exact: set[str] = set()
    bare: tuple[str, ...] = ()
    if names is not None:
        for nm in names:
            exact.add(nm)
            exact.update(f"{nm}.{s}" for s in REP_SUFFIXES)
        bare = tuple(nm for nm in names if nm in REP_SUFFIXES)
    meta_tail = None if meta_key is None else "." + meta_key

    def want(ext: str) -> bool:
        if meta_key is not None and (ext == meta_key or ext.endswith(meta_tail)):
            return True
        if not reps:
            return False
        if names is None:
            return ext.rpartition(".")[2] in REP_SUFFIXES
        return ext in exact or (bool(bare) and ext.endswith(bare))

    return want


def discover_representations(urls, peek: int = 1) -> list[str]:
    """Return the representation names found in the first `peek` samples.

    ``<id>.<model>.npy`` gives "model"; a bare ``<id>.npy`` gives "npy"."""
    names: set[str] = set()
    if peek <= 0:
        return []
    it = _iter_samples(urls, _member_filter(None, None))  # features only
    for i, sample in enumerate(it):
        for k in sample:
            if k == "__key__":
                continue
            head, _, tail = k.rpartition(".")
            if tail in REP_SUFFIXES:
                names.add(head or tail)
        if i + 1 >= peek:  # stop before decoding one more sample
            break
    it.close()
    return sorted(names)


def _resolve_rep_key(sample: dict, name: str) -> str | None:
    """Return the sample entry holding representation `name`."""
    if name in sample:  # exact key ("model1.npy" or bare "npy")
        return name
    for s in REP_SUFFIXES:
        if f"{name}.{s}" in sample:
            return f"{name}.{s}"
    if name in REP_SUFFIXES:  # bare suffix: first entry with that extension
        for k in sorted(sample):
            if k != "__key__" and k.endswith(name):
                return k
    return None


def _extract_meta(sample: dict, meta_key: str, meta_fields, i: int) -> dict:
    meta: dict = {"key": sample.get("__key__", str(i))}
    for k, v in sample.items():
        if k == meta_key or k.endswith("." + meta_key):
            record = json.loads(v)
            if meta_fields is not None:
                record = {f: record.get(f) for f in meta_fields}
            else:
                record = {kk: vv for kk, vv in record.items()
                          if np.isscalar(vv) or vv is None}
            meta.update(record)
    return meta


def _pool_rep(arr: np.ndarray, pool: str | None, dtype) -> np.ndarray:
    """Reduce an entry over all but its last axis by `pool`, or flatten it."""
    a = np.asarray(arr)
    if a.ndim <= 1 or pool in (None, "none", "flatten"):
        return a.reshape(-1).astype(dtype, copy=False)
    a2 = a.reshape(-1, a.shape[-1]).astype(dtype, copy=False)
    if pool == "mean":
        return a2.mean(axis=0)
    if pool == "first":
        return a2[0]
    if pool == "last":
        return a2[-1]
    if pool == "max":
        return a2.max(axis=0)
    raise ValueError(f"unknown pool {pool!r}")


CACHE_ENV = "TAGADA_CACHE_DIR"
_CACHE_VERSION = 1


class _NpyAppender:
    """Stream rows into a .npy file of unknown length, fixing the header on close."""

    def __init__(self, path: Path, dtype, row_shape):
        from numpy.lib import format as npf

        self.path, self.dtype = Path(path), np.dtype(dtype)
        self.row_shape = tuple(int(v) for v in row_shape)
        self._npf = npf
        row_bytes = max(1, self.dtype.itemsize * int(np.prod(self.row_shape)))
        self.buf = np.empty((max(1, (16 << 20) // row_bytes),) + self.row_shape,
                            dtype=self.dtype)
        self.k = self.n = 0
        self.f = open(self.path, "wb")
        self._header(0)
        self.data_offset = self.f.tell()

    def _header(self, n: int):
        self._npf.write_array_header_1_0(self.f, {
            "descr": self._npf.dtype_to_descr(self.dtype),
            "fortran_order": False, "shape": (n,) + self.row_shape})

    def append(self, v: np.ndarray):
        if v.shape != self.row_shape:
            raise ValueError("all input arrays must have the same shape "
                             f"(got {v.shape}, expected {self.row_shape})")
        self.buf[self.k] = v
        self.k += 1
        if self.k == len(self.buf):
            self._flush()

    def _flush(self):
        if self.k:
            self.f.write(self.buf[:self.k].data)
            self.n += self.k
            self.k = 0

    def close(self) -> int:
        self._flush()
        self.f.seek(0)
        self._header(self.n)
        if self.f.tell() != self.data_offset:
            raise RuntimeError("npy header size changed")  # cannot happen
        self.f.close()
        return self.n

    def abort(self):
        try:
            self.f.close()
        finally:
            self.path.unlink(missing_ok=True)


class _ListSink:
    """In-RAM sink for the non-memmap path."""

    def __init__(self):
        self.rows: list[np.ndarray] = []

    def append(self, v):
        self.rows.append(v)


def _scan(shards, names, rep_names_needed, want_meta, meta_key, meta_fields,
          limit, pool, dtype, progress, make_sink):
    """Read the samples once; returns (names, sinks, metas, pooled_shapes, count)."""
    need = None if rep_names_needed is None else list(rep_names_needed)
    want = _member_filter(need, meta_key if want_meta else None,
                          reps=need is None or bool(need))
    sinks: dict = {}
    metas: list[dict] = []
    pooled: dict[str, tuple] = {}
    it = _iter_samples(shards, want)
    if progress:
        from tqdm import tqdm

        it = tqdm(it, total=limit, desc="loading webdataset", unit=" samples")
    count = 0
    for i, sample in enumerate(it):
        if limit is not None and i >= limit:
            break
        if names is None:
            names = sorted(
                (k.rpartition(".")[0] or k) for k in sample
                if k != "__key__" and k.rpartition(".")[2] in REP_SUFFIXES
            )
            if not names:
                raise ValueError("no representation entries found in first sample")
        if need is None:
            need = list(names)
        for name in need:
            k = _resolve_rep_key(sample, name)
            if k is None:
                raise KeyError(
                    f"sample {sample.get('__key__')} has no representation {name!r}"
                )
            raw = _decode_rep(k, sample[k])
            if np.ndim(raw) > 1 and name not in pooled:
                pooled[name] = tuple(np.shape(raw))
            vec = _pool_rep(raw, pool, dtype)
            if name not in sinks:
                sinks[name] = make_sink(name, vec)
            sinks[name].append(vec)
        if want_meta:
            metas.append(_extract_meta(sample, meta_key, meta_fields, i))
        count += 1
    if count == 0:
        raise ValueError("no samples read from webdataset")
    return names, sinks, metas, pooled, count


def _resolve_cache_dir(shards: list[str], cache_dir) -> Path | None:
    if cache_dir is not None:
        d = Path(cache_dir)
    elif os.environ.get(CACHE_ENV):
        d = Path(os.environ[CACHE_ENV])
    elif shards and not any(_is_remote(u) for u in shards):
        d = Path(shards[0]).resolve().parent / ".tagada_cache"
    else:
        return None  # remote shards and no cache dir: in-RAM
    try:
        d.mkdir(parents=True, exist_ok=True)
        probe = d / f".probe-{os.getpid()}"
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as e:
        warnings.warn(f"feature cache dir {d} is not writable ({e}); loading "
                      "in RAM (pass cache_dir=... or set $TAGADA_CACHE_DIR)",
                      stacklevel=3)
        return None
    return d


def _fingerprint(shards: list[str]) -> list:
    fp = []
    for u in shards:
        if _is_remote(u):
            fp.append([u])
        else:
            st = os.stat(u)
            fp.append([str(Path(u).resolve()), st.st_size, st.st_mtime_ns])
    return fp


def _digest(key: dict) -> str:
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:20]


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:48]


def _read_sidecar(path: Path, key: dict) -> dict | None:
    try:
        side = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return side if side.get("key") == json.loads(json.dumps(key)) else None


def _write_json_atomic(path: Path, obj: dict):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _commit(tmp: Path, final: Path) -> Path:
    """Atomically rename tmp to final; return tmp if Windows refuses (mapped file)."""
    try:
        os.replace(tmp, final)
        return final
    except OSError:
        return tmp


def _load_cached(shards, names, meta_key, meta_fields, limit, pool, dtype,
                 progress, cdir: Path):
    fp = _fingerprint(shards)
    if names is None:
        names = discover_representations(shards)
        if not names:
            raise ValueError("no representation entries found in first sample")
    base = {"v": _CACHE_VERSION, "shards": fp, "limit": limit}
    mkey = dict(base, meta_key=meta_key, meta_fields=meta_fields)
    mstem = f"{_digest(mkey)}.meta"
    rkeys = {nm: dict(base, rep=nm, dtype=np.dtype(dtype).str, pool=pool)
             for nm in names}
    rstem = {nm: f"{_digest(k)}.{_safe(nm)}" for nm, k in rkeys.items()}

    md, n_meta = None, None
    side = _read_sidecar(cdir / f"{mstem}.json", mkey)
    if side is not None and (cdir / f"{mstem}.pkl").exists():
        md = pd.read_pickle(cdir / f"{mstem}.pkl")
        n_meta = len(md)
    arrays, pooled, missing = {}, {}, []
    for nm in names:
        side = _read_sidecar(cdir / f"{rstem[nm]}.json", rkeys[nm])
        f = cdir / f"{rstem[nm]}.npy"
        if side is not None and f.exists() and (n_meta is None or side["n"] == n_meta):
            arrays[nm] = np.load(f, mmap_mode="r")
            if side.get("pooled_shape"):
                pooled[nm] = tuple(side["pooled_shape"])
        else:
            missing.append(nm)
    ns = {len(a) for a in arrays.values()} | ({n_meta} if n_meta is not None else set())
    if len(ns) > 1:  # inconsistent entries: rebuild everything
        arrays, pooled, missing, md, n_meta = {}, {}, list(names), None, None
    if missing or md is None:
        tag = f"{os.getpid()}.tmp"
        tmp_files: dict[str, Path] = {}
        appenders: list[_NpyAppender] = []

        def make_sink(name, first):
            path = cdir / f"{rstem[name]}.npy.{tag}"
            tmp_files[name] = path
            appenders.append(_NpyAppender(path, dtype, first.shape))
            return appenders[-1]

        try:
            _, sinks, metas, pooled_new, count = _scan(
                shards, list(names), missing, md is None, meta_key, meta_fields,
                limit, pool, dtype, progress, make_sink)
            for sk in sinks.values():
                sk.close()
        except BaseException:
            for ap in appenders:  # close the handles first (Windows), then delete
                ap.abort()
            raise
        known = {len(a) for a in arrays.values()} | (
            {n_meta} if n_meta is not None else set())
        if known and known != {count}:
            for path in tmp_files.values():
                path.unlink(missing_ok=True)
            raise RuntimeError("cached features/metadata do not match the "
                               f"shards; delete {cdir} and retry")
        for nm in missing:
            final = _commit(tmp_files[nm], cdir / f"{rstem[nm]}.npy")
            if final.name.endswith(".npy"):
                _write_json_atomic(cdir / f"{rstem[nm]}.json", {
                    "key": rkeys[nm], "n": count,
                    "pooled_shape": list(pooled_new.get(nm, ())) or None})
            arrays[nm] = np.load(final, mmap_mode="r")
            if nm in pooled_new:
                pooled[nm] = pooled_new[nm]
        if md is None:
            md = pd.DataFrame(metas)
            mtmp = cdir / f"{mstem}.pkl.{tag}"
            md.to_pickle(mtmp)
            final = _commit(mtmp, cdir / f"{mstem}.pkl")
            if final.name.endswith(".pkl"):
                _write_json_atomic(cdir / f"{mstem}.json",
                                   {"key": mkey, "n": count})
    return {nm: arrays[nm] for nm in names}, md, pooled


def load_webdataset_multi(
    urls: str | Iterable[str],
    rep_names: Iterable[str] | None = None,
    meta_key: str = "json",
    meta_fields: Iterable[str] | None = None,
    limit: int | None = None,
    metric: str = "euclidean",
    pool: str | None = "mean",
    dtype=np.float32,
    progress: bool = True,
    dist_backend: str = "sklearn",
    memmap: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, PointCloud]:
    """Load WebDataset representations as {name: PointCloud} sharing one metadata frame.

    Samples look like ``<id>.json`` + ``<id>.<model>.npy`` + ...;
    `rep_names=None` discovers the names from the first sample. `meta_fields`
    selects json fields (None = all scalar fields); ``__key__`` is column
    "key". Entries are cast to `dtype` and multi-dimensional ones (e.g. tokens
    (T, d)) are reduced by `pool` ("mean", "first", "last", "max"; None
    flattens). With `memmap=True` features are cached as ``.npy`` files under
    `cache_dir` and returned as read-only memmaps; identical calls reuse them.
    """
    shards = _expand_shards(urls)
    names: list[str] | None = list(rep_names) if rep_names is not None else None
    meta_fields = list(meta_fields) if meta_fields is not None else None
    dtype = np.dtype(dtype)
    cdir = _resolve_cache_dir(shards, cache_dir) if memmap else None
    if cdir is not None:
        arrays, md, pooled_shapes = _load_cached(
            shards, names, meta_key, meta_fields, limit, pool, dtype,
            progress, cdir)
    else:
        names, sinks, metas, pooled_shapes, _ = _scan(
            shards, names, names, True, meta_key, meta_fields, limit, pool,
            dtype, progress, lambda name, first: _ListSink())
        md = pd.DataFrame(metas)
        arrays = {}
        for name in list(sinks):  # free each row list right after stacking
            arrays[name] = np.stack(sinks.pop(name).rows)
    if pooled_shapes:
        how = pool if pool not in (None, "none", "flatten") else "flatten"
        warnings.warn(
            f"multi-dimensional representation entries reduced via {how!r}: "
            + ", ".join(f"{n} {s}" for n, s in pooled_shapes.items()),
            stacklevel=2,
        )
    return {
        name: PointCloud(arr, metadata=md, metric=metric, name=name,
                         dist_backend=dist_backend)
        for name, arr in arrays.items()
    }


def load_webdataset(
    urls: str | Iterable[str],
    rep_key: str = "npy",
    meta_key: str = "json",
    meta_fields: Iterable[str] | None = None,
    limit: int | None = None,
    metric: str = "euclidean",
    name: str | None = None,
    memmap: bool = True,
    cache_dir: str | Path | None = None,
) -> PointCloud:
    """Load one representation of WebDataset tar shards as a PointCloud.

    rep_key    : representation name ("model1") or bare extension ("npy").
    meta_key   : extension of the metadata entry ("json").
    meta_fields: keep only these metadata fields (None = all scalar fields).
    limit      : stop after this many samples.
    memmap, cache_dir : see `load_webdataset_multi`.
    """
    clouds = load_webdataset_multi(
        urls, [rep_key], meta_key=meta_key, meta_fields=meta_fields,
        limit=limit, metric=metric, memmap=memmap, cache_dir=cache_dir,
    )
    pc = clouds[rep_key]
    pc.name = name or (rep_key if rep_key not in REP_SUFFIXES else "webdataset")
    return pc
