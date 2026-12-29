"""CT access for the organisers' newer stores: one level of a uint8 ZYX Zarr v3 array whose shards hold small
chunks packed with their vc-delta3d codec (names ending in ".vcd3d.zarr").

A shard is one object of up to a few hundred megabytes; its last bytes are an index (offset and length of every
inner chunk, then a CRC-32C). Only that index and the inner chunks a cutout touches are fetched, by byte range.
The codec itself is the organisers' package `vc-delta3d` (MIT); nothing is decoded here by hand. If it is not
installed, set VC_DELTA3D_PATH to a folder that holds an unpacked wheel of it.

Same contract as ct.CT: .shape, .chunks, .crop(origin, shape). A missing shard or inner chunk is sparse fill
(zeros); any other failure raises. Nothing is ever replaced by zeros silently.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from itertools import islice, product
import http.client
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from urllib.parse import urlsplit

import numpy as np

from .ct import atomic, digest, fetch, json_bytes, remote

MISSING = 2**64 - 1


def _crc32c_table():
    t = np.zeros(256, np.uint32)
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ (0x82F63B78 if c & 1 else 0)
        t[i] = c
    return [int(v) for v in t]


_TABLE = _crc32c_table()


def crc32c(data):
    """CRC-32C (Castagnoli), the checksum Zarr v3 puts after a shard index."""
    c = 0xFFFFFFFF
    for b in data:
        c = _TABLE[(c ^ b) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


def decoder():
    """The organisers' codec object (decode(bytes) -> bytes)."""
    try:
        import vc_delta3d
    except ImportError:
        path = os.environ.get("VC_DELTA3D_PATH")
        if not path:
            raise ImportError("this volume is packed with the vc-delta3d codec: install the package vc-delta3d, "
                              "or set VC_DELTA3D_PATH to a folder holding an unpacked wheel of it") from None
        sys.path.insert(0, path)
        import vc_delta3d
    return vc_delta3d.Delta3D()


def is_v3(source):
    """True if `source` (a store or one of its levels) is a Zarr v3 node."""
    path = str(source).rstrip("/")
    if not remote(path):
        return (Path(path) / "zarr.json").exists()
    try:
        return fetch(path + "/zarr.json", 8 * 1024**2, missing=True) is not None
    except Exception:
        return False


class _Ranges:
    """Byte ranges of public objects over connections that are kept open (one per thread)."""

    def __init__(self, base):
        u = urlsplit(base)
        if u.username or u.password or u.query or u.fragment:
            raise ValueError("use a public URL without credentials or query parameters")
        self.scheme, self.host, self.root = u.scheme, u.netloc, u.path.rstrip("/")
        self.local = threading.local()

    def _conn(self, fresh=False):
        c = getattr(self.local, "c", None)
        if c is None or fresh:
            if c is not None:
                c.close()
            cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
            c = self.local.c = cls(self.host, timeout=60)
        return c

    def get(self, name, start=None, length=None, suffix=None):
        """Bytes [start, start + length) of an object, or its last `suffix` bytes. None if the object is missing."""
        rng = f"bytes=-{suffix}" if suffix else f"bytes={start}-{start + length - 1}"
        want = suffix if suffix else length
        for attempt in range(5):
            try:
                c = self._conn(fresh=attempt > 0)
                c.request("GET", f"{self.root}/{name}", headers={"Range": rng, "User-Agent": "counterface"})
                r = c.getresponse()
                body = r.read()
                if r.status == 404:
                    return None
                if r.status in (200, 206) and len(body) == want:
                    return body
                if r.status == 206 and suffix and len(body) < want:
                    return body                                  # an object shorter than the index: caller rejects it
                if r.status < 500 and r.status not in (408, 429):
                    raise IOError(f"HTTP {r.status} for {name} ({rng}), {len(body)} bytes")
            except (http.client.HTTPException, OSError, TimeoutError) as exc:
                if attempt == 4:
                    raise IOError(f"cannot read {name} ({rng}): {exc}") from exc
            time.sleep(2**attempt)
        raise IOError(f"cannot read {name} ({rng})")


def _local_range(root, name, start=None, length=None, suffix=None):
    p = Path(root) / name
    if not p.exists():
        return None
    with open(p, "rb") as f:
        if suffix:
            size = p.stat().st_size
            f.seek(max(0, size - suffix))
            return f.read(suffix)
        f.seek(start)
        return f.read(length)


class CT3:
    """One level of a Zarr v3 store with shards of vc-delta3d chunks. Bounded LRU, optional cache folder for URLs."""

    def __init__(self, source, readers=4, cache_mb=128, cache_dir=None):
        path = str(source).rstrip("/")
        self.net = remote(path)
        if not self.net:
            path = str(Path(path).resolve())
        self.folder = Path(cache_dir) / digest(path.encode()) if self.net and cache_dir is not None else None
        meta = (self.folder / "metadata.json") if self.folder else None
        if meta and meta.exists():
            rec = json.loads(meta.read_bytes())
            self.source, self.info = rec["source"], rec["info"]
            if self.source not in (path, path + "/0"):
                raise ValueError("mismatched volume cache")
        else:
            self.source = path
            info = json.loads(fetch(path + "/zarr.json", 8 * 1024**2))
            if info.get("node_type") == "group":                      # a store: take its first level
                self.source = path + "/0"
                info = json.loads(fetch(self.source + "/zarr.json", 8 * 1024**2))
            self.info = info
            if meta:
                atomic(meta, json_bytes(dict(source=self.source, info=self.info)))
        m = self.info
        try:
            self.shape = tuple(m["shape"])
            self.shard = tuple(m["chunk_grid"]["configuration"]["chunk_shape"])
            key = m.get("chunk_key_encoding", {"name": "default"})
            self.sep = (key.get("configuration") or {}).get("separator", "/")
            (sh,) = m["codecs"]
            cfg = sh["configuration"]
            self.chunks = tuple(cfg["chunk_shape"])
            inner = [c["name"] for c in cfg["codecs"]]
            index = [c["name"] for c in cfg["index_codecs"]]
            good = (m["zarr_format"] == 3 and m["node_type"] == "array" and m["data_type"] == "uint8" and m["fill_value"] == 0
                    and m["chunk_grid"]["name"] == "regular" and key["name"] == "default" and sh["name"] == "sharding_indexed"
                    and inner == ["bytes", "vc-delta3d"] and index == ["bytes", "crc32c"] and cfg.get("index_location", "end") == "end"
                    and len(self.shape) == len(self.shard) == len(self.chunks) == 3
                    and all(isinstance(n, int) and n > 0 for n in self.shape + self.shard + self.chunks)
                    and all(s % c == 0 for s, c in zip(self.shard, self.chunks)))
        except (KeyError, TypeError, ValueError):
            good = False
        if not good:
            raise ValueError("expected a zero-filled ZYX uint8 Zarr v3 array with shards of [bytes, vc-delta3d] chunks")
        self.per = tuple(s // c for s, c in zip(self.shard, self.chunks))          # inner chunks per shard, each axis
        self.index_bytes = 16 * math.prod(self.per) + 4
        self.block_bytes = math.prod(self.chunks)
        if self.block_bytes > 256 * 1024**2:
            raise ValueError("inner chunks larger than 256 MiB are not supported")
        self.codec = decoder()
        self.ranges = _Ranges(self.source) if self.net else None
        self.max_blocks = max(0, int(cache_mb * 1024**2) // self.block_bytes)
        self.bytes = 0
        self.lru = OrderedDict()
        self.indexes = {}
        self.lock = threading.Lock()
        self.index_locks = {}
        self.readers = max(1, min(int(readers), 32))
        self.pool = ThreadPoolExecutor(max_workers=self.readers)

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.lru.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _get(self, name, **kw):
        return self.ranges.get(name, **kw) if self.net else _local_range(self.source, name, **kw)

    def _index(self, s):
        """Offsets and lengths [n, 2] of the inner chunks of shard s, or None if the shard does not exist."""
        with self.lock:
            if s in self.indexes:
                return self.indexes[s]
            gate = self.index_locks.setdefault(s, threading.Lock())
        with gate:
            with self.lock:
                if s in self.indexes:
                    return self.indexes[s]
            name = "c" + self.sep + self.sep.join(map(str, s))
            f = (self.folder / "index" / ".".join(map(str, s))) if self.folder else None
            if f is not None and f.exists():
                raw = f.read_bytes() or None
            else:
                raw = self._get(name, suffix=self.index_bytes)
                if raw is not None and len(raw) != self.index_bytes:
                    raise IOError(f"shard {self.source}/{name} is shorter than its index")
                if raw is not None and int.from_bytes(raw[-4:], "little") != crc32c(raw[:-4]):
                    raise IOError(f"damaged index in shard {self.source}/{name}")
                if f is not None:
                    atomic(f, raw or b"")
            table = None if raw is None else np.frombuffer(raw[:-4], "<u8").reshape(-1, 2)
            with self.lock:
                self.indexes[s] = table
            return table

    def _read(self, ijk):
        """One inner chunk by its place in the whole array's grid of inner chunks. None = sparse fill."""
        with self.lock:
            if ijk in self.lru:
                self.lru.move_to_end(ijk)
                return self.lru[ijk]
        s = tuple(i // p for i, p in zip(ijk, self.per))
        within = tuple(i % p for i, p in zip(ijk, self.per))
        n = (within[0] * self.per[1] + within[1]) * self.per[2] + within[2]
        table = self._index(s)
        raw = None
        f = (self.folder / "c" / ".".join(map(str, s)) / str(n)) if self.folder else None
        cached = f is not None and f.exists()
        if cached:
            raw = f.read_bytes() or None
        elif table is not None:
            off, size = int(table[n, 0]), int(table[n, 1])
            if not (off == MISSING and size == MISSING):
                if size <= 0 or size > 2 * self.block_bytes + 65536:
                    raise IOError(f"implausible inner chunk size {size} in shard {s} of {self.source}")
                name = "c" + self.sep + self.sep.join(map(str, s))
                raw = self._get(name, start=off, length=size)
                if raw is None or len(raw) != size:
                    raise IOError(f"inner chunk {n} of shard {s} of {self.source} could not be read")
        result = None
        if raw is not None:
            data = self.codec.decode(raw)
            result = np.frombuffer(data, np.uint8)
            if result.size != self.block_bytes:
                raise IOError(f"invalid decoded chunk {n} of shard {s} of {self.source}")
            result = result.reshape(self.chunks)
        if f is not None and not cached:
            atomic(f, raw or b"")
        with self.lock:
            if raw is not None and not cached:
                self.bytes += len(raw)
            if self.max_blocks:
                self.lru[ijk] = result
                while len(self.lru) > self.max_blocks:
                    self.lru.popitem(last=False)
        return result

    def crop(self, origin, shape):
        """Strict half-open ZYX cutout, no implicit outside context or padding."""
        lo, shape = np.asarray(origin, dtype=np.int64), np.asarray(shape, dtype=np.int64)
        hi = lo + shape
        if lo.shape != (3,) or shape.shape != (3,) or (lo < 0).any() or (shape <= 0).any() or (hi > self.shape).any():
            raise ValueError("CT crop outside volume")
        out = np.zeros(tuple(shape), np.uint8)
        keys = product(*(range(a // c, (b - 1) // c + 1) for a, b, c in zip(lo, hi, self.chunks)))

        def copy(key):
            brick = self._read(key)
            if brick is None:
                return
            start = np.array(key) * self.chunks
            a, b = np.maximum(start, lo), np.minimum(start + self.chunks, hi)
            out[tuple(map(slice, a - lo, b - lo))] = brick[tuple(map(slice, a - start, b - start))]

        while batch := list(islice(keys, 4 * self.readers)):
            # Disjoint writes. Exhaust the iterator to propagate all storage errors.
            list(self.pool.map(copy, batch))
        return out


def open_volume(source, **kw):
    """A volume level by its kind: Zarr v3 with vc-delta3d shards (CT3) or plain Zarr v2 (ct.CT)."""
    if is_v3(source):
        return CT3(source, **kw)
    from .ct import CT
    return CT(source, **kw)
