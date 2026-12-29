"""CT access: level 0 of a uint8 ZYX OME-Zarr v2 array, from a local folder or a public URL.

Bricks are fetched on demand, kept in a bounded memory cache and, for URLs, in an optional folder on disk.
A missing brick is sparse fill (zeros); any other failure raises. Nothing is ever replaced by zeros silently.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import islice, product
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

import numpy as np


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(record):
    return (json.dumps(record, sort_keys=True, allow_nan=False) + "\n").encode()


def atomic(path, data):
    """Same-directory replacement. A partially written file is never a checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".part-", delete=False
    ) as f:
        try:
            f.write(data)
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def remote(path):
    return str(path).startswith(("https://", "http://"))


def fetch(path, limit, missing=False):
    """Public URLs only. A 404 may be sparse fill. Never substitute zeros on failure."""
    if not remote(path):
        try:
            return Path(path).read_bytes()
        except FileNotFoundError:
            if missing:
                return None
            raise
    url = urlsplit(path)
    if url.username or url.password or url.query or url.fragment:
        raise ValueError("use a public URL without credentials or query parameters")
    for attempt in range(4):
        try:
            with urlopen(path, timeout=40) as response:
                if response.status != 200:
                    raise IOError(f"HTTP {response.status} for {path}")
                raw = response.read(limit + 1)
                if len(raw) > limit:
                    raise ValueError(f"{path} exceeds {limit} bytes")
                size = response.headers.get("Content-Length")
                if size is not None and int(size) != len(raw):
                    raise IOError(f"truncated {path}")
                return raw
        except HTTPError as exc:
            if missing and exc.code == 404:
                return None
            if (exc.code < 500 and exc.code not in (408, 429)) or attempt == 3:
                raise
        except (URLError, TimeoutError, OSError):
            if attempt == 3:
                raise
        time.sleep(2**attempt)


class CT:
    """Read L0 from a local path or public URL. Bounded LRU, optional persistent URL cache."""

    def __init__(self, source, readers=4, cache_mb=128, cache_dir=None):
        path = str(source).rstrip("/")
        self.net = remote(path)
        if not self.net:
            path = str(Path(path).resolve())
        self.folder = (
            Path(cache_dir) / digest(path.encode())
            if self.net and cache_dir is not None
            else None
        )
        meta = (self.folder / "metadata.json") if self.folder else None
        if meta and meta.exists():
            rec = json.loads(meta.read_bytes())
            self.source, self.info = rec["source"], rec["info"]
            if self.source not in (path, path + "/0"):
                raise ValueError("mismatched volume cache")
        else:
            self.source = path
            try:
                raw = fetch(path + "/.zarray", 65536, missing=True)
            except HTTPError as exc:
                if exc.code != 403:
                    raise
                raw = None  # Some stores forbid probing a group for the array marker.
            if raw is None:
                self.source += "/0"
                raw = fetch(self.source + "/.zarray", 65536)
            self.info = json.loads(raw)
            if meta:
                atomic(meta, json_bytes(dict(source=self.source, info=self.info)))
        m = self.info
        self.shape = tuple(m["shape"])
        self.chunks = tuple(m["chunks"])
        self.sep = m.get("dimension_separator", ".")
        if not (
            m["zarr_format"] == 2
            and m["dtype"] in ("|u1", "uint8", "u1")
            and len(self.shape) == len(self.chunks) == 3
            and m["order"] == "C"
            and all(isinstance(n, int) and n > 0 for n in self.shape + self.chunks)
            and self.sep in (".", "/")
            and m["fill_value"] in (0, None)
            and not m.get("filters")
        ):
            raise ValueError("expected C-order zero-filled ZYX uint8 Zarr v2")
        self.block_bytes = math.prod(self.chunks)
        if self.block_bytes > 256 * 1024**2:
            raise ValueError("input bricks larger than 256 MiB are not supported")
        self.codec = None
        if m["compressor"]:
            from numcodecs import get_codec

            if m["compressor"]["id"] not in ("blosc", "zstd", "zlib", "gzip", "lz4"):
                raise ValueError("unsupported input compressor")
            self.codec = get_codec(m["compressor"])
        self.max_blocks = max(0, int(cache_mb * 1024**2) // self.block_bytes)
        self.bytes = 0
        self.lru = OrderedDict()
        self.lock = threading.Lock()
        self.readers = max(1, min(int(readers), 32, 256 * 1024**2 // self.block_bytes))
        self.pool = ThreadPoolExecutor(max_workers=self.readers)

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.lru.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _read(self, ijk):
        with self.lock:
            if ijk in self.lru:
                self.lru.move_to_end(ijk)
                return self.lru[ijk]
        name = self.sep.join(map(str, ijk))
        f = (self.folder / name) if self.folder else None
        cached = f and f.exists()
        if cached:
            raw = f.read_bytes() or None
        else:
            raw = fetch(
                self.source + "/" + name, 2 * self.block_bytes + 65536, missing=True
            )
        result = None
        if raw is not None:
            data = self.codec.decode(raw) if self.codec else raw
            result = np.frombuffer(data, np.uint8)
            if result.size != self.block_bytes:
                raise IOError(f"invalid decompressed brick {self.source}/{name}")
            result = result.reshape(self.chunks)
        if f and not cached:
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
        lo, shape = np.asarray(origin, dtype=np.int64), np.asarray(
            shape, dtype=np.int64
        )
        hi = lo + shape
        if (
            lo.shape != (3,)
            or shape.shape != (3,)
            or (lo < 0).any()
            or (shape <= 0).any()
            or (hi > self.shape).any()
        ):
            raise ValueError("CT crop outside volume")
        out = np.zeros(tuple(shape), np.uint8)
        keys = product(
            *(range(a // c, (b - 1) // c + 1) for a, b, c in zip(lo, hi, self.chunks))
        )

        def copy(key):
            brick = self._read(key)
            if brick is None:
                return
            start = np.array(key) * self.chunks
            a, b = np.maximum(start, lo), np.minimum(start + self.chunks, hi)
            out[tuple(map(slice, a - lo, b - lo))] = brick[
                tuple(map(slice, a - start, b - start))
            ]

        while batch := list(islice(keys, 2 * self.readers)):
            # Disjoint writes. Exhaust the iterator to propagate all storage errors.
            list(self.pool.map(copy, batch))
        return out
