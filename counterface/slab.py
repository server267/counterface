"""The raw CT around a surface: a slab of samples one voxel apart along the surface normals."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def sample_slab(volume, P, N, ok=None, depth=24, block=192, log=None):
    """volume: an object with .shape and .crop(origin, shape) -> uint8 [Z, Y, X]  (ct.CT), or a NumPy array.
    P, N: points and unit normals [H, W, 3] in (z, y, x). Returns
      slab [2 * depth + 1, H, W] uint8: layer i is the CT at P + (i - depth) * N, trilinear, 0 outside the volume
      real [H, W] bool: at least 90 % of the samples along the normal are real (non-zero) and the point is valid
    Where neighbouring samples of the surface lie far apart in the scan (a tear in a traced mesh) the small piece
    around the tear is left unread (zeros, not real) instead of fetching the scan between the two sides.
    """
    H, W = P.shape[:2]
    qs = np.arange(-depth, depth + 1, dtype="f8")
    out = np.zeros((len(qs), H, W), np.uint8)
    shape = np.asarray(volume.shape)
    is_array = isinstance(volume, np.ndarray)
    torn = np.zeros((H, W), bool)

    def read(i0, i1, j0, j1):
        if ok is not None and not ok[i0:i1, j0:j1].any():
            return                                          # no surface here: nothing to read
        p = P[i0:i1, j0:j1]; n = N[i0:i1, j0:j1]
        ends = np.concatenate([(p - depth * n).reshape(-1, 3), (p + depth * n).reshape(-1, 3)])
        if ok is not None:                                  # the box is spanned by the valid points only: a point without
            v = ok[i0:i1, j0:j1].reshape(-1)                # a position must never widen it to half the scan
            ends = ends[np.concatenate([v, v])]
        if not np.isfinite(ends).all():
            raise ValueError("the surface has valid points without a finite position")
        size = max(i1 - i0, j1 - j0)
        if (np.ptp(ends, 0) > 3 * size + 4 * depth + 16).any():
            # neighbouring samples lie far apart in the scan: a tear in the mesh (or a point without a position that
            # is marked valid). Halve the block until the tear is boxed in, and leave that small piece unread.
            if size <= 24:
                torn[i0:i1, j0:j1] = True
                return
            im, jm = (i0 + i1 + 1) // 2, (j0 + j1 + 1) // 2
            for a, b in ((i0, im), (im, i1)):
                for c, d in ((j0, jm), (jm, j1)):
                    if b > a and d > c:
                        read(a, b, c, d)
            return
        lo = np.maximum(np.floor(ends.min(0)).astype(np.int64) - 1, 0)
        hi = np.minimum(np.ceil(ends.max(0)).astype(np.int64) + 2, shape)
        if (hi <= lo).any():
            return
        cube = volume[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] if is_array else volume.crop(lo, hi - lo)
        cube = np.asarray(cube, np.float32)
        pts = p[None] + qs[:, None, None, None] * n[None] - lo                      # [L, h, w, 3]
        v = ndi.map_coordinates(cube, np.moveaxis(pts, -1, 0), order=1, mode="constant", cval=0.0, output=np.float32)
        out[:, i0:i1, j0:j1] = np.clip(np.rint(v), 0, 255).astype(np.uint8)

    for i in range(0, H, block):
        for j in range(0, W, block):
            read(i, min(i + block, H), j, min(j + block, W))
            if log:
                log(f"slab block {i}:{j}")
    real = (out > 0).mean(0) > 0.9
    real &= ~torn
    if ok is not None:
        real &= ok
    return out, real
