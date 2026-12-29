"""The two views a reader is given: each face of the sheet presented the way a written face is presented.

A reader stack has 17 layers one voxel apart: layer 0 lies 8 voxels inside the sheet side, layer 16 lies 8 voxels
out on the gap side, and the layer in the middle sits `inside` voxels inside the papyrus from the face.
  view A: face A as it is.
  view B: face B seen from the other side of the sheet (layers run the opposite way), turned a quarter turn in the
          plane so that its top fibre layer runs the way a written face's top layer runs. Whatever a reader answers
          to papyrus alone it answers on this view too; ink is the one thing that can be on one face only.
"""
from __future__ import annotations

import numpy as np


def cut(slab, z, sign, inside=2.0):
    """17 layers around the smooth face map z (layer index of the slab): sample t = -8..8 at z - sign*inside + sign*t."""
    S = np.asarray(slab, "f4"); L = S.shape[0]
    centre = z - sign * inside
    out = np.zeros((17,) + z.shape, "f4")
    for n, t in enumerate(range(-8, 9)):
        p = np.clip(centre + sign * t, 0, L - 1.001)
        i0 = np.floor(p).astype(int); f = (p - i0).astype("f4")
        out[n] = (1 - f) * np.take_along_axis(S, i0[None], 0)[0] + f * np.take_along_axis(S, (i0 + 1)[None], 0)[0]
    return out


def view_a(slab, faces, inside=2.0):
    return cut(slab, faces["za"], +1, inside)


def view_b(slab, faces, inside=2.0):
    return cut(slab, faces["zb"], -1, inside)


def turned(stack, quarter_turns):
    """Turn a stack [17, H, W] (or a map [H, W], or features [C, h, w]) in the plane by quarter turns."""
    return np.rot90(stack, quarter_turns, axes=(-2, -1)).copy()
