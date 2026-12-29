"""Surfaces: a grid of points on one papyrus sheet, with unit normals, at one voxel per sample.

A surface only tells the tool WHERE a sheet is. Which side of it carries writing is not assumed: both faces of the
sheet are located and read (faces.py, views.py), and the contrast decides.

Accepted inputs
  *.npz with p, n        points and normals [rows, cols, 3] in (z, y, x) voxel coordinates, `step` voxels apart
  *.npz with x, y, z     a traced grid (values < 0 = no point), `k` voxels apart (read from its `info` record)
  folder with x.tif, y.tif, z.tif and meta.json (the "tifxyz" layout of published segments)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi


def _fill(a, ok):
    """Fill invalid grid nodes with the nearest valid one (only used to interpolate up to the valid border)."""
    if ok.all():
        return a
    idx = ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def _normals(p, ok, sigma=1.0):
    """Unit normals of a grid of points [R, C, 3]: cross product of the two grid tangents, lightly smoothed
    (`sigma` in grid nodes; a grid finer than about 12 voxels per node is smoothed over about 12 voxels)."""
    q = np.stack([ndi.gaussian_filter(_fill(p[..., i], ok), sigma) for i in range(3)], -1)
    du = np.gradient(q, axis=0); dv = np.gradient(q, axis=1)
    n = np.cross(du, dv)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    return n


def centre_fn(rows):
    """Centre line from rows of (z, x, y): returns f(z) -> (cy, cx)."""
    a = np.asarray(rows, "f8")
    a = a[np.argsort(a[:, 0])]

    def centre(z):
        return np.interp(z, a[:, 0], a[:, 2]), np.interp(z, a[:, 0], a[:, 1])

    return centre


def load_centre(path):
    """A centre line file: a JSON list of [z, x, y] rows, or a record that holds them under "knots_z_x_y" or "axis",
    or as "control_points" with z, x, y fields."""
    rec = json.loads(Path(path).read_text())
    if isinstance(rec, dict):
        if "control_points" in rec:
            rec = [[p["z"], p["x"], p["y"]] for p in rec["control_points"]]
        else:
            rec = rec.get("knots_z_x_y", rec.get("axis"))
    rows = np.asarray(rec, "f8")
    if rows.ndim != 2 or rows.shape[1] != 3 or len(rows) < 2 or not np.isfinite(rows).all():
        raise ValueError("expected at least two finite [z, x, y] centre line rows")
    return centre_fn(rows)


class Surface:
    """Points p and unit normals n [rows, cols, 3] in (z, y, x), `step` voxels between neighbouring samples."""

    def __init__(self, p, n, ok, step):
        self.p, self.n, self.ok, self.step = np.asarray(p, "f8"), np.asarray(n, "f8"), np.asarray(ok, bool), float(step)

    @property
    def shape(self):
        return self.p.shape[:2]

    def crop(self, rows=None, cols=None):
        r = slice(*rows) if rows else slice(None); c = slice(*cols) if cols else slice(None)
        return Surface(self.p[r, c], self.n[r, c], self.ok[r, c], self.step)

    def orient(self, centre=None, flip=False):
        """Make the normals point toward the centre line (if one is given), then apply `flip`."""
        n = self.n
        if centre is not None:
            cy, cx = centre(self.p[..., 0])
            to_c = np.stack([np.zeros_like(cy), cy - self.p[..., 1], cx - self.p[..., 2]], -1)
            share = float(((n * to_c).sum(-1)[self.ok] > 0).mean()) if self.ok.any() else 1.0
            if share < 0.5:
                n = -n
            self.inward = max(share, 1 - share)
        if flip:
            n = -n
        self.n = n
        return self

    def dense(self):
        """The same surface at one voxel per sample: (P, N, ok) with shape [rows * step, cols * step, ...]."""
        f = int(round(self.step))
        if f == 1:
            # invalid nodes carry no position (-1 or NaN in the file): give them their nearest valid neighbour's, as the
            # interpolating branch below does, so that nothing downstream ever sees a point far outside the sheet
            P = np.stack([_fill(self.p[..., i], self.ok) for i in range(3)], -1)
            N = np.stack([_fill(self.n[..., i], self.ok) for i in range(3)], -1)
            return P, N, self.ok
        R, C = self.shape
        rr, cc = np.mgrid[0:R * f, 0:C * f] / f
        P = np.stack([ndi.map_coordinates(_fill(self.p[..., i], self.ok), (rr, cc), order=1, mode="nearest") for i in range(3)], -1)
        N = np.stack([ndi.map_coordinates(_fill(self.n[..., i], self.ok), (rr, cc), order=1, mode="nearest") for i in range(3)], -1)
        N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9)
        ok = ndi.map_coordinates(self.ok.astype("f4"), (rr, cc), order=1, mode="nearest") > 0.999
        return P, N, ok


def load_surface(path, step=None):
    path = Path(path)
    if path.is_dir():
        import cv2
        x, y, z = (cv2.imread(str(path / f"{a}.tif"), cv2.IMREAD_UNCHANGED).astype("f8") for a in "xyz")
        meta = json.loads((path / "meta.json").read_text())
        k = 1.0 / float(meta["scale"][0])
    else:
        with np.load(path, allow_pickle=False) as f:
            if "p" in f.files:
                p, n = f["p"].astype("f8"), f["n"].astype("f8")
                n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
                ok = np.isfinite(p).all(-1) & (np.abs(n).sum(-1) > 0)
                st = float(f["step"]) if "step" in f.files else (step or 4.0)
                return Surface(p, n, ok, st)
            x, y, z = (f[a].astype("f8") for a in "xyz")
            info = json.loads(str(f["info"])) if "info" in f.files else {}
            k = float(info.get("k", step or 1.0))
    ok = (x >= 0) & (y >= 0) & (z >= 0) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    p = np.stack([z, y, x], -1)
    st = step or k
    return Surface(p, _normals(p, ok, max(1.0, 12.0 / float(st))), ok, st)


def moved(P, N, matrix):
    """Carry points and unit normals [..., 3] (z, y, x) into another frame: p' = A p + t with matrix = [A | t], 3 x 4.
    Normals go with the inverse transpose of A and are made unit again. Used when a surface was traced on one
    reconstruction of a scan and is read on another (the two differ by a shift, a slight scaling and a tiny turn)."""
    M = np.asarray(matrix, "f8")
    if M.shape != (3, 4):
        raise ValueError("the transform must be a 3 x 4 matrix in z, y, x order")
    A, t = M[:, :3], M[:, 3]
    if not 0.5 < abs(np.linalg.det(A)) < 2.0:
        raise ValueError("the transform changes volume by more than a factor of two: wrong file or wrong axis order")
    P2 = P @ A.T + t
    N2 = N @ np.linalg.inv(A)                      # row vectors: n' = A^-T n
    N2 = N2 / np.maximum(np.linalg.norm(N2, axis=-1, keepdims=True), 1e-9)
    return P2, N2
