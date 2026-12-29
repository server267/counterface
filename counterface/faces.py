"""Both faces of a sheet, found by ONE detector.

Around the surface the CT is bright inside the papyrus and dark in the gaps between sheets. Along the normal
(q = -depth .. +depth, + = the direction the normals point) the tool looks for
  face A: the papyrus -> gap step toward +q nearest to the surface (the face that looks along the normals)
  face B: the next papyrus -> gap step toward -q behind it (the other side of the same sheet)
Each is the steepest step of the lightly smoothed profile, refined to a fraction of a voxel. The two maps are then
smoothed heavily (sigma 24 voxels) before anything is read along them: a frozen reader must be given smooth
geometry, a per-pixel fit of the face distorts the texture it was trained on and makes it answer everywhere.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def _refine(G, i):
    i = np.clip(i, 1, G.shape[0] - 2)
    a = np.take_along_axis(G, (i - 1)[None], 0)[0]; b = np.take_along_axis(G, i[None], 0)[0]; c = np.take_along_axis(G, (i + 1)[None], 0)[0]
    den = a - 2 * b + c
    return i + np.where(np.abs(den) > 1e-6, 0.5 * (a - c) / den, 0.0).clip(-1, 1)


def _sides(S, z, sign):
    """Mean CT 2..4 voxels inside the papyrus and 2..4 voxels out in the gap of a face at z (gap toward sign)."""
    L = S.shape[0]; zi = np.rint(z).astype(int)
    ins = sum(np.take_along_axis(S, np.clip(zi - sign * d, 0, L - 1)[None], 0)[0] for d in (2, 3, 4)) / 3
    out = sum(np.take_along_axis(S, np.clip(zi + sign * d, 0, L - 1)[None], 0)[0] for d in (2, 3, 4)) / 3
    return ins, out


def _smooth(z, ok, sigma):
    w = ndi.gaussian_filter(ok.astype("f4"), sigma)
    m = ndi.gaussian_filter(np.where(ok, z, 0).astype("f4"), sigma) / np.maximum(w, 1e-3)
    return m, w


def _gap(S, z, sign, ins, out):
    """Width of the gap in front of a face: voxels from the face to where the CT rises back above the midpoint
    between papyrus and gap (the next sheet). L (the slab length) where no sheet follows inside the slab."""
    L = S.shape[0]; idx = np.arange(L, dtype="f4")[:, None, None]
    rise = S > (0.5 * (ins + out))[None]
    if sign > 0:
        m = rise & (idx > (z + 2.0)[None])
        first = np.argmax(m, 0).astype("f4")
        return np.where(m.any(0), first - z, float(L))
    m = rise & (idx < (z - 2.0)[None])
    last = (L - 1 - np.argmax(m[::-1], 0)).astype("f4")
    return np.where(m.any(0), z - last, float(L))


def find_faces(slab, real=None, front=(-5, 9), back=(5, 22), steep=2.5, contrast=10.0, sigma=24.0, clear=9.0):
    """slab [L, H, W] (L odd, the surface in the middle layer). Returns a dict:
      za, zb      smooth depth (layer index, float) of face A and face B at every point
      oka, okb    where the face was really found (its own detection, consistent with its neighbours)
      wa, wb      local support 0..1 of the smooth maps (share of found points nearby)
      ca, cb      local share 0..1 of found points whose gap is at least `clear` voxels wide: there the next sheet
                  stays outside a reader stack, so the face can serve as a blank control for the other one
      off, thick  median offset of face A from the surface, median sheet thickness (voxels)
    `steep` (grey levels per voxel) and `contrast` (papyrus minus gap, grey levels) are for 8-bit scans whose
    papyrus/gap difference is a few tens of grey levels; they are scaled by the slab's own contrast.
    """
    S = ndi.gaussian_filter(np.asarray(slab, "f4"), (0.7, 1.5, 1.5))
    L = S.shape[0]; mid = L // 2
    real = np.ones(S.shape[1:], bool) if real is None else real
    # scale the thresholds to this scan: 83 grey levels between the 10 % and 90 % points of the smoothed slab is the
    # reference (the mean of the four open development lines, where the thresholds were set)
    v = S[:, real][:, ::7] if real.any() else S.reshape(L, -1)
    spread = float(np.percentile(v, 90) - np.percentile(v, 10)) if v.size else 40.0
    k = max(spread, 1.0) / 83.0
    steep, contrast = steep * k, contrast * k
    G = np.gradient(S, axis=0)
    idx = np.arange(L)[:, None, None]
    lo, hi = mid + front[0], mid + front[1]
    ia = lo + np.argmin(G[lo:hi + 1], 0)
    za = _refine(-G, ia)
    ga = -np.take_along_axis(G, ia[None], 0)[0]
    ins, out = _sides(S, za, +1)
    oka = real & (ga >= steep) & (ins - out >= contrast) & (ia > lo) & (ia < hi)
    peak = (G >= steep) & (G >= np.roll(G, 1, 0)) & (G >= np.roll(G, -1, 0)) & (idx <= ia[None] - back[0]) & (idx >= ia[None] - back[1]) & (idx >= 1) & (idx <= L - 2)
    ib = (L - 1) - np.argmax(peak[::-1], 0)
    zb = _refine(G, ib)
    ins2, out2 = _sides(S, zb, -1)
    okb = real & peak.any(0) & (ins2 - out2 >= contrast)
    res = {}
    gaps = {"a": _gap(S, za, +1, ins, out), "b": _gap(S, zb, -1, ins2, out2)}
    for name, z, ok in (("a", za, oka), ("b", zb, okb)):
        m, w = _smooth(z, ok, 3.0)
        good = ok & (np.abs(z - m) <= 2.0) & (w > 0.3)          # drop points that leave their neighbourhood
        res["ok" + name] = good
        res["z" + name], res["w" + name] = _smooth(z, good, sigma)
        res["c" + name] = ndi.gaussian_filter((good & (gaps[name] >= clear)).astype("f4"), 6.0)
        res["gap_" + name] = float(np.median(gaps[name][good])) if good.any() else 0.0
    both = res["oka"] & res["okb"]
    off = float(np.median(za[res["oka"]]) - mid) if res["oka"].any() else 1.5
    thick = float(np.median((za - zb)[both])) if both.any() else 8.0
    res["za"] = np.where(res["wa"] > 0.03, res["za"], mid + off).astype("f4")
    res["zb"] = np.where(res["wb"] > 0.03, res["zb"], res["za"] - thick).astype("f4")
    res["off"], res["thick"] = off, thick
    return res
