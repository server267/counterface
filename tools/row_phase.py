"""are the rows of marks on two pieces of papyrus THE SAME LINES OF TEXT? A test in 3D, without any
surface between the pieces.

Lines of writing run at right angles to the roll's axis, so every line lies in a plane a.p = constant (a = unit vector
along the local axis). For piece 1 the direction a is found by making the profile of its marks along a.p as rough as
possible (two free numbers). The same a is then used for the other pieces: if their rows are the same lines, their
profiles line up with piece 1's at zero shift; rows of another column of text can sit at any shift.

usage: row_phase.py NAME=RUN:SURFACE_FOLDER:X0,X1,Y0,Y1 [NAME=...]      first piece = reference
RUN: a stored run (maps.npz stock_a, faces.npz real) made on SURFACE_FOLDER (tifxyz, 16 voxels per node, same pixel
layout as the run; window in the run's stored columns / rows)."""
import sys
from pathlib import Path
import numpy as np, cv2
from scipy import ndimage as ndi
import os
RUNS = Path(os.environ.get("COUNTERFACE_RUNS", "runs"))      # the folder that holds the run folders
MM = 1000.0 / 9.362
BIN = 0.1 * MM                                     # profile bins of 0.1 mm


def piece(spec):
    name, rest = spec.split("=", 1); run, folder, win = rest.split(":"); x0, x1, y0, y1 = map(int, win.split(","))
    p = RUNS / run
    with np.load(p / "maps.npz") as m:
        A = m["stock_a"].astype("f4")
    with np.load(p / "faces.npz") as f:
        real = f["real"].astype(bool)
    x, y, z = (cv2.imread(str(Path(folder) / f"{a}.tif"), cv2.IMREAD_UNCHANGED).astype("f8") for a in "xyz")
    ok = (x > 0) & (y > 0) & (z > 0)
    idx = ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True)
    F = 4
    y1, x1 = min(y1, real.shape[0], A.shape[0]), min(x1, real.shape[1], A.shape[1])      # a window may be given larger than the run
    rr, cc = np.mgrid[y0 + F // 2:y1:F, x0 + F // 2:x1:F]
    P = np.stack([ndi.map_coordinates(a[tuple(idx)], (rr / 16.0, cc / 16.0), order=1, mode="nearest") for a in (z, y, x)], -1)
    good = real[rr, cc]
    ink = (A[rr, cc] >= .5) & good
    return name, P[good], ink[good]


def profile(u, ink, lo, n):
    b = np.floor((u - lo) / BIN).astype(int); k = (b >= 0) & (b < n)
    sup = np.bincount(b[k], minlength=n).astype("f8"); cnt = np.bincount(b[k], weights=ink[k].astype("f8"), minlength=n)
    ok = sup > 0.25 * np.median(sup[sup > 0]) if (sup > 0).any() else sup > 0
    q = np.where(ok, cnt / np.maximum(sup, 1), np.nan)
    f = np.where(ok, q, np.nanmean(q) if ok.any() else 0.0)
    f = f - ndi.uniform_filter1d(f, int(round(8 * MM / BIN)), mode="nearest")
    f = ndi.gaussian_filter1d(f, 0.35 * MM / BIN)
    return np.where(ok, f, np.nan)


def axis(ay, ax):
    a = np.array([1.0, ay, ax]); return a / np.linalg.norm(a)


pieces = [piece(s) for s in sys.argv[1:]]
name0, P0, ink0 = pieces[0]
best = None
for ay in np.arange(-0.40, 0.401, 0.02):
    for ax in np.arange(-0.40, 0.401, 0.02):
        u = P0 @ axis(ay, ax); lo = u.min(); n = int((u.max() - lo) / BIN) + 1
        q = profile(u, ink0, lo, n); r = float(np.nanstd(q))
        if best is None or r > best[0]:
            best = (r, ay, ax)
r0, ay, ax = best
for day in np.arange(-0.02, 0.0201, 0.005):
    for dax in np.arange(-0.02, 0.0201, 0.005):
        u = P0 @ axis(ay + day, ax + dax); lo = u.min(); n = int((u.max() - lo) / BIN) + 1
        r = float(np.nanstd(profile(u, ink0, lo, n)))
        if r > best[0]:
            best = (r, ay + day, ax + dax)
a = axis(best[1], best[2])
print(f"reference {name0}: {len(P0)} points, {100*ink0.mean():.1f} % marked; axis (z, y, x) = ({a[0]:.3f}, {a[1]:+.3f}, {a[2]:+.3f}), tilt against z {np.degrees(np.arccos(a[0])):.1f} degrees")
lo = min((P @ a).min() for _, P, _ in pieces); hi = max((P @ a).max() for _, P, _ in pieces); n = int((hi - lo) / BIN) + 1
prof = {nm: profile(P @ a, ink, lo, n) for nm, P, ink in pieces}
q0 = prof[name0]; f0 = np.nan_to_num(q0 - np.nanmean(q0))
ac = np.correlate(f0, f0, "full")[len(f0) - 1:]; ac /= max(ac[0], 1e-12); l0, l1 = int(3.0 * MM / BIN), int(7.5 * MM / BIN)
pitch = (l0 + int(np.argmax(ac[l0:l1]))) * BIN / MM
print(f"   rows of {name0} repeat every {pitch:.2f} mm along the axis (autocorrelation {ac[int(round(pitch*MM/BIN))]:+.2f})")
L = int(round(0.5 * pitch * MM / BIN)) + 2
names = [nm for nm, _, _ in pieces]
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        qa, qb = prof[names[i]], prof[names[j]]; res = []
        for lag in range(-L, L + 1):
            if lag >= 0:
                xa, xb = qa[lag:], qb[:len(qb) - lag]
            else:
                xa, xb = qa[:lag], qb[-lag:]
            k = np.isfinite(xa) & np.isfinite(xb)
            res.append((np.corrcoef(xa[k], xb[k])[0, 1] if k.sum() > 30 else np.nan, lag, int(k.sum())))
        r_zero = [r for r in res if r[1] == 0][0]; r_best = max(res, key=lambda r: -9 if np.isnan(r[0]) else r[0])
        print(f"   {names[i]} against {names[j]}: common length {r_zero[2]*BIN/MM:.1f} mm; r at zero shift {r_zero[0]:+.2f}; best r {r_best[0]:+.2f} at a shift of {r_best[1]*BIN/MM:+.2f} mm (rows repeat every {pitch:.2f} mm)")
