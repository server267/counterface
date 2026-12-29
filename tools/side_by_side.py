"""two stored runs on two traced strips of ONE trace shown side by side in reading orientation, registered
by height (z), with a gap between them: to see whether rows of marks on one piece run on into the other across a fold
that neither surface covers. Nothing is joined or interpolated: each half is its own reading; only the vertical
registration (median z of every chart row) and the horizontal gap are mine.

usage: side_by_side.py RUN_L SURF_L RUN_R SURF_R OUT.jpg [GAP_PX=80] [KEY=stock_a] [XL0 XL1 XR0 XR1]
       left piece first (reading order). X ranges: reading-orientation columns of each piece (default all)."""
import sys
from pathlib import Path
import numpy as np, cv2
import os
RUNS = Path(os.environ.get("COUNTERFACE_RUNS", "runs"))      # the folder that holds the run folders
a = sys.argv[1:]
runL, surfL, runR, surfR, out = a[:5]
gap = int(a[5]) if len(a) > 5 else 80
key = a[6] if len(a) > 6 else "stock_a"
xr = [int(v) for v in a[7:11]] if len(a) >= 11 else None


def piece(run, surf):
    p = RUNS / run
    if key.startswith("stock"):
        with np.load(p / "maps.npz") as m:
            A = m[key].astype("f4")
    elif key.startswith("v5_"):
        with np.load(p / "v5.npz") as m:
            A = m[key[3:]].astype("f4")
    else:
        with np.load(p / "others.npz") as m:
            A = m[key].astype("f4")
    with np.load(p / "maps.npz") as m:
        ct = m["ct_a"].astype("f4") if "ct_a" in m.files else np.zeros_like(A)
    with np.load(p / "faces.npz") as f:
        real = f["real"].astype(bool)
    z = cv2.imread(str(Path(surf) / "z.tif"), cv2.IMREAD_UNCHANGED).astype("f8")
    z[z <= 0] = np.nan
    zr = np.nanmedian(z, 1)                                  # one height per node row
    rows = np.arange(A.shape[0]) / 16.0
    good = np.isfinite(zr)
    zrow = np.interp(rows, np.flatnonzero(good), zr[good])   # height of every pixel row
    op = np.clip((A - .25) / .55, 0, 1)
    paper = np.array([150, 200, 232], "f4")                  # tan (BGR)
    tex = np.clip(ct / max(1e-6, np.percentile(ct[real], 99) if real.any() else 1), 0, 1)[..., None]
    img = paper * (0.72 + 0.28 * tex)
    img = img * (1 - op[..., None]) + np.array([30, 40, 50], "f4") * op[..., None]
    img[~real] = 246
    # reading orientation: half a turn
    return img[::-1, ::-1].astype("u1"), zrow[::-1]


(L, zL), (R, zR) = piece(runL, surfL), piece(runR, surfR)
if xr:
    L = L[:, xr[0]:xr[1]]; R = R[:, xr[2]:xr[3]]
ztop = max(np.nanmax(zL), np.nanmax(zR)); zbot = min(np.nanmin(zL), np.nanmin(zR))
Hh = int(round(ztop - zbot)) + 1
canvas = np.full((Hh, L.shape[1] + gap + R.shape[1], 3), 246, "u1")
for img, zrow, x0 in ((L, zL, 0), (R, zR, L.shape[1] + gap)):
    zz = ztop - np.arange(Hh)                               # height of every canvas row
    src = np.interp(zz, zrow[::-1], np.arange(len(zrow))[::-1], left=-1, right=-1)   # zrow decreases downwards
    ok = src >= 0
    canvas[ok, x0:x0 + img.shape[1]] = img[np.round(src[ok]).astype(int).clip(0, img.shape[0] - 1)]
canvas[:, L.shape[1]:L.shape[1] + gap] = (225, 225, 240)
bar = int(round(10000 / 9.362))
canvas[-18:-12, 20:20 + bar] = 0
cv2.putText(canvas, "1 cm", (30 + bar, canvas.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
for zt in range(int(zbot // 200 + 1) * 200, int(ztop), 200):
    y = int(round(ztop - zt)); cv2.putText(canvas, f"z {zt}", (L.shape[1] + 2, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (90, 90, 90), 1, cv2.LINE_AA)
cv2.imwrite(out, canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
print(out, canvas.shape, "left", L.shape, "right", R.shape, "z", round(zbot), round(ztop), key)
