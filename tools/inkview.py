"""a stored run shown the way published results are shown: the reader's answer as dark ink on a tan
rendering of the papyrus (the CT just under the face), in reading orientation (half a turn for PHerc0257), with a
1 cm bar. Nothing is drawn: every pixel comes from the scan and a reader.

usage: inkview.py RUN OUT.jpg KEYS [X0 X1 Y0 Y1] [SCALE] [TURN]
TURN: degrees; the picture is turned about the window's centre before the window is cut (positive = counter-clockwise,
      which makes a line that runs down to the right level). The 1 cm bar stays true: a turn keeps distances.
KEYS: comma list of panels, top to bottom: stock_a (Reader V3, front face), stock_b (back face, the control),
      reader-v4_a, v5_a, v5_b, fuse (mean of the readers present on the front face), ct_a (the papyrus alone)
X0 X1 Y0 Y1: window in reading-orientation pixels (0 0 0 0 or omitted = the whole strip)."""
import sys
from pathlib import Path
import numpy as np, cv2
import os
RUNS = Path(os.environ.get("COUNTERFACE_RUNS", "runs"))      # the folder that holds the run folders
run, out, keys = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
win = [int(v) for v in sys.argv[4:8]] if len(sys.argv) >= 8 else [0, 0, 0, 0]
scale = int(sys.argv[8]) if len(sys.argv) > 8 else 1
turn = float(sys.argv[9]) if len(sys.argv) > 9 else 0.0
p = RUNS / run
TURNED = not (p / "UPRIGHT").exists()          # a run on a surface that is already in reading orientation carries this marker file
flip = (lambda v: v[::-1, ::-1]) if TURNED else (lambda v: v)
M = np.load(p / "maps.npz")
O = np.load(p / "others.npz") if (p / "others.npz").exists() else None
V = np.load(p / "v5.npz") if (p / "v5.npz").exists() else None
NAMES = {"stock_a": "Reader V3, front face", "stock_b": "Reader V3 on the BACK face of the same sheet (control)", "reader-v4_a": "Reader V4, front face", "v5_a": "Reader V5, front face",
         "v5_b": "Reader V5 on the BACK face (control)", "fuse": "mean of the readers, front face", "ct_a": "the papyrus alone (CT under the front face)",
         "agree": "where all readers agree (geometric mean), front face", "agree_b": "where all readers agree (geometric mean), BACK face (control)"}


def opacity(key):
    if key.startswith("stock"):
        return np.clip((M[key].astype("f4") - .25) / .55, 0, 1)
    if O is not None and key in O.files and not key.startswith("reader-v4"):      # any other public reader stored by others.py (ink9-s42_a, argus-v3_b ...)
        return np.clip((O[key].astype("f4") - .25) / .55, 0, 1)
    if key.startswith("reader-v4"):
        return None if O is None or key not in O.files else np.clip((O[key].astype("f4") - .25) / .55, 0, 1)
    if key.startswith("v5_"):
        return None if V is None else np.clip((V[key[3:]].astype("f4") - .2) / .7, 0, 1)
    if key == "fuse":
        parts = [a for a in (opacity("stock_a"), opacity("reader-v4_a"), opacity("v5_a")) if a is not None]
        return sum(parts) / len(parts)
    if key in ("agree", "agree_b"):                    # where ALL readers present answer: geometric mean of their opacities (front, or back as control)
        f = key[-1] if key.endswith("_b") else "a"
        parts = [a for a in (opacity("stock_" + f), opacity("reader-v4_" + f), opacity("v5_" + f)) if a is not None]
        g = np.ones_like(parts[0])
        for a in parts:
            g = g * np.maximum(a, 1e-4)
        return g ** (1.0 / len(parts))
    if key == "ct_a":
        return np.zeros(M["ct_a"].shape, "f4")
    raise SystemExit("unknown key " + key)


REAL = None
if (p / "faces.npz").exists():
    with np.load(p / "faces.npz") as _f:
        REAL = _f["real"].astype(bool) if "real" in _f.files else None


def papyrus(face):
    c = M["ct_" + face].astype("f4"); v = c > 0
    if REAL is not None and REAL.shape == v.shape:
        v &= REAL                                   # only where the surface is real: a filled-in coordinate off the sheet is not papyrus
    lo, hi = np.percentile(c[v], (1, 99)) if v.any() else (0, 1)
    return np.clip((c - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.8, v


tan = np.array([150, 205, 232], "f4"); inkc = np.array([18, 22, 30], "f4")
panels = []
for key in keys:
    a = opacity(key)
    if a is None:
        print("no map for", key); continue
    face = "b" if key.endswith("_b") else "a"
    pg, valid = papyrus(face)
    a = flip(a); pg = flip(pg); valid = flip(valid)
    H, W = a.shape
    x0, x1, y0, y1 = win
    if x1 <= x0 or y1 <= y0:
        ys, xs = np.where(valid); x0, x1, y0, y1 = max(0, xs.min() - 20), min(W, xs.max() + 20), max(0, ys.min() - 20), min(H, ys.max() + 20)
    if turn:
        Mt = cv2.getRotationMatrix2D(((x0 + x1) / 2.0, (y0 + y1) / 2.0), turn, 1.0)
        a = cv2.warpAffine(np.ascontiguousarray(a), Mt, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
        pg = cv2.warpAffine(np.ascontiguousarray(pg), Mt, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
        valid = cv2.warpAffine(np.ascontiguousarray(valid).astype("u1"), Mt, (W, H), flags=cv2.INTER_NEAREST, borderValue=0).astype(bool)
    a, pg, valid = a[y0:y1, x0:x1], pg[y0:y1, x0:x1], valid[y0:y1, x0:x1]
    bg = (0.38 + 0.62 * pg)[..., None] * tan[None, None]
    al = (0.93 * a)[..., None]
    img = bg * (1 - al) + inkc[None, None] * al
    img[~valid] = (246, 246, 246)
    img = np.clip(img, 0, 255).astype("u1")
    if scale > 1:
        img = cv2.resize(img, (img.shape[1] // scale, img.shape[0] // scale), interpolation=cv2.INTER_AREA)
    n = int(round(10000 / 9.362 / scale)); h = img.shape[0]
    cv2.rectangle(img, (30, h - 34), (30 + n, h - 28), (20, 20, 20), -1); cv2.putText(img, "1 cm", (30 + n + 10, h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    cap = np.full((40, img.shape[1], 3), 255, "u1")
    cv2.putText(cap, f"{run}: {NAMES.get(key, key)}; window x {x0}-{x1}, y {y0}-{y1}" + (f", turned {turn:g} degrees" if turn else "") + "; nothing drawn", (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1, cv2.LINE_AA)
    panels += [cap, img]
cv2.imwrite(out, np.concatenate(panels, 0), [cv2.IMWRITE_JPEG_QUALITY, 93]); print(out, [q.shape for q in panels[1::2]])
