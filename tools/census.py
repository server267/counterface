"""rank stored runs by how much they look like LINES OF WRITING on one face, without anybody looking.

For every run whose name starts with PREFIX: the front-face and back-face Reader V3 maps are cut at 0.5 inside the
run's real support, and the separate FORMS are counted: connected areas of 0.15 to 7 mm2 whose box is at most 5 mm
long and whose strongest answer is at least 0.7 (this leaves out broad clouds and faint smudges). Then the longest
ROW: forms whose centres lie within a band 2.2 mm high and follow each other at most 4.5 mm apart, tried at slopes
of -12 to +16 degrees in steps of 2. Sorted by the front face's longest row, then by its forms per cm2.

usage: census.py PREFIX OUT.tsv [TOP=0 PICTURE_DIR]     with TOP > 0 an ink picture (tools/inkview.py) is made of the best TOP"""
import sys, json, glob, os, subprocess
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import os
RUNS = Path(os.environ.get("COUNTERFACE_RUNS", "runs"))      # the folder that holds the run folders
prefix, out = sys.argv[1], sys.argv[2]
top = int(sys.argv[3]) if len(sys.argv) > 3 else 0
picdir = Path(sys.argv[4]) if len(sys.argv) > 4 else None
MM = 1000.0 / 9.362


def forms(M, real, um_scale=1.0):
    mm = MM * um_scale
    lab, n = ndi.label((M >= .5) & real)
    if n == 0:
        return np.zeros((0, 2))
    idx = np.arange(1, n + 1)
    area = ndi.sum(np.ones_like(M, "f4"), lab, idx) / mm ** 2
    peak = ndi.maximum(M, lab, idx)
    sl = ndi.find_objects(lab)
    keep = []
    for i in range(n):
        h = (sl[i][0].stop - sl[i][0].start) / mm; w = (sl[i][1].stop - sl[i][1].start) / mm
        if 0.15 <= area[i] <= 7.0 and max(h, w) <= 5.0 and peak[i] >= .7:
            keep.append(i + 1)
    if not keep:
        return np.zeros((0, 2))
    c = np.array(ndi.center_of_mass(np.ones_like(M, "f4"), lab, keep))          # (y, x) in pixels
    return c / mm                                                               # in mm


def longest_row(c):
    """c: centres (y, x) in mm. Longest chain of forms in one band at any of the tried slopes."""
    best = (0, 0.0)
    if len(c) < 2:
        return (len(c), 0.0)
    for deg in range(-12, 17, 2):
        t = np.tan(np.radians(deg)); y = c[:, 0] - c[:, 1] * t; x = c[:, 1]
        for y0 in np.arange(y.min(), y.max() + 0.01, 0.55):
            m = (y >= y0) & (y < y0 + 2.2)
            if m.sum() <= best[0]:
                continue
            xs = np.sort(x[m]); run = cur = 1
            for a, b in zip(xs[:-1], xs[1:]):
                cur = cur + 1 if (b - a) <= 4.5 and (b - a) >= 0.8 else (cur if (b - a) < 0.8 else 1)
                run = max(run, cur)
            if run > best[0]:
                best = (run, float(deg))
    return best


rows = []
for p in sorted(glob.glob(str(RUNS / (prefix + "*")))):
    p = Path(p)
    if not (p / "report.json").exists() or not (p / "faces.npz").exists():
        continue
    try:
        rep = json.loads((p / "report.json").read_text())
        with np.load(p / "maps.npz") as m:
            A, B = m["stock_a"].astype("f4"), m["stock_b"].astype("f4")
        with np.load(p / "faces.npz") as f:
            real = f["real"].astype(bool)
    except Exception as e:
        print("skip", p.name, repr(e)[:80]); continue
    um = float(rep.get("um") or 9.362); s = um / 9.362
    cm2 = real.sum() / (MM / s) ** 2 / 100.0
    if cm2 < 0.3:
        continue
    fa, fb = forms(A, real, 1 / s), forms(B, real, 1 / s)
    ra, rb = longest_row(fa), longest_row(fb)
    w = rep.get("written_face") or "-"
    own = (rep.get("candidate_" + w) or {}).get("at_level") if w != "-" else None
    rows.append(dict(run=p.name, cm2=cm2, grade=str(rep.get("evidence")), face=w.upper(), excess=100 * own["difference"] if own else 0.0,
                     marks_a=100 * float(((A >= .5) & real).sum()) / max(real.sum(), 1), marks_b=100 * float(((B >= .5) & real).sum()) / max(real.sum(), 1),
                     forms_a=len(fa), forms_b=len(fb), row_a=ra[0], deg_a=ra[1], row_b=rb[0], deg_b=rb[1]))
rows.sort(key=lambda r: (-(r["row_a"] - 0.5 * r["row_b"]), -r["forms_a"] / r["cm2"]))
with open(out, "w") as fh:
    fh.write("run\tcm2\tgrade\tface\texcess_%\tmarks_front_%\tmarks_back_%\tforms_front\tforms_back\tforms_front_per_cm2\tlongest_row_front\tslope\tlongest_row_back\n")
    for r in rows:
        fh.write(f"{r['run']}\t{r['cm2']:.1f}\t{r['grade']}\t{r['face']}\t{r['excess']:+.1f}\t{r['marks_a']:.1f}\t{r['marks_b']:.1f}\t{r['forms_a']}\t{r['forms_b']}\t{r['forms_a']/r['cm2']:.1f}\t{r['row_a']}\t{r['deg_a']:+.0f}\t{r['row_b']}\n")
print(len(rows), "runs ->", out)
for r in rows[:max(top, 12)]:
    print(f"  {r['run']}: {r['cm2']:.1f} cm2, {r['grade']} {r['face']} {r['excess']:+.1f} %, marks {r['marks_a']:.1f} / {r['marks_b']:.1f} %, forms {r['forms_a']} / {r['forms_b']}, longest row front {r['row_a']} at {r['deg_a']:+.0f} deg, back {r['row_b']}")
if top > 0 and picdir is not None:
    picdir.mkdir(parents=True, exist_ok=True)
    for r in rows[:top]:
        o = picdir / (r["run"] + ".jpg")
        if not o.exists():
            subprocess.run([sys.executable, str(Path(__file__).parent / "inkview.py"), r["run"], str(o), "stock_a,stock_b", "0", "0", "0", "0", "3"], capture_output=True)
