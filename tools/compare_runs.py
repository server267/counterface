"""the same surface read on two reconstructions (two stored runs). Prints how the reader's answers
compare and writes a picture of one window: CT, reader on face A and on face B, old above new.
usage: compare_runs.py RUN_OLD RUN_NEW OUT.jpg [C0 C1] [R0 R1]     (columns / rows of the slab in voxels; default: the
1,600-column window where the new run's face A has most reader marks)"""
import sys, json
from pathlib import Path
import numpy as np, cv2
import os
RUNS = Path(os.environ.get("COUNTERFACE_RUNS", "runs"))      # the folder that holds the run folders


def load(run):
    with np.load(RUNS / run / "maps.npz") as z:
        m = {k: z[k] for k in ("stock_a", "stock_b", "ct_a", "ct_b", "oka", "okb")}
    m["rep"] = json.loads((RUNS / run / "report.json").read_text())
    return m


def up(mask, shape):
    return cv2.resize(mask.astype("u1"), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    out = sys.argv[3]
    H, W = a["stock_a"].shape
    for name, m in (("old", a), ("new", b)):
        r = m["rep"]; st = r["stock"]
        print(f"{name}: faces found A {100*r['face_a_found']:.0f} % B {100*r['face_b_found']:.0f} %; reader >= .5 on A {100*st['a_over_half']:.1f} %, on B {100*st['b_over_half']:.1f} %; "
              f"written {r.get('written_face')}, {r.get('evidence')}; thickness {r['thickness']:.1f}")
    for f in ("a", "b"):
        ok = up(a["ok" + f] & b["ok" + f], (H, W))
        x, y = a["stock_" + f].astype("f4")[ok], b["stock_" + f].astype("f4")[ok]
        print(f"face {f.upper()}: points on both {ok.sum()}; correlation of the reader's answers old/new {np.corrcoef(x, y)[0, 1]:.3f}; mean old {x.mean():.3f} new {y.mean():.3f}; "
              f">= .5 old {100*(x >= .5).mean():.2f} % new {100*(y >= .5).mean():.2f} %; >= .8 old {100*(x >= .8).mean():.2f} % new {100*(y >= .8).mean():.2f} %; "
              f"both >= .5: {100*((x >= .5) & (y >= .5)).mean():.2f} %")
    if len(sys.argv) > 5:
        c0, c1 = int(sys.argv[4]), int(sys.argv[5])
    else:
        col = (b["stock_a"].astype("f4") >= .5).sum(0).astype("f8")
        cs = np.concatenate([[0], np.cumsum(col)]); w = min(1600, W)
        c0 = int(np.argmax(cs[w:] - cs[:-w])); c1 = c0 + w
    r0, r1 = (int(sys.argv[6]), int(sys.argv[7])) if len(sys.argv) > 7 else (0, H)
    cut = lambda m_: m_[r0:r1, c0:c1]
    def g(m_, lo=0.0, hi=1.0):
        return np.clip((cut(m_).astype("f4") - lo) / (hi - lo) * 255, 0, 255).astype("u1")
    def ct(m_):
        v = cut(m_).astype("f4"); p1, p99 = np.percentile(v[v > 0], [1, 99]) if (v > 0).any() else (0, 1)
        return np.clip((v - p1) / max(p99 - p1, 1) * 255, 0, 255).astype("u1")
    rows = [("CT one voxel inside face A, old", ct(a["ct_a"])), ("CT one voxel inside face A, new", ct(b["ct_a"])),
            ("reader, face A, old", g(a["stock_a"], .2, 1)), ("reader, face A, new", g(b["stock_a"], .2, 1)),
            ("reader, face B, old", g(a["stock_b"], .2, 1)), ("reader, face B, new", g(b["stock_b"], .2, 1))]
    tiles = []
    for cap, im in rows:
        bar = np.full((26, im.shape[1]), 30, "u1"); cv2.putText(bar, cap, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 1, cv2.LINE_AA)
        tiles += [bar, im]
    pic = np.concatenate(tiles, 0)
    cv2.imwrite(out, pic, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"window rows {r0}:{r1}, columns {c0}:{c1}; picture {out} {pic.shape}")


if __name__ == "__main__":
    main()
