"""Pictures of a run: the CT at the face, the reader's own answer, the contrast, the paired evidence, the marks."""
from __future__ import annotations

import numpy as np
import cv2


def _gray(a, lo, hi):
    return (255 * np.clip((np.asarray(a, "f4") - lo) / max(hi - lo, 1e-9), 0, 1)).astype("u1")


def _up(a, shape):
    return cv2.resize(np.asarray(a, "f4"), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def _caption(img, text):
    bar = np.full((22, img.shape[1]), 32, "u1")
    cv2.putText(bar, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def sheet_picture(maps, rep, path, um=None, zmax=12.0):
    """Rows from the top: CT at the candidate face; the frozen reader's own trained answer there; the contrast on the
    candidate face and on the control face (one axis, fitted without any ink label); the paired difference between
    the two faces (grey = none, white = the candidate face has it, black = the other face has it); the marks."""
    w = rep.get("written_face") or "a"; c = "b" if w == "a" else "a"
    H, W = maps["stock_" + w].shape
    rows = [_caption(_gray(maps["ct_" + w], 40, 200), f"CT at face {w.upper()}"),
            _caption(_gray(maps["stock_" + w], 0, 1), f"frozen reader on face {w.upper()}: its own trained answer"),
            _caption(_gray(maps["stock_" + c], 0, 1), f"frozen reader on the other face {c.upper()}, shown to it the same way")]
    if "z_" + w in maps:
        info = rep["candidate_" + w]
        zs = maps.get("show_" + w, maps["z_" + w]); zcs = maps.get("showc_" + w, maps["zc_" + w])
        rows.append(_caption(_gray(_up(zs, (H, W)), 0, zmax), f"counter-face contrast on face {w.upper()} (no ink label used); white = {zmax:.0f} spreads of the other face"))
        rows.append(_caption(_gray(_up(zcs, (H, W)), 0, zmax), f"the same axis on the other face {c.upper()}"))
        d = _up(maps["d_" + w], (H, W)); pair = _up(maps["pair_" + w].astype("f4"), (H, W)) > 0.5
        rows.append(_caption(np.where(pair, _gray(d, -zmax, zmax), 96).astype("u1"), "paired difference: white = only this face, black = only the other face, flat grey = one face not found or set aside"))
        if "aside" in maps:
            up = lambda k: _up(maps[k].astype("f4"), (H, W)) > 0.5
            tone = np.where(up("aside"), 70, 0); tone = np.where(up("broad_" + c), 160, tone); tone = np.where(up("broad_" + w), 255, tone)
            rows.append(_caption(tone.astype("u1"), f"broad areas, not judged as strokes: white = on face {w.upper()}, light grey = on face {c.upper()}, dark grey = their margin (all set aside)"))
        for q in ("5", "10", "20"):
            lvl = info.get(f"level_{q}pct")
            if lvl is not None:
                rows.append(_caption(np.where(pair & (d >= lvl), 255, 0).astype("u1"), f"marks: difference above {lvl:.2f}; at most {q} % of them expected without ink on this face"))
                break
        else:
            rows.append(_caption(np.zeros((40, W), "u1"), "no level passes, even allowing 20 % false marks: the other face shows differences of the same size as often"))
    if um:
        mm = int(round(1000.0 / um))
        bar = np.full((14, W), 32, "u1"); bar[4:10, 10:10 + mm] = 255
        cv2.putText(bar, "1 mm", (16 + mm, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 255, 1, cv2.LINE_AA)
        rows.append(bar)
    img = np.vstack(rows)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return img.shape
