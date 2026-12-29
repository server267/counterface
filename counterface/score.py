"""Scores of a run against reference ink (development only: where a sheet's text is already known)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .sheet import pool


def auc(y, x):
    y = np.asarray(y, bool); x = np.asarray(x, "f8")
    order = np.argsort(x, kind="stable"); y = y[order]
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    return float((np.arange(1, len(y) + 1)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(y, x):
    y = np.asarray(y, bool); order = np.argsort(-np.asarray(x, "f8"), kind="stable"); y = y[order]
    tp = np.cumsum(y)
    return float((tp[y] / (np.flatnonzero(y) + 1)).mean()) if y.any() else None


def score(run, labels, trust=0.75):
    """labels: npz with lab [H, W] in 0..1 and ok [H, W] (where the label is trusted), at full resolution.
    Scored on face A (the face the surface normals point from), where reference ink exists by construction."""
    run = Path(run)
    rep = json.loads((run / "report.json").read_text())
    with np.load(run / "maps.npz") as m:
        maps = {k: m[k] for k in m.files}
    with np.load(labels) as f:
        lab, lok = f["lab"].astype("f4"), f["ok"].astype(bool)
    oka = maps["oka"]; h, wd = oka.shape
    y = pool(lab)[:h, :wd] >= 0.5; trusted = pool(lok.astype("f4"))[:h, :wd] >= trust
    m = oka & trusted
    out = dict(decided_face=rep.get("written_face"), evidence=rep.get("evidence"), points=int(m.sum()), ink_share=float(y[m].mean()) if m.any() else None)
    stock = pool(maps["stock_a"].astype("f4"))[:h, :wd]
    out["stock"] = dict(auc=auc(y[m], stock[m]), ap=average_precision(y[m], stock[m]), recall_at_half=float((stock[m][y[m]] >= .5).mean()),
                        bare_marked_at_half=float((stock[m][~y[m]] >= .5).mean()))
    if "z_a" in maps:
        z = maps["z_a"].astype("f4"); d = maps["d_a"].astype("f4"); pair = maps["pair_a"]; mp = pair & trusted
        info = rep["candidate_a"]; lvl = info.get("level_5pct")
        out["contrast"] = dict(auc=auc(y[m], z[m]), ap=average_precision(y[m], z[m]))
        out["paired"] = dict(points=int(mp.sum()), auc=auc(y[mp], d[mp]), stock_auc_same_points=auc(y[mp], stock[mp]), level_5pct=lvl)
        if lvl is not None:
            # scores are averaged over neighbours, so ink has a halo: "away" = bare and at least 6 feature points (24 voxels) from labelled ink
            away = mp & ~y & (ndi.distance_transform_edt(~(y & trusted)) >= 6)
            out["paired"].update(recall_at_level=float((d[mp][y[mp]] >= lvl).mean()), bare_marked_at_level=float((d[mp][~y[mp]] >= lvl).mean()),
                                 bare_away_from_ink_marked_at_level=float((d[away] >= lvl).mean()) if away.sum() > 100 else None, bare_away_points=int(away.sum()))
    (run / "score.json").write_text(json.dumps(out, indent=1))
    return out
