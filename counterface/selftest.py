"""Checks that need no weights and no scroll data: synthetic sheet for the faces, planted axis for the contrast."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import contrast
from .faces import find_faces
from .views import view_a, view_b


def synthetic_slab(H=160, W=200, depth=24, thick=9.0, seed=0):
    """A slab with one papyrus sheet (bright) between two gaps (dark), gently undulating, plus texture noise."""
    rng = np.random.default_rng(seed)
    q = np.arange(-depth, depth + 1, dtype="f4")[:, None, None]
    wave = 1.5 * np.sin(np.arange(W) / 23.0)[None, :] + 1.0 * np.cos(np.arange(H) / 17.0)[:, None]
    front = 2.0 + wave; back = front - thick
    inside = 1 / (1 + np.exp(-(front[None] - q) / 0.7)) * 1 / (1 + np.exp(-(q - back[None]) / 0.7))
    far = 1 / (1 + np.exp(-(q - (front[None] + 9.0)) / 0.7))                      # the next sheet beyond the gap
    vol = 60 + 90 * np.maximum(inside, far) + ndi.gaussian_filter(rng.normal(0, 14, inside.shape), (0.6, 1.2, 1.2))
    return np.clip(vol, 0, 255).astype("u1"), front + depth, back + depth


def run(log=print):
    slab, front, back = synthetic_slab()
    real = np.ones(slab.shape[1:], bool)
    f = find_faces(slab, real)
    ea = float(np.abs(f["za"] - front)[f["wa"] > 0.5].mean()); eb = float(np.abs(f["zb"] - back)[f["wb"] > 0.5].mean())
    log(f"faces: A found at {100*f['oka'].mean():.0f} %, B at {100*f['okb'].mean():.0f} %; mean error {ea:.2f} / {eb:.2f} voxels; thickness {f['thick']:.1f} (true 9.0)")
    assert f["oka"].mean() > 0.9 and f["okb"].mean() > 0.9 and ea < 0.6 and eb < 0.6 and abs(f["thick"] - 9.0) < 0.7
    a, b = view_a(slab, f), view_b(slab, f)
    pa, pb = a.mean((1, 2)), b.mean((1, 2))
    log("views: mean profile, layer 0 (inside) to 16 (gap): A " + " ".join(f"{v:.0f}" for v in pa[::4]) + " | B " + " ".join(f"{v:.0f}" for v in pb[::4]))
    assert pa[2] > pa[14] + 40 and pb[2] > pb[14] + 40 and float(np.abs(pa - pb).max()) < 12        # both views look alike
    # planted axis: 32 features, a constant per-face offset (which a face classifier would learn) and ink on one face
    rng = np.random.default_rng(1); C, h, w = 32, 60, 80
    base = rng.normal(0, 1, (C, C)); cov = base @ base.T / C
    Lc = np.linalg.cholesky(cov + 0.1 * np.eye(C))
    ink = ndi.gaussian_filter(rng.normal(0, 1, (h, w)), 4) > 0.06                 # blobs on about a fifth of the face
    u = rng.normal(0, 1, C); u /= np.linalg.norm(u)
    Fw = (Lc @ rng.normal(0, 1, (C, h * w))).reshape(C, h, w) + 7.0 * u[:, None, None] * ink[None] + 5.0 * rng.normal(0, 1, C)[:, None, None]
    Fc = (Lc @ rng.normal(0, 1, (C, h * w))).reshape(C, h, w)
    ok = np.ones((h, w), bool)
    cf = contrast.crossfit(Fw, Fc, ok, ok)
    assert cf["done"].all() and len(cf["fits"]) >= 2
    d = contrast.paired(cf["zw"], cf["zc"], ok)
    order = np.argsort(d.ravel()); y = ink.ravel()[order]
    a_ = (np.arange(1, y.size + 1)[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (y.size - y.sum()))
    asy = contrast.asymmetry(d, ok); lvl = contrast.level_for(d, ok)
    away = ~ndi.binary_dilation(ink, iterations=5)                              # scores are averaged over neighbours: ink has a halo
    log(f"contrast (axis fitted on other bands): planted ink ({100*ink.mean():.0f} % of the face) recovered with AUC {a_:.3f}; paired difference above +5: "
        f"{100*asy['above']:.1f} %, below -5: {100*asy['below']:.2f} %; 5 % level {lvl}; above the level: ink {100*(d[ink] >= lvl).mean():.0f} %, "
        f"bare papyrus away from ink {100*(d[away] >= lvl).mean():.2f} %")
    assert a_ > 0.9 and asy["low"] > 0.02 and lvl is not None and (d[ink] >= lvl).mean() > 0.5 and (d[away] >= lvl).mean() < 0.03
    # blank against blank: nothing may pass. If the axis were judged on its own fitting points, something would.
    diffs = []; levels = []; naive = []
    for seed in range(8):
        r2 = np.random.default_rng(100 + seed)
        Fw0 = (Lc @ r2.normal(0, 1, (C, h * w))).reshape(C, h, w) + 5.0 * r2.normal(0, 1, C)[:, None, None]
        Fc0 = (Lc @ r2.normal(0, 1, (C, h * w))).reshape(C, h, w)
        c0 = contrast.crossfit(Fw0, Fc0, ok, ok)
        d0 = contrast.paired(c0["zw"], c0["zc"], ok)
        diffs.append(contrast.asymmetry(d0, ok, t=3.0)["difference"]); levels.append(contrast.level_for(d0, ok))
        dn = contrast.paired(c0["show_w"], c0["show_c"], ok)                    # the all-points axis, judged on its own points
        naive.append(contrast.asymmetry(dn, ok, t=3.0)["difference"])
    log(f"blank face against blank face, 8 draws: mean (share above +3) - (share below -3) = {100*np.mean(diffs):+.3f} % with bands, "
        f"{100*np.mean(naive):+.3f} % if the axis were judged on its own fitting points; levels reported: {sum(l is not None for l in levels)} of 8")
    assert abs(np.mean(diffs)) < 0.003 and sum(l is not None for l in levels) == 0
    log("SELFTEST PASS")
    return True
