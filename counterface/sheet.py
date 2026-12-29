"""One sheet region, end to end: slab -> both faces -> two views -> frozen features -> contrast -> calibrated maps."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import contrast
from .faces import find_faces
from .views import view_a, view_b, turned

POOL = 4                      # the trunk's features are averaged over 4 x 4 pixels


def pool(a, f=POOL):
    H, W = a.shape[-2] // f * f, a.shape[-1] // f * f
    return a[..., :H, :W].reshape(*a.shape[:-2], H // f, f, W // f, f).mean((-3, -1))


def read_views(trunk, slab, faces, real, inside=2.0, log=None, quick=False):
    """Read face A (as it is and turned half a turn) and face B (seen from the other side, turned a quarter and three
    quarter turns). Returns features [32, h, w] and stock answers [H, W] for both, averaged over the two turns.
    `quick`: one turn per face instead of two (half the time; for screening many strips)."""
    out = {}
    ta, tb = ((0,), (1,)) if quick else ((0, 2), (1, 3))
    for name, stack, turns in (("a", view_a(slab, faces, inside), ta), ("b", view_b(slab, faces, inside), tb)):
        feats = None; stock = None
        for r in turns:
            f, s = trunk.read(turned(stack, r), turned(real, r), log=log)
            f, s = turned(f, -r), turned(s, -r)
            feats = f if feats is None else feats + f
            stock = s if stock is None else stock + s
        out["f" + name] = feats / len(turns); out["stock_" + name] = stock / len(turns)
        out["ct_" + name] = stack[8 - 1].astype("f4")                    # CT one voxel inside the smooth face
        if log:
            log(f"face {name.upper()} read ({trunk.backend})")
    return out


BROAD = 496                   # voxels: the window in which a face's score must have bare ground (4.6 mm at 9.4 um)
BROAD_MM = 4.6                # the same in millimetres, used when the voxel size is known
BROAD_LEVEL = 3.0             # spreads: where even the lower quartile of the window lies above this (and above half its upper decile)


def broad_window(um=None, broad=None):
    """The broad-area window in voxels: as given; else 4.6 mm at the stated voxel size; else 496 voxels."""
    if broad is not None:
        return int(broad)
    return int(round(BROAD_MM * 1000.0 / um)) if um else BROAD


def _direction(fw, fc, okw, okc, clc, fitw=None, fitc=None, keep=None):
    """One direction (fw = candidate face, fc = control). Returns (pieces, record); pieces is None if no contrast was
    possible. `keep` = the points that may be counted (broad areas are left out)."""
    cf = contrast.crossfit(fw, fc, okw, okc, fitw=fitw, fitc=fitc)
    if not cf["fits"]:
        return None, dict(error="too few points on the two faces for a contrast")
    zw, zc, done = cf["zw"], cf["zc"], cf["done"]
    keep = np.ones_like(okw) if keep is None else keep
    pair = okw & okc & done & keep
    d = contrast.paired(zw, zc, pair)
    fits = cf["fits"]
    agree = float(np.mean([abs(float(fits[0]["u"] @ f["u"])) for f in fits[1:]])) if len(fits) > 1 else None
    cw, cc, cg = okw & done & keep, okc & done & keep, clc & done & keep
    lvl5 = contrast.level_for(d, pair, 0.05)
    rec = dict(
        asymmetry=contrast.asymmetry(d, pair), tails=contrast.tails(d, pair),
        at_level=contrast.asymmetry(d, pair, t=lvl5) if lvl5 is not None else None,
        level_5pct=lvl5, level_1pct=contrast.level_for(d, pair, 0.01), level_10pct=contrast.level_for(d, pair, 0.10),
        level_20pct=contrast.level_for(d, pair, 0.20),
        same_place=float(np.corrcoef(zw[pair], zc[pair])[0, 1]) if pair.sum() > 500 else None,
        control_above={str(t): (float((zc[cc] >= t).mean()) if cc.any() else None) for t in (3, 5, 8)},
        control_wide_gap_above={str(t): (float((zc[cg] >= t).mean()) if cg.sum() > 200 else None) for t in (3, 5, 8)},
        candidate_above={str(t): (float((zw[cw] >= t).mean()) if cw.any() else None) for t in (3, 5, 8)},
        bands=len(fits), axis_agreement=agree, calibration=cf["cal"], fits=[{k_: v for k_, v in f.items() if k_ != "u"} for f in fits])
    return dict(cf=cf, zw=zw, zc=zc, d=d, pair=pair, done=done), rec


CLEAR = 0.05                  # lower bound of the excess at the own level for the grade "clear" (share of paired points)
WEAK = 0.005                  # ... and for the grade "weak"


def _grade(recs):
    """(favoured face, grade). Each direction is counted at its OWN 5 % level, the lowest level at which at most 5 %
    of the marks are expected without ink on that face (contrast.level_for): marks above it minus points below its
    negative, as a share of the paired points ("at_level"). "clear": the interval of that share lies above 5 %.
    "weak": it lies above half a per cent; shares of one or two per cent also arise between two faces for reasons
    other than ink (the reverse direction on known text shows about +2 %), so "weak" needs other support. Below
    half a per cent nothing is graded: a few dozen points with no decoy pass any test on a strip of a million.
    A direction without a 5 % level counts as nothing; if neither has one the grade is "none" and the face named is
    the one with the larger difference at the fixed level of 5 spreads.
    Up to version 0.2 the count itself was taken at that fixed level. The unit is the control face's spread, and a
    control face with a wider spread then pushed plain known text under the level: the PHerc0343 line read +20.7 %
    on the 2025 reconstruction and +0.2 % on the sharper one of December 2026, with the same letters in both."""
    cands = {t: r["at_level"] for t, r in recs.items() if r.get("at_level")}
    best = max(cands, key=lambda t: cands[t]["difference"]) if cands else None
    grade = "none"
    if best is not None and cands[best]["low"] > WEAK:
        grade = "clear" if cands[best]["low"] > CLEAR else "weak"
    if best is None:
        fixed = {t: r["asymmetry"] for t, r in recs.items() if "asymmetry" in r}
        best = max(fixed, key=lambda t: fixed[t]["difference"]) if fixed else None
    return best, grade


def analyse(read, faces, real, margin=4, support=0.3, clear=0.5, broad=BROAD, broad_level=BROAD_LEVEL, passes=3):
    """Contrast in both directions, paired evidence and the maps. Returns (maps, report, models).
    Each face is tried as the candidate with the other as its control. Points count where a face was found; the
    paired evidence uses the points where BOTH were found.
    Broad areas: after a first pass, places where even the low values of a face's own score are high (see
    contrast.broad_areas) are set aside on BOTH faces, out to half a window, and the contrast is fitted again without
    them (up to `passes` times). What is reported as evidence is what remains. The first pass is kept in the report
    under "first_pass". `broad` is the window in voxels (0 switches the step off)."""
    fa, fb = read["fa"], read["fb"]
    h, w = fa.shape[1:]
    edge = np.zeros((h, w), bool); edge[margin:h - margin, margin:w - margin] = True
    r4 = pool(real.astype("f4"))[:h, :w] > 0.9
    oka = (pool(faces["wa"])[:h, :w] > support) & r4 & edge
    okb = (pool(faces["wb"])[:h, :w] > support) & r4 & edge
    cla = oka & (pool(faces["ca"])[:h, :w] > clear); clb = okb & (pool(faces["cb"])[:h, :w] > clear)
    maps = dict(oka=oka, okb=okb, cla=cla, clb=clb, stock_a=read["stock_a"], stock_b=read["stock_b"], ct_a=read["ct_a"], ct_b=read["ct_b"])
    sa, sb = pool(read["stock_a"])[:h, :w], pool(read["stock_b"])[:h, :w]
    rep = dict(points_a=int(oka.sum()), points_b=int(okb.sum()), points_both=int((oka & okb).sum()),
               face_a_found=float(faces["oka"][real].mean()) if real.any() else 0.0, face_b_found=float(faces["okb"][real].mean()) if real.any() else 0.0,
               offset=faces["off"], thickness=faces["thick"], gap_a=faces["gap_a"], gap_b=faces["gap_b"],
               wide_gap_a=float(cla.sum() / max(oka.sum(), 1)), wide_gap_b=float(clb.sum() / max(okb.sum(), 1)),
               stock=dict(a_over_half=float((sa[oka] >= .5).mean()) if oka.any() else None, b_over_half=float((sb[okb] >= .5).mean()) if okb.any() else None))
    sides = {"a": (fa, fb, oka, okb, clb), "b": (fb, fa, okb, oka, cla)}
    both = oka & okb
    aside = np.zeros((h, w), bool); wide = {"a": np.zeros((h, w), bool), "b": np.zeros((h, w), bool)}
    window = int(round(broad / POOL)) if broad else 0
    first = None; n_pass = 0
    while True:
        n_pass += 1
        keep = ~aside
        res = {t: _direction(*sides[t], fitw=sides[t][2] & keep, fitc=sides[t][3] & keep, keep=keep) for t in sides}
        recs = {t: r for t, (_, r) in res.items()}
        if first is None:
            best1, grade1 = _grade(recs)
            first = dict(written_face=best1, evidence=grade1,
                         **{"candidate_" + t: dict(asymmetry=r["asymmetry"], at_level=r["at_level"], level_5pct=r["level_5pct"]) for t, r in recs.items() if "asymmetry" in r})
        if not window or n_pass >= passes:
            break
        new = np.zeros((h, w), bool)
        for t, (pc, _) in res.items():
            if pc is not None:
                new_t = contrast.broad_areas(pc["zw"], sides[t][2] & pc["done"], window, broad_level) & ~aside
                wide[t] |= new_t; new |= new_t
        if new.sum() < 0.005 * max(both.sum(), 1):                     # nothing more of any size: done
            break
        from scipy import ndimage as ndi
        aside |= ndi.distance_transform_edt(~(wide["a"] | wide["b"])) <= window / 2.0   # the area reaches half a window beyond its centres
    models = {}
    for t, (pc, r) in res.items():
        rep["candidate_" + t] = r
        if pc is None:
            continue
        maps["z_" + t], maps["zc_" + t], maps["d_" + t], maps["pair_" + t] = pc["zw"].astype("f4"), pc["zc"].astype("f4"), pc["d"].astype("f4"), pc["pair"]
        cf = pc["cf"]
        if "show_w" in cf:
            maps["show_" + t], maps["showc_" + t] = cf["show_w"].astype("f4"), cf["show_c"].astype("f4")
        models[t] = dict(u=np.stack([f["u"] for f in cf["fits"]]), bands=np.array([f["band"] for f in cf["fits"]]), u_all=cf.get("u_all", cf["fits"][0]["u"]))
    best, grade = _grade(recs)
    rep["written_face"], rep["evidence"] = best, grade
    nb = max(both.sum(), 1)
    rep["broad"] = dict(window_voxels=int(broad or 0), level=broad_level, passes=n_pass, face_a=float((wide["a"] & both).sum() / nb), face_b=float((wide["b"] & both).sum() / nb),
                        set_aside=float((aside & both).sum() / nb))
    if aside.any():
        rep["first_pass"] = first
        maps["aside"], maps["broad_a"], maps["broad_b"] = aside, wide["a"], wide["b"]
    if best is not None and "d_" + best in maps:
        lvl = recs[best]["level_5pct"] or 5.0
        rep["places"] = [dict(rows=[POOL * q["rows"][0], POOL * q["rows"][1]], cols=[POOL * q["cols"][0], POOL * q["cols"][1]], **{k_: q[k_] for k_ in ("paired", "marks", "decoys", "excess")})
                         for q in contrast.places(maps["d_" + best], maps["pair_" + best], lvl)]
        rep["places_level"] = float(lvl)
    return maps, rep, models


def run(slab, real, trunk, out=None, um=None, log=print, inside=2.0, clear=9.0, broad=None, quick=False):
    t0 = time.time()
    faces = find_faces(slab, real, clear=clear)
    log(f"faces: A found at {100*faces['oka'][real].mean():.0f} % of points ({faces['off']:+.1f} voxels from the surface), "
        f"B at {100*faces['okb'][real].mean():.0f} %; sheet thickness {faces['thick']:.1f} voxels")
    read = read_views(trunk, slab, faces, real, inside=inside, log=log, quick=quick)
    maps, rep, models = analyse(read, faces, real, broad=broad_window(um, broad))
    rep.update(seconds=round(time.time() - t0, 1), inside=inside, clear=clear, backend=trunk.backend, reader_sha256=trunk.digest, shape=list(slab.shape[1:]), um=um, quick=bool(quick))
    if out is not None:
        out = Path(out); out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "maps.npz", **{k: (v.astype("f2") if v.dtype.kind == "f" else v) for k, v in maps.items()})
        np.savez_compressed(out / "features.npz", fa=read["fa"].astype("f2"), fb=read["fb"].astype("f2"))
        np.savez_compressed(out / "faces.npz", real=real, **faces)
        for t, m in models.items():
            np.savez(out / f"axis_{t}.npz", **m)
        (out / "report.json").write_text(json.dumps(rep, indent=1))
    return maps, rep, models


def load_run(out):
    """The stored pieces of a finished run: (read, faces, real, old report)."""
    out = Path(out)
    with np.load(out / "faces.npz") as f:
        faces = {k: (f[k] if f[k].ndim else float(f[k])) for k in f.files}
    old = json.loads((out / "report.json").read_text())
    if "real" in faces:
        real = faces.pop("real").astype(bool)
    elif (out / "slab.npy").exists():                  # runs stored before the mask was kept: take it from the slab
        real = (np.asarray(np.load(out / "slab.npy", mmap_mode="r")[::4]) > 0).mean(0) > 0.9
    else:
        with np.load(out / "maps.npz") as f:
            real = f["ct_a"].astype("f4") > 0
    for key, name in (("off", "offset"), ("thick", "thickness"), ("gap_a", "gap_a"), ("gap_b", "gap_b")):
        faces.setdefault(key, float(old.get(name) or 0.0))
    with np.load(out / "features.npz") as f:
        read = dict(fa=f["fa"].astype("f4"), fb=f["fb"].astype("f4"))
    with np.load(out / "maps.npz") as f:
        read.update({k: f[k].astype("f4") for k in ("stock_a", "stock_b", "ct_a", "ct_b")})
    return read, faces, real, old


def reanalyse(out, log=print, broad=None):
    """Redo the contrast and the report of a finished run from its stored features (nothing is read again)."""
    out = Path(out)
    read, faces, real, old = load_run(out)
    maps, rep, models = analyse(read, faces, real, broad=broad_window(old.get("um"), broad))
    rep.update({k: old.get(k) for k in ("seconds", "inside", "clear", "backend", "reader_sha256", "shape", "um", "quick")})
    np.savez_compressed(out / "maps.npz", **{k: (v.astype("f2") if v.dtype.kind == "f" else v) for k, v in maps.items()})
    for t, m in models.items():
        np.savez(out / f"axis_{t}.npz", **m)
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    return maps, rep, models
