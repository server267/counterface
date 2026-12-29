"""Command line.

  counterface sheet     read one sheet region: both faces, contrast, paired evidence, picture, report
  counterface analyse   redo the contrast and the picture of a finished run from its stored features
  counterface score     development: score a run against reference ink where the text is known
  counterface selftest  checks that need no weights and no scroll data
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def _span(text):
    a, b = text.split(":")
    return int(a), int(b)


def _summary(rep, log):
    w = rep.get("written_face")
    if not w:
        log("no contrast was possible (too few points with both faces)")
        return
    e = rep["candidate_" + w]["asymmetry"]; own = rep["candidate_" + w].get("at_level")
    b = rep.get("broad") or {}
    if b.get("set_aside"):
        f1 = rep.get("first_pass") or {}
        log(f"broad areas (even the low scores are high over {b['window_voxels']} voxels: no bare ground, not judged as writing): {100*b['face_a']:.1f} % of paired points on face A, "
            f"{100*b['face_b']:.1f} % on face B; {100*b['set_aside']:.1f} % set aside with their margin. Before that: face {str(f1.get('written_face')).upper()}, {f1.get('evidence')}")
    if own:
        log(f"face {w.upper()} against the other, at its own 5 % level of {own['level']:g} spreads: {100*own['above']:.1f} % of paired points lie above it, {100*own['below']:.2f} % below "
            f"its negative (difference {100*own['difference']:+.1f} %, interval {100*own['low']:+.1f} to {100*own['high']:+.1f}); "
            f"evidence that this face carries what the other lacks: {str(rep['evidence']).upper()}")
    else:
        log(f"neither face has a level at which at most 5 % of its marks would be expected without ink: evidence {str(rep['evidence']).upper()}")
    log(f"   at the fixed level of 5 spreads, face {w.upper()}: {100*e['above']:.1f} % above, {100*e['below']:.2f} % below (difference {100*e['difference']:+.1f} %, "
        f"interval {100*e['low']:+.1f} to {100*e['high']:+.1f})")
    for q in (rep.get("places") or [])[:3]:
        log(f"   place: rows {q['rows'][0]}:{q['rows'][1]}, columns {q['cols'][0]}:{q['cols'][1]} (voxels of the slab): {q['marks']} points above {rep.get('places_level', 5.0):g} against "
            f"{q['decoys']} on the other face, excess {100*q['excess']:+.1f} % of {q['paired']} paired points")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="counterface", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet", help="read one sheet region")
    s.add_argument("--volume", help="level 0 of a uint8 OME-Zarr volume (folder or public URL): Zarr v2, or the Zarr v3 stores with vc-delta3d shards")
    s.add_argument("--move", help="JSON file with a 3 x 4 matrix (z, y, x order) that carries the surface's coordinates into the frame of --volume "
                                  "(for a surface traced on another reconstruction of the same scan)")
    s.add_argument("--surface", help="surface grid: npz (p, n) or (x, y, z), or a tifxyz folder")
    s.add_argument("--slab", help="instead of --volume/--surface: a slab already cut along a surface, npy [L, H, W], surface in the middle layer")
    s.add_argument("--step", type=float, help="voxels between surface grid nodes (read from the file when it says)")
    s.add_argument("--rows", type=_span, help="first:last grid row to read"); s.add_argument("--cols", type=_span, help="first:last grid column to read")
    s.add_argument("--centre", help="centre line file (JSON rows of z, x, y): normals are turned toward it")
    s.add_argument("--flip", action="store_true", help="reverse the normals")
    s.add_argument("--weights", required=True, help="the public Reader V3 checkpoint (digest is checked); \"standin\" = the test stand-in, no checkpoint")
    s.add_argument("--out", required=True); s.add_argument("--threads", type=int, default=8)
    s.add_argument("--um", type=float, help="voxel size in micrometres (for the scale bar)")
    s.add_argument("--cache", help="folder for downloaded CT bricks and the compiled trunk")
    s.add_argument("--depth", type=int, default=24, help="half thickness of the slab in voxels")
    s.add_argument("--no-openvino", action="store_true")
    s.add_argument("--inside", type=float, default=2.0, help="reader stack centre, voxels inside the papyrus from the face")
    s.add_argument("--clear", type=float, default=9.0, help="least gap (voxels) in front of a face for it to serve as a control")
    s.add_argument("--broad", type=int, help="window (voxels) of the broad-area rule; default 4.6 mm at --um, else 496; 0 switches it off")
    s.add_argument("--quick", action="store_true", help="read each face at one turn instead of two (half the time; for screening)")
    s.add_argument("--no-slab", action="store_true", help="do not keep slab.npy in the run folder")
    c = sub.add_parser("score", help="score a run against reference ink")
    c.add_argument("--run", required=True); c.add_argument("--labels", required=True, help="npz with lab [H, W] 0..1 and ok [H, W]")
    r = sub.add_parser("analyse", help="redo the contrast and the picture of a finished run from its stored features")
    r.add_argument("--run", required=True)
    r.add_argument("--broad", type=int, help="window (voxels) of the broad-area rule; default 4.6 mm at the run's voxel size, else 496; 0 switches it off")
    sub.add_parser("selftest", help="synthetic checks")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        from . import selftest
        selftest.run()
        return 0
    if a.cmd == "score":
        from .score import score
        print(json.dumps(score(a.run, a.labels), indent=1))
        return 0
    from . import sheet, render
    t0 = time.time()
    log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)
    if a.cmd == "analyse":
        maps, rep, _ = sheet.reanalyse(a.run, log, broad=a.broad)
        render.sheet_picture(maps, rep, Path(a.run) / "sheet.jpg", um=rep.get("um"))
        _summary(rep, log)
        return 0
    from .backbone import Trunk
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.slab:
        slab = np.load(a.slab, mmap_mode="r")
        real = (np.asarray(slab[::4]) > 0).mean(0) > 0.9
    else:
        if not (a.volume and a.surface):
            ap.error("give --slab, or --volume and --surface")
        from .ct3 import open_volume
        from .slab import sample_slab
        from .surface import load_surface, load_centre
        surf = load_surface(a.surface, a.step).crop(a.rows, a.cols).orient(load_centre(a.centre) if a.centre else None, a.flip)
        P, N, ok = surf.dense()
        log(f"surface {surf.shape[0]} x {surf.shape[1]} nodes every {surf.step:g} voxels -> {P.shape[0]} x {P.shape[1]} points")
        if a.move:
            from .surface import moved
            rec = json.loads(Path(a.move).read_text())
            P, N = moved(P, N, rec["matrix"] if isinstance(rec, dict) else rec)
            log(f"surface carried into the volume's own frame with {a.move}")
        with open_volume(a.volume, readers=16, cache_mb=1024, cache_dir=a.cache) as ct:
            slab, real = sample_slab(ct, P, N, ok, depth=a.depth)
        if not a.no_slab:
            np.save(out / "slab.npy", slab)
        log(f"slab {slab.shape}, real at {100*real.mean():.0f} % of points")
    if a.weights == "standin":
        from .backbone import Standin
        trunk = Standin()
    else:
        trunk = Trunk(a.weights, threads=a.threads, openvino=not a.no_openvino, cache=a.cache)
    maps, rep, _ = sheet.run(slab, real, trunk, out, um=a.um, log=log, inside=a.inside, clear=a.clear, broad=a.broad, quick=a.quick)
    render.sheet_picture(maps, rep, out / "sheet.jpg", um=a.um)
    _summary(rep, log)
    log(f"done: {out}/sheet.jpg, report.json, maps.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
