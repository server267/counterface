"""Tests that need no weights and no scroll data. Run:  python -m unittest discover -s tests -v"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from counterface import contrast, selftest, sheet                # noqa: E402
from counterface.cli import main                                 # noqa: E402
from counterface.faces import find_faces                         # noqa: E402
from counterface.score import auc, average_precision             # noqa: E402
from counterface.slab import sample_slab                         # noqa: E402
from counterface.surface import Surface, centre_fn, load_surface # noqa: E402
from counterface.views import view_a, view_b, turned             # noqa: E402


def sheet_volume(shape=(96, 140, 160), z0=40.0, thick=9.0, seed=0, ink=None):
    """A volume with one horizontal sheet: papyrus between z0 - thick and z0, gaps on both sides, next sheets beyond.
    The face at z0 looks toward +z. `ink` [Y, X] bool brightens the top two voxels of that face."""
    rng = np.random.default_rng(seed)
    z = np.arange(shape[0], dtype="f4")[:, None, None]
    wave = 1.2 * np.sin(np.arange(shape[2]) / 19.0)[None, None, :] + 0.8 * np.cos(np.arange(shape[1]) / 15.0)[None, :, None]
    front = z0 + wave; back = front - thick
    sig = lambda t: 1 / (1 + np.exp(-t / 0.7))
    body = sig(front - z) * sig(z - back)
    others = sig(z - (front + 12.0)) + sig((back - 12.0) - z)
    vol = 55 + 95 * np.maximum(body, others)
    tex = ndi.gaussian_filter(rng.normal(0, 16, shape), (0.6, 1.2, 1.2))
    vol = vol + tex * (0.3 + 0.7 * np.maximum(body, others))
    if ink is not None:
        layer = sig(front - z) * sig(z - (front - 2.5))
        vol = vol + 55 * layer * ink[None]
    return np.clip(vol, 0, 255).astype("u1"), z0, thick


class Geometry(unittest.TestCase):
    def test_surface_forms_and_orientation(self):
        yy, xx = np.mgrid[0:30, 0:40].astype("f8")
        p = np.stack([np.full_like(yy, 50.0) + 0.05 * xx, 100 + 4 * yy, 200 + 4 * xx], -1)
        n = np.zeros_like(p); n[..., 0] = 1
        with tempfile.TemporaryDirectory() as t:
            np.savez(Path(t) / "a.npz", p=p, n=n, step=4.0)
            s1 = load_surface(Path(t) / "a.npz")
            np.savez(Path(t) / "b.npz", x=p[..., 2], y=p[..., 1], z=p[..., 0], info=json.dumps(dict(k=4)))
            s2 = load_surface(Path(t) / "b.npz")
        self.assertEqual(s1.shape, (30, 40)); self.assertEqual(s2.step, 4.0)
        self.assertGreater(np.abs(s2.n[..., 0]).mean(), 0.99)            # the normal of a nearly flat grid is along z
        P, N, ok = s1.dense()
        self.assertEqual(P.shape, (120, 160, 3))
        self.assertAlmostEqual(float(P[4, 8, 2]), 200 + 8, places=5)      # node (1, 2) sits at dense index (4, 8)
        # normals are turned toward the centre line
        c = centre_fn([[0, 208.0, 104.0], [100, 208.0, 104.0]])
        yy, xx = np.mgrid[0:20, 0:20].astype("f8")
        q = np.stack([40 + yy, np.full_like(yy, 60.0), 150 + xx], -1)     # a wall at y = 60; the centre lies at y = 104
        s3 = Surface(q, np.tile(np.array([0, -1.0, 0]), (20, 20, 1)), np.ones((20, 20), bool), 1).orient(c)
        self.assertTrue((s3.n[..., 1] > 0).all())

    def test_slab_follows_the_normals(self):
        vol, z0, thick = sheet_volume()
        yy, xx = np.mgrid[10:130, 10:150].astype("f8")
        P = np.stack([np.full_like(yy, z0), yy, xx], -1); N = np.zeros_like(P); N[..., 0] = 1
        slab, real = sample_slab(vol, P, N, depth=24, block=64)
        self.assertEqual(slab.shape, (49, 120, 140)); self.assertTrue(real.all())
        np.testing.assert_array_equal(slab[24], vol[int(z0), 10:130, 10:150])
        np.testing.assert_array_equal(slab[24 + 7], vol[int(z0) + 7, 10:130, 10:150])
        prof = slab.mean((1, 2))
        self.assertGreater(prof[20], prof[30] + 40)                       # papyrus behind the face, gap in front

    def test_faces_and_views(self):
        vol, z0, thick = sheet_volume()
        yy, xx = np.mgrid[10:130, 10:150].astype("f8")
        P = np.stack([np.full_like(yy, z0 - 2.0), yy, xx], -1); N = np.zeros_like(P); N[..., 0] = 1    # surface 2 voxels inside
        slab, real = sample_slab(vol, P, N)
        f = find_faces(slab, real)
        self.assertGreater(f["oka"].mean(), 0.9); self.assertGreater(f["okb"].mean(), 0.9)
        self.assertAlmostEqual(f["thick"], thick, delta=0.8)
        self.assertAlmostEqual(f["off"], 2.0, delta=0.8)
        self.assertGreater(f["gap_a"], 9); self.assertGreater(f["gap_b"], 9)
        a, b = view_a(slab, f), view_b(slab, f)
        self.assertEqual(a.shape, (17, 120, 140))
        pa, pb = a.mean((1, 2)), b.mean((1, 2))
        self.assertLess(np.abs(pa - pb).max(), 12)                        # the two faces are presented alike
        self.assertGreater(pa[3], pa[13] + 40)                            # layer 0 inside the sheet, layer 16 in the gap
        np.testing.assert_array_equal(turned(turned(a, 1), -1), a)

    def test_touching_sheets_are_not_wide_gaps(self):
        vol, z0, thick = sheet_volume()
        vol2 = vol.copy(); vol2[int(z0) + 4:int(z0) + 14] = 150            # a neighbour pressed close to face A
        yy, xx = np.mgrid[10:130, 10:150].astype("f8")
        P = np.stack([np.full_like(yy, z0 - 2.0), yy, xx], -1); N = np.zeros_like(P); N[..., 0] = 1
        f = find_faces(sample_slab(vol2, P, N)[0])
        self.assertLess(f["gap_a"], 9); self.assertLess(float(f["ca"].mean()), 0.2)


class FinePitch(unittest.TestCase):
    def test_a_surface_at_one_voxel_per_node_never_sends_a_missing_point_downstream(self):
        """28 Dec 2026: a surface stored at one voxel per node kept (-1, -1, -1) for its missing nodes; the slab step
        then asked for a box from the scan's corner to the sheet (tens of gigabytes). Missing nodes must be given their
        nearest valid neighbour's position, and the slab step must refuse a block that spans far more than its size."""
        from counterface.surface import Surface, _normals
        from counterface.slab import sample_slab
        rr, cc = np.mgrid[0:40, 0:60].astype("f8")
        p = np.stack([500 + rr, 300 + cc, np.full_like(rr, 200.0)], -1)
        ok = np.ones((40, 60), bool); ok[10:20, 30:45] = False
        p[~ok] = -1.0
        surf = Surface(p, _normals(p, ok, 12.0), ok, 1.0)
        P, N, good = surf.dense()
        self.assertTrue(np.isfinite(P).all()); self.assertTrue((P[..., 0] >= 499).all())            # no point left at -1
        self.assertTrue(np.allclose(P[ok], p[ok])); self.assertTrue((good == ok).all())
        vol = np.full((560, 380, 230), 60, np.uint8); vol[:, :, 198:203] = 180
        slab, real = sample_slab(vol, P, N, good, depth=6, block=32)
        self.assertEqual(slab.shape, (13, 40, 60)); self.assertFalse(real[12, 35]); self.assertTrue(real[5, 5])
        # a point without a position that is nevertheless marked valid (or a tear in a mesh): the piece around it
        # is left unread, and nothing larger than a block's neighbourhood is ever fetched
        class Recorder:
            shape = vol.shape; largest = 0
            def crop(self, lo, size):
                Recorder.largest = max(Recorder.largest, int(np.prod(size)))
                lo = np.asarray(lo); return vol[lo[0]:lo[0] + size[0], lo[1]:lo[1] + size[1], lo[2]:lo[2] + size[2]]
        bad = P.copy(); bad[15, 35] = (-1.0, -1.0, -1.0); allok = np.ones_like(good)
        slab2, real2 = sample_slab(Recorder(), bad, N, allok, depth=6, block=32)
        self.assertFalse(real2[15, 35]); self.assertTrue(real2[5, 5]); self.assertTrue(real2[35, 55])
        self.assertLess(Recorder.largest, 80 * 80 * 80)
        self.assertTrue((slab2[:, 5, 5] == slab[:, 5, 5]).all())
        torn = P.copy(); torn[:, 40:] += (0.0, 0.0, 3000.0)                       # a mesh torn along a column
        slab3, real3 = sample_slab(Recorder(), torn, N, np.ones_like(good), depth=6, block=32)
        self.assertLess(Recorder.largest, 80 * 80 * 80); self.assertTrue(real3[5, 5])


class Contrast(unittest.TestCase):
    def test_selftest(self):
        self.assertTrue(selftest.run(log=lambda m: None))

    def test_scores(self):
        y = np.array([0, 0, 1, 1], bool)
        self.assertEqual(auc(y, np.array([.1, .2, .3, .4])), 1.0)
        self.assertEqual(auc(y, np.array([.4, .3, .2, .1])), 0.0)
        self.assertAlmostEqual(average_precision(y, np.array([.9, .1, .8, .7])), (1 / 2 + 2 / 3) / 2)

    def test_mode_holds_when_ink_is_the_majority(self):
        rng = np.random.default_rng(3)
        v = np.r_[rng.normal(0, 1, 4000), rng.normal(9, 3, 6000)]         # 60 % "ink", spread out; 40 % bare, tight
        self.assertLess(abs(contrast.bulk_centre(v)), 0.6)
        self.assertEqual(contrast.ink_side(v, rng.normal(0, 1, 5000)), 1.0)
        self.assertEqual(contrast.ink_side(-v, rng.normal(0, 1, 5000)), -1.0)

    def test_ink_on_the_other_face_is_not_called_on_this_one(self):
        rng = np.random.default_rng(5); C, h, w = 16, 60, 96
        ink_a = ndi.gaussian_filter(rng.normal(0, 1, (h, w)), 4) > 0.07
        ink_b = ndi.gaussian_filter(rng.normal(0, 1, (h, w)), 4) > 0.07
        u = rng.normal(0, 1, C); u /= np.linalg.norm(u)
        Fa = rng.normal(0, 1, (C, h, w)) + 7 * u[:, None, None] * ink_a
        Fb = rng.normal(0, 1, (C, h, w)) + 7 * u[:, None, None] * ink_b      # the "control" carries as much ink as the candidate
        ok = np.ones((h, w), bool)
        cf = contrast.crossfit(Fa, Fb, ok, ok)
        self.assertTrue(cf["fits"])
        d = contrast.paired(cf["zw"], cf["zc"], ok)
        self.assertIsNone(contrast.level_for(d, ok))                       # both faces differ equally often: nothing passes
        asy = contrast.asymmetry(d, ok)
        self.assertLess(abs(asy["difference"]), 0.08)


class BroadAreas(unittest.TestCase):
    def test_a_cloud_is_broad_and_bold_writing_is_not(self):
        rng = np.random.default_rng(11); h, w = 300, 640
        z = rng.normal(0, 1, (h, w)).astype("f4")
        yy, xx = np.mgrid[0:h, 0:w]
        cloud = (yy - 150) ** 2 + (xx - 150) ** 2 <= 100 ** 2            # a soft area 200 feature points across, high throughout
        z[cloud] = 20 + rng.normal(0, 3, int(cloud.sum()))
        bold = (xx >= 340) & (xx < 620) & (yy >= 20) & (yy < 280) & ((xx // 14) % 2 == 0)   # bold strokes 14 wide, 14 apart
        z[bold] = 22 + rng.normal(0, 3, int(bold.sum()))
        z = ndi.gaussian_filter(z, 1.5)                                    # strokes spill a little into the ground between them
        ok = np.ones((h, w), bool)
        b = contrast.broad_areas(z, ok, window=124)
        inner = (yy - 150) ** 2 + (xx - 150) ** 2 <= 40 ** 2
        self.assertGreater(b[inner].mean(), 0.9)                           # the middle of the cloud is found
        self.assertEqual(int(b[:, 330:].sum()), 0)                         # half the area under bold strokes, yet ground between them
        self.assertEqual(int(contrast.broad_areas(z[:40], ok[:40], window=124).sum()), 0)   # too narrow to judge: nothing is set aside

    def test_a_cloud_on_one_face_does_not_decide_the_face(self):
        rng = np.random.default_rng(12); C, h, w = 16, 320, 480
        yy, xx = np.mgrid[0:h, 0:w]
        strokes = ((xx + yy // 3) % 46 < 5) & (yy % 80 < 50)              # thin slanted strokes in lines, on face A
        cloud = (yy - 160) ** 2 + (xx - 300) ** 2 <= 115 ** 2             # one soft area on face B
        u = rng.normal(0, 1, C); u /= np.linalg.norm(u)
        fa = (rng.normal(0, 1, (C, h, w)) + 7 * u[:, None, None] * strokes).astype("f4")
        fb = (rng.normal(0, 1, (C, h, w)) + 9 * u[:, None, None] * cloud).astype("f4")
        H, W = 4 * h, 4 * w; one = np.ones((H, W), "f4"); zero = np.zeros((H, W), "f4")
        read = dict(fa=fa, fb=fb, stock_a=zero, stock_b=zero, ct_a=zero, ct_b=zero)
        faces = dict(wa=one, wb=one, ca=one, cb=one, oka=one > 0, okb=one > 0, off=2.0, thick=8.0, gap_a=12.0, gap_b=12.0)
        real = one > 0
        _, plain, _ = sheet.analyse(read, faces, real, broad=0)
        self.assertEqual(plain["written_face"], "b"); self.assertEqual(plain["evidence"], "clear")   # without the rule the cloud wins
        maps, rep, _ = sheet.analyse(read, faces, real, broad=496)
        self.assertEqual(rep["first_pass"]["written_face"], "b")
        self.assertGreater(rep["broad"]["face_b"], 0.05); self.assertLess(rep["broad"]["face_a"], 0.005)
        self.assertGreater(maps["aside"][cloud[4:-4, 4:-4].nonzero()[0] + 4, cloud[4:-4, 4:-4].nonzero()[1] + 4].mean(), 0.95)
        self.assertEqual(rep["written_face"], "a"); self.assertIn(rep["evidence"], ("weak", "clear"))
        self.assertTrue(rep["places"]) ; self.assertGreater(rep["places"][0]["marks"], 5 * max(rep["places"][0]["decoys"], 1))


class EndToEnd(unittest.TestCase):
    def test_sheet_command_on_a_synthetic_sheet(self):
        rng = np.random.default_rng(7)
        shape = (96, 220, 400)
        ink = ndi.gaussian_filter(rng.normal(0, 1, shape[1:]), 5) > 0.055
        vol, z0, thick = sheet_volume(shape, ink=ink)
        yy, xx = np.mgrid[2:52, 2:98].astype("f8")
        p = np.stack([np.full_like(yy, z0 - 2.0), yy * 4, xx * 4], -1); n = np.zeros_like(p); n[..., 0] = 1
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            np.save(t / "vol.npy", vol)
            P, N, ok = Surface(p, n, np.ones(p.shape[:2], bool), 4).dense()
            slab, real = sample_slab(vol, P, N)
            np.save(t / "slab.npy", slab)
            lab = ndi.map_coordinates(ink.astype("f4"), [P[..., 1], P[..., 2]], order=1)
            np.savez(t / "lab.npz", lab=lab, ok=np.ones(lab.shape, bool))
            self.assertEqual(main(["sheet", "--slab", str(t / "slab.npy"), "--weights", "standin", "--out", str(t / "run"), "--um", "9.4"]), 0)
            rep = json.loads((t / "run" / "report.json").read_text())
            self.assertEqual(rep["written_face"], "a"); self.assertEqual(rep["evidence"], "clear")
            self.assertTrue((t / "run" / "sheet.jpg").exists())
            self.assertEqual(main(["score", "--run", str(t / "run"), "--labels", str(t / "lab.npz")]), 0)
            sc = json.loads((t / "run" / "score.json").read_text())
            self.assertGreater(sc["paired"]["auc"], 0.85)
            self.assertGreater(sc["paired"]["recall_at_level"], 0.5); self.assertLess(sc["paired"]["bare_away_from_ink_marked_at_level"], 0.05)
            self.assertEqual(main(["analyse", "--run", str(t / "run")]), 0)
            rep2 = json.loads((t / "run" / "report.json").read_text())
            self.assertEqual(rep2["candidate_a"]["level_5pct"], rep["candidate_a"]["level_5pct"])
            # the screening mode (one turn per face) names the same face
            self.assertEqual(main(["sheet", "--slab", str(t / "slab.npy"), "--weights", "standin", "--out", str(t / "runq"), "--quick"]), 0)
            repq = json.loads((t / "runq" / "report.json").read_text())
            self.assertEqual(repq["written_face"], "a"); self.assertTrue(repq["quick"]); self.assertIn(repq["evidence"], ("clear", "weak"))
            # the same sheet with no ink: no evidence on either face
            vol0, _, _ = sheet_volume(shape, seed=11)
            slab0, _ = sample_slab(vol0, P, N); np.save(t / "slab0.npy", slab0)
            self.assertEqual(main(["sheet", "--slab", str(t / "slab0.npy"), "--weights", "standin", "--out", str(t / "run0")]), 0)
            rep0 = json.loads((t / "run0" / "report.json").read_text())
            self.assertEqual(rep0["evidence"], "none")


class NewerVolumes(unittest.TestCase):
    """The Zarr v3 stores with shards of vc-delta3d chunks, and a surface carried into another reconstruction."""

    def test_crc32c_reference_value(self):
        from counterface.ct3 import crc32c
        self.assertEqual(crc32c(b"123456789"), 0xE3069283)

    def test_a_surface_is_carried_with_its_normals(self):
        from counterface.surface import moved
        rng = np.random.default_rng(3)
        P = rng.uniform(0, 500, (6, 7, 3)); N = rng.normal(size=(6, 7, 3)); N /= np.linalg.norm(N, axis=-1, keepdims=True)
        A = np.diag([1.003, 0.9996, 1.0002]); A[0, 1] = 2e-4; t = np.array([-49.8, 1.5, 1.6])
        P2, N2 = moved(P, N, np.concatenate([A, t[:, None]], 1))
        self.assertTrue(np.allclose(P2, P @ A.T + t))
        self.assertTrue(np.allclose(np.linalg.norm(N2, axis=-1), 1.0))
        # a vector lying in the surface stays at right angles to the carried normal
        T = np.cross(N, rng.normal(size=N.shape))
        self.assertLess(np.abs(((T @ A.T) * N2).sum(-1)).max(), 1e-9)
        with self.assertRaises(ValueError):
            moved(P, N, np.eye(4))

    def test_sharded_store_reads_back_exactly(self):
        try:
            from counterface.ct3 import CT3, MISSING, crc32c, decoder, open_volume
            codec = decoder()
        except ImportError:
            self.skipTest("the vc-delta3d codec is not installed here")
        rng = np.random.default_rng(5)
        shape, shard, inner = (100, 130, 70), (64, 64, 64), (32, 32, 32)
        vol = (ndi.gaussian_filter(rng.normal(size=shape), 2) * 400 + 120).clip(1, 255).astype(np.uint8)
        vol[64:128, 0:64, 0:64] = 0                       # one whole shard is empty: it is not written at all
        vol[0:32, 32:64, 0:32] = 0                        # one inner chunk is empty: marked missing in its index
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "v.zarr" / "0"; root.mkdir(parents=True)
            (root.parent / "zarr.json").write_text(json.dumps(dict(zarr_format=3, node_type="group", attributes={})))
            (root / "zarr.json").write_text(json.dumps(dict(
                zarr_format=3, node_type="array", shape=list(shape), data_type="uint8", fill_value=0, attributes={},
                chunk_grid=dict(name="regular", configuration=dict(chunk_shape=list(shard))),
                chunk_key_encoding=dict(name="default", configuration=dict(separator="/")),
                codecs=[dict(name="sharding_indexed", configuration=dict(
                    chunk_shape=list(inner), index_location="end",
                    codecs=[dict(name="bytes", configuration=dict(endian="little")), dict(name="vc-delta3d", configuration=dict(predictor="fast", quant=1))],
                    index_codecs=[dict(name="bytes", configuration=dict(endian="little")), dict(name="crc32c")]))])))
            pad = np.zeros([-(-n // s) * s for n, s in zip(shape, shard)], np.uint8); pad[:shape[0], :shape[1], :shape[2]] = vol
            for si in np.ndindex(*[n // s for n, s in zip(pad.shape, shard)]):
                block = pad[tuple(slice(i * s, (i + 1) * s) for i, s in zip(si, shard))]
                if not block.any():
                    continue
                body = b""; table = []
                for ci in np.ndindex(2, 2, 2):
                    piece = np.ascontiguousarray(block[tuple(slice(i * c, (i + 1) * c) for i, c in zip(ci, inner))])
                    if not piece.any():
                        table.append((MISSING, MISSING)); continue
                    enc = bytes(codec.encode(piece)); table.append((len(body), len(enc))); body += enc
                index = np.array(table, "<u8").tobytes()
                f = root / "c" / "/".join(map(str, si)); f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(body + index + crc32c(index).to_bytes(4, "little"))
            for src in (root.parent, root):               # the store and its level both open
                with open_volume(src, readers=3, cache_mb=4) as ct:
                    self.assertIsInstance(ct, CT3)
                    self.assertEqual(ct.shape, shape); self.assertEqual(ct.chunks, inner)
                    self.assertTrue(np.array_equal(ct.crop((0, 0, 0), shape), vol))
                    self.assertTrue(np.array_equal(ct.crop((17, 40, 5), (60, 77, 50)), vol[17:77, 40:117, 5:55]))
                    with self.assertRaises(ValueError):
                        ct.crop((0, 0, 0), (101, 10, 10))
            # a damaged index is refused, never read as zeros
            f = root / "c" / "0" / "0" / "0"; raw = bytearray(f.read_bytes()); raw[-10] ^= 1; f.write_bytes(bytes(raw))
            with open_volume(root, readers=1, cache_mb=0) as ct:
                with self.assertRaises(IOError):
                    ct.crop((0, 0, 0), (8, 8, 8))


if __name__ == "__main__":
    unittest.main()
