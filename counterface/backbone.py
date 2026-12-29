"""The frozen feature extractor: the trunk of the public Reader V3, read tile by tile.

For every reading tile the trunk gives two things:
  features   the 32 channels of its last decoder stage (what its own ink head looks at), averaged over 4 x 4 pixels
  stock      the answer of its own trained ink head, 0..1 (kept for comparison, and calibrated the same way)
Nothing here is trained or changed; the checkpoint must match the pinned public digest (reader_v3.py).
"""
from __future__ import annotations

import warnings

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .reader_v3 import Reader, load_reader

TILE = 320


class _Tap(nn.Module):
    """Reader V3 up to its last decoder stage, plus its ink head."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, x):
        m = self.m; net = m.network; enc, dec = net.shared_encoder, net.shared_decoder
        x = F.leaky_relu(enc.stem.convs(m.depth_fusion(x)))
        skips = []
        for stage in enc.stages:
            x = stage.blocks(x); skips.append(x)
        for i, (up, stage) in enumerate(zip(dec.transpconvs, dec.stages)):
            x = F.leaky_relu(stage.convs(torch.cat((up(x), skips[-2 - i]), 1)))
        ink = net.task_heads["ink"](x).float().sigmoid()[:, 0]
        return F.avg_pool2d(x.float(), 4), ink


class Trunk:
    channels = 32

    def __init__(self, weights, threads=8, openvino=True, cache=None):
        torch.set_num_threads(int(threads))
        model, self.digest = load_reader(weights)
        self.tap = _Tap(model).eval()
        model.depth_fusion.sliced = not (torch.backends.mkldnn.is_available() and torch.backends.mkldnn.enabled)
        self.backend = "torch"
        self.ov = None
        if openvino:
            try:
                self._compile(int(threads), cache)
            except Exception as exc:                      # the PyTorch path is always there
                warnings.warn(f"OpenVINO unavailable for the trunk, using PyTorch ({exc})")

    @torch.inference_mode(False)
    def _compile(self, threads, cache):
        import openvino as ov
        core = ov.Core()
        props = {"INFERENCE_NUM_THREADS": threads, "NUM_STREAMS": 1, "INFERENCE_PRECISION_HINT": "f32", "ENABLE_CPU_PINNING": False}
        if cache is not None:
            from pathlib import Path
            folder = Path(cache) / "trunk_ov"; folder.mkdir(parents=True, exist_ok=True)
            props["CACHE_DIR"] = str(folder)
        sample = torch.zeros((1, 1, 17, TILE, TILE))
        ir = ov.convert_model(torch.export.export(self.tap, (sample,)))
        ir.reshape(list(sample.shape))
        compiled = core.compile_model(ir, "CPU", props)
        x = torch.randn((1, 1, 17, TILE, TILE), generator=torch.Generator().manual_seed(7))
        req = compiled.create_infer_request(); req.infer({0: x.numpy()})
        with torch.inference_mode():
            f, ink = self.tap(x)
        outs = [req.get_output_tensor(i).data for i in range(2)]
        fo = next(o for o in outs if o.ndim == 4); io = next(o for o in outs if o.ndim == 3)
        err = max(float(np.abs(fo - f.numpy()).mean() / (np.abs(f.numpy()).mean() + 1e-9)), float(np.abs(io - ink.numpy()).mean()))
        if not np.isfinite(err) or err > 0.01:
            raise RuntimeError(f"parity check failed ({err:.4f})")
        self.ov, self.req, self.backend = compiled, req, "openvino"
        self._order = (0, 1) if outs[0].ndim == 4 else (1, 0)

    @torch.inference_mode()
    def _tile(self, v, ok):
        """v [17, t, t] raw values, ok [t, t]. Returns (features [32, t/4, t/4], ink [t, t]) or None for an empty tile."""
        x, active = Reader._normalize(torch.from_numpy(v[None]), torch.from_numpy(ok[None]))
        if not active:
            return None
        if self.ov is not None:
            self.req.infer({0: x[:, None].numpy()})
            a, b = (self.req.get_output_tensor(i).data for i in self._order)
            return a[0].copy(), b[0].copy()
        f, ink = self.tap(x[:, None])
        return f[0].numpy(), ink[0].numpy()

    def read(self, stack, ok=None, step=160, log=None):
        """stack [17, H, W] raw CT values (layer 0 inside the sheet, 16 out in the gap), ok [H, W].
        Returns features [32, H//4, W//4] and the stock answer [H, W], Hann-blended over overlapping tiles."""
        L, H, W = stack.shape
        assert L == 17
        ok = np.ones((H, W), bool) if ok is None else ok
        ph, pw = max(TILE, -(-H // 4) * 4), max(TILE, -(-W // 4) * 4)
        s = np.zeros((17, ph, pw), "f4"); s[:, :H, :W] = stack
        m = np.zeros((ph, pw), bool); m[:H, :W] = ok

        def starts(n):
            a = list(range(0, n - TILE + 1, step))
            if a[-1] != n - TILE:
                a.append(n - TILE)
            return a

        w1 = np.hanning(TILE + 2)[1:-1].astype("f4"); w2 = w1[:, None] * w1[None] + 0.02
        w4 = w2.reshape(TILE // 4, 4, TILE // 4, 4).mean((1, 3))
        fnum = np.zeros((self.channels, ph // 4, pw // 4), "f4"); fden = np.zeros((ph // 4, pw // 4), "f4")
        inum = np.zeros((ph, pw), "f4"); iden = np.zeros((ph, pw), "f4")
        jobs = [(i, j) for i in starts(ph) for j in starts(pw)]
        for n, (i, j) in enumerate(jobs):
            mm = m[i:i + TILE, j:j + TILE]
            if mm.sum() < 2000:
                continue
            res = self._tile(s[:, i:i + TILE, j:j + TILE], mm)
            if res is None:
                continue
            f, ink = res
            fnum[:, i // 4:(i + TILE) // 4, j // 4:(j + TILE) // 4] += f * w4; fden[i // 4:(i + TILE) // 4, j // 4:(j + TILE) // 4] += w4
            inum[i:i + TILE, j:j + TILE] += ink * w2; iden[i:i + TILE, j:j + TILE] += w2
            if log and (n + 1) % 20 == 0:
                log(f"   tile {n + 1} of {len(jobs)}")
        feats = (fnum / np.maximum(fden, 1e-6))[:, :H // 4, :W // 4]
        ink = (inum / np.maximum(iden, 1e-6))[:H, :W] * ok
        return feats, ink


class Standin:
    """A tiny stand-in for the trunk, for tests only (`--weights standin`): 8 hand-made local statistics of the stack
    and a made-up "stock" answer. It needs no checkpoint and reads nothing; it exists so that the whole pipeline can
    be exercised on synthetic data in seconds."""
    channels = 8
    backend = "standin"
    digest = "standin"

    def read(self, stack, ok=None, step=160, log=None):
        from scipy import ndimage as ndi
        L, H, W = stack.shape
        s = np.asarray(stack, "f4") / 255.0
        near = s[6:9].mean(0); deep = s[2:5].mean(0); gap = s[11:14].mean(0)
        chans = [near, deep, gap, near - deep, ndi.gaussian_filter(near, 2.0), np.abs(near - ndi.gaussian_filter(near, 3.0)),
                 s[7] - s[9], s.std(0)]
        h, w = H // 4, W // 4
        f = np.stack([c[:h * 4, :w * 4].reshape(h, 4, w, 4).mean((1, 3)) for c in chans]).astype("f4")
        ink = 1.0 / (1.0 + np.exp(-(near - ndi.gaussian_filter(near, 12.0)) * 30.0))
        return f, (ink * (np.ones((H, W), bool) if ok is None else ok)).astype("f4")
