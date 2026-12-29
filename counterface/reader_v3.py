"""Frozen V3 architecture for single-crop inference.

Inference-only implementation of the Vesuvius Challenge villa hybrid 3D/2D
model. No network, training stack, or repository paths required at runtime.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SHA256 = {
    "reader-v3": "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a",
    "reader-v4": "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb",
    "argus-v3": "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3",
}
_WIDTHS = (32, 64, 128, 256, 320, 320)
_COUNTS = (1, 3, 4, 6, 6, 6)


class _Stem(nn.Module):
    """Attention mean and maximum over depth, concatenated in that order."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1, bias=False),
            nn.InstanceNorm3d(16, affine=True), nn.LeakyReLU(),
            nn.Conv3d(16, 16, 3, padding=1, bias=False),
            nn.InstanceNorm3d(16, affine=True), nn.LeakyReLU(),
        )
        self.attention_logits = nn.Conv3d(16, 1, 1)
        self.sliced = False

    def _conv(self, layer, x):
        if not self.sliced:
            return layer(x)
        # Some CPU builds materialize the full im2col for a 3D convolution.
        # Limit only the convolution workspace. Norms still see all 17 layers.
        z = F.pad(x, (0, 0, 0, 0, 1, 1))
        return torch.cat([
            F.conv3d(z[:, :, i:i+3], layer.weight, padding=(0, 1, 1))
            for i in range(17)
        ], dim=2)

    def forward(self, x):
        for i in (0, 3):
            y = self._conv(self.features[i], x)
            x = self.features[i+2](self.features[i+1](y.float())).to(y.dtype)
        weights = self.attention_logits(x).float().softmax(dim=2)
        return torch.cat(((weights * x.float()).sum(2), x.amax(2).float()), 1)


class _Convolution(nn.Module):
    def __init__(self, src, dst, stride=1, projection=False):
        super().__init__()
        self.conv = nn.Conv2d(src, dst, 1 if projection else 3, stride,
                              padding=0 if projection else 1, bias=not projection)
        self.norm = nn.InstanceNorm2d(dst, affine=True)

    def forward(self, x):
        x = self.conv(x)
        return self.norm(x.float()).to(x.dtype)


class _Residual(nn.Module):
    def __init__(self, src, dst, stride):
        super().__init__()
        self.conv1 = _Convolution(src, dst, stride)
        self.conv2 = _Convolution(dst, dst)
        skip = []
        if stride == 2:
            skip.append(nn.AvgPool2d(2))
        if src != dst:
            skip.append(_Convolution(src, dst, projection=True))
        self.skip = nn.Sequential(*skip)

    def forward(self, x):
        y = self.conv2(F.leaky_relu(self.conv1(x)))
        return F.leaky_relu(y + self.skip(x))


class _Network(nn.Module):
    """Keep the upstream state names so every parameter must match strictly."""
    def __init__(self):
        super().__init__()
        self.depth_fusion = _Stem()
        self.network = nn.Module()
        enc = self.network.shared_encoder = nn.Module()
        enc.stem = nn.Module()
        enc.stem.convs = nn.Sequential(_Convolution(32, 32))
        enc.stages = nn.ModuleList()
        src = _WIDTHS[0]
        for i, (dst, count) in enumerate(zip(_WIDTHS, _COUNTS)):
            stage = nn.Module()
            stage.blocks = nn.Sequential(
                _Residual(src, dst, 2 if i else 1),
                *(_Residual(dst, dst, 1) for _ in range(count - 1)),
            )
            enc.stages.append(stage)
            src = dst
        dec = self.network.shared_decoder = nn.Module()
        dec.transpconvs = nn.ModuleList()
        dec.stages = nn.ModuleList()
        for dst in reversed(_WIDTHS[:-1]):
            dec.transpconvs.append(nn.ConvTranspose2d(src, dst, 2, stride=2))
            stage = nn.Module()
            stage.convs = nn.Sequential(_Convolution(2*dst, dst))
            dec.stages.append(stage)
            src = dst
        self.network.task_heads = nn.ModuleDict({"ink": nn.Conv2d(src, 1, 1)})

    def forward(self, x):
        enc, dec = self.network.shared_encoder, self.network.shared_decoder
        x = F.leaky_relu(enc.stem.convs(self.depth_fusion(x)))
        skips = []
        for stage in enc.stages:
            x = stage.blocks(x)
            skips.append(x)
        for i, (up, stage) in enumerate(zip(dec.transpconvs, dec.stages)):
            x = F.leaky_relu(stage.convs(torch.cat((up(x), skips[-2-i]), 1)))
        return self.network.task_heads["ink"](x).float().sigmoid()


@torch.inference_mode(False)
def load_reader(path):
    """Accept only a pinned, unmodified public checkpoint. No pickle fallback."""
    with Path(path).open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest not in SHA256.values():
            raise ValueError(f"{path} does not match the released Reader V3 digests")
        f.seek(0)
        ck = torch.load(f, map_location="cpu", weights_only=True)
    state = next(ck[k] for k in ("ema_model", "state_dict", "model_state_dict", "model")
                 if isinstance(ck.get(k), dict))
    # villa registers each convolution and normalization twice under aliases.
    state = {k.removeprefix("module."): w for k, w in state.items() if ".all_modules." not in k}
    with torch.device("meta"):
        model = _Network()
    model.load_state_dict(state, strict=True, assign=True)
    return model.requires_grad_(False).eval(), digest


class _OpenVINO:
    """Static one-chart IRs, with independent requests over the chart batch."""
    @torch.inference_mode(False)
    def __init__(self, models, threads, cache, tile):
        import openvino as ov
        self.ov = ov
        self.tile = tile
        self.streams = max(1, min(4, threads // 6))
        core = ov.Core()
        props = {"INFERENCE_NUM_THREADS": threads,
                 "NUM_STREAMS": self.streams,
                 "PERFORMANCE_HINT": "THROUGHPUT",
                 "INFERENCE_PRECISION_HINT": "f32",
                 "ENABLE_CPU_PINNING": False}
        if cache is not None:
            folder = Path(cache) / "reader_ov"
            folder.mkdir(parents=True, exist_ok=True)
            props["CACHE_DIR"] = str(folder)
        self.compiled = []
        sample = torch.zeros((1, 1, 17, tile, tile))
        for model in models:
            ir = ov.convert_model(torch.export.export(model, (sample,)))
            # Some OpenVINO builds lose spatial constraints during import.
            ir.reshape(list(sample.shape))
            self.compiled.append(core.compile_model(ir, "CPU", props))

    def predict(self, x):
        inputs = x.contiguous().numpy()
        a = np.empty((len(x), self.tile, self.tile), dtype=np.float32)
        mean = np.zeros_like(a)

        def copy_output(request, i):
            np.copyto(a[i], request.get_output_tensor(0).data[0, 0])

        for compiled in self.compiled:
            queue = self.ov.AsyncInferQueue(compiled, min(len(x), self.streams))
            queue.set_callback(copy_output)
            for i in range(len(x)):
                queue.start_async({0: inputs[i:i+1]}, i)
            queue.wait_all()
            mean += a
        return torch.from_numpy(mean / len(self.compiled))


class Reader:
    """Pass raw 0–255 chart samples and a boolean validity mask per chart."""
    def __init__(self, paths, device="cpu", *, ov=False, threads=1, cache=None,
                 half=False, tile=320):
        self.device = torch.device(device)
        if isinstance(paths, (str, Path)):
            paths = [paths]
        if not paths or int(threads) < 1:
            raise ValueError("Provide at least one checkpoint and one thread")
        if tile < 64 or tile % 32:
            raise ValueError("Reader tile must be a multiple of 32 and >= 64")
        if ov and self.device.type != "cpu":
            raise ValueError("OpenVINO acceleration here targets CPU only")
        self.dtype = None
        if half:
            if self.device.type != "cuda" or half not in (True, torch.float16, torch.bfloat16):
                raise ValueError("Reader mixed precision requires CUDA and fp16 or bf16")
            if half == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                raise ValueError("Reader bf16 requires CUDA support")
            self.dtype = torch.float16 if half is True else half
        self.models, self.digests = zip(*(load_reader(p) for p in paths))
        self.backend = "torch"
        self.ov = None
        if ov:
            try:
                self.ov = _OpenVINO(self.models, int(threads), cache, tile)
                self.backend = "openvino"
            except Exception as exc:
                warnings.warn(f"Reader OpenVINO unavailable, using PyTorch ({exc})")
        for model in self.models:
            model.to(self.device)
            model.depth_fusion.sliced = self.device.type == "cpu" and not (
                torch.backends.mkldnn.is_available() and torch.backends.mkldnn.enabled)

    @staticmethod
    def _normalize(v, ok):
        """Valid-only subsampled robust MAD, with a fallback for quantized CT."""
        out = torch.zeros_like(v, dtype=torch.float32)
        active = []
        for i in range(len(v)):
            data = v[i].float()
            q = data[:, ok[i]][:, ::3].flatten()
            if q.numel() < 2000:
                continue
            q = q[::max(1, q.numel() // 200000)].sort().values
            n = len(q) - 1
            lo, med, hi = q[int(.01*n)], q[n//2], q[int(.99*n)]
            mad = (q.clamp(lo, hi) - med).abs().sort().values[n//2] * 1.4826
            scale = torch.where(mad < .001, q.std(unbiased=False), mad).clamp_min(.01)
            # Bound leverage of rare intense samples against an almost constant tile.
            scale = torch.maximum(scale, (hi - lo) / 128)
            scaled = (data.clamp(lo, hi) - med) / scale
            out[i] = torch.where(ok[i], scaled, (lo - med) / scale)
            active.append(i)
        return out, active

    @staticmethod
    def scale(v, ok):
        return Reader._normalize(v, ok)[0]

    def _torch(self, x):
        # A CPU or MPS stem can need substantial scratch. CUDA cap limits the
        # attention tensors even when geometry sends a large batch.
        batch = 4 if self.device.type == "cuda" else 1
        result = []
        for block in x.split(batch):
            score = 0.
            for model in self.models:
                if self.dtype is None:
                    score = score + model(block)
                else:
                    with torch.autocast("cuda", dtype=self.dtype):
                        score = score + model(block)
            result.append(score[:, 0] / len(self.models))
        return torch.cat(result)

    @torch.inference_mode()
    def verify_ov(self):
        """Compare the compiled tile to PyTorch before using OV on real data."""
        if self.ov is None:
            return None
        n = self.ov.tile
        x = torch.randn((1, 1, 17, n, n), generator=torch.Generator().manual_seed(7))
        try:
            mae = float((self.ov.predict(x) - self._torch(x)).abs().mean())
            if np.isfinite(mae) and mae <= .002:
                return mae
            warnings.warn(f"Reader OpenVINO failed parity check (MAE {mae}), using PyTorch")
        except Exception as exc:
            warnings.warn(f"Reader OpenVINO failed parity check ({exc}), using PyTorch")
            mae = None
        self.ov = None
        self.backend = "torch"
        return mae

    @torch.inference_mode()
    def __call__(self, v, ok):
        if v.ndim != 4 or v.shape[1] != 17 or ok.shape != v[:, 0].shape or ok.dtype != torch.bool:
            raise ValueError("Expected [B,17,H,W] and boolean [B,H,W]")
        h, w = v.shape[-2:]
        if min(h,w) < 64 or h % 32 or w % 32:
            raise ValueError("Chart dimensions must be multiples of 32 and >= 64")
        scores = torch.zeros_like(ok, dtype=torch.float32, device=self.device)
        ok = ok.to(self.device)
        if self.device.type == "mps" and v.device.type == "cpu":
            # Use identical CPU quantiles for the portable Metal path.
            normalized, active = self._normalize(v, ok.cpu())
            normalized = normalized.to(self.device)
        else:
            normalized, active = self._normalize(v.to(self.device), ok)
        if active:
            x = normalized[active, None] if len(active) != len(v) else normalized[:, None]
            if self.ov is not None and h == w == self.ov.tile:
                try:
                    pred = self.ov.predict(x)
                    self.backend = "openvino"
                except Exception as exc:
                    warnings.warn(f"Reader OpenVINO failed, switching to PyTorch ({exc})")
                    self.ov = None
                    self.backend = "torch"
                    pred = self._torch(x)
            else:
                self.backend = "torch"
                pred = self._torch(x)
            if not torch.isfinite(pred).all():
                raise FloatingPointError("Non-finite Reader scores")
            scores[active] = pred
        return (scores * ok).to(v.device)
