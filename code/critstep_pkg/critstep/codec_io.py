"""RCN2 bitstream and exact rate control (CritStep spec 7, 8)."""
from __future__ import annotations

import math
import struct
import time

import numpy as np
import torch

from .sideinfo import block_levels, pack_levels, unpack_levels
from .stepmod import StepModulatedCodec, delta_from_levels, f16, pad_to

MAGIC = b"RCN2"
VERSION = 1
HEADER = struct.Struct(">4sBBBHHeBBBHII")
assert HEADER.size == 26


class BudgetError(RuntimeError):
    pass


def pack_header(model_id, quality, H, W, s, contrast_q, K, block, side_len, z_len, y_len):
    return HEADER.pack(MAGIC, VERSION, model_id, quality, H, W, f16(s), contrast_q, K, block // 16,
                       side_len, z_len, y_len)


def unpack_header(b: bytes):
    if len(b) < HEADER.size:
        raise ValueError("stream shorter than the header")
    magic, ver, mid, q, H, W, s, cq, K, b16, sl, zl, yl = HEADER.unpack(b[:HEADER.size])
    if magic != MAGIC or ver != VERSION:
        raise ValueError("not an RCN2 v1 stream")
    return dict(model_id=mid, quality=q, H=H, W=W, s=float(s), contrast_q=cq, K=K, block=b16 * 16,
                side_len=sl, z_len=zl, y_len=yl)


class RoadConnectCodec:
    def __init__(self, model: StepModulatedCodec, quality: int, device="cpu", block=64):
        self.model = model.to(device).eval()
        self.quality = int(quality)
        self.device = device
        self.block = block
        self.K = model.K

    # -------------------------------------------------------------- helpers
    def _to_tensor(self, img):
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float().div(255)
        return x.to(self.device)

    def delta_for(self, levels, s, a, latent_hw):
        lv = torch.from_numpy(np.asarray(levels)).to(self.device)
        lg = self.model.log_gamma if self.model.log_gamma.abs().sum() > 0 else None
        return delta_from_levels(lv, f16(s), a, latent_hw, self.block, self.K, lg)

    # -------------------------------------------------------------- encode with exact rate control (7.2)
    @torch.no_grad()
    def encode(self, img, budget_bytes, W=None, a=math.log(2), y_override=None, max_trials=14,
               s_range=(-3.0, 4.0), return_recon=False, fixed_s=None):
        """img: H x W x 3 uint8. W: importance map (H x W in [0,1]) or None (uniform arm).
        Returns (stream, info). The stream is the largest one whose total length <= budget_bytes."""
        t0 = time.time()
        H, Wd = img.shape[:2]
        x, _ = pad_to(self._to_tensor(img), 64)
        Hp, Wp = x.shape[-2:]
        shape_b = (Hp // self.block, Wp // self.block)
        if W is None:
            levels = np.zeros(shape_b, np.uint8)
        else:
            levels = block_levels(W, (Hp, Wp), self.block, self.K)
        payload = pack_levels(levels, self.K)
        a_eff = min(a, math.log(3)) if levels.any() else 0.0
        cq = int(round(a_eff * 32)) if levels.any() else 0
        a_used = cq / 32.0
        prep = self.model.prepare(x, y_override)
        lat_hw = prep["y"].shape[-2:]
        z_bytes = prep["z_bytes"]
        fixed = HEADER.size + len(payload) + len(z_bytes)
        tol = max(8, budget_bytes // 400)
        lo, hi = s_range
        best = None
        trials = []
        s = 0.0
        if fixed_s is not None:
            max_trials, budget_bytes = 1, 1 << 40
        for t in range(max_trials):
            s = f16((0.0 if fixed_s is None else fixed_s) if t == 0 else (lo + hi) / 2)
            delta = self.delta_for(levels, s, a_used, lat_hw)
            y_bytes, y_hat = self.model.code_y(prep, delta)
            size = fixed + len(y_bytes)
            trials.append((s, size))
            if size <= budget_bytes:
                if best is None or size > best[1]:
                    best = (s, size, y_bytes, y_hat)
                hi = s
            else:
                lo = s
            if best is not None and budget_bytes - best[1] <= tol:
                break
            if hi - lo < 1e-3:
                break
        if best is None:
            raise BudgetError(f"budget {budget_bytes} B too small (smallest stream {min(z for _, z in trials)} B)")
        s, size, y_bytes, y_hat = best
        stream = pack_header(self.model.model_id, self.quality, H, Wd, s, cq, self.K, self.block,
                             len(payload), len(z_bytes), len(y_bytes)) + payload + z_bytes + y_bytes
        assert len(stream) == size <= budget_bytes
        if fixed_s is not None:
            budget_bytes = size
        info = dict(bytes=len(stream), bpp=8 * len(stream) / (H * Wd), s=s, contrast_q=cq,
                    side_bytes=len(payload), z_bytes=len(z_bytes), y_bytes=len(y_bytes),
                    trials=len(trials), level_hist=np.bincount(levels.ravel(), minlength=self.K).tolist(),
                    encode_s=time.time() - t0)
        if return_recon:
            info["recon"] = self._to_uint8(self.model.synthesize(y_hat), H, Wd)
        return stream, info

    def _to_uint8(self, x_hat, H, W):
        x = x_hat[0, :, :H, :W].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        return (x * 255 + 0.5).astype(np.uint8)

    # -------------------------------------------------------------- decode (8.2)
    @torch.no_grad()
    def decode(self, stream: bytes):
        h = unpack_header(stream)
        if h["model_id"] != self.model.model_id or h["quality"] != self.quality or h["K"] != self.K:
            raise ValueError(f"stream for model {h['model_id']} q{h['quality']} K{h['K']}, "
                             f"loaded model {self.model.model_id} q{self.quality} K{self.K}")
        if len(stream) != HEADER.size + h["side_len"] + h["z_len"] + h["y_len"]:
            raise ValueError("stream length does not match its header")
        o = HEADER.size
        side = stream[o:o + h["side_len"]]; o += h["side_len"]
        zb = stream[o:o + h["z_len"]]; o += h["z_len"]
        yb = stream[o:o + h["y_len"]]
        Hp, Wp = math.ceil(h["H"] / 64) * 64, math.ceil(h["W"] / 64) * 64
        levels = unpack_levels(side, (Hp // h["block"], Wp // h["block"]), h["K"])
        lat_hw = (Hp // 16, Wp // 16)
        delta = self.delta_for(levels, h["s"], h["contrast_q"] / 32.0, lat_hw)
        y_hat = self.model.decode_y(yb, zb, (Hp // 64, Wp // 64), delta)
        return self._to_uint8(self.model.synthesize(y_hat), h["H"], h["W"])
