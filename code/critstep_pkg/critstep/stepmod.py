"""Step-modulated learned codec (CritStep spec 6.3-6.6).

Wraps a CompressAI mean-scale model (mbt2018-mean) or a joint autoregressive one (mbt2018,
cheng2020-anchor, cheng2020-attn). Every latent element y is coded as v = y / delta with the
model's own probability tables: scale sigma/delta, mean mu/delta. delta == 1 is the original codec.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARCHS = {  # name -> (model_id, kind)
    "mbt2018-mean": (1, "mean"),
    "mbt2018": (2, "ar"),
    "cheng2020-anchor": (3, "ar"),
    "cheng2020-attn": (4, "ar"),
}
LAMBDAS = {1: 0.0018, 2: 0.0035, 3: 0.0067, 4: 0.0130, 5: 0.0250, 6: 0.0483, 7: 0.0932, 8: 0.1800}


def f16(x: float) -> float:
    return float(np.float16(x))


def pad_to(x: torch.Tensor, multiple=64):
    H, W = x.shape[-2:]
    Hp, Wp = math.ceil(H / multiple) * multiple, math.ceil(W / multiple) * multiple
    if (Hp, Wp) == (H, W):
        return x, (H, W)
    return F.pad(x, (0, Wp - W, 0, Hp - H), mode="replicate"), (H, W)


def ste_round(x):
    return torch.round(x) - x.detach() + x


def load_backbone(arch: str, quality: int, pretrained=True):
    from compressai.zoo import mbt2018_mean, mbt2018, cheng2020_anchor, cheng2020_attn
    fn = {"mbt2018-mean": mbt2018_mean, "mbt2018": mbt2018,
          "cheng2020-anchor": cheng2020_anchor, "cheng2020-attn": cheng2020_attn}[arch]
    import os
    if os.environ.get("CRITSTEP_PRETRAINED", "1") == "0":   # local smoke tests only
        pretrained = False
    if arch.startswith("cheng2020") and quality > 6:
        raise ValueError("cheng2020 models exist for quality 1-6 only")
    return fn(quality=quality, metric="mse", pretrained=pretrained)


def delta_from_levels(levels: torch.Tensor, s: float, a: float, latent_hw, block=64, K=4,
                      log_gamma: torch.Tensor | None = None) -> torch.Tensor:
    """levels: (B, hb, wb) integer block levels. Returns delta (B, 1 or M, h, w) at latent resolution.
    log delta = s - a * l / (K-1) + log_gamma[l, c]; s is used as float16."""
    if levels.dim() == 2:
        levels = levels[None]
    lv = levels.long()
    r = block // 16
    lv = lv.repeat_interleave(r, 1).repeat_interleave(r, 2)[:, : latent_hw[0], : latent_hw[1]]
    s_t = torch.as_tensor(s, dtype=torch.float32, device=lv.device)
    if s_t.dim() == 0:
        s_t = s_t.expand(lv.shape[0])
    a_t = torch.as_tensor(a, dtype=torch.float32, device=lv.device)
    if a_t.dim() == 0:
        a_t = a_t.expand(lv.shape[0])
    logd = s_t[:, None, None] - a_t[:, None, None] * lv.float() / (K - 1)
    logd = logd[:, None]                                              # (B,1,h,w)
    if log_gamma is not None and torch.any(log_gamma != 0):
        g = log_gamma[lv]                                             # (B,h,w,M)
        logd = logd + g.permute(0, 3, 1, 2)
    return torch.exp(logd)


class StepModulatedCodec(nn.Module):
    def __init__(self, net: nn.Module, arch: str, K=4, train_gamma=False):
        super().__init__()
        if arch not in ARCHS:
            raise ValueError(arch)
        self.net, self.arch, self.K = net, arch, K
        self.model_id, self.kind = ARCHS[arch]
        M = net.g_a[-1].out_channels if hasattr(net.g_a[-1], "out_channels") else net.M
        self.M = M
        self.log_gamma = nn.Parameter(torch.zeros(K, M), requires_grad=train_gamma)

    # ------------------------------------------------------------------ differentiable forward (6.6)
    def _gauss_lik(self, v, scales, means):
        gc = self.net.gaussian_conditional
        lik = gc._likelihood(v, scales, means)
        if gc.use_likelihood_bound:
            lik = gc.likelihood_lower_bound(lik)
        return lik

    def _z_ste(self, z):
        eb = self.net.entropy_bottleneck
        med = eb._get_medians()
        z_hat = ste_round(z - med) + med
        lik = eb._likelihood(z_hat)
        lik = lik[0] if isinstance(lik, tuple) else lik
        if eb.use_likelihood_bound:
            lik = eb.likelihood_lower_bound(lik)
        return z_hat, lik

    def forward_from_y(self, y, delta, mode="noise"):
        net = self.net
        z = net.h_a(y)
        if mode == "noise":
            z_hat, z_lik = net.entropy_bottleneck(z, training=True)
        else:
            z_hat, z_lik = self._z_ste(z)
        params = net.h_s(z_hat)
        v = y / delta
        if self.kind == "mean":
            scales, means = params.chunk(2, 1)
            if mode == "noise":
                vt = v + torch.empty_like(v).uniform_(-0.5, 0.5)
            else:
                vt = ste_round(v - means / delta) + means / delta
        else:
            if mode == "noise":
                vt = v + torch.empty_like(v).uniform_(-0.5, 0.5)
                ctx = net.context_prediction(vt * delta)
            else:
                ctx = net.context_prediction(ste_round(v) * delta)
            gp = net.entropy_parameters(torch.cat((params, ctx), 1))
            scales, means = gp.chunk(2, 1)
            if mode != "noise":
                vt = ste_round(v - means / delta) + means / delta
        y_lik = self._gauss_lik(vt, scales / delta, means / delta)
        y_hat = vt * delta
        x_hat = net.g_s(y_hat)
        return {"x_hat": x_hat, "y_hat": y_hat, "likelihoods": {"y": y_lik, "z": z_lik}}

    def forward(self, x, delta, mode="noise"):
        return self.forward_from_y(self.net.g_a(x), delta, mode)

    # ------------------------------------------------------------------ real coding (6.4)
    @torch.no_grad()
    def prepare(self, x, y_override=None):
        """Analysis + z coding, done once per tile (z does not depend on the step map)."""
        net = self.net
        y = net.g_a(x) if y_override is None else y_override
        z = net.h_a(y)
        z_strings = net.entropy_bottleneck.compress(z)
        z_hat = net.entropy_bottleneck.decompress(z_strings, z.shape[-2:])
        params = net.h_s(z_hat)
        return {"y": y, "z_bytes": z_strings[0], "z_shape": tuple(z.shape[-2:]), "params": params}

    @torch.no_grad()
    def code_y(self, prep, delta):
        """Entropy-code y with step delta. Returns (y_bytes, y_hat)."""
        y, params = prep["y"], prep["params"]
        gc = self.net.gaussian_conditional
        if self.kind == "mean":
            scales, means = params.chunk(2, 1)
            idx = gc.build_indexes(scales / delta)
            m = means / delta
            strings = gc.compress(y / delta, idx, means=m)
            sym = gc.quantize(y / delta, "symbols", m)
            y_hat = (sym.float() + m) * delta
            return strings[0], y_hat
        return self._code_ar(y, params, delta)

    def _ar_setup(self):
        net = self.net
        gc = net.gaussian_conditional
        cp = net.context_prediction
        k = cp.weight.shape[-1]
        return (gc.quantized_cdf.tolist(), gc.cdf_length.tolist(), gc.offset.tolist(),
                cp.weight * cp.mask, cp.bias, k, k // 2)

    def _delta_at(self, delta, h, w):
        d = delta[:, :, h, w]                      # (B,1) or (B,M)
        return d

    @torch.no_grad()
    def _code_ar(self, y, params, delta):
        from compressai.ans import BufferedRansEncoder
        net = self.net
        gc = net.gaussian_conditional
        cdf, cdf_len, offs, mw, bias, k, pad = self._ar_setup()
        B, M, H, W = y.shape
        buf = torch.zeros((B, M, H + 2 * pad, W + 2 * pad), device=y.device, dtype=y.dtype)
        enc = BufferedRansEncoder()
        syms, idxs = [], []
        for h in range(H):
            for w in range(W):
                ctx = F.conv2d(buf[:, :, h:h + k, w:w + k], mw, bias=bias)
                gp = net.entropy_parameters(torch.cat((params[:, :, h:h + 1, w:w + 1], ctx), 1))
                gp = gp.squeeze(3).squeeze(2)
                scales, means = gp.chunk(2, 1)
                d = self._delta_at(delta, h, w)
                idx = gc.build_indexes(scales / d)
                m = means / d
                q = gc.quantize(y[:, :, h, w] / d, "symbols", m)
                buf[:, :, h + pad, w + pad] = (q.float() + m) * d
                syms.extend(q.squeeze(0).tolist())
                idxs.extend(idx.squeeze(0).tolist())
        enc.encode_with_indexes(syms, idxs, cdf, cdf_len, offs)
        y_hat = buf[:, :, pad:pad + H, pad:pad + W]
        return enc.flush(), y_hat

    @torch.no_grad()
    def decode_y(self, y_bytes, z_bytes, z_shape, delta):
        net = self.net
        z_hat = net.entropy_bottleneck.decompress([z_bytes], z_shape)
        params = net.h_s(z_hat)
        gc = net.gaussian_conditional
        H, W = delta.shape[-2:]
        if self.kind == "mean":
            scales, means = params.chunk(2, 1)
            d = delta.expand(-1, scales.shape[1], -1, -1) if delta.shape[1] == 1 else delta
            idx = gc.build_indexes(scales / d)
            m = means / d
            v = gc.decompress([y_bytes], idx, means=m)
            return v * d
        from compressai.ans import RansDecoder
        cdf, cdf_len, offs, mw, bias, k, pad = self._ar_setup()
        M = net.M if hasattr(net, "M") else self.M
        B = 1
        buf = torch.zeros((B, M, H + 2 * pad, W + 2 * pad), device=params.device)
        dec = RansDecoder()
        dec.set_stream(y_bytes)
        for h in range(H):
            for w in range(W):
                ctx = F.conv2d(buf[:, :, h:h + k, w:w + k], mw, bias=bias)
                gp = net.entropy_parameters(torch.cat((params[:, :, h:h + 1, w:w + 1], ctx), 1))
                scales, means = gp.squeeze(3).squeeze(2).chunk(2, 1)
                d = self._delta_at(delta, h, w)
                idx = gc.build_indexes(scales / d)
                rv = dec.decode_stream(idx.squeeze(0).tolist(), cdf, cdf_len, offs)
                rv = torch.tensor(rv, device=params.device, dtype=torch.float32).reshape(1, -1)
                m = means / d
                buf[:, :, h + pad, w + pad] = (rv + m) * d
        return buf[:, :, pad:pad + H, pad:pad + W]

    @torch.no_grad()
    def synthesize(self, y_hat):
        return self.net.g_s(y_hat).clamp(0, 1)
