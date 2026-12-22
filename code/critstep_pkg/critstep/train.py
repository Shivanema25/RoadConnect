"""Stage A fine-tuning of the step-modulated codec on aerial TRAIN tiles (spec 10.1).
alpha = 3 -> CritRD (the method); alpha = 0 -> control "codec-aerial"."""
from __future__ import annotations

import math
import os
import time

import numpy as np
import torch

from .stepmod import LAMBDAS, StepModulatedCodec, delta_from_levels, load_backbone


def rd_weights(Wmap, alpha):
    w = 1 + alpha * Wmap
    return w / w.mean(dim=(1, 2, 3), keepdim=True)


def rate_bpp(likelihoods, num_pixels):
    return sum(torch.log(l).sum() for l in likelihoods.values()) / (-math.log(2) * num_pixels)


def random_delta(B, crop, device, gen, block=64, K=4, s_range=1.0, a_max=math.log(4)):
    nb = crop // block
    levels = torch.randint(0, K, (B, nb, nb), generator=gen).to(device)
    s = (torch.rand(B, generator=gen) * 2 - 1) * s_range
    a = torch.rand(B, generator=gen) * a_max
    return delta_from_levels(levels, s.to(device), a.to(device), (crop // 16, crop // 16), block, K)


def _batch(T, Wm, B, crop, gen):
    N, _, H, W = T.shape
    idx = torch.randint(0, N, (B,), generator=gen).tolist()
    xs, ws = [], []
    for i in idx:
        r = int(torch.randint(0, H - crop + 1, (1,), generator=gen))
        c = int(torch.randint(0, W - crop + 1, (1,), generator=gen))
        x = T[i, :, r:r + crop, c:c + crop]
        w = Wm[i, None, r:r + crop, c:c + crop]
        k = int(torch.randint(0, 4, (1,), generator=gen))
        x, w = torch.rot90(x, k, (1, 2)), torch.rot90(w, k, (1, 2))
        if torch.rand(1, generator=gen) < 0.5:
            x, w = x.flip(2), w.flip(2)
        xs.append(x)
        ws.append(w)
    return torch.stack(xs).float().div(255), torch.stack(ws).float()


def save_codec(path, model: StepModulatedCodec, quality, alpha, extra=None):
    model.net.update(force=True)
    d = {"arch": model.arch, "quality": quality, "alpha": alpha, "K": model.K,
         "state_dict": model.net.state_dict(), "log_gamma": model.log_gamma.detach().cpu()}
    d.update(extra or {})
    torch.save(d, path)


def load_codec(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = load_backbone(ck["arch"], ck["quality"], pretrained=False)
    net.load_state_dict(ck["state_dict"])
    net.update(force=True)
    m = StepModulatedCodec(net, ck["arch"], K=ck.get("K", 4))
    if "log_gamma" in ck:
        m.log_gamma.data.copy_(ck["log_gamma"])
    return m.to(device).eval(), ck


def train_codec(train_rgb, train_W, arch, quality, alpha, out_path, device="cuda", steps=20000, batch=8,
                crop=256, lr=5e-5, aux_lr=1e-3, clip=1.0, p_aug=0.5, seed=0, log_every=200, save_every=2000,
                extra=None, log=print):
    """train_rgb: (N,H,W,3) uint8; train_W: (N,H,W) float16 GT importance maps (same order)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1000 * quality + int(alpha * 10))
    lam = LAMBDAS[quality]
    T = torch.from_numpy(np.ascontiguousarray(train_rgb)).permute(0, 3, 1, 2).contiguous().to(device)
    Wm = torch.from_numpy(np.array(train_W)).to(device)
    net = load_backbone(arch, quality, pretrained=True)
    model = StepModulatedCodec(net, arch).to(device).train()
    main_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.endswith(".quantiles")]
    aux_p = [p for n, p in model.named_parameters() if n.endswith(".quantiles")]
    opt = torch.optim.Adam(main_p, lr=lr)
    aux = torch.optim.Adam(aux_p, lr=aux_lr)
    step0 = 0
    rpath = out_path + ".resume"
    if os.path.exists(rpath):
        ck = torch.load(rpath, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        opt.load_state_dict(ck["opt"]); aux.load_state_dict(ck["aux"])
        step0 = ck["step"]
        gen.set_state(ck["gen"])
        log(f"resumed {os.path.basename(out_path)} at step {step0}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t0, acc = time.time(), np.zeros(4)
    for step in range(step0, steps):
        x, w = _batch(T, Wm, batch, crop, gen)
        if torch.rand(1, generator=gen).item() < p_aug:
            delta = random_delta(batch, crop, device, gen)
        else:
            delta = torch.ones((batch, 1, crop // 16, crop // 16), device=device)
        out = model(x, delta, mode="noise")
        bpp = rate_bpp(out["likelihoods"], batch * crop * crop)
        se = (out["x_hat"] - x).pow(2).mean(1, keepdim=True)
        wmse = (rd_weights(w, alpha) * se).mean()
        loss = bpp + lam * 255 ** 2 * wmse
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(main_p, clip)
        opt.step()
        aux_loss = model.net.aux_loss()
        aux.zero_grad(set_to_none=True)
        aux_loss.backward()
        aux.step()
        mse = se.mean().item()
        acc += [loss.item(), bpp.item(), mse, aux_loss.item()]
        if (step + 1) % log_every == 0:
            a = acc / log_every
            psnr = 10 * math.log10(1 / max(a[2], 1e-10))
            log(f"q{quality} a{alpha:g} step {step + 1}/{steps} loss {a[0]:.4f} bpp {a[1]:.4f} "
                f"psnr {psnr:.2f} aux {a[3]:.1f} ({(time.time() - t0) / 60:.1f} min)")
            acc[:] = 0
        if (step + 1) % save_every == 0 and step + 1 < steps:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "aux": aux.state_dict(),
                        "step": step + 1, "gen": gen.get_state()}, rpath)
    model.eval()
    save_codec(out_path, model, quality, alpha, dict(extra or {}, steps=steps))
    if os.path.exists(rpath):
        os.remove(rpath)
    return model
