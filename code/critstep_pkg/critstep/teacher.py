"""Encoder teacher: our own UNet with a ResNet-34 encoder, trained on TRAIN tiles only (spec 4)."""
from __future__ import annotations

import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class _Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], 1)
        return self.conv(x)


class UNetR34(nn.Module):
    """UNet decoder on a torchvision ResNet-34 encoder; 1 output channel (road logit). Input multiple of 32."""

    def __init__(self, imagenet=True):
        super().__init__()
        import torchvision
        w = None
        if imagenet:
            try:
                w = torchvision.models.ResNet34_Weights.IMAGENET1K_V1
                r = torchvision.models.resnet34(weights=w)
            except Exception as e:  # noqa
                print(f"WARNING: ImageNet weights unavailable ({e}); random init")
                r = torchvision.models.resnet34(weights=None)
        else:
            r = torchvision.models.resnet34(weights=None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)        # /2, 64
        self.pool = r.maxpool                                     # /4
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4   # 64,128,256,512
        self.d4 = _Up(512, 256, 256)
        self.d3 = _Up(256, 128, 128)
        self.d2 = _Up(128, 64, 64)
        self.d1 = _Up(64, 64, 32)
        self.d0 = _Up(32, 0, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):                                         # x: ImageNet-normalised
        s0 = self.stem(x)
        e1 = self.l1(self.pool(s0))
        e2 = self.l2(e1)
        e3 = self.l3(e2)
        e4 = self.l4(e3)
        d = self.d4(e4, e3)
        d = self.d3(d, e2)
        d = self.d2(d, e1)
        d = self.d1(d, s0)
        d = self.d0(d)
        return self.head(d)


def _pad32(x):
    H, W = x.shape[-2:]
    Hp, Wp = math.ceil(H / 32) * 32, math.ceil(W / 32) * 32
    return F.pad(x, (0, Wp - W, 0, Hp - H), mode="replicate"), (H, W)


class ResampledTeacher(nn.Module):
    """x in [0,1] (B,3,H,W) at the coded GSD -> road probability at the coded resolution."""

    def __init__(self, net, scale=1.0):
        super().__init__()
        self.net, self.scale = net.eval(), float(scale)
        for p in self.net.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        H, W = x.shape[-2:]
        if self.scale != 1.0:
            x = F.interpolate(x, scale_factor=1 / self.scale, mode="bilinear", align_corners=False,
                              antialias=self.scale > 1)
        x = (x - MEAN.to(x)) / STD.to(x)
        xp, (h, w) = _pad32(x)
        p = torch.sigmoid(self.net(xp)[..., :h, :w])
        if p.shape[-2:] != (H, W):
            p = F.interpolate(p, size=(H, W), mode="bilinear", align_corners=False)
        return p

    @torch.no_grad()
    def prob(self, img_uint8, device):
        x = torch.from_numpy(np.ascontiguousarray(img_uint8)).permute(2, 0, 1)[None].float().div(255).to(device)
        return self.forward(x)[0, 0].float().cpu().numpy()


def load_teacher(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = UNetR34(imagenet=False)
    net.load_state_dict(ck["state_dict"])
    return ResampledTeacher(net.to(device), ck.get("scale", 1.0)).to(device)


# ----------------------------------------------------------------------------------------- training
def _augment(x, y, gen):
    """x (B,3,h,w) float [0,1], y (B,1,h,w): rot90 + flips + mild colour jitter, per sample."""
    B = x.shape[0]
    xs, ys = [], []
    for i in range(B):
        k = int(torch.randint(0, 4, (1,), generator=gen))
        xi, yi = torch.rot90(x[i], k, (1, 2)), torch.rot90(y[i], k, (1, 2))
        if torch.rand(1, generator=gen) < 0.5:
            xi, yi = xi.flip(2), yi.flip(2)
        if torch.rand(1, generator=gen) < 0.5:
            xi, yi = xi.flip(1), yi.flip(1)
        b = (torch.rand(1, generator=gen).item() - 0.5) * 0.2
        c = 1 + (torch.rand(1, generator=gen).item() - 0.5) * 0.2
        m = xi.mean()
        xi = ((xi - m) * c + m + b).clamp(0, 1)
        xs.append(xi)
        ys.append(yi)
    return torch.stack(xs), torch.stack(ys)


def _crop_batch(T, M, idx, crop, gen):
    N, _, H, W = T.shape
    xs, ys = [], []
    for i in idx:
        r = int(torch.randint(0, H - crop + 1, (1,), generator=gen))
        c = int(torch.randint(0, W - crop + 1, (1,), generator=gen))
        xs.append(T[i, :, r:r + crop, c:c + crop])
        ys.append(M[i, :, r:r + crop, c:c + crop])
    return torch.stack(xs).float().div(255), torch.stack(ys).float()


def dice_loss(logit, y, eps=1.0):
    p = torch.sigmoid(logit)
    inter = (p * y).sum((1, 2, 3))
    return (1 - (2 * inter + eps) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + eps)).mean()


@torch.no_grad()
def eval_iou(net, T, M, device, bs=8):
    net.eval()
    inter = union = 0.0
    for i in range(0, len(T), bs):
        x = T[i:i + bs].to(device).float().div(255)
        x = (x - MEAN.to(x)) / STD.to(x)
        xp, (h, w) = _pad32(x)
        p = net(xp)[..., :h, :w] > 0
        y = M[i:i + bs].to(device) > 0
        inter += (p & y).sum().item()
        union += (p | y).sum().item()
    net.train()
    return inter / max(union, 1)


def train_teacher(train_rgb, train_mask, val_rgb, val_mask, out_path, device="cuda", epochs=100, batch=8,
                  crop=256, lr=1e-4, eval_every=5, seed=0, log=print):
    """train_rgb: (N,H,W,3) uint8; train_mask: (N,H,W) uint8 (GT lines dilated r=3)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    T = torch.from_numpy(train_rgb).permute(0, 3, 1, 2).contiguous().to(device)
    Mk = torch.from_numpy(train_mask)[:, None].contiguous().to(device)
    VT = torch.from_numpy(val_rgb).permute(0, 3, 1, 2).contiguous()
    VM = torch.from_numpy(val_mask)[:, None].contiguous()
    net = UNetR34(imagenet=True).to(device).train()
    steps_per_epoch = math.ceil(len(T) / batch)
    total = epochs * steps_per_epoch
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    best, t0, step = -1.0, time.time(), 0
    start_epoch = 0
    ck_path = out_path + ".resume"
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch, best = ck["epoch"], ck["best"]
        step = start_epoch * steps_per_epoch
        log(f"resumed teacher at epoch {start_epoch}, best IoU {best:.4f}")
    bce = nn.BCEWithLogitsLoss()
    for ep in range(start_epoch, epochs):
        perm = torch.randperm(len(T), generator=gen).tolist()
        tot = 0.0
        for k in range(steps_per_epoch):
            idx = perm[k * batch:(k + 1) * batch]
            if not idx:
                continue
            x, y = _crop_batch(T, Mk, idx, crop, gen)
            x, y = _augment(x, y, gen)
            xn = (x - MEAN.to(x)) / STD.to(x)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                logit = net(xn)
            logit = logit.float()
            loss = bce(logit, y) + dice_loss(logit, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            step += 1
        msg = f"teacher epoch {ep + 1}/{epochs} loss {tot / steps_per_epoch:.4f} ({(time.time() - t0) / 60:.1f} min)"
        if (ep + 1) % eval_every == 0 or ep + 1 == epochs:
            iou = eval_iou(net, VT, VM, device)
            msg += f"  val IoU {iou:.4f}"
            if iou > best:
                best = iou
                torch.save({"state_dict": net.state_dict(), "scale": 1.0, "val_iou": iou, "epoch": ep + 1,
                            "arch": "unet-r34"}, out_path)
                msg += "  (best, saved)"
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "epoch": ep + 1, "best": best}, ck_path)
        log(msg)
    if os.path.exists(ck_path):
        os.remove(ck_path)
    return best
