"""
Shared helpers for the two ROI baselines (qmap_road.py = #7 QmapCompression, croi_road.py = #8 Customizable ROI).

Road mask (encoder side only, never ground truth): SAM-Road's road probability on the ORIGINAL tile, which the judge
already saved at results/full/<city>/original/samroad/road_mask/<name>.png (0-255). Threshold = SAM-Road's own tuned
road threshold 0.341 (config ROAD_THRESHOLD), then dilated by ~2 m so road edges are inside the ROI.

Rate rule (same as every other baseline): ladder of rungs, a rung fits target t if bytes <= floor(t * H * W / 8).
Among the rungs that fit, keep the one with the best PSNR inside the predicted road mask (label-free; it is the ROI
the method is told to protect); ties -> best full-image PSNR. Tiles with no predicted road use full-image PSNR.
No rung fits -> smallest rung, feasible = 0 (same as lic_baselines.py).
"""
import csv, os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

TARGETS = [0.05, 0.10, 0.15, 0.20]
ROAD_THRESHOLD = 0.341


def psnr(a, b, mask=None):
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    mse = d.mean() if mask is None else d[mask].mean()
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def road_mask(res_dir, name, H, W, dilate_px):
    p = os.path.join(res_dir, "original", "samroad", "road_mask", name + ".png")
    m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"no SAM-Road mask for the original tile: {p}")
    if m.shape != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
    m = (m >= ROAD_THRESHOLD * 255).astype(np.uint8)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        m = cv2.dilate(m, k)
    return m.astype(bool)


def to_uint8(t, H, W, h, w):
    """Crop the padding, upsample back to H x W (bicubic, same as lic_baselines.py)."""
    t = t[..., :h, :w].clamp(0, 1)
    if (h, w) != (H, W):
        t = F.interpolate(t, size=(H, W), mode="bicubic", align_corners=False).clamp(0, 1)
    return (t[0].detach().permute(1, 2, 0).float().cpu().numpy() * 255 + 0.5).astype(np.uint8)


def scaled_inputs(x, mask_t, s, div):
    """Area-downscale image and road mask by s, reflect-pad bottom/right to a multiple of div."""
    H, W = x.shape[-2:]
    h, w = round(H * s), round(W * s)
    xs = F.interpolate(x, size=(h, w), mode="area") if s < 1 else x
    ms = F.interpolate(mask_t, size=(h, w), mode="area") if s < 1 else mask_t
    pad = (0, (-w) % div, 0, (-h) % div)
    return F.pad(xs, pad, mode="reflect"), F.pad(ms, pad, mode="reflect"), h, w


class Picker:
    """Collects rungs of one tile and picks per target with the rule above."""

    def __init__(self, ref, mask):
        self.ref, self.mask = ref, mask if mask.any() else None
        self.H, self.W = ref.shape[:2]
        self.best = {t: None for t in TARGETS}
        self.smallest = None

    def add(self, img, nbytes, setting):
        p_full = psnr(self.ref, img)
        p_road = psnr(self.ref, img, self.mask) if self.mask is not None else p_full
        r = dict(img=img, bytes=nbytes, setting=setting, psnr=p_full, road_psnr=p_road)
        if self.smallest is None or nbytes < self.smallest["bytes"]:
            self.smallest = r
        for t in TARGETS:
            if nbytes <= int(t * self.H * self.W / 8):
                b = self.best[t]
                if b is None or (p_road, p_full) > (b["road_psnr"], b["psnr"]):
                    self.best[t] = r
        return p_full, p_road

    def write(self, out_dir, name, codec, pick_rows, mode):
        for t in TARGETS:
            b, ok = (self.best[t], 1) if self.best[t] is not None else (self.smallest, 0)
            d = os.path.join(out_dir, f"bpp{t:.2f}")
            os.makedirs(d, exist_ok=True)
            cv2.imwrite(os.path.join(d, name + ".png"), cv2.cvtColor(b["img"], cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_PNG_COMPRESSION, 1])
            pick_rows.append(dict(name=name, codec=codec, target_bpp=t, setting=b["setting"], bytes=b["bytes"],
                                  bpp=round(b["bytes"] * 8 / (self.H * self.W), 4), feasible=ok,
                                  psnr=round(b["psnr"], 2), road_psnr=round(b["road_psnr"], 2),
                                  road_frac=round(float(self.mask.mean()) if self.mask is not None else 0.0, 4),
                                  mode=mode))


def save_csv(path, rows):
    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def load_done(path):
    """Resume support: names already in picks.csv."""
    if not os.path.exists(path):
        return [], set()
    with open(path) as f:
        rows = list(csv.DictReader(f))
    names = {r["name"] for r in rows}
    # keep only complete tiles (all 4 targets)
    full = {n for n in names if sum(r["name"] == n for r in rows) == len(TARGETS)}
    return [r for r in rows if r["name"] in full], full


def summary(pick_rows, codec):
    for t in TARGETS:
        sel = [r for r in pick_rows if float(r["target_bpp"]) == t]
        if sel:
            print(f"  {codec:10} {t:.2f}  bpp {np.mean([float(r['bpp']) for r in sel]):.4f}  "
                  f"PSNR {np.mean([float(r['psnr']) for r in sel]):.2f}  "
                  f"road PSNR {np.mean([float(r['road_psnr']) for r in sel]):.2f}  "
                  f"feasible {sum(int(r['feasible']) for r in sel)}/{len(sel)}", flush=True)
