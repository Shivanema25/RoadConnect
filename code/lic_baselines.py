"""
Learned-codec baselines with the OFFICIAL CompressAI pretrained models (trained on Vimeo-90K,
so no SpaceNet overlap): bmshj2018-hyperprior, mbt2018-mean, mbt2018, cheng2020-attn.

Rate control is the same as for AFP-GIC (afp_batch.py + pick_rungs.py):
  ladder = every downscale factor x every quality level; for each tile and each target bpp we keep
  the rung with the highest PSNR whose bytes fit the budget (largest-<=-target rule, label-free).
  If no rung fits, the smallest rung is kept and the tile is marked feasible=0.

Bytes:
  bmshj2018-hyperprior, mbt2018-mean -> real entropy coding (model.compress / model.decompress),
      bytes = sum(4 + len(string)) like afp_batch.py.
  mbt2018, cheng2020-attn (autoregressive, serial decoding is very slow at 1300 px) ->
      CompressAI's official entropy estimate: bits = sum(-log2 likelihoods), + 4 bytes per string,
      then charged conservatively: est * (1 + margin_pct/100) + margin_bytes (default 5% + 200 B),
      because --verify on real coding showed the raw estimate can be up to ~200 B short.
  Column 'mode' says which one was used. --verify N real-codes N tiles (smallest scale only, on CPU) for the estimate models
  to measure the estimate-vs-real gap (report it in the doc).

Outputs (same layout as compress_baselines.py, so the judge script treats all codecs alike):
  <pilot>/<city>/decoded/<model>/bpp0.05/<tile>.png ...
  <pilot>/<city>/decoded/<model>/ladder.csv   every rung: name, scale, q, bytes, bpp, psnr, mode
  <pilot>/<city>/decoded/<model>/picks.csv    the chosen rung per tile and target

Usage:
  python code/lic_baselines.py --models bmshj2018-hyperprior --limit 2     (smoke test)
  python code/lic_baselines.py --models bmshj2018-hyperprior,mbt2018-mean,mbt2018,cheng2020-attn
"""
import argparse, csv, os, time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from compressai.zoo import image_models

TARGETS = [0.05, 0.10, 0.15, 0.20]
REAL = {"bmshj2018-hyperprior", "mbt2018-mean", "bmshj2018-factorized"}
MAXQ = {"cheng2020-attn": 6, "cheng2020-anchor": 6}
MARGIN_PCT, MARGIN_BYTES = 0.0, 0


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def to_uint8(t, H, W, h, w):
    t = t[..., :h, :w].clamp(0, 1)
    if (h, w) != (H, W):
        t = F.interpolate(t, size=(H, W), mode="bicubic", align_corners=False).clamp(0, 1)
    return (t[0].detach().permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)


@torch.no_grad()
def run_rung(net, xp, real):
    """Return (x_hat padded, bytes)."""
    if real:
        enc = net.compress(xp)
        nbytes = sum(4 + len(s) for strings in enc["strings"] for s in strings)
        x_hat = net.decompress(enc["strings"], enc["shape"])["x_hat"]
    else:
        out = net(xp)
        bits = sum((-torch.log2(l)).sum().item() for l in out["likelihoods"].values())
        nbytes = int(np.ceil(bits / 8)) + 4 * len(out["likelihoods"])
        # safety margin so the estimate never undercounts real bytes (measured with --verify)
        nbytes = int(np.ceil(nbytes * (1 + MARGIN_PCT / 100))) + MARGIN_BYTES
        x_hat = out["x_hat"]
    return x_hat, nbytes


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    R = Path.home() / "roadconnect"
    ap.add_argument("--pilot", default=str(R / "data/pilot2"))
    ap.add_argument("--city", default="AOI_3_Paris")
    ap.add_argument("--models", default="bmshj2018-hyperprior,mbt2018-mean,mbt2018,cheng2020-attn")
    ap.add_argument("--scales", default="0.35,0.5,0.65,1.0")
    ap.add_argument("--qs", default="1,2,3,4,5,6")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--verify", type=int, default=0, help="real-code N tiles for estimate-mode models")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--margin_pct", type=float, default=5.0, help="estimate mode: charge est*(1+pct/100)")
    ap.add_argument("--margin_bytes", type=int, default=200, help="estimate mode: plus this many bytes")
    args = ap.parse_args()
    global MARGIN_PCT, MARGIN_BYTES
    MARGIN_PCT, MARGIN_BYTES = args.margin_pct, args.margin_bytes

    base = Path(args.pilot) / args.city
    tiles = sorted((base / "rgb8").glob("*.png"))
    if args.limit:
        tiles = tiles[: args.limit]
    scales = [float(s) for s in args.scales.split(",")]
    torch.backends.cudnn.deterministic = True

    for mname in args.models.split(","):
        qs = [int(q) for q in args.qs.split(",") if int(q) <= MAXQ.get(mname, 8)]
        real = mname in REAL
        out = base / "decoded" / mname
        for t in TARGETS:
            (out / f"bpp{t:.2f}").mkdir(parents=True, exist_ok=True)
        nets = {}
        for q in qs:
            nets[q] = image_models[mname](quality=q, metric="mse", pretrained=True).eval().to(args.device)
            nets[q].update(force=True)
        print(f"== {mname}: {len(tiles)} tiles x {len(scales)} scales x q{qs}  "
              f"({'real coding' if real else 'entropy estimate'})", flush=True)

        lad_rows, pick_rows, ver_rows, t0 = [], [], [], time.time()
        for i, tp in enumerate(tiles, 1):
            name = tp.stem
            ref = cv2.cvtColor(cv2.imread(str(tp)), cv2.COLOR_BGR2RGB)
            H, W = ref.shape[:2]
            x = torch.from_numpy(ref).permute(2, 0, 1)[None].float().div(255).to(args.device)
            best = {t: None for t in TARGETS}  # (psnr, bytes, img, scale, q)
            smallest = None
            for s in scales:
                h, w = round(H * s), round(W * s)
                xs = F.interpolate(x, size=(h, w), mode="area") if s < 1 else x
                xp = F.pad(xs, (0, (-w) % 64, 0, (-h) % 64), mode="reflect")
                for q in qs:
                    x_hat, nbytes = run_rung(nets[q], xp, real)
                    img = to_uint8(x_hat, H, W, h, w)
                    p = psnr(ref, img)
                    bpp = nbytes * 8 / (H * W)
                    lad_rows.append(dict(name=name, scale=s, q=q, bytes=nbytes, bpp=round(bpp, 5),
                                         psnr=round(p, 2), mode="real" if real else "est"))
                    if smallest is None or nbytes < smallest[1]:
                        smallest = (p, nbytes, img, s, q)
                    for t in TARGETS:
                        if nbytes <= int(t * H * W / 8) and (best[t] is None or p > best[t][0]):
                            best[t] = (p, nbytes, img, s, q)
                    if not real and i <= args.verify and s == scales[0]:
                        cpu = nets[q].to("cpu")
                        enc = cpu.compress(xp.cpu())
                        rb = sum(4 + len(st) for ss in enc["strings"] for st in ss)
                        rimg = to_uint8(cpu.decompress(enc["strings"], enc["shape"])["x_hat"], H, W, h, w)
                        nets[q].to(args.device)
                        ver_rows.append(dict(name=name, scale=s, q=q, est_bytes=nbytes, real_bytes=rb,
                                             gap_pct=round(100 * (rb - nbytes) / rb, 2),
                                             est_psnr=round(p, 2), real_psnr=round(psnr(ref, rimg), 2)))
            for t in TARGETS:
                b, ok = (best[t], 1) if best[t] is not None else (smallest, 0)
                cv2.imwrite(str(out / f"bpp{t:.2f}" / f"{name}.png"), cv2.cvtColor(b[2], cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_PNG_COMPRESSION, 1])
                pick_rows.append(dict(name=name, codec=mname, target_bpp=t, setting=f"s{b[3]}_q{b[4]}",
                                      bytes=b[1], bpp=round(b[1] * 8 / (H * W), 4), feasible=ok,
                                      psnr=round(b[0], 2), mode="real" if real else "est"))
            if i % 5 == 0 or i == len(tiles):
                print(f"  {i}/{len(tiles)}  {(time.time() - t0) / i:.1f} s/tile", flush=True)

        for fn, rows in (("ladder.csv", lad_rows), ("picks.csv", pick_rows), ("verify.csv", ver_rows)):
            if rows:
                with open(out / fn, "w", newline="") as f:
                    wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    wr.writeheader()
                    wr.writerows(rows)
        for t in TARGETS:
            sel = [r for r in pick_rows if r["target_bpp"] == t]
            print(f"  {mname:22} {t:.2f}  bpp {np.mean([r['bpp'] for r in sel]):.4f}  "
                  f"PSNR {np.mean([r['psnr'] for r in sel]):.2f}  feasible {sum(r['feasible'] for r in sel)}/{len(sel)}")
        if ver_rows:
            print(f"  estimate vs real bytes: mean gap {np.mean([r['gap_pct'] for r in ver_rows]):.2f}%  "
                  f"(max {max(abs(r['gap_pct']) for r in ver_rows):.2f}%)")
        del nets
        torch.cuda.empty_cache() if args.device.startswith("cuda") else None
    print("LIC_DONE", flush=True)


if __name__ == "__main__":
    main()
