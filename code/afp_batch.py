"""AFP-GIC rate ladder: every tile x scale x quality -> decoded PNG + exact bytes (resumable).
Usage: python code/afp_batch.py --limit 10      (test)   |   nohup python code/afp_batch.py > results/afp_batch.log 2>&1 &
"""
import argparse, csv, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from huggingface_hub import hf_hub_download

root = Path.home() / "roadconnect"
runtime = (root / "AFP_GIC/public_release/runtime").resolve()
sys.path.insert(0, str(runtime))
import eval_public_release as afp

ap = argparse.ArgumentParser()
ap.add_argument("--input", default=str(root / "data/pilot/AOI_3_Paris/rgb8"))
ap.add_argument("--out", default=str(root / "data/pilot/AOI_3_Paris/decoded/afp"))
ap.add_argument("--scales", default="0.35,0.5,0.65")
ap.add_argument("--qs", default="0,1,2,3,4")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
scales = [float(s) for s in args.scales.split(",")]
qs = [int(q) for q in args.qs.split(",")]
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
log = out / "ladder.csv"
done = set()
if log.exists():
    done = {(r["name"], float(r["scale"]), int(r["q"])) for r in csv.DictReader(open(log))}

dev = "cuda:0"
w = hf_hub_download(repo_id="yifeipet/AFP-GIC", filename="afp_gic_release.pth.tar")
cfg = afp.load_infer_config(str(runtime / "config/afp_gic_release.yaml"), dev)
model = afp.build_comp_model(cfg).to(dev)
model.load_learned_weight(ckpt_path=w)
model.codec_setup()
model.eval()

tiles = sorted(Path(args.input).glob("*.png"))
if args.limit:
    tiles = tiles[: args.limit]
new_file = not log.exists()
f = open(log, "a", newline="")
wr = csv.DictWriter(f, fieldnames=["name", "scale", "q", "bytes", "bpp", "psnr", "seconds"])
if new_file:
    wr.writeheader()
total, t_start, n_new = len(tiles) * len(scales) * len(qs), time.time(), 0
print(f"{len(tiles)} tiles x {len(scales)} scales x {len(qs)} q = {total} encodes ({len(done)} already done)", flush=True)
for i, tp in enumerate(tiles, 1):
    name = tp.stem
    x = afp.read_real_tensor(str(tp)).to(dev)
    H, W = x.shape[-2:]
    ref = np.asarray(Image.open(tp).convert("RGB")).astype(np.float64)
    for s in scales:
        h, w2 = round(H * s), round(W * s)
        xs = F.interpolate(x, size=(h, w2), mode="area") if s < 1 else x
        xp = F.pad(xs, (0, (-w2) % 64, 0, (-h) % 64), mode="reflect")
        for q in qs:
            if (name, s, q) in done:
                continue
            t0 = time.time()
            with torch.no_grad():
                parts = model.compress(xp, quality_ind=q)["string_list"]
                nbytes = sum(4 + len(p) for p in parts)
                rec, _, _ = model.decompress(parts)
            rec = rec[..., :h, :w2].clamp(-1, 1)
            if s < 1:
                rec = F.interpolate(rec, size=(H, W), mode="bicubic", align_corners=False).clamp(-1, 1)
            d = out / f"s{s}_q{q}"
            d.mkdir(exist_ok=True)
            afp.img_utils.imwrite(str(d / f"{name}.png"), rec)
            dec = np.asarray(Image.open(d / f"{name}.png").convert("RGB")).astype(np.float64)
            psnr = 10 * np.log10(255**2 / max(np.mean((ref - dec) ** 2), 1e-9))
            wr.writerow(dict(name=name, scale=s, q=q, bytes=nbytes, bpp=round(nbytes * 8 / (H * W), 5),
                             psnr=round(psnr, 2), seconds=round(time.time() - t0, 2)))
            f.flush()
            n_new += 1
    el = time.time() - t_start
    left = (total - len(done) - n_new) * el / max(n_new, 1)
    print(f"  tile {i}/{len(tiles)} {name}  elapsed {el/60:.1f} min, ~{left/60:.0f} min left", flush=True)
f.close()
print(f"Done. Ladder saved to {log}")
for i, tp in enumerate(tiles, 1):
    name = tp.stem
    x = afp.read_real_tensor(str(tp)).to(dev)
    H, W = x.shape[-2:]
    ref = np.asarray(Image.open(tp).convert("RGB")).astype(np.float64)
    for s in scales:
        h, w2 = round(H * s), round(W * s)
        xs = F.interpolate(x, size=(h, w2), mode="area") if s < 1 else x
        xp = F.pad(xs, (0, (-w2) % 64, 0, (-h) % 64), mode="reflect")
        for q in qs:
            if (name, s, q) in done:
                continue
            t0 = time.time()
            with torch.no_grad():
                parts = model.compress(xp, quality_ind=q)["string_list"]
                nbytes = sum(4 + len(p) for p in parts)
                rec, _, _ = model.decompress(parts)
            rec = rec[..., :h, :w2].clamp(-1, 1)
            if s < 1:
                rec = F.interpolate(rec, size=(H, W), mode="bicubic", align_corners=False).clamp(-1, 1)
            d = out / f"s{s}_q{q}"
            d.mkdir(exist_ok=True)
            afp.img_utils.imwrite(str(d / f"{name}.png"), rec)
            dec = np.asarray(Image.open(d / f"{name}.png").convert("RGB")).astype(np.float64)
            psnr = 10 * np.log10(255**2 / max(np.mean((ref - dec) ** 2), 1e-9))
            wr.writerow(dict(name=name, scale=s, q=q, bytes=nbytes, bpp=round(nbytes * 8 / (H * W), 5),
                             psnr=round(psnr, 2), seconds=round(time.time() - t0, 2)))
            f.flush()
            n_new += 1
    el = time.time() - t_start
    left = (total - len(done) - n_new) * el / max(n_new, 1)
    print(f"  tile {i}/{len(tiles)} {name}  elapsed {el/60:.1f} min, ~{left/60:.0f} min left", flush=True)
f.close()
print(f"Done. Ladder saved to {log}")
