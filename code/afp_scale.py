import sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from huggingface_hub import hf_hub_download

root = Path.home() / "roadconnect"
runtime = (root / "AFP_GIC/public_release/runtime").resolve()
sys.path.insert(0, str(runtime))
import eval_public_release as afp

tile = sys.argv[1] if len(sys.argv) > 1 else str(sorted((root / "data/pilot/AOI_3_Paris/rgb8").glob("*.png"))[0])
dev = "cuda:0"
w = hf_hub_download(repo_id="yifeipet/AFP-GIC", filename="afp_gic_release.pth.tar")
cfg = afp.load_infer_config(str(runtime / "config/afp_gic_release.yaml"), dev)
model = afp.build_comp_model(cfg).to(dev)
model.load_learned_weight(ckpt_path=w)
model.codec_setup()
model.eval()

x = afp.read_real_tensor(tile).to(dev)
H, W = x.shape[-2:]
ref = np.asarray(Image.open(tile).convert("RGB")).astype(np.float64)
out = root / "results/afp_scale"
out.mkdir(parents=True, exist_ok=True)
print(f"tile {Path(tile).name} {W}x{H}; bpp always counted over {W}x{H} pixels")
print(f"{'scale':>5} {'size':>9} {'q':>2} {'bytes':>7} {'bpp':>7} {'PSNR':>6} {'time':>5}")
for s in (1.0, 0.5, 0.35):
    h, w2 = round(H * s), round(W * s)
    xs = F.interpolate(x, size=(h, w2), mode="area") if s < 1 else x
    ph, pw = (-h) % 64, (-w2) % 64
    xp = F.pad(xs, (0, pw, 0, ph), mode="reflect")
    for q in range(5):
        t0 = time.time()
        with torch.no_grad():
            parts = model.compress(xp, quality_ind=q)["string_list"]
            nbytes = sum(4 + len(p) for p in parts)
            rec, _, _ = model.decompress(parts)
        rec = rec[..., :h, :w2].clamp(-1, 1)
        if s < 1:
            rec = F.interpolate(rec, size=(H, W), mode="bicubic", align_corners=False).clamp(-1, 1)
        torch.cuda.synchronize()
        p = out / f"s{s}_q{q}.png"
        afp.img_utils.imwrite(str(p), rec)
        dec = np.asarray(Image.open(p).convert("RGB")).astype(np.float64)
        psnr = 10 * np.log10(255**2 / np.mean((ref - dec) ** 2))
        print(f"{s:5.2f} {w2:4d}x{h:<4d} {q:2d} {nbytes:7d} {nbytes*8/(H*W):7.4f} {psnr:6.2f} {time.time()-t0:5.1f}")
