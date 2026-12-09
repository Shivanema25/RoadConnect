import struct, sys, time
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
ph, pw = (-H) % 64, (-W) % 64
xp = F.pad(x, (0, pw, 0, ph), mode="reflect")
ref = np.asarray(Image.open(tile).convert("RGB")).astype(np.float64)
out = root / "results/afp_smoke"
out.mkdir(parents=True, exist_ok=True)
print(f"tile {Path(tile).name} {W}x{H} padded to {W+pw}x{H+ph}")
for q in range(5):
    t0 = time.time()
    with torch.no_grad():
        parts = model.compress(xp, quality_ind=q)["string_list"]
        nbytes = sum(4 + len(p) for p in parts)
        rec, _, _ = model.decompress(parts)
    torch.cuda.synchronize()
    rec = rec[..., :H, :W]
    p = out / f"q{q}.png"
    afp.img_utils.imwrite(str(p), rec)
    dec = np.asarray(Image.open(p).convert("RGB")).astype(np.float64)
    psnr = 10 * np.log10(255**2 / np.mean((ref - dec) ** 2))
    print(f"q{q}: {nbytes:7d} bytes  {nbytes*8/(H*W):.4f} bpp  PSNR {psnr:.2f} dB  {time.time()-t0:.1f} s")
