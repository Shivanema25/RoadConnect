"""
Baseline 8: Customizable ROI-based deep image compression (Jin et al., TCSVT 2025), OFFICIAL code and the five
released models (github.com/hccavgcyv/Customizable-ROI-Based-Deep-Image-Compression, lambda 0.0013 ... 0.0932).

ROI input: the official code makes its ROI map from a text prompt with LSeg/CLIP. Its README says to replace that
part for mask input; we pass the predicted road mask instead (roi_common.py: SAM-Road on the ORIGINAL tile, never
ground truth), at half resolution, as the official forward() expects. LSeg/CLIP are not loaded (stubbed), and their
weights in the checkpoint are dropped exactly as the official eval_kodak.py does (compatible keys only).

Bytes: the model is autoregressive (serial decoding at 1300 px is very slow), so, exactly like mbt2018 and cheng2020 in
lic_baselines.py: entropy estimate sum(-log2 likelihoods) + 4 B per string, charged *1.05 + 200 B.
(The official eval_kodak.py also reports this estimate.) Images are padded to a multiple of 128 (window attention).
Ladder = scales {0.35, 0.5, 0.65, 1.0} x the 5 released models.

Outputs: <base>/decoded/croi/bpp0.05 ... bpp0.20/<name>.png, ladder.csv, picks.csv (for table_all2.py).
Usage:
  python code/croi_road2.py --base data/full/AOI_3_Paris --res results/full/AOI_3_Paris --limit 2   (smoke test)
"""
import argparse, glob, os, re, sys, time, types
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from roi_common import TARGETS, Picker, road_mask, scaled_inputs, to_uint8, save_csv, load_done, summary  # noqa: E402

MARGIN_PCT, MARGIN_BYTES = 5.0, 200


class _LSegStub(nn.Module):  # text-prompt ROI network, replaced by the road mask
    def __init__(self, **kw):
        super().__init__()


def rename_old_compressai(sd):
    """The checkpoints were saved with CompressAI 1.2.0b3, where EntropyBottleneck stored its parameters as
    _matrix{i}, _bias{i}, _factor{i}; current CompressAI uses matrices.{i}, biases.{i}, factors.{i}.
    Same tensors, new names only."""
    out = {}
    for k, v in sd.items():
        k2 = re.sub(r"\._matrix(\d+)$", r".matrices.\1", k)
        k2 = re.sub(r"\._bias(\d+)$", r".biases.\1", k2)
        k2 = re.sub(r"\._factor(\d+)$", r".factors.\1", k2)
        out[k2] = v
    return out


def load_models(repo, device):
    for mod in ("clip", "lseg", "lseg.lseg_net"):
        sys.modules.setdefault(mod, types.ModuleType(mod))
    sys.modules["lseg.lseg_net"].LSegNet = _LSegStub
    sys.path.insert(0, repo)
    from model_tic import TIC  # official code
    nets = []
    for ck in sorted(glob.glob(os.path.join(repo, "ckpt_lambda*.pth.tar")),
                     key=lambda p: float(re.search(r"lambda([\d.]+)\.pth", p).group(1))):
        lam = float(re.search(r"lambda([\d.]+)\.pth", ck).group(1))
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        sd = rename_old_compressai(sd)
        N, M = sd["g_a0.weight"].size(0), sd["g_a6.weight"].size(0)
        net = TIC(N=N, M=M)
        model_dict = net.state_dict()
        compatible = {k: v for k, v in sd.items() if k in model_dict}
        missing = [k for k in model_dict if k not in compatible]
        model_dict.update(compatible)
        net.load_state_dict(model_dict)
        print(f"loaded lambda {lam} N={N} M={M}: {len(compatible)} tensors, "
              f"{len(missing)} model tensors missing from checkpoint {missing[:3]}", flush=True)
        if missing:
            raise RuntimeError(f"checkpoint {ck} does not cover the model; refusing to run with random weights")
        nets.append((lam, net.to(device).eval()))
    if not nets:
        raise FileNotFoundError(f"no ckpt_lambda*.pth.tar in {repo}")
    return nets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--res", required=True, help="results/full/<city> (holds original/samroad/road_mask)")
    ap.add_argument("--repo", default="~/roadconnect/third_party/CustomROI")
    ap.add_argument("--scales", default="0.35,0.5,0.65,1.0")
    ap.add_argument("--gsd", type=float, default=0.3)
    ap.add_argument("--dilate_m", type=float, default=2.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    nets = load_models(os.path.abspath(os.path.expanduser(args.repo)), args.device)
    base = Path(os.path.expanduser(args.base))
    out = base / "decoded" / "croi"
    out.mkdir(parents=True, exist_ok=True)
    tiles = sorted((base / "rgb8").glob("*.png"))[: args.limit or None]
    scales = [float(v) for v in args.scales.split(",")]
    dil = max(1, round(args.dilate_m / args.gsd))
    pick_rows, done = load_done(out / "picks.csv")
    lad_rows = []
    print(f"{len(tiles)} tiles ({len(done)} already done), {len(nets)} models, dilate {dil}px", flush=True)

    t0, n_new = time.time(), 0
    for i, tp in enumerate(tiles, 1):
        name = tp.stem
        if name in done:
            continue
        ref = cv2.cvtColor(cv2.imread(str(tp)), cv2.COLOR_BGR2RGB)
        H, W = ref.shape[:2]
        mask = road_mask(os.path.expanduser(args.res), name, H, W, dil)
        x = torch.from_numpy(ref).permute(2, 0, 1)[None].float().div(255).to(args.device)
        m = torch.from_numpy(mask.astype(np.float32))[None, None].to(args.device)
        pk = Picker(ref, mask)
        with torch.no_grad():
            for s in scales:
                xp, mp, h, w = scaled_inputs(x, m, s, 128)
                sim = torch.nn.functional.interpolate(mp, scale_factor=0.5, mode="area")  # half resolution
                for lam, net in nets:
                    o = net(xp, sim)
                    bits = sum((-torch.log2(l)).sum().item() for l in o["likelihoods"].values())
                    nbytes = int(np.ceil(bits / 8)) + 4 * len(o["likelihoods"])
                    nbytes = int(np.ceil(nbytes * (1 + MARGIN_PCT / 100))) + MARGIN_BYTES
                    img = to_uint8(o["x_hat"], H, W, h, w)
                    pf, pr = pk.add(img, nbytes, f"s{s}_lambda{lam}")
                    lad_rows.append(dict(name=name, scale=s, lam=lam, bytes=nbytes, psnr=round(pf, 2),
                                         road_psnr=round(pr, 2), mode="est"))
        pk.write(str(out), name, "croi", pick_rows, "est")
        n_new += 1
        save_csv(out / "picks.csv", pick_rows)
        if n_new % 5 == 0 or i == len(tiles):
            print(f"  {i}/{len(tiles)}  {(time.time() - t0) / n_new:.1f} s/tile", flush=True)

    lad_path = out / "ladder.csv"
    if lad_rows:
        old = []
        if lad_path.exists():
            import csv
            old = list(csv.DictReader(open(lad_path)))
        save_csv(lad_path, old + lad_rows)
    summary(pick_rows, "croi")
    print("CROI_DONE", flush=True)


if __name__ == "__main__":
    main()
