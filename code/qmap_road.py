"""
Baseline 7: QmapCompression (Song et al., ICCV 2021), OFFICIAL code and pretrained model
(github.com/micmic123/QmapCompression, results/pretrained_dist/snapshots/2M_itrs.pt, trained on COCO).

Quality map = road ROI: q = bg everywhere, q = min(1, bg + DELTA) on the predicted road mask (roi_common.py:
SAM-Road on the ORIGINAL tile, never ground truth). DELTA = 0.5 fixed a priori (not tuned on test).
Ladder = scales {0.35, 0.5, 0.65, 1.0} x bg {0.0, 0.1, ..., 1.0}. Real entropy coding with the official
model.compress / model.decompress; bytes = sum(4 + len(string)) (same as lic_baselines.py).
Rungs whose entropy estimate is far above the largest budget are skipped (they cannot fit anyway).
The decoder needs no quality map (the official decompress takes only the strings).

Outputs: <base>/decoded/qmap/bpp0.05 ... bpp0.20/<name>.png, ladder.csv, picks.csv (for table_all2.py).
Usage:
  python code/qmap_road.py --base data/full/AOI_3_Paris --res results/full/AOI_3_Paris --limit 2   (smoke test)
  python code/qmap_road.py --base data/full/MASS --res results/full/MASS --gsd 1.0
"""
import argparse, os, sys, time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from roi_common import TARGETS, Picker, road_mask, scaled_inputs, to_uint8, save_csv, load_done, summary  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--res", required=True, help="results/full/<city> (holds original/samroad/road_mask)")
    ap.add_argument("--repo", default="~/roadconnect/third_party/QmapCompression")
    ap.add_argument("--snapshot", default="results/pretrained_dist/snapshots/2M_itrs.pt")
    ap.add_argument("--delta", type=float, default=0.5)
    ap.add_argument("--levels", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0")
    ap.add_argument("--scales", default="0.35,0.5,0.65,1.0")
    ap.add_argument("--gsd", type=float, default=0.3)
    ap.add_argument("--dilate_m", type=float, default=2.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    repo = os.path.abspath(os.path.expanduser(args.repo))
    sys.path.insert(0, repo)
    from models.models import SpatiallyAdaptiveCompression  # official code
    import compressai
    compressai.set_entropy_coder("ans")

    snap = os.path.join(repo, args.snapshot)
    cfg = {"N": 192, "M": 192, "sft_ks": 3}
    cfg_path = os.path.join(os.path.dirname(os.path.dirname(snap)), "config.yaml")
    if os.path.exists(cfg_path):
        import yaml
        cfg.update({k: v for k, v in yaml.safe_load(open(cfg_path)).items() if k in cfg})
    net = SpatiallyAdaptiveCompression(N=cfg["N"], M=cfg["M"], sft_ks=cfg["sft_ks"], prior_nc=64)
    sd = torch.load(snap, map_location="cpu", weights_only=False)
    net.load_state_dict(sd["model"])  # strict: every weight must match the official model
    net = net.to(args.device).eval()
    net.update()
    print(f"loaded {snap} (itr {sd.get('itr')}), config {cfg}", flush=True)

    base = Path(os.path.expanduser(args.base))
    out = base / "decoded" / "qmap"
    out.mkdir(parents=True, exist_ok=True)
    tiles = sorted((base / "rgb8").glob("*.png"))[: args.limit or None]
    levels = [float(v) for v in args.levels.split(",")]
    scales = [float(v) for v in args.scales.split(",")]
    dil = max(1, round(args.dilate_m / args.gsd))
    pick_rows, done = load_done(out / "picks.csv")
    lad_rows = []
    print(f"{len(tiles)} tiles ({len(done)} already done), delta {args.delta}, dilate {dil}px", flush=True)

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
        max_budget = int(max(TARGETS) * H * W / 8)
        with torch.no_grad():
            for s in scales:
                xp, mp, h, w = scaled_inputs(x, m, s, 64)
                for bg in levels:
                    qmap = (bg + args.delta * mp).clamp(0, 1)
                    # cheap entropy estimate first: skip rungs that cannot fit the largest budget
                    lk = net(xp, qmap)["likelihoods"]
                    est = sum((-torch.log2(l)).sum().item() for l in lk.values()) / 8
                    if est > 1.15 * max_budget:
                        lad_rows.append(dict(name=name, scale=s, bg=bg, bytes="", est_bytes=round(est), psnr="",
                                             road_psnr="", status="skipped_too_big"))
                        continue
                    enc = net.compress(xp, qmap)
                    nbytes = sum(4 + len(st) for strings in enc["strings"] for st in strings)
                    x_hat = net.decompress(enc["strings"], enc["shape"])["x_hat"]
                    img = to_uint8(x_hat, H, W, h, w)
                    pf, pr = pk.add(img, nbytes, f"s{s}_bg{bg}")
                    lad_rows.append(dict(name=name, scale=s, bg=bg, bytes=nbytes, est_bytes=round(est),
                                         psnr=round(pf, 2), road_psnr=round(pr, 2), status="coded"))
        if pk.smallest is None:  # every rung too big: code the smallest one so the tile still has an output
            xp, mp, h, w = scaled_inputs(x, m, min(scales), 64)
            with torch.no_grad():
                enc = net.compress(xp, (min(levels) + args.delta * mp).clamp(0, 1))
                x_hat = net.decompress(enc["strings"], enc["shape"])["x_hat"]
            pk.add(to_uint8(x_hat, H, W, h, w), sum(4 + len(st) for ss in enc["strings"] for st in ss),
                   f"s{min(scales)}_bg{min(levels)}")
        pk.write(str(out), name, "qmap", pick_rows, "real")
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
    summary(pick_rows, "qmap")
    print("QMAP_DONE", flush=True)


if __name__ == "__main__":
    main()
