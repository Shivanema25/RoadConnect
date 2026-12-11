"""
Turn a rate ladder (afp_batch.py output: <ladder_dir>/ladder.csv + <ladder_dir>/s{scale}_q{q}/<tile>.png)
into fixed-bitrate baselines, with the same rule as lic_baselines.py:
  for each tile and target, keep the rung with the highest PSNR whose bytes <= target budget.
  No rung fits -> keep the smallest rung and mark feasible=0.
PSNR is measured against the input image only (no road labels), so the choice is label-free.

Outputs: <ladder_dir>/bpp0.05/<tile>.png ... (hard links, copy if links fail) and <ladder_dir>/picks.csv

Usage:
  python code/pick_rungs.py --ladder_dir data/pilot2/AOI_3_Paris/decoded/afp --codec afp --expect 54
"""
import argparse, csv, os, shutil
from collections import defaultdict

import cv2
import numpy as np

TARGETS = [0.05, 0.10, 0.15, 0.20]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ladder_dir", required=True)
    ap.add_argument("--codec", default="afp", help="must equal the folder name under decoded/")
    ap.add_argument("--expect", type=int, default=54, help="tiles expected (stop if ladder is incomplete)")
    args = ap.parse_args()
    d = os.path.abspath(os.path.expanduser(args.ladder_dir))

    rungs = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(d, "ladder.csv"))):
        rungs[r["name"]].append(r)
    sizes = {len(v) for v in rungs.values()}
    print(f"{len(rungs)} tiles in ladder, rungs per tile: {sorted(sizes)}")
    if len(rungs) < args.expect or len(sizes) != 1:
        raise SystemExit("Ladder incomplete -> let afp_batch.py finish first (it is resumable).")

    first = next(iter(rungs.values()))[0]
    probe = os.path.join(d, f"s{float(first['scale'])}_q{int(first['q'])}", first["name"] + ".png")
    H, W = cv2.imread(probe).shape[:2]
    print(f"tile size {W}x{H}")
    rows = []
    for t in TARGETS:
        os.makedirs(os.path.join(d, f"bpp{t:.2f}"), exist_ok=True)
    for name, rs in sorted(rungs.items()):
        for t in TARGETS:
            budget = int(t * H * W / 8)
            fit = [r for r in rs if int(r["bytes"]) <= budget]
            if fit:
                b, ok = max(fit, key=lambda r: float(r["psnr"])), 1
            else:
                b, ok = min(rs, key=lambda r: int(r["bytes"])), 0
            src = os.path.join(d, f"s{float(b['scale'])}_q{int(b['q'])}", name + ".png")
            dst = os.path.join(d, f"bpp{t:.2f}", name + ".png")
            if os.path.exists(dst):
                os.remove(dst)
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
            rows.append(dict(name=name, codec=args.codec, target_bpp=t,
                             setting=f"s{float(b['scale'])}_q{int(b['q'])}", bytes=int(b["bytes"]),
                             bpp=round(int(b["bytes"]) * 8 / (H * W), 4), feasible=ok,
                             psnr=float(b["psnr"]), mode="real"))

    with open(os.path.join(d, "picks.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for t in TARGETS:
        sel = [r for r in rows if r["target_bpp"] == t]
        print(f"{args.codec:10} {t:.2f}  bpp {np.mean([r['bpp'] for r in sel]):.4f}  "
              f"PSNR {np.mean([r['psnr'] for r in sel]):.2f}  feasible {sum(r['feasible'] for r in sel)}/{len(sel)}")
    print(f"Saved {d}/picks.csv and {d}/bpp*/")


if __name__ == "__main__":
    main()
