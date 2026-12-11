"""
Pixel-level road metrics between SAM-Road's predicted road mask and the ground-truth road mask.
Used for Massachusetts Roads (masks only, no graphs) and, as extra metrics, for SpaceNet.

Per tile:
  IoU         strict pixel IoU of road masks (prediction thresholded at 0.5)
  relaxed P/R/F1  a predicted road pixel counts as correct if a true road pixel lies within --tol_m metres,
                  and vice versa (Mnih 2013 uses 3 px at 1 m/px)
  clDice      centreline Dice (Shit et al., CVPR 2021): skeleton of each mask vs the other mask
Output: <out> csv, one row per tile, plus a printed mean.
Usage: python code/mask_eval.py --pred results/full/X/run/samroad/road_mask --gt data/full/X/mask_gt --gsd 0.3 --out .../mask.csv
"""
import argparse, csv, glob, os
from multiprocessing import Pool

import cv2
import numpy as np
from skimage.morphology import skeletonize


def metrics(args):
    name, gt_path, pred_path, tol_px = args
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE) > 127
    if os.path.exists(pred_path):
        pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
        pred = pred > 127
    else:
        pred = np.zeros_like(gt)
    if gt.sum() == 0:
        return None
    inter, union = (gt & pred).sum(), (gt | pred).sum()
    iou = inter / union if union else 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol_px + 1, 2 * tol_px + 1))
    gt_d = cv2.dilate(gt.astype(np.uint8), k) > 0
    pr_d = cv2.dilate(pred.astype(np.uint8), k) > 0
    prec = (pred & gt_d).sum() / pred.sum() if pred.sum() else 0.0
    rec = (gt & pr_d).sum() / gt.sum()
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    s_pred, s_gt = skeletonize(pred), skeletonize(gt)
    tprec = (s_pred & gt).sum() / s_pred.sum() if s_pred.sum() else 0.0
    tsens = (s_gt & pred).sum() / s_gt.sum() if s_gt.sum() else 0.0
    cl = 2 * tprec * tsens / (tprec + tsens) if tprec + tsens else 0.0
    return dict(name=name, iou=round(float(iou), 4), rel_p=round(float(prec), 4), rel_r=round(float(rec), 4),
                rel_f1=round(float(f1), 4), cldice=round(float(cl), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="folder of predicted road masks (PNG, 0-255)")
    ap.add_argument("--gt", required=True, help="folder of ground-truth road masks (PNG, 0/255)")
    ap.add_argument("--gsd", type=float, default=0.3, help="metres per pixel")
    ap.add_argument("--tol_m", type=float, default=3.0, help="relaxed tolerance in metres")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tol_px = max(1, int(round(a.tol_m / a.gsd)))
    gts = sorted(glob.glob(os.path.join(a.gt, "*.png")))
    jobs = [(os.path.splitext(os.path.basename(g))[0], g, os.path.join(a.pred, os.path.basename(g)), tol_px) for g in gts]
    with Pool(a.workers) as p:
        rows = [r for r in p.map(metrics, jobs) if r]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"mask n={len(rows)}  IoU {np.mean([r['iou'] for r in rows]):.3f}  relaxed F1 {np.mean([r['rel_f1'] for r in rows]):.3f}"
          f"  clDice {np.mean([r['cldice'] for r in rows]):.3f}  (tol {tol_px}px)  -> {a.out}")


if __name__ == "__main__":
    main()
