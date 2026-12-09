"""Reverse-engineer how SAM-Road's (RNGDet++) 1 m images were made from SpaceNet PS-RGB 16-bit tiles.
1) for each resize method, fit an affine colour map (3x3 + bias) raw16 -> their 8-bit pixels; report R^2
2) run SAM-Road on our reproduced 400 px images vs THEIR GT, compare with their own images (target ~= A)
3) full pipeline check: reproduce at 1300 px (what we'd compress), then resize -> SAM-Road vs OUR GT
Usage: python code/reproduce_prep.py
"""
import glob, json, os, sys
import cv2
import numpy as np
import tifffile
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rngdet_check import THEIRS, SN3, SAM, INFER_TF, their_gt, our_tile, S
from run_samroad import to_nx
from apls_eval import apls

METHODS = {"area": cv2.INTER_AREA, "linear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST,
           "cubic": cv2.INTER_CUBIC}


def raw16(k):
    return tifffile.imread(glob.glob(os.path.join(SN3, "PS-RGB", f"*_img{k}.tif"))[0]).astype(np.float32)


def fit_affine(X, Y):
    """Least squares Y ~ [X, 1] @ M, X,Y: (N,3). Returns M (4,3) and R^2 per channel."""
    Xa = np.hstack([X, np.ones((len(X), 1), np.float32)])
    M, *_ = np.linalg.lstsq(Xa, Y, rcond=None)
    pred = Xa @ M
    r2 = 1 - ((Y - pred) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    return M, r2


def apply_affine(img16, M):
    h, w, _ = img16.shape
    flat = np.hstack([img16.reshape(-1, 3), np.ones((h * w, 1), np.float32)]) @ M
    out = np.clip(np.round(flat), 0, 255).astype(np.uint8).reshape(h, w, 3)
    out[img16.sum(2) == 0] = 0
    return out


def main():
    split = json.load(open(os.path.join(SAM, "spacenet", "data_split.json")))
    ids = [int(n.rsplit("_", 1)[1]) for n in split["test"] if n.startswith("AOI_3_Paris_")]
    ids = [k for k in ids if glob.glob(os.path.join(SN3, "geojson_roads", f"*_img{k}.geojson"))]
    theirs = {k: cv2.cvtColor(cv2.imread(os.path.join(THEIRS, f"AOI_3_Paris_{k}__rgb.png")), cv2.COLOR_BGR2RGB)
              for k in ids}
    raws = {k: raw16(k) for k in ids}
    print(f"{len(ids)} Paris test tiles; raw16 mean {np.mean([r[r.sum(2)>0].mean() for r in raws.values()]):.0f}")

    print("\n1) colour-map fit per resize method (R^2 per channel, higher = closer to their recipe)")
    fits = {}
    for name, interp in METHODS.items():
        X, Y = [], []
        for k in ids:
            small = cv2.resize(raws[k], (400, 400), interpolation=interp)
            valid = (theirs[k].sum(2) > 0) & (small.sum(2) > 0)
            X.append(small[valid]); Y.append(theirs[k][valid].astype(np.float32))
        M, r2 = fit_affine(np.concatenate(X), np.concatenate(Y))
        fits[name] = (M, r2)
        print(f"   {name:8} R^2 {np.round(r2, 4).tolist()}  diag gains {np.round(np.diag(M[:3]), 4).tolist()}"
              f"  bias {np.round(M[3], 1).tolist()}")
    best = max(fits, key=lambda n: fits[n][1].mean())
    M = fits[best][0]
    print(f"   best: {best}")
    np.save(os.path.join(os.path.expanduser("~/roadconnect"), "colour_map_rngdet.npy"), M)

    os.chdir(SAM)
    sys.path.insert(0, SAM)
    sys.argv = [sys.argv[0], "--device", "cuda"]
    import inferencer
    from utils import load_config
    from model import SAMRoad
    config = load_config("config/toponet_vitb_256_spacenet.yaml")
    net = SAMRoad(config)
    net.load_state_dict(torch.load("ckpts/spacenet_vitb_256_e10.ckpt", map_location="cpu",
                                   weights_only=False)["state_dict"], strict=True)
    net.eval().cuda()
    run = lambda img: to_nx(*inferencer.infer_one_img(net, img, config)[:2], S)

    print("\n2) SAM-Road vs THEIR GT: their images vs our reproductions (per resize method)")
    res = {"theirs": []}
    for k in ids:
        gt = their_gt(os.path.join(THEIRS, f"AOI_3_Paris_{k}__gt_graph.p"), INFER_TF)
        res["theirs"].append(apls(gt, run(theirs[k]))["apls"])
        for name, interp in METHODS.items():
            rep = apply_affine(cv2.resize(raws[k], (400, 400), interpolation=interp), fits[name][0])
            res.setdefault(name, []).append(apls(gt, run(rep))["apls"])
    for name, v in res.items():
        print(f"   {name:8} APLS {np.nanmean(v):.3f}")

    print(f"\n3) full pipeline: their colours at 1300 px, then resize to 400 ({best}) -> SAM-Road vs OUR GT")
    full = []
    for k in ids:
        _, o_gt = our_tile(k)
        img1300 = apply_affine(raws[k], M)
        full.append(apls(o_gt, run(cv2.resize(img1300, (400, 400), interpolation=METHODS[best])))["apls"])
    print(f"   APLS {np.nanmean(full):.3f}   (old pipeline was 0.190)")
    print("Saved colour map to ~/roadconnect/colour_map_rngdet.npy")


if __name__ == "__main__":
    main()
