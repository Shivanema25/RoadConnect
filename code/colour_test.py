import argparse, glob, os, pickle, re, sys
import cv2
import numpy as np
import tifffile
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_samroad import to_nx, SAM_SIZE
from apls_eval import apls


def stretch(img16, lo_p, hi_p, gamma=1.0, joint=False):
    valid = img16.sum(axis=2) > 0
    out = np.zeros(img16.shape, np.float32)
    if joint:
        v = img16[valid].astype(np.float32)
        lo, hi = np.percentile(v, (lo_p, hi_p))
        out = (img16.astype(np.float32) - lo) / max(hi - lo, 1e-6)
    else:
        for c in range(3):
            v = img16[..., c][valid].astype(np.float32)
            lo, hi = np.percentile(v, (lo_p, hi_p))
            out[..., c] = (img16[..., c].astype(np.float32) - lo) / max(hi - lo, 1e-6)
    out = np.clip(out, 0, 1) ** gamma
    out = (out * 255).astype(np.uint8)
    out[~valid] = 0
    return out


def clahe(img16):
    base = stretch(img16, 1, 99)
    lab = cv2.cvtColor(base, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


METHODS = {
    "current_p2-98": lambda x: stretch(x, 2, 98),
    "p2-98_gamma0.6": lambda x: stretch(x, 2, 98, 0.6),
    "p0.5-99.5": lambda x: stretch(x, 0.5, 99.5),
    "joint_p2-98": lambda x: stretch(x, 2, 98, joint=True),
    "joint_p1-99_gamma0.7": lambda x: stretch(x, 1, 99, 0.7, joint=True),
    "clahe": clahe,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--root", default="~/roadconnect/data/sn3/AOI_3_Paris/PS-RGB")
    ap.add_argument("--gt", default="~/roadconnect/data/pilot/AOI_3_Paris/graph_gt")
    ap.add_argument("--sam_dir", default="~/roadconnect/sam_road")
    args = ap.parse_args()
    root, gt_dir, sam_dir = (os.path.expanduser(p) for p in (args.root, args.gt, args.sam_dir))
    names = sorted((os.path.basename(p)[:-4] for p in glob.glob(os.path.join(gt_dir, "*.pkl"))),
                   key=lambda s: int(s[3:]))[: args.n]

    os.chdir(sam_dir)
    sys.path.insert(0, sam_dir)
    sys.argv = [sys.argv[0], "--device", "cuda"]
    import inferencer
    from utils import load_config
    from model import SAMRoad
    config = load_config("config/toponet_vitb_256_spacenet.yaml")
    net = SAMRoad(config)
    net.load_state_dict(torch.load("ckpts/spacenet_vitb_256_e10.ckpt", map_location="cpu",
                                   weights_only=False)["state_dict"], strict=True)
    net.eval().cuda()

    imgs16 = {}
    for n in names:
        k = re.search(r"\d+", n).group()
        imgs16[n] = tifffile.imread(glob.glob(os.path.join(root, f"*_img{k}.tif"))[0])
    nodata = np.mean([(v.sum(2) == 0).mean() for v in imgs16.values()])
    print(f"{len(names)} tiles, mean no-data fraction {nodata:.1%}\n")

    out_dir = os.path.expanduser("~/roadconnect/results/colour_test")
    os.makedirs(out_dir, exist_ok=True)
    print(f"{'method':22} {'brightness':>10} {'APLS':>6} {'broken':>7}")
    for mname, fn in METHODS.items():
        scores, broken, bright = [], [], []
        for i, n in enumerate(names):
            img = fn(imgs16[n])
            if i == 0:
                cv2.imwrite(os.path.join(out_dir, mname + ".jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            valid = img.sum(2) > 0
            bright.append(img[valid].mean() if valid.any() else 0)
            small = cv2.resize(img, (SAM_SIZE, SAM_SIZE), interpolation=cv2.INTER_AREA)
            nodes, edges, _, _ = inferencer.infer_one_img(net, small, config)
            G = to_nx(nodes, edges, img.shape[0] / SAM_SIZE)
            r = apls(pickle.load(open(os.path.join(gt_dir, n + ".pkl"), "rb")), G)
            if not np.isnan(r["apls"]):
                scores.append(r["apls"])
                broken.append(r["broken"])
        print(f"{mname:22} {np.mean(bright):10.0f} {np.mean(scores):6.3f} {np.mean(broken):7.3f}")


if __name__ == "__main__":
    main()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--root", default="~/roadconnect/data/sn3/AOI_3_Paris/PS-RGB")
    ap.add_argument("--gt", default="~/roadconnect/data/pilot/AOI_3_Paris/graph_gt")
    ap.add_argument("--sam_dir", default="~/roadconnect/sam_road")
    args = ap.parse_args()
    root, gt_dir, sam_dir = (os.path.expanduser(p) for p in (args.root, args.gt, args.sam_dir))
    names = sorted((os.path.basename(p)[:-4] for p in glob.glob(os.path.join(gt_dir, "*.pkl"))),
                   key=lambda s: int(s[3:]))[: args.n]

    os.chdir(sam_dir)
    sys.path.insert(0, sam_dir)
    sys.argv = [sys.argv[0], "--device", "cuda"]
    import inferencer
    from utils import load_config
    from model import SAMRoad
    config = load_config("config/toponet_vitb_256_spacenet.yaml")
    net = SAMRoad(config)
    net.load_state_dict(torch.load("ckpts/spacenet_vitb_256_e10.ckpt", map_location="cpu",
                                   weights_only=False)["state_dict"], strict=True)
    net.eval().cuda()

    imgs16 = {}
    for n in names:
        k = re.search(r"\d+", n).group()
        imgs16[n] = tifffile.imread(glob.glob(os.path.join(root, f"*_img{k}.tif"))[0])
    nodata = np.mean([(v.sum(2) == 0).mean() for v in imgs16.values()])
    print(f"{len(names)} tiles, mean no-data fraction {nodata:.1%}\n")

    out_dir = os.path.expanduser("~/roadconnect/results/colour_test")
    os.makedirs(out_dir, exist_ok=True)
    print(f"{'method':22} {'brightness':>10} {'APLS':>6} {'broken':>7}")
    for mname, fn in METHODS.items():
        scores, broken, bright = [], [], []
        for i, n in enumerate(names):
            img = fn(imgs16[n])
            if i == 0:
                cv2.imwrite(os.path.join(out_dir, mname + ".jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            valid = img.sum(2) > 0
            bright.append(img[valid].mean() if valid.any() else 0)
            small = cv2.resize(img, (SAM_SIZE, SAM_SIZE), interpolation=cv2.INTER_AREA)
            nodes, edges, _, _ = inferencer.infer_one_img(net, small, config)
            G = to_nx(nodes, edges, img.shape[0] / SAM_SIZE)
            r = apls(pickle.load(open(os.path.join(gt_dir, n + ".pkl"), "rb")), G)
            if not np.isnan(r["apls"]):
                scores.append(r["apls"])
                broken.append(r["broken"])
        print(f"{mname:22} {np.mean(bright):10.0f} {np.mean(scores):6.3f} {np.mean(broken):7.3f}")


if __name__ == "__main__":
    main()
