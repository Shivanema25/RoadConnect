"""Compare our Paris tiles with SAM-Road's own (RNGDet++) 1 m SpaceNet images on the Paris test split.
A: SAM-Road on THEIR images vs THEIR GT (validates model setup + our APLS)
B: their GT vs our GT under 8 flips/rotations (frame check)
C: image colour stats + best orientation match
D: SAM-Road on OUR images vs OUR GT, plain and histogram-matched to their colours
Usage: python code/rngdet_check.py
"""
import glob, json, os, pickle, re, sys
import cv2
import networkx as nx
import numpy as np
import tifffile
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_samroad import to_nx, SAM_SIZE
from apls_eval import apls
from prep_pilot import geo_transform, lines_from_geojson, build_graph, to_uint8

R = os.path.expanduser("~/roadconnect")
SAM = os.path.join(R, "sam_road")
THEIRS = os.path.join(SAM, "rngdet_tmp", "RGB_1.0_meter")
SN3 = os.path.join(R, "data", "sn3", "AOI_3_Paris")
S = 1300 / 400


def tf(i):
    """8 flips/rotations of a (g0, g1) point in the 400-px frame -> (x, y)."""
    swap, fx, fy = i & 4, i & 2, i & 1
    def f(p):
        u, v = (p[1], p[0]) if swap else (p[0], p[1])
        return (400 - u if fx else u, 400 - v if fy else v)
    return f


INFER_TF = lambda p: (p[1], 400 - p[0])  # transform SAM-Road's inferencer uses for SpaceNet GT


def their_gt(path, f):
    G = nx.Graph()
    for n, nbrs in pickle.load(open(path, "rb")).items():
        for m in nbrs:
            a, b = f(n), f(m)
            a, b = (round(a[0] * S, 1), round(a[1] * S, 1)), (round(b[0] * S, 1), round(b[1] * S, 1))
            if a != b:
                G.add_edge(a, b, length=float(np.hypot(a[0] - b[0], a[1] - b[1])) * 0.3)
    return G


def our_tile(k):
    tif = glob.glob(os.path.join(SN3, "PS-RGB", f"*_img{k}.tif"))[0]
    gj = glob.glob(os.path.join(SN3, "geojson_roads", f"*_img{k}.geojson"))[0]
    with tifffile.TiffFile(tif) as t:
        img16 = t.asarray()
        x0, y0, sx, sy = geo_transform(t)
    lines = [np.stack([(np.asarray(c)[:, 0] - x0) / sx, (y0 - np.asarray(c)[:, 1]) / sy], 1)
             for c in lines_from_geojson(gj)]
    return to_uint8(img16), build_graph(lines)


def match_to(img, ref_cdf):
    out, valid = img.copy(), img.sum(2) > 0
    for c in range(3):
        h = np.bincount(img[..., c][valid], minlength=256).astype(float)
        cdf = np.cumsum(h) / max(h.sum(), 1)
        out[..., c] = np.interp(cdf, ref_cdf[c], np.arange(256))[img[..., c]].astype(np.uint8)
    out[~valid] = 0
    return out


def predict(net, config, inferencer, img):
    small = img if img.shape[0] == SAM_SIZE else cv2.resize(img, (SAM_SIZE, SAM_SIZE), interpolation=cv2.INTER_AREA)
    nodes, edges, _, _ = inferencer.infer_one_img(net, small, config)
    return to_nx(nodes, edges, S)


def main():
    split = json.load(open(os.path.join(SAM, "spacenet", "data_split.json")))
    ids = [int(n.rsplit("_", 1)[1]) for n in split["test"] if n.startswith("AOI_3_Paris_")]
    ids = [k for k in ids if glob.glob(os.path.join(SN3, "geojson_roads", f"*_img{k}.geojson"))]
    print(f"{len(ids)} Paris test tiles")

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

    theirs = {k: cv2.cvtColor(cv2.imread(os.path.join(THEIRS, f"AOI_3_Paris_{k}__rgb.png")), cv2.COLOR_BGR2RGB)
              for k in ids}
    pool = np.concatenate([t[t.sum(2) > 0] for t in theirs.values()])
    ref_cdf = [np.cumsum(np.bincount(pool[:, c], minlength=256)) / len(pool) + np.arange(256) * 1e-9
               for c in range(3)]

    A, B, Bt, Ct, D0, D1, ours_px = [], [], [], [], [], [], []
    for i, k in enumerate(ids, 1):
        t_img = theirs[k]
        gt_path = os.path.join(THEIRS, f"AOI_3_Paris_{k}__gt_graph.p")
        A.append(apls(their_gt(gt_path, INFER_TF), predict(net, config, inferencer, t_img))["apls"])

        o_img, o_gt = our_tile(k)
        scores = [apls(o_gt, their_gt(gt_path, tf(j)))["apls"] for j in range(8)]
        B.append(np.nanmax(scores)); Bt.append(int(np.nanargmax(scores)))

        o_small = cv2.resize(o_img, (400, 400), interpolation=cv2.INTER_AREA).astype(np.float32).mean(2)
        t_gray = t_img.astype(np.float32).mean(2)
        cands = [o_small, o_small.T]
        cands = [np.flip(c, ax) if ax is not None else c for c in cands for ax in (None, 0, 1)] + \
                [np.flip(np.flip(c, 0), 1) for c in cands]
        Ct.append(int(np.argmax([np.corrcoef(c.ravel(), t_gray.ravel())[0, 1] for c in cands])))
        ours_px.append(o_img[o_img.sum(2) > 0])

        D0.append(apls(o_gt, predict(net, config, inferencer, o_img))["apls"])
        D1.append(apls(o_gt, predict(net, config, inferencer, match_to(o_img, ref_cdf)))["apls"])
        if i % 10 == 0:
            print(f"  {i}/{len(ids)}", flush=True)

    m = lambda v: np.nanmean(v)
    ours_pool = np.concatenate(ours_px)
    print("\n=== RESULTS ===")
    print(f"A  SAM-Road on THEIR images vs THEIR GT:      APLS {m(A):.3f}")
    print(f"B  their GT vs our GT (best orientation):     APLS {m(B):.3f}  orientation ids {np.bincount(Bt, minlength=8).tolist()}")
    print(f"C  best image orientation ids:                {np.bincount(Ct, minlength=8).tolist()}")
    print(f"C  their mean/std RGB: {pool.mean(0).round(0).tolist()} / {pool.std(0).round(0).tolist()}")
    print(f"C  ours  mean/std RGB: {ours_pool.mean(0).round(0).tolist()} / {ours_pool.std(0).round(0).tolist()}")
    print(f"D0 SAM-Road on OUR images vs OUR GT:          APLS {m(D0):.3f}")
    print(f"D1 OUR images colour-matched vs OUR GT:       APLS {m(D1):.3f}")


if __name__ == "__main__":
    main()
