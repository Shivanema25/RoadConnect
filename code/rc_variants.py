"""Seam diagnostic for RoadConnect v1 at one target bpp.
Re-creates the SAME patch selections as roadconnect.py (same seeds), then builds 4 variants per method:
  webp_hard     : what v1 did (WebP patch pasted with hard edges)            -> should reproduce v1
  webp_feather  : same bytes, decoder blends patch edges over F px            -> legit, no extra bits
  oracle_hard   : perfect original pixels, hard edges                         -> diagnostic only
  oracle_feather: perfect original pixels, feathered                          -> diagnostic only
If oracle_hard < base  -> seams are the problem.  If webp_feather > base -> feathering fixes it.
Usage: python code/rc_variants.py --target 0.05
"""
import argparse, csv, io, os, pickle, random, sys
from multiprocessing import Pool

import cv2
import networkx as nx
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import roadconnect as rc

F = 8  # feather width in px (~2.4 m)
_d = np.minimum(np.arange(rc.K), np.arange(rc.K)[::-1]).astype(np.float32)
_w = np.clip((_d + 1) / F, 0, 1)
MASK = np.minimum.outer(_w, _w)[..., None]
METHODS = ["density", "roadconnect"]
VARIANTS = ["webp_hard", "webp_feather", "oracle_hard", "oracle_feather"]


def job(a):
    name, target, q = a
    t = f"{target:.2f}"
    orig = rc.load_rgb(os.path.join(rc.P, "rgb8", name + ".png"))
    base = rc.load_rgb(os.path.join(rc.RC, f"base_{t}", name + ".png"))
    G1 = pickle.load(open(os.path.join(rc.R, "results", "v2", "samroad", "orig", "graph", name + ".pkl"), "rb"))
    g2p = os.path.join(rc.R, "results", "v2", "samroad", f"rcbase_{t}", "graph", name + ".pkl")
    G2 = pickle.load(open(g2p, "rb")) if os.path.exists(g2p) else nx.Graph()
    H, W = orig.shape[:2]
    base_bytes = {r["name"]: int(r["base_bytes"]) for r in
                  csv.DictReader(open(os.path.join(rc.RC, f"base_{t}", "base_bytes.csv")))}[name]
    budget = int(target * W * H / 8) - base_bytes - rc.HEADER

    valid = rc.per_cell((orig.sum(2) > 0).astype(np.uint8)) > 0
    cells_bytes = {c: rc.encode_patch(orig, c, q) for c in range(rc.G * rc.G) if valid[c]}
    m1, m2 = rc.raster(G1, (H, W)), rc.raster(G2, (H, W))
    ker = np.ones((27, 27), np.uint8)
    d = (m1 & (1 - cv2.dilate(m2, ker))) | (m2 & (1 - cv2.dilate(m1, ker)))
    err = ((orig.astype(np.float32) - base.astype(np.float32)) ** 2).sum(2)
    scores = {"mse": rc.per_cell(err), "density": rc.per_cell(m1), "disagree": rc.per_cell(d)}
    rng = random.Random(int(name[3:]) * 1000 + int(target * 100))
    routes, _ = rc.disrupted_routes(G1, G2, rng)
    disagree_cells = {c for c in cells_bytes if scores["disagree"][c] >= 10}

    chosen = {}
    for method in rc.METHODS:  # replay the exact RNG sequence of roadconnect.select_job
        if method == "base":
            continue
        if method == "roadconnect":
            chosen[method] = rc.roadconnect_pick(routes, disagree_cells, cells_bytes, budget,
                                                 scores["disagree"], scores["mse"])[0]
        else:
            chosen[method] = rc.fill(rc.rank(method, cells_bytes, scores, random.Random(rng.random())),
                                     cells_bytes, budget)[0]

    for method in METHODS:
        for v in VARIANTS:
            img = base.astype(np.float32)
            for c in chosen[method]:
                r, k = divmod(c, rc.G)
                sl = (slice(r * rc.K, (r + 1) * rc.K), slice(k * rc.K, (k + 1) * rc.K))
                if v.startswith("webp"):
                    patch = np.asarray(Image.open(io.BytesIO(cells_bytes[c])).convert("RGB"), np.float32)
                else:
                    patch = orig[sl].astype(np.float32)
                img[sl] = patch if v.endswith("hard") else MASK * patch + (1 - MASK) * img[sl]
            out = os.path.join(rc.RC, f"var_{t}", f"{method}_{v}")
            os.makedirs(out, exist_ok=True)
            Image.fromarray(np.clip(np.round(img), 0, 255).astype(np.uint8)).save(os.path.join(out, name + ".png"))
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, required=True)
    ap.add_argument("--q", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    with Pool(args.workers) as pool:
        done = pool.map(job, [(n, args.target, args.q) for n in rc.names()])
    print(f"built {len(METHODS) * len(VARIANTS)} variant folders for {len(done)} tiles in "
          f"{os.path.join(rc.RC, f'var_{args.target:.2f}')}")


if __name__ == "__main__":
    main()
