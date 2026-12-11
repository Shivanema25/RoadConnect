"""RoadConnect v2: better patch coding for dark, low-contrast tiles.
Same base layer, same disruption analysis and same byte budget as v1; only the patch codec changes, and the
selection is re-run with each codec's true byte costs (cheaper/better patches -> different choices).

Patch codecs (all bytes counted, incl. their side info):
  webp     : plain WebP (v1)
  gain     : per-patch contrast stretch to 0..255 before WebP, inverse after (+2 bytes: lo, hi)
  residual : WebP of (orig - base) * g + 128, decoder adds it back to the base (+1 byte: g)
Methods: density | disagree | roadconnect
Usage: python code/rc_v2.py --target 0.05
Output: data/pilot2/AOI_3_Paris/rc/v2_<t>/<codec>_q<q>/<method>/*.png  and  rc/v2_<t>/summary.csv
"""
import argparse, csv, io, os, pickle, random, sys
from multiprocessing import Pool

import cv2
import networkx as nx
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import roadconnect as rc

CONFIGS = [("webp", 40), ("webp", 70), ("gain", 20), ("gain", 40), ("residual", 40), ("residual", 70)]
METHODS = ["density", "disagree", "roadconnect"]


def _webp(arr, q):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "WEBP", quality=q, method=6)
    return buf.getvalue()


def _unwebp(b):
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), np.float32)


def encode(codec, q, orig_p, base_p):
    if codec == "webp":
        return _webp(orig_p, q)
    if codec == "gain":
        lo, hi = np.percentile(orig_p, (1, 99)).astype(int)
        lo, hi = int(np.clip(lo, 0, 254)), int(np.clip(max(hi, lo + 1), 1, 255))
        x = np.clip((orig_p.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
        return bytes([lo, hi]) + _webp(x, q)
    if codec == "residual":
        r = orig_p.astype(np.float32) - base_p.astype(np.float32)
        g = int(np.clip(round(127.0 / max(np.percentile(np.abs(r), 99), 1.0)), 1, 32))
        x = np.clip(r * g + 128, 0, 255).astype(np.uint8)
        return bytes([g]) + _webp(x, q)
    raise ValueError(codec)


def decode(codec, blob, base_p):
    if codec == "webp":
        return _unwebp(blob)
    if codec == "gain":
        lo, hi = blob[0], blob[1]
        return _unwebp(blob[2:]) * (hi - lo) / 255.0 + lo
    if codec == "residual":
        g = blob[0]
        return base_p.astype(np.float32) + (_unwebp(blob[1:]) - 128.0) / g
    raise ValueError(codec)


def cell(c):
    r, k = divmod(c, rc.G)
    return slice(r * rc.K, (r + 1) * rc.K), slice(k * rc.K, (k + 1) * rc.K)


def job(a):
    name, target = a
    t = f"{target:.2f}"
    orig = rc.load_rgb(os.path.join(rc.P, "rgb8", name + ".png"))
    base = rc.load_rgb(os.path.join(rc.RC, f"base_{t}", name + ".png"))
    G1 = pickle.load(open(os.path.join(rc.R, "results", "v2", "samroad", "orig", "graph", name + ".pkl"), "rb"))
    g2p = os.path.join(rc.R, "results", "v2", "samroad", f"rcbase_{t}", "graph", name + ".pkl")
    G2 = pickle.load(open(g2p, "rb")) if os.path.exists(g2p) else nx.Graph()
    H, W = orig.shape[:2]
    base_bytes = {r["name"]: int(r["base_bytes"]) for r in
                  csv.DictReader(open(os.path.join(rc.RC, f"base_{t}", "base_bytes.csv")))}[name]
    total = int(target * W * H / 8)
    budget = total - base_bytes - rc.HEADER

    valid = rc.per_cell((orig.sum(2) > 0).astype(np.uint8)) > 0
    cells = [c for c in range(rc.G * rc.G) if valid[c]]
    m1, m2 = rc.raster(G1, (H, W)), rc.raster(G2, (H, W))
    ker = np.ones((27, 27), np.uint8)
    d = (m1 & (1 - cv2.dilate(m2, ker))) | (m2 & (1 - cv2.dilate(m1, ker)))
    err = ((orig.astype(np.float32) - base.astype(np.float32)) ** 2).sum(2)
    scores = {"mse": rc.per_cell(err), "density": rc.per_cell(m1), "disagree": rc.per_cell(d)}
    routes, _ = rc.disrupted_routes(G1, G2, random.Random(int(name[3:]) * 1000 + int(target * 100)))
    disagree_cells = {c for c in cells if scores["disagree"][c] >= 10}

    rows = []
    for codec, q in CONFIGS:
        blobs = {c: encode(codec, q, orig[cell(c)], base[cell(c)]) for c in cells}
        for method in METHODS:
            if method == "roadconnect":
                chosen, used, _ = rc.roadconnect_pick(routes, disagree_cells, blobs, budget,
                                                      scores["disagree"], scores["mse"])
            else:
                chosen, used = rc.fill(rc.rank(method, blobs, scores, None), blobs, budget)
            img = base.astype(np.float32)
            for c in chosen:
                img[cell(c)] = decode(codec, blobs[c], base[cell(c)])
            out = os.path.join(rc.RC, f"v2_{t}", f"{codec}_q{q}", method)
            os.makedirs(out, exist_ok=True)
            Image.fromarray(np.clip(np.round(img), 0, 255).astype(np.uint8)).save(os.path.join(out, name + ".png"))
            tot = base_bytes + rc.HEADER + used
            assert tot <= total, (name, codec, q, method, tot, total)
            rows.append(dict(name=name, config=f"{codec}_q{q}", method=method, n_patches=len(chosen),
                             bpp=round(tot * 8 / (W * H), 5)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    t = f"{args.target:.2f}"
    with Pool(args.workers) as pool:
        rows = [r for rs in pool.map(job, [(n, args.target) for n in rc.names()]) for r in rs]
    out = os.path.join(rc.RC, f"v2_{t}", "summary.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'config':14} {'method':12} {'patches':>8} {'bpp':>7}")
    for codec, q in CONFIGS:
        for m in METHODS:
            s = [r for r in rows if r["config"] == f"{codec}_q{q}" and r["method"] == m]
            print(f"{codec + '_q' + str(q):14} {m:12} {np.mean([r['n_patches'] for r in s]):8.1f} "
                  f"{np.mean([r['bpp'] for r in s]):7.4f}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
