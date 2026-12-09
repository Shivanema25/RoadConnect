"""Extractor B (DeepLabV3+ judge) on a folder of 1300x1300 tiles -> graphs in our format.
Fixed judge preprocessing: per-image 2-98 % contrast stretch per channel (B is blind without it).
Output: <out>/graph/<name>.pkl  (node = (x, y) px, edge 'length' in metres), <out>/summary.csv
Usage: python code/run_segB.py --input data/pilot2/AOI_3_Paris/rgb8 --out results/v2/segB/orig
"""
import argparse, csv, glob, os, pickle, sys, time
import cv2
import networkx as nx
import numpy as np

R = os.path.expanduser("~/roadconnect")
sys.path.insert(0, os.path.join(R, "src", "extract"))
GSD = 0.3


def stretch(x, lo=2, hi=98):
    out, valid = np.zeros_like(x), x.sum(2) > 0
    for c in range(3):
        v = x[..., c][valid].astype(np.float32)
        a, b = np.percentile(v, (lo, hi)) if v.size else (0, 255)
        out[..., c] = np.clip((x[..., c].astype(np.float32) - a) / max(b - a, 1e-6) * 255, 0, 255)
    out[~valid] = 0
    return out


def to_ours(Gb):
    """B's graph (int nodes with x=col, y=row; length in px) -> (x, y)-tuple nodes, length in metres."""
    G = nx.Graph()
    pos = {n: (round(float(d["x"]), 1), round(float(d["y"]), 1)) for n, d in Gb.nodes(data=True)}
    for a, b in Gb.edges:
        pa, pb = pos[a], pos[b]
        if pa == pb:
            continue
        G.add_node(pa, x=pa[0], y=pa[1])
        G.add_node(pb, x=pb[0], y=pb[1])
        G.add_edge(pa, pb, length=float(np.hypot(pa[0] - pb[0], pa[1] - pb[1])) * GSD)
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=os.path.join(R, "extractors", "extB_deeplabv3p_r50.pth"))
    args = ap.parse_args()
    from segB_extractor import SegExtractor
    ext = SegExtractor(args.ckpt, gsd_in=GSD, device="cuda")

    out = os.path.abspath(os.path.expanduser(args.out))
    os.makedirs(os.path.join(out, "graph"), exist_ok=True)
    pngs = sorted(glob.glob(os.path.join(os.path.expanduser(args.input), "*.png")))
    rows, t0 = [], time.time()
    for i, p in enumerate(pngs, 1):
        name = os.path.splitext(os.path.basename(p))[0]
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        Gb, _ = ext.extract(stretch(img))
        G = to_ours(Gb)
        pickle.dump(G, open(os.path.join(out, "graph", name + ".pkl"), "wb"))
        rows.append(dict(name=name, nodes=G.number_of_nodes(), edges=G.number_of_edges(),
                         road_km=round(sum(d["length"] for *_, d in G.edges(data=True)) / 1000, 3)))
        if i % 20 == 0 or i == len(pngs):
            print(f"  {i}/{len(pngs)}  ({(time.time() - t0) / i:.2f} s/tile)", flush=True)
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"segB: {len(rows)} tiles, mean road {np.mean([r['road_km'] for r in rows]):.2f} km -> {out}")


if __name__ == "__main__":
    main()
