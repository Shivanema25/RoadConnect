"""
RoadConnect pilot, step 3: run frozen SAM-Road (extractor A) on a folder of 1300x1300 tiles.
Tiles are resized to 400x400 (~1 m/px, SAM-Road's training resolution); the predicted graph is
scaled back to 1300-px coords, same format as GT graphs (node=(x,y), edge 'length' in metres).
Usage:
  python code/run_samroad.py --input data/pilot/AOI_3_Paris/rgb8 --out results/samroad/orig
"""
import argparse, csv, glob, json, os, pickle, re, sys, time
import cv2
import networkx as nx
import numpy as np
import torch

GSD = 0.3
SAM_SIZE = 400


def to_nx(nodes_rc, edges, scale):
    G = nx.Graph()
    pts = [(round(float(c) * scale, 1), round(float(r) * scale, 1)) for r, c in np.asarray(nodes_rc)]
    for a, b in np.asarray(edges).reshape(-1, 2):
        a, b = int(a), int(b)
        if a == b or pts[a] == pts[b]:
            continue
        pa, pb = pts[a], pts[b]
        G.add_node(pa, x=pa[0], y=pa[1])
        G.add_node(pb, x=pb[0], y=pb[1])
        G.add_edge(pa, pb, length=float(np.hypot(pa[0] - pb[0], pa[1] - pb[1])) * GSD)
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--city", default="AOI_3_Paris")
    ap.add_argument("--sam_dir", default="~/roadconnect/sam_road")
    ap.add_argument("--config", default="toponet_vitb_256_spacenet.yaml")
    ap.add_argument("--ckpt", default="ckpts/spacenet_vitb_256_e10.ckpt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n_viz", type=int, default=5)
    args = ap.parse_args()

    inp = os.path.abspath(os.path.expanduser(args.input))
    out = os.path.abspath(os.path.expanduser(args.out))
    sam_dir = os.path.abspath(os.path.expanduser(args.sam_dir))
    for sub in ("graph", "road_mask", "viz"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    os.chdir(sam_dir)
    sys.path.insert(0, sam_dir)
    sys.argv = [sys.argv[0], "--device", args.device]
    import inferencer
    from utils import load_config
    from model import SAMRoad

    with open(os.path.join(sam_dir, "spacenet", "data_split.json")) as f:
        split = {name: k for k, names in json.load(f).items() for name in names}

    config = load_config(os.path.join("config", args.config))
    net = SAMRoad(config)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["state_dict"], strict=True)
    net.eval().to(args.device)
    print(f"Loaded {args.ckpt}")

    pngs = sorted(glob.glob(os.path.join(inp, "*.png")))
    print(f"{len(pngs)} tiles in {inp}")
    rows, t0 = [], time.time()
    for i, p in enumerate(pngs, 1):
        name = os.path.splitext(os.path.basename(p))[0]
        k = int(re.search(r"(\d+)$", name).group(1))
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        H = img.shape[0]
        small = cv2.resize(img, (SAM_SIZE, SAM_SIZE), interpolation=cv2.INTER_AREA)
        nodes_rc, edges, _, road = inferencer.infer_one_img(net, small, config)
        G = to_nx(nodes_rc, edges, H / SAM_SIZE)

        with open(os.path.join(out, "graph", name + ".pkl"), "wb") as f:
            pickle.dump(G, f)
        cv2.imwrite(os.path.join(out, "road_mask", name + ".png"),
                    cv2.resize(road, (H, H), interpolation=cv2.INTER_LINEAR))
        if i <= args.n_viz:
            viz = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            for a, b in G.edges:
                cv2.line(viz, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 255, 0), 3)
            cv2.imwrite(os.path.join(out, "viz", name + ".jpg"), viz)

        rows.append(dict(name=name, split=split.get(f"{args.city}_{k}", "unknown"),
                         nodes=G.number_of_nodes(), edges=G.number_of_edges(),
                         road_km=round(sum(d["length"] for *_, d in G.edges(data=True)) / 1000, 3)))
        if i % 10 == 0 or i == len(pngs):
            print(f"  {i}/{len(pngs)}  ({(time.time() - t0) / i:.2f} s/tile)")

    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for s in ("train", "validation", "test", "unknown"):
        sel = [r for r in rows if r["split"] == s]
        if sel:
            print(f"{s:10} {len(sel):3d} tiles, mean predicted road {np.mean([r['road_km'] for r in sel]):.2f} km")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
