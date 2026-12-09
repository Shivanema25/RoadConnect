"""RoadConnect pilot: topology-aware patch allocation on top of a low-bitrate base codec.

Steps (run in order; GPU steps use run_samroad.py / apls_eval.py):
  1) base   : encode every tile with JPEG 2000 at FRAC x target budget          (CPU)
  2) [GPU]  : run_samroad.py on the base images -> G2 graphs
  3) select : spend the remaining bytes on 65x65 WebP patches with 6 strategies  (CPU)
              base | random | mse | density | disagree | roadconnect
  4) [GPU]  : run_samroad.py + apls_eval.py on every strategy's final images

Every byte is counted: base stream + 4-byte header + per patch (2-byte cell index + 2-byte length + WebP payload).
Ground-truth labels are never used for selection; only extractor A's graphs on original vs base.

Usage:
  python code/roadconnect.py base   --target 0.10
  python code/roadconnect.py select --target 0.10
"""
import argparse, csv, glob, io, os, pickle, random, sys
from multiprocessing import Pool

import cv2
import networkx as nx
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from apls_eval import densify, snap, GSD
from compress_baselines import fit_quality

R = os.path.expanduser("~/roadconnect")
P = os.path.join(R, "data", "pilot2", "AOI_3_Paris")
RC = os.path.join(P, "rc")
K = 65                      # patch size in px (1300 / 65 = 20 x 20 grid)
G = 1300 // K
HEADER = 4                  # bytes: patch count + webp quality + reserved
PER_PATCH = 4               # bytes: cell index (2) + payload length (2)
METHODS = ["base", "random", "mse", "density", "disagree", "roadconnect"]


def names():
    return sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(P, "rgb8", "*.png")))


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


# ---------------------------------------------------------------- step 1: base layer
def base_job(a):
    name, target, frac = a
    img = Image.open(os.path.join(P, "rgb8", name + ".png")).convert("RGB")
    w, h = img.size
    budget = int(frac * target * w * h / 8)
    data, setting, ok = fit_quality(img, "jp2", budget)
    out = os.path.join(RC, f"base_{target:.2f}")
    os.makedirs(out, exist_ok=True)
    Image.open(io.BytesIO(data)).convert("RGB").save(os.path.join(out, name + ".png"))
    return dict(name=name, base_bytes=len(data), feasible=int(ok))


def cmd_base(args):
    rows = Pool(args.workers).map(base_job, [(n, args.target, args.frac) for n in names()])
    out = os.path.join(RC, f"base_{args.target:.2f}", "base_bytes.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"base layer at {args.frac:.0%} of {args.target} bpp: mean {np.mean([r['base_bytes'] for r in rows]):.0f} B, "
          f"feasible {sum(r['feasible'] for r in rows)}/{len(rows)} -> {out}")


# ---------------------------------------------------------------- step 3: patch selection
def cell_of(x, y):
    return min(int(y) // K, G - 1) * G + min(int(x) // K, G - 1)


def raster(Gr, shape):
    m = np.zeros(shape, np.uint8)
    for a, b in Gr.edges:
        cv2.line(m, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 1, 2)
    return m


def per_cell(mask):
    return mask[: G * K, : G * K].astype(np.int64).reshape(G, K, G, K).sum((1, 3)).ravel()


def encode_patch(rgb, c, q):
    r, k = divmod(c, G)
    buf = io.BytesIO()
    Image.fromarray(rgb[r * K:(r + 1) * K, k * K:(k + 1) * K]).save(buf, "WEBP", quality=q, method=6)
    return buf.getvalue()


def disrupted_routes(G1, G2, rng, n_src=20, n_tgt=10, step_m=3.0, buffer_m=4.0, min_len_m=40.0):
    """Sample source->target routes on G1 (extractor A on ORIGINAL); a route is disrupted when the
    same endpoints are disconnected in G2 (extractor A on BASE) or the path length changes >25%.
    Returns list of (set_of_cells_on_route)."""
    if G1.number_of_edges() == 0:
        return [], 0
    D1 = densify(G1, step_m)
    D2 = densify(G2, 1.0) if G2.number_of_edges() else nx.Graph()
    nodes = list(D1.nodes)
    srcs = rng.sample(nodes, min(n_src, len(nodes)))
    m_src = snap(srcs, D2, buffer_m / GSD)
    out, total = [], 0
    for s, ms in zip(srcs, m_src):
        L1, paths = nx.single_source_dijkstra(D1, s, weight="length")
        cands = [t for t, l in L1.items() if l >= min_len_m]
        if not cands:
            continue
        tgts = rng.sample(cands, min(n_tgt, len(cands)))
        L2 = nx.single_source_dijkstra_path_length(D2, ms, weight="length") if ms is not None else {}
        for t, mt in zip(tgts, snap(tgts, D2, buffer_m / GSD)):
            total += 1
            l2 = L2.get(mt) if mt is not None else None
            if l2 is None or abs(l2 - L1[t]) / L1[t] > 0.25:
                out.append({cell_of(x, y) for x, y in paths[t]})
    return out, total


def rank(method, cells_bytes, scores, rng):
    cells = [c for c in cells_bytes]
    if method == "random":
        rng.shuffle(cells)
        return cells
    return sorted(cells, key=lambda c: -float(scores[method][c]))


def fill(order, cells_bytes, budget):
    chosen, used = [], 0
    for c in order:
        b = PER_PATCH + len(cells_bytes[c])
        if used + b <= budget:
            chosen.append(c)
            used += b
    return chosen, used


def roadconnect_pick(routes, disagree_cells, cells_bytes, budget, fallback_scores, mse_scores):
    """Greedy marginal route-repair gain per byte; a route's credit is shared across its remaining
    disagreement cells (diminishing returns), and drops to 0 once all its cells are selected."""
    rem = [r & disagree_cells for r in routes]
    rem = [r for r in rem if r]
    chosen, used = [], 0
    while True:
        gain = {}
        for r in rem:
            for c in r:
                gain[c] = gain.get(c, 0.0) + 1.0 / len(r)
        best, best_s = None, 0.0
        for c, g in gain.items():
            b = PER_PATCH + len(cells_bytes[c])
            if c not in chosen and used + b <= budget and g / b > best_s:
                best, best_s = c, g / b
        if best is None:
            break
        chosen.append(best)
        used += PER_PATCH + len(cells_bytes[best])
        rem = [r - {best} for r in rem]
        rem = [r for r in rem if r]
    n_topo = len(chosen)
    # spend any leftover bytes like the strongest control would: disagreement first, then pixel error
    for c in sorted(cells_bytes, key=lambda c: (-int(fallback_scores[c]), -float(mse_scores[c]))):
        b = PER_PATCH + len(cells_bytes[c])
        if c not in chosen and used + b <= budget:
            chosen.append(c)
            used += b
    return chosen, used, n_topo


def select_job(a):
    name, target, q = a
    t = f"{target:.2f}"
    orig = load_rgb(os.path.join(P, "rgb8", name + ".png"))
    base = load_rgb(os.path.join(RC, f"base_{t}", name + ".png"))
    G1 = pickle.load(open(os.path.join(R, "results", "v2", "samroad", "orig", "graph", name + ".pkl"), "rb"))
    g2p = os.path.join(R, "results", "v2", "samroad", f"rcbase_{t}", "graph", name + ".pkl")
    G2 = pickle.load(open(g2p, "rb")) if os.path.exists(g2p) else nx.Graph()
    H, W = orig.shape[:2]
    base_bytes = {r["name"]: int(r["base_bytes"]) for r in csv.DictReader(open(os.path.join(RC, f"base_{t}", "base_bytes.csv")))}[name]
    total = int(target * W * H / 8)
    budget = total - base_bytes - HEADER

    valid = per_cell((orig.sum(2) > 0).astype(np.uint8)) > 0
    cells_bytes = {c: encode_patch(orig, c, q) for c in range(G * G) if valid[c]}
    m1, m2 = raster(G1, (H, W)), raster(G2, (H, W))
    ker = np.ones((27, 27), np.uint8)  # ~4 m buffer each side
    d = (m1 & (1 - cv2.dilate(m2, ker))) | (m2 & (1 - cv2.dilate(m1, ker)))
    err = ((orig.astype(np.float32) - base.astype(np.float32)) ** 2).sum(2)
    scores = {"mse": per_cell(err), "density": per_cell(m1), "disagree": per_cell(d)}
    rng = random.Random(int(name[3:]) * 1000 + int(target * 100))
    routes, n_routes = disrupted_routes(G1, G2, rng)
    disagree_cells = {c for c in cells_bytes if scores["disagree"][c] >= 10}

    rows = []
    for method in METHODS:
        n_topo = 0
        if method == "base":
            chosen, used = [], 0
        elif method == "roadconnect":
            chosen, used, n_topo = roadconnect_pick(routes, disagree_cells, cells_bytes, budget, scores["disagree"], scores["mse"])
        else:
            chosen, used = fill(rank(method, cells_bytes, scores, random.Random(rng.random())), cells_bytes, budget)
        img = base.copy()
        for c in chosen:
            r, k = divmod(c, G)
            img[r * K:(r + 1) * K, k * K:(k + 1) * K] = np.asarray(Image.open(io.BytesIO(cells_bytes[c])).convert("RGB"))
        out = os.path.join(RC, f"final_{t}", method)
        os.makedirs(out, exist_ok=True)
        Image.fromarray(img).save(os.path.join(out, name + ".png"))
        tot = base_bytes + (HEADER + used if method != "base" else 0)
        assert tot <= total, (name, method, tot, total)
        rows.append(dict(name=name, method=method, target=target, base_bytes=base_bytes, patch_bytes=used,
                         total_bytes=tot, bpp=round(tot * 8 / (W * H), 5), n_patches=len(chosen), n_topo=n_topo,
                         disrupted=len(routes), routes=n_routes))
    return rows


def cmd_select(args):
    t = f"{args.target:.2f}"
    with Pool(args.workers) as pool:
        rows = [r for rs in pool.map(select_job, [(n, args.target, args.q) for n in names()]) for r in rs]
    out = os.path.join(RC, f"select_{t}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"target {t} bpp | disrupted routes per tile: {np.mean([r['disrupted'] for r in rows if r['method']=='base']):.1f}"
          f" of {np.mean([r['routes'] for r in rows if r['method']=='base']):.0f} sampled")
    print(f"{'method':12} {'bpp':>7} {'patches':>8} {'topo':>5}")
    for m in METHODS:
        s = [r for r in rows if r["method"] == m]
        print(f"{m:12} {np.mean([r['bpp'] for r in s]):7.4f} {np.mean([r['n_patches'] for r in s]):8.1f} "
              f"{np.mean([r['n_topo'] for r in s]):5.1f}")
    print(f"Saved {out}; images in {os.path.join(RC, 'final_' + t)}/<method>/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["base", "select"])
    ap.add_argument("--target", type=float, required=True)
    ap.add_argument("--frac", type=float, default=0.8, help="share of budget for the base layer")
    ap.add_argument("--q", type=int, default=40, help="WebP quality for patches")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    {"base": cmd_base, "select": cmd_select}[args.cmd](args)


if __name__ == "__main__":
    main()
