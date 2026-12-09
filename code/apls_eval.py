"""
RoadConnect: APLS + Broken Route Rate + False Shortcut Rate (pred vs GT road graphs).
Graphs: networkx, node=(x,y) px, edge 'length' in metres.
Simplified APLS re-implementation for fast iteration (cross-check with official CosmiQ
code for final paper numbers):
  control nodes = junctions/endpoints + points every --step m; snapped to other graph within --buffer m;
  d = min(1, |L_A-L_B|/L_A) or 1 if no path; score = 1-mean(d); APLS = harmonic mean of both directions.
Usage: python code/apls_eval.py --pred results/samroad/orig/graph --gt data/pilot/AOI_3_Paris/graph_gt
"""
import argparse, csv, glob, os, pickle
from multiprocessing import Pool
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

GSD = 0.3


def densify(G, step_m):
    H = nx.Graph()
    for a, b, d in G.edges(data=True):
        L = d.get("length", np.hypot(a[0] - b[0], a[1] - b[1]) * GSD)
        n = max(1, int(np.ceil(L / step_m)))
        pts = [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for t in np.linspace(0, 1, n + 1)]
        pts = [(round(x, 2), round(y, 2)) for x, y in pts]
        for p, q in zip(pts[:-1], pts[1:]):
            if p != q:
                H.add_edge(p, q, length=L / n)
    return H


def control_nodes(G, step_m):
    D = densify(G, step_m)
    keep = set(n for n in G.nodes if G.degree(n) != 2) | set(D.nodes)
    return D, sorted(keep)


def snap(points, D_fine, buffer_px):
    nodes = list(D_fine.nodes)
    if not nodes or not points:
        return [None] * len(points)
    dist, idx = cKDTree(np.array(nodes)).query(np.array(points), distance_upper_bound=buffer_px)
    return [nodes[i] if np.isfinite(dd) else None for dd, i in zip(dist, idx)]


def one_direction(GA, GB, step_m, buffer_m, fine_m=1.0):
    DA, ctrl = control_nodes(GA, step_m)
    if len(ctrl) < 2:
        return None, None, None
    DB = densify(GB, fine_m) if GB.number_of_edges() else nx.Graph()
    mapped = snap(ctrl, DB, buffer_m / GSD)
    diffs, broken, shortcut = [], 0, 0
    for i, u in enumerate(ctrl):
        la = nx.single_source_dijkstra_path_length(DA, u, weight="length")
        lb = (nx.single_source_dijkstra_path_length(DB, mapped[i], weight="length")
              if mapped[i] is not None else {})
        for j in range(i + 1, len(ctrl)):
            v = ctrl[j]
            if v not in la or la[v] == 0:
                continue
            if mapped[j] is None or mapped[j] not in lb:
                diffs.append(1.0)
                broken += 1
                continue
            L_a, L_b = la[v], lb[mapped[j]]
            diffs.append(min(1.0, abs(L_a - L_b) / L_a))
            if L_b < 0.75 * L_a:
                shortcut += 1
    if not diffs:
        return None, None, None
    n = len(diffs)
    return 1.0 - float(np.mean(diffs)), broken / n, shortcut / n


def apls(G_gt, G_pred, step_m=50.0, buffer_m=4.0):
    nan = dict(apls=np.nan, gt2p=np.nan, p2gt=np.nan, broken=np.nan, shortcut=np.nan)
    if G_gt.number_of_edges() == 0:
        return nan
    if G_pred.number_of_edges() == 0:
        return dict(apls=0.0, gt2p=0.0, p2gt=0.0, broken=1.0, shortcut=0.0)
    a, broken, shortcut = one_direction(G_gt, G_pred, step_m, buffer_m)
    b, _, _ = one_direction(G_pred, G_gt, step_m, buffer_m)
    if a is None:
        return nan
    b = 0.0 if b is None else b
    score = 0.0 if a + b == 0 else 2 * a * b / (a + b)
    return dict(apls=score, gt2p=a, p2gt=b, broken=broken, shortcut=shortcut)


def job(args):
    name, gt_path, pred_path, step, buf = args
    G_gt = pickle.load(open(gt_path, "rb"))
    G_pred = pickle.load(open(pred_path, "rb")) if os.path.exists(pred_path) else nx.Graph()
    return dict(name=name, **{k: round(v, 4) for k, v in apls(G_gt, G_pred, step, buf).items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--split_csv", default=None)
    ap.add_argument("--step", type=float, default=50.0)
    ap.add_argument("--buffer", type=float, default=4.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    gts = sorted(glob.glob(os.path.join(args.gt, "*.pkl")))
    jobs = [(os.path.splitext(os.path.basename(g))[0], g,
             os.path.join(args.pred, os.path.basename(g)), args.step, args.buffer) for g in gts]
    with Pool(args.workers) as pool:
        rows = pool.map(job, jobs)

    split_csv = args.split_csv or os.path.join(os.path.dirname(os.path.normpath(args.pred)), "summary.csv")
    if os.path.exists(split_csv):
        split = {r["name"]: r["split"] for r in csv.DictReader(open(split_csv))}
        for r in rows:
            r["split"] = split.get(r["name"], "unknown")

    out = args.out or os.path.join(os.path.dirname(os.path.normpath(args.pred)), "apls.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def report(label, sel):
        v = [r for r in sel if not np.isnan(r["apls"])]
        if v:
            print(f"{label:12} n={len(v):3d}  APLS {np.mean([r['apls'] for r in v]):.3f}  "
                  f"broken {np.mean([r['broken'] for r in v]):.3f}  "
                  f"shortcut {np.mean([r['shortcut'] for r in v]):.3f}")

    report("all", rows)
    for s in ("train", "validation", "test", "unknown"):
        report(s, [r for r in rows if r.get("split") == s])
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
