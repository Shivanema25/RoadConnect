"""SpaceNet (Sat2Graph / SAM-Road split) at 1 m/px: tiles, GT graphs, GT importance maps (spec 2, 5.5, 10.1)."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from multiprocessing import Pool

import cv2
import networkx as nx
import numpy as np

from .criticality import (combined_score, edge_criticality, graph_from_adjacency, importance_map,
                          road_raster, vertex_to_rc)

RGB_PAT = "{id}__rgb.png"
GT_PAT = "{id}__gt_graph.p"


def load_split(split_json):
    d = json.load(open(split_json))
    out = {}
    for k, v in d.items():
        key = {"valid": "validation", "val": "validation"}.get(k, k)
        out[key] = list(v)
    return out


def read_rgb(root, tid):
    p = os.path.join(root, RGB_PAT.format(id=tid))
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(p)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def read_adj(root, tid):
    with open(os.path.join(root, GT_PAT.format(id=tid)), "rb") as f:
        return pickle.load(f)


def adj_to_nx(adj, shape, coord, gsd=1.0):
    """GT graph for APLS: node = (x, y) pixel tuple, edge 'length' in metres (raw vertices)."""
    G = nx.Graph()
    for v, nbrs in adj.items():
        r, c = vertex_to_rc(np.asarray(v, float), shape, coord)
        a = (round(float(c), 2), round(float(r), 2))     # apls_eval matches nodes after rounding to 2 dp
        for u in nbrs:
            r2, c2 = vertex_to_rc(np.asarray(u, float), shape, coord)
            b = (round(float(c2), 2), round(float(r2), 2))
            if a != b:
                G.add_edge(a, b, length=float(np.hypot(a[0] - b[0], a[1] - b[1])) * gsd)
    return G                                             # isolated vertices are not roads and are dropped


def _gt_job(args):
    root, tid, coord, spacing = args
    try:
        img_shape = cv2.imread(os.path.join(root, RGB_PAT.format(id=tid)), cv2.IMREAD_UNCHANGED).shape[:2]
        G = graph_from_adjacency(read_adj(root, tid), img_shape, spacing=spacing, coord=coord)
        if G.n_edges:
            edge_criticality(G)
        else:
            G.criticality = G.betweenness = np.zeros(0)
        return tid, img_shape, G
    except Exception as e:  # noqa
        return tid, None, repr(e)


def gt_graphs(root, ids, coord, cache_dir, spacing=50, workers=6):
    key = hashlib.md5(f"{coord}|{spacing}|{len(ids)}|{ids[0]}|{ids[-1]}".encode()).hexdigest()[:10]
    path = os.path.join(cache_dir, f"gtgraphs_{key}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    os.makedirs(cache_dir, exist_ok=True)
    out, bad = {}, []
    with Pool(workers) as pool:
        for i, (tid, shape, G) in enumerate(pool.imap_unordered(_gt_job, [(root, t, coord, spacing) for t in ids],
                                                                 chunksize=4), 1):
            if shape is None:
                bad.append((tid, G))
            else:
                out[tid] = (shape, G)
            if i % 200 == 0:
                print(f"  gt graphs {i}/{len(ids)}", flush=True)
    if bad:
        print(f"  WARNING {len(bad)} tiles failed, first: {bad[0]}")
    pickle.dump(out, open(path, "wb"))
    return out


def dataset_scale(graphs: dict, beta=0.25):
    vals = [combined_score(G, beta) for _, G in graphs.values() if G.n_edges]
    v = np.concatenate(vals) if vals else np.zeros(0)
    v = v[v > 0]
    return float(np.percentile(v, 95)) if len(v) else 1.0


def gt_importance(G, shape, S, beta=0.25, radius=4, floor=0.3, mode="criticality"):
    """W_gt: road mask = GT graph corridor (radius 4)."""
    return importance_map(G, shape, road_mask=None, radius=radius, road_floor=floor, scale=S,
                          betweenness_mix=beta, mode=mode)


def gt_maps(graphs, ids, S, cache_dir, coord, beta=0.25, radius=4, floor=0.3):
    """Stack of float16 W_gt maps, cached with a key on every setting (spec 10.1)."""
    key = hashlib.md5(f"{S:.6f}|{beta}|{radius}|{floor}|{coord}|{len(ids)}|{ids[0]}|{ids[-1]}".encode()).hexdigest()[:10]
    path = os.path.join(cache_dir, f"wgt_{key}.npy")
    if os.path.exists(path):
        return np.load(path, mmap_mode="r")
    shape0 = graphs[ids[0]][0]
    arr = np.zeros((len(ids),) + tuple(shape0), np.float16)
    for i, t in enumerate(ids):
        shape, G = graphs[t]
        arr[i] = gt_importance(G, shape, S, beta, radius, floor)
    np.save(path, arr)
    return arr


def road_masks(graphs, ids, radius=3):
    shape0 = graphs[ids[0]][0]
    out = np.zeros((len(ids),) + tuple(shape0), np.uint8)
    for i, t in enumerate(ids):
        shape, G = graphs[t]
        if G.n_edges:
            out[i] = road_raster(G, shape, radius)
    return out


def load_tiles(root, ids):
    return np.stack([read_rgb(root, t) for t in ids])
