"""Encoder pipeline: teacher -> graph -> criticality -> importance map -> RCN2 stream (spec 8.1, 12)."""
from __future__ import annotations

import time

import numpy as np

from .criticality import MAP_MODES, build_graph, edge_criticality, importance_map

ALL_MODES = MAP_MODES  # criticality, road, betweenness, shuffled, inverted (+ uniform = no map)


def encoder_graph(img, teacher, device, threshold=0.5, spacing=50, min_spur=10, min_component=40):
    t0 = time.time()
    prob = teacher.prob(img, device)
    G = build_graph(prob, threshold, spacing=spacing, min_spur=min_spur, min_component=min_component)
    if G.n_edges:
        edge_criticality(G)
    else:
        G.criticality = G.betweenness = np.zeros(0)
    return prob, G, time.time() - t0


def map_for_mode(G, prob, mode, S, beta=0.25, radius=4, floor=0.3, seed=0):
    if mode == "uniform":
        return None
    return importance_map(G, prob.shape, road_mask=prob >= 0.5, radius=radius, road_floor=floor, scale=S,
                          betweenness_mix=beta, mode=mode, seed=seed)


def encode_tile(img, codec, budget_bytes, teacher=None, device="cpu", S=1.0, mode="criticality",
                a=np.log(2)):
    """Single-tile convenience wrapper (spec 8.1, refine_steps = 0)."""
    W = None
    if teacher is not None and mode != "uniform":
        prob, G, _ = encoder_graph(img, teacher, device)
        W = map_for_mode(G, prob, mode, S)
    return codec.encode(img, budget_bytes, W=W, a=a)
