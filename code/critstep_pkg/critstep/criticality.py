"""Road graphs, exact route criticality and importance maps (CritStep spec section 5).

All distances are in pixels of the map passed in (1 m/px at the working resolution).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

SQRT2 = float(np.sqrt(2.0))


@dataclass
class RoadGraph:
    nodes: np.ndarray                      # (N, 2) float, row/col
    edges: np.ndarray                      # (E, 2) int
    lengths: np.ndarray                    # (E,) float
    paths: list = field(default_factory=list)   # E arrays (k, 2) int row/col
    confidence: Optional[np.ndarray] = None     # (E,)
    criticality: Optional[np.ndarray] = None    # (E,)
    betweenness: Optional[np.ndarray] = None    # (E,)

    @property
    def n_nodes(self):
        return len(self.nodes)

    @property
    def n_edges(self):
        return len(self.edges)

    @staticmethod
    def empty():
        return RoadGraph(np.zeros((0, 2)), np.zeros((0, 2), int), np.zeros(0), [], np.zeros(0))


# --------------------------------------------------------------------------- helpers
_RING = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]   # N, NE, E, SE, S, SW, W, NW
_N4 = [(-1, 0), (0, 1), (1, 0), (0, -1)]
_N8_ORDER = _N4 + [(-1, 1), (1, 1), (1, -1), (-1, -1)]       # 4-connected first


def _path_length(path: np.ndarray) -> float:
    if len(path) < 2:
        return 0.0
    d = np.abs(np.diff(path.astype(np.int64), axis=0)).sum(axis=1)
    return float(np.sum(np.where(d == 2, SQRT2, 1.0)))


def _degree_and_crossing(skel: np.ndarray):
    s = np.pad(skel.astype(np.uint8), 1)
    H, W = skel.shape
    ring = [s[1 + dr:1 + dr + H, 1 + dc:1 + dc + W] for dr, dc in _RING]
    deg = sum(r.astype(np.int16) for r in ring)
    cn = np.zeros((H, W), np.int16)
    for i in range(8):
        a, b = ring[i], ring[(i + 1) % 8]
        cn += ((a == 0) & (b == 1)).astype(np.int16)
    return deg, cn


def disk(radius: int) -> np.ndarray:
    r = int(radius)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (yy * yy + xx * xx) <= r * r


def bresenham(r0, c0, r1, c1) -> np.ndarray:
    from skimage.draw import line
    rr, cc = line(int(round(r0)), int(round(c0)), int(round(r1)), int(round(c1)))
    return np.stack([rr, cc], 1)


# --------------------------------------------------------------------------- 5.1 graph from probability
def build_graph(prob: np.ndarray, threshold=0.5, spacing=50, min_spur=10, min_component=40,
                min_confidence=0.0) -> RoadGraph:
    from skimage.morphology import skeletonize
    prob = np.asarray(prob, np.float32)
    mask = prob >= threshold
    if not mask.any():
        return RoadGraph.empty()
    skel = skeletonize(mask)
    H, W = skel.shape
    deg, cn = _degree_and_crossing(skel)
    node_px = skel & ((deg <= 1) | (cn >= 3) | (deg >= 4))

    # pure loops: skeleton components with no node pixel get one node at their first pixel
    comp, ncomp = ndimage.label(skel, structure=np.ones((3, 3)))
    if ncomp:
        has_node = ndimage.maximum(node_px, comp, index=np.arange(1, ncomp + 1))
        for k in np.where(np.asarray(has_node) == 0)[0]:
            rr, cc = np.nonzero(comp == k + 1)
            node_px[rr[0], cc[0]] = True

    nlab, nclus = ndimage.label(node_px, structure=np.ones((3, 3)))
    nlab = nlab.astype(np.int64)
    clusters = {c: [] for c in range(1, nclus + 1)}
    rr, cc = np.nonzero(nlab)
    for r, c in zip(rr, cc):
        clusters[nlab[r, c]].append((r, c))

    def inside(r, c):
        return 0 <= r < H and 0 <= c < W

    visited = np.zeros_like(skel, bool)
    raw_edges = []            # (a, b, path)
    direct = set()
    queue = list(range(1, nclus + 1))
    qi = 0
    while qi < len(queue):
        cid = queue[qi]
        qi += 1
        for (pr, pc) in list(clusters[cid]):
            for dr, dc in _N8_ORDER:
                qr, qc = pr + dr, pc + dc
                if not inside(qr, qc) or not skel[qr, qc]:
                    continue
                other = nlab[qr, qc]
                if other and other != cid:
                    key = (min(cid, other), max(cid, other))
                    if key not in direct:
                        direct.add(key)
                        raw_edges.append((cid, other, [(pr, pc), (qr, qc)]))
                    continue
                if other or visited[qr, qc]:
                    continue
                # walk the chain
                path = [(pr, pc), (qr, qc)]
                visited[qr, qc] = True
                prev, cur, steps = (pr, pc), (qr, qc), 1
                while True:
                    end, nxt = None, None
                    for er, ec in _N8_ORDER:
                        nr, nc = cur[0] + er, cur[1] + ec
                        if (nr, nc) == prev or not inside(nr, nc) or not skel[nr, nc]:
                            continue
                        lab = nlab[nr, nc]
                        if lab:
                            if lab == cid and steps < 3:
                                continue
                            if end is None:
                                end = (nr, nc)
                        elif not visited[nr, nc] and nxt is None:
                            nxt = (nr, nc)
                    if end is not None:
                        path.append(end)
                        raw_edges.append((cid, int(nlab[end]), path))
                        break
                    if nxt is None:      # dead end in an unlabelled blob: make it a node
                        nclus += 1
                        nlab[cur] = nclus
                        clusters[nclus] = [cur]
                        queue.append(nclus)
                        raw_edges.append((cid, nclus, path))
                        break
                    visited[nxt] = True
                    path.append(nxt)
                    prev, cur = cur, nxt
                    steps += 1

    if not raw_edges:
        return RoadGraph.empty()
    cent = np.zeros((nclus + 1, 2))
    for c, px in clusters.items():
        cent[c] = np.mean(np.array(px, float), axis=0)
    nodes = cent[1:]
    edges, paths, lengths, conf = [], [], [], []
    for a, b, path in raw_edges:
        p = np.array(path, np.int64)
        edges.append((a - 1, b - 1))
        paths.append(p)
        lengths.append(_path_length(p))
        conf.append(float(prob[p[:, 0], p[:, 1]].mean()))
    G = RoadGraph(nodes, np.array(edges, np.int64), np.array(lengths), paths, np.array(conf))
    return simplify(G, spacing=spacing, min_spur=min_spur, min_component=min_component,
                    min_confidence=min_confidence, prune=True)


# --------------------------------------------------------------------------- simplification (5.1 step 7)
def _degrees(n, edges):
    deg = np.zeros(n, int)
    for a, b in edges:
        deg[a] += 1
        deg[b] += 1
    return deg


def simplify(G: RoadGraph, spacing=50, min_spur=10, min_component=40, min_confidence=0.0, prune=True) -> RoadGraph:
    nodes = [tuple(x) for x in np.asarray(G.nodes, float)]
    E = [(int(a), int(b), np.asarray(p, np.int64), float(L), float(c))
         for (a, b), p, L, c in zip(G.edges, G.paths, G.lengths, G.confidence)]
    E = [e for e in E if e[3] > 0 and e[4] >= min_confidence]
    if prune:
        for _ in range(3):
            deg = _degrees(len(nodes), [(a, b) for a, b, *_ in E])
            E = [e for e in E if not (e[3] < min_spur and (deg[e[0]] == 1 or deg[e[1]] == 1))]

    # split every edge into ceil(length/spacing) pieces at path pixels
    out = []
    for a, b, p, L, c in E:
        n = max(1, int(np.ceil(L / spacing - 1e-9)))
        if a == b:
            n = max(n, 3)
        if n == 1 or len(p) < 3:
            out.append((a, b, p, L, c))
            continue
        steps = np.abs(np.diff(p, axis=0)).sum(axis=1)
        cum = np.concatenate([[0.0], np.cumsum(np.where(steps == 2, SQRT2, 1.0))])
        pix_len = cum[-1] if cum[-1] > 0 else 1.0
        cum = cum * (L / pix_len)          # scale pixel arc length to the edge's length
        cuts = [0]
        for k in range(1, n):
            idx = int(np.argmin(np.abs(cum - k * L / n)))
            idx = min(max(idx, cuts[-1] + 1), len(p) - 2)
            if idx > cuts[-1]:
                cuts.append(idx)
        cuts.append(len(p) - 1)
        ids = [a]
        for idx in cuts[1:-1]:
            nodes.append((float(p[idx, 0]), float(p[idx, 1])))
            ids.append(len(nodes) - 1)
        ids.append(b)
        for k in range(len(cuts) - 1):
            i0, i1 = cuts[k], cuts[k + 1]
            out.append((ids[k], ids[k + 1], p[i0:i1 + 1], float(cum[i1] - cum[i0]), c))
    E = [e for e in out if e[0] != e[1] and e[3] > 0]

    # parallel edges: keep the shortest
    best = {}
    for e in E:
        key = (min(e[0], e[1]), max(e[0], e[1]))
        if key not in best or e[3] < best[key][3]:
            best[key] = e
    E = list(best.values())

    # drop small components
    if min_component > 0 and E:
        parent = list(range(len(nodes)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for a, b, *_ in E:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        tot = {}
        for a, b, p, L, c in E:
            r = find(a)
            tot[r] = tot.get(r, 0.0) + L
        E = [e for e in E if tot[find(e[0])] >= min_component]

    used = sorted({a for a, *_ in E} | {b for _, b, *_ in E})
    remap = {old: i for i, old in enumerate(used)}
    if not E:
        return RoadGraph.empty()
    return RoadGraph(np.array([nodes[i] for i in used], float),
                     np.array([(remap[a], remap[b]) for a, b, *_ in E], np.int64),
                     np.array([e[3] for e in E], float),
                     [e[2] for e in E],
                     np.array([e[4] for e in E], float))


# --------------------------------------------------------------------------- 5.2 graph from GT adjacency
def vertex_to_rc(v, shape, coord):
    """coord: 'rc' = (row, col); 'xy' = (x, y) = (col, row);
    'samroad_spacenet' = SAM-Road SpaceNet pickles: image x = v[1], y = H - v[0]."""
    if coord == "rc":
        return float(v[0]), float(v[1])
    if coord == "xy":
        return float(v[1]), float(v[0])
    if coord == "samroad_spacenet":
        return float(shape[0] - v[0]), float(v[1])
    raise ValueError(coord)


def graph_from_adjacency(adj: dict, shape, spacing=50, coord="samroad_spacenet") -> RoadGraph:
    nbr = {}
    for v, ns in adj.items():
        v = tuple(v)
        for u in ns:
            u = tuple(u)
            if u == v:
                continue
            nbr.setdefault(v, set()).add(u)
            nbr.setdefault(u, set()).add(v)
    if not nbr:
        return RoadGraph.empty()
    verts = sorted(nbr)
    deg = {v: len(nbr[v]) for v in verts}
    key = [v for v in verts if deg[v] != 2]
    used = set()
    polylines = []

    def walk(start, first):
        line = [start, first]
        used.add(frozenset((start, first)))
        prev, cur = start, first
        while deg[cur] == 2 and cur != start:
            nxt = [u for u in nbr[cur] if u != prev]
            if not nxt:
                break
            n = nxt[0]
            e = frozenset((cur, n))
            if e in used:
                break
            used.add(e)
            line.append(n)
            prev, cur = cur, n
        return line

    for s in key:
        for u in sorted(nbr[s]):
            if frozenset((s, u)) not in used:
                polylines.append(walk(s, u))
    for v in verts:                      # leftover cycles of degree-2 vertices
        for u in sorted(nbr[v]):
            if frozenset((v, u)) not in used:
                polylines.append(walk(v, u))

    node_ids, nodes = {}, []

    def nid(v):
        if v not in node_ids:
            node_ids[v] = len(nodes)
            nodes.append(vertex_to_rc(v, shape, coord))
        return node_ids[v]

    edges, paths, lengths = [], [], []
    for line in polylines:
        rc = [vertex_to_rc(v, shape, coord) for v in line]
        segs = [bresenham(*rc[i], *rc[i + 1]) for i in range(len(rc) - 1)]
        pix = np.concatenate([segs[0]] + [s[1:] for s in segs[1:]], 0) if segs else np.zeros((0, 2), int)
        L = float(sum(np.hypot(rc[i + 1][0] - rc[i][0], rc[i + 1][1] - rc[i][1]) for i in range(len(rc) - 1)))
        a, b = nid(line[0]), nid(line[-1])
        edges.append((a, b))
        paths.append(pix)
        lengths.append(L)
    G = RoadGraph(np.array(nodes, float), np.array(edges, np.int64), np.array(lengths),
                  paths, np.ones(len(edges)))
    return simplify(G, spacing=spacing, min_spur=0, min_component=0, min_confidence=0.0, prune=False)


# --------------------------------------------------------------------------- 5.3 exact edge criticality
def _csr(n, edges, lengths, skip=None):
    keep = np.ones(len(edges), bool)
    if skip is not None:
        keep[skip] = False
    e = edges[keep]
    w = lengths[keep]
    rows = np.concatenate([e[:, 0], e[:, 1]])
    cols = np.concatenate([e[:, 1], e[:, 0]])
    return csr_matrix((np.concatenate([w, w]), (rows, cols)), shape=(n, n))


def edge_criticality(G: RoadGraph, max_controls=400, seed=0):
    """c(e): exact drop of G's self-APLS (one direction, missing route = 1) when e alone is cut.
    b(e): fraction of control pairs whose shortest path uses e. Stores both on G."""
    E, N = G.n_edges, G.n_nodes
    c = np.zeros(E)
    b = np.zeros(E)
    if E == 0 or N < 2:
        G.criticality, G.betweenness = c, b
        return c, b
    ctrl = np.arange(N)
    if N > max_controls:
        ctrl = np.sort(np.random.default_rng(seed).choice(N, max_controls, replace=False))
    A = _csr(N, G.edges, G.lengths)
    d_ctrl = dijkstra(A, directed=False, indices=ctrl)          # (C, N)
    D = d_ctrl[:, ctrl]
    C = len(ctrl)
    iu = np.triu(np.ones((C, C), bool), 1)
    P = iu & np.isfinite(D) & (D > 0)
    nP = int(P.sum())
    if nP == 0:
        G.criticality, G.betweenness = c, b
        return c, b
    tol = 1e-6 * (1.0 + np.where(np.isfinite(D), D, 0.0))
    with np.errstate(invalid="ignore"):
        for k, ((u, v), w) in enumerate(zip(G.edges, G.lengths)):
            a1 = d_ctrl[:, u][:, None] + w + d_ctrl[:, v][None, :]
            a2 = d_ctrl[:, v][:, None] + w + d_ctrl[:, u][None, :]
            on = P & ((np.abs(a1 - D) <= tol) | (np.abs(a2 - D) <= tol))
            n_on = int(on.sum())
            if n_on == 0:
                continue
            b[k] = n_on / nP
            rows = np.unique(np.nonzero(on)[0])
            dn = dijkstra(_csr(N, G.edges, G.lengths, skip=k), directed=False, indices=ctrl[rows])[:, ctrl]
            ii, jj = np.nonzero(on[rows])
            dnew = dn[ii, jj]
            dold = D[rows[ii], jj]
            pen = np.where(np.isfinite(dnew), np.minimum(1.0, (dnew - dold) / dold), 1.0)
            c[k] = float(np.maximum(pen, 0.0).sum()) / nP
    G.criticality, G.betweenness = c, b
    return c, b


def self_apls_drop_bruteforce(G: RoadGraph, k: int, max_controls=400, seed=0) -> float:
    """Reference for the tests: self-APLS(G) - self-APLS(G with edge k cut), computed naively."""
    N = G.n_nodes
    ctrl = np.arange(N)
    if N > max_controls:
        ctrl = np.sort(np.random.default_rng(seed).choice(N, max_controls, replace=False))
    D0 = dijkstra(_csr(N, G.edges, G.lengths), directed=False, indices=ctrl)[:, ctrl]
    D1 = dijkstra(_csr(N, G.edges, G.lengths, skip=k), directed=False, indices=ctrl)[:, ctrl]
    pens = []
    for i in range(len(ctrl)):
        for j in range(i + 1, len(ctrl)):
            if not np.isfinite(D0[i, j]) or D0[i, j] <= 0:
                continue
            pens.append(1.0 if not np.isfinite(D1[i, j]) else min(1.0, (D1[i, j] - D0[i, j]) / D0[i, j]))
    return float(np.mean(np.maximum(pens, 0))) if pens else 0.0


def edge_betweenness(G: RoadGraph, **kw):
    if G.betweenness is None:
        edge_criticality(G, **kw)
    return G.betweenness


def combined_score(G: RoadGraph, beta=0.25):
    if G.criticality is None:
        edge_criticality(G)
    return G.criticality + beta * G.betweenness


# --------------------------------------------------------------------------- 5.4 importance map + 12 map modes
MAP_MODES = ("criticality", "road", "betweenness", "shuffled", "inverted")


def _reassign(values, order_key):
    """k-th smallest value goes to the edge with the k-th smallest ordering key."""
    out = np.empty_like(values)
    out[np.argsort(order_key, kind="stable")] = np.sort(values)
    return out


def edge_values(G: RoadGraph, mode="criticality", beta=0.25, seed=0):
    ch = combined_score(G, beta)
    if mode == "criticality":
        return ch
    if mode == "road":
        return np.full_like(ch, ch.mean() if len(ch) else 0.0)
    if mode == "betweenness":
        return _reassign(ch, G.betweenness)
    if mode == "shuffled":
        return ch[np.random.default_rng(seed).permutation(len(ch))]
    if mode == "inverted":
        return _reassign(ch, -ch)
    raise ValueError(mode)


def road_raster(G: RoadGraph, shape, radius=4) -> np.ndarray:
    m = np.zeros(shape, bool)
    for p in G.paths:
        p = p[(p[:, 0] >= 0) & (p[:, 0] < shape[0]) & (p[:, 1] >= 0) & (p[:, 1] < shape[1])]
        m[p[:, 0], p[:, 1]] = True
    if radius > 0:
        m = ndimage.binary_dilation(m, structure=disk(radius))
    return m


def importance_map(G: RoadGraph, shape, road_mask=None, radius=4, road_floor=0.3, scale=None,
                   betweenness_mix=0.25, confidence_power=1.0, junction_boost=0.0, mode="criticality",
                   seed=0) -> np.ndarray:
    H, W = shape
    raster = np.zeros((H, W), np.float32)
    if G.n_edges:
        ch_all = combined_score(G, betweenness_mix)
        vals = edge_values(G, mode, betweenness_mix, seed)
        S = scale
        if S is None or S <= 0:
            nz = ch_all[ch_all > 0]
            S = float(np.percentile(nz, 95)) if len(nz) else 1.0
        conf = G.confidence if G.confidence is not None else np.ones(G.n_edges)
        val = np.clip(vals / S, 0, 1) * np.power(np.clip(conf, 0, 1), confidence_power)
        for p, v in zip(G.paths, val):
            p = p[(p[:, 0] >= 0) & (p[:, 0] < H) & (p[:, 1] >= 0) & (p[:, 1] < W)]
            raster[p[:, 0], p[:, 1]] = np.maximum(raster[p[:, 0], p[:, 1]], v)
        if junction_boost > 0:
            deg = _degrees(G.n_nodes, G.edges)
            for (r, c), d in zip(G.nodes, deg):
                if d >= 3 and 0 <= int(r) < H and 0 <= int(c) < W:
                    raster[int(r), int(c)] = max(raster[int(r), int(c)], junction_boost)
        if radius > 0:
            raster = ndimage.grey_dilation(raster, footprint=disk(radius))
    if road_mask is None:
        road_mask = road_raster(G, shape, radius) if G.n_edges else np.zeros(shape, bool)
    raster = np.maximum(raster, road_floor * road_mask.astype(np.float32))
    return np.clip(raster, 0, 1).astype(np.float32)


def route_samples(G: RoadGraph, n_routes=32, seed=0, beta=0.25):
    """Sample shortest routes between control pairs, weighted by route criticality (section 10.3)."""
    if G.n_edges == 0:
        return []
    rng = np.random.default_rng(seed)
    ch = combined_score(G, beta)
    A = _csr(G.n_nodes, G.edges, G.lengths)
    n_src = max(4, n_routes // 2)
    srcs = rng.choice(G.n_nodes, min(n_src, G.n_nodes), replace=False)
    dist, pred = dijkstra(A, directed=False, indices=srcs, return_predecessors=True)
    eid = {}
    for k, (a, b) in enumerate(G.edges):
        eid[(int(a), int(b))] = k
        eid[(int(b), int(a))] = k
    cands = []
    for si, s in enumerate(srcs):
        reach = np.nonzero(np.isfinite(dist[si]) & (dist[si] > 0))[0]
        if len(reach) == 0:
            continue
        for t in rng.choice(reach, min(len(reach), 4 * n_routes // len(srcs) + 1), replace=False):
            es, cur = [], t
            while cur != s and pred[si, cur] >= 0:
                es.append(eid[(int(pred[si, cur]), int(cur))])
                cur = pred[si, cur]
            if es:
                cands.append(es)
    if not cands:
        return []
    w = np.array([ch[e].max() for e in cands])
    p = w + 0.1 * w.max() + 1e-12
    pick = rng.choice(len(cands), min(n_routes, len(cands)), replace=False, p=p / p.sum())
    out = []
    for i in pick:
        poly = np.concatenate([G.paths[e] for e in cands[i]], 0)
        out.append((poly, float(w[i])))
    return out
