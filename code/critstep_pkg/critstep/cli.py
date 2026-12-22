"""CritStep command line.

  python -m critstep.cli check-data      # counts + GT overlay PNGs (confirm the coordinate convention by eye)
  python -m critstep.cli prep            # GT graphs + criticality, scale S, GT maps, eval folder (test tiles)
  python -m critstep.cli train-teacher   # UNet-R34 teacher on TRAIN tiles, selected by validation IoU
  python -m critstep.cli train-codec --alpha 3 --qualities 1 2 3 4 5 6
  python -m critstep.cli run-arms --qualities 1 2 3 4 5 6
  python -m critstep.cli judge           # frozen SAM-Road on every arm + APLS at 1 m/px
  python -m critstep.cli table
  python -m critstep.cli invariants      # invariants 1, 2, 3, 7 on the trained models
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import pickle
import subprocess
import sys
import time

import cv2
import numpy as np

HOME = os.path.expanduser("~/roadconnect")


def P(*a):
    print(*a, flush=True)


def common(ap):
    ap.add_argument("--data_root", default=f"{HOME}/sam_road/spacenet/RGB_1.0_meter")
    ap.add_argument("--split", default=f"{HOME}/sam_road/spacenet/data_split.json")
    ap.add_argument("--work", default=f"{HOME}/critstep")
    ap.add_argument("--coord", default="samroad_spacenet", choices=["samroad_spacenet", "rc", "xy"])
    ap.add_argument("--arch", default="mbt2018-mean")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only the first N tiles of each split")


def _split(args):
    from .data import load_split
    sp = load_split(args.split)
    have = {os.path.basename(p)[:-len("__rgb.png")] for p in glob.glob(os.path.join(args.data_root, "*__rgb.png"))}
    out = {}
    for k in ("train", "validation", "test"):
        ids = [t for t in sp.get(k, []) if t in have]
        out[k] = ids[:args.limit] if args.limit else ids
    return out


def _meta(args):
    return json.load(open(os.path.join(args.work, "meta.json")))


# ------------------------------------------------------------------------------------------------ check-data
def cmd_check_data(args):
    from .data import load_split, read_adj, read_rgb
    from .criticality import vertex_to_rc
    sp = load_split(args.split)
    files = glob.glob(os.path.join(args.data_root, "*__rgb.png"))
    P(f"data_root {args.data_root}: {len(files)} RGB tiles, "
      f"{len(glob.glob(os.path.join(args.data_root, '*__gt_graph.p')))} GT graphs")
    have = {os.path.basename(p)[:-len('__rgb.png')] for p in files}
    for k, v in sp.items():
        P(f"  split {k:10} {len(v):5d} ids, {sum(t in have for t in v):5d} with files")
    test = [t for t in sp.get("test", []) if t in have][:3]
    os.makedirs(os.path.join(args.work, "check"), exist_ok=True)
    for tid in test:
        img = read_rgb(args.data_root, tid)
        adj = read_adj(args.data_root, tid)
        V = np.array(list(adj.keys()), float)
        P(f"  {tid}: image {img.shape}, {len(adj)} vertices, v[:,0] {V[:,0].min():.0f}..{V[:,0].max():.0f}, "
          f"v[:,1] {V[:,1].min():.0f}..{V[:,1].max():.0f}")
        panels = []
        for coord in ("samroad_spacenet", "rc", "xy"):
            im = cv2.cvtColor(img, cv2.COLOR_RGB2BGR).copy()
            for v, nb in adj.items():
                r0, c0 = vertex_to_rc(np.asarray(v, float), img.shape[:2], coord)
                for u in nb:
                    r1, c1 = vertex_to_rc(np.asarray(u, float), img.shape[:2], coord)
                    cv2.line(im, (int(c0), int(r0)), (int(c1), int(r1)), (0, 0, 255), 2)
            cv2.putText(im, coord, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            panels.append(im)
        out = os.path.join(args.work, "check", f"overlay_{tid}.png")
        cv2.imwrite(out, np.concatenate(panels, 1))
        P(f"    wrote {out}  (the panel whose red lines sit on the roads is the right convention)")


# ------------------------------------------------------------------------------------------------ prep
def cmd_prep(args):
    from .data import adj_to_nx, dataset_scale, gt_graphs, gt_maps, read_adj, read_rgb
    sp = _split(args)
    P({k: len(v) for k, v in sp.items()})
    cache = os.path.join(args.work, "cache")
    t0 = time.time()
    graphs = {}
    for k in ("train", "validation", "test"):
        g = gt_graphs(args.data_root, sp[k], args.coord, cache, workers=args.workers)
        graphs.update(g)
        sp[k] = [t for t in sp[k] if t in g]
        P(f"  {k}: {len(g)} GT graphs with criticality ({(time.time() - t0) / 60:.1f} min)")
    S = dataset_scale({t: graphs[t] for t in sp["train"]}, beta=0.25)
    P(f"dataset scale S (95th pct of c_hat > 0 over TRAIN GT) = {S:.5f}")
    meta = dict(S=S, beta=0.25, coord=args.coord, data_root=args.data_root, split=args.split,
                ids={k: v for k, v in sp.items()})
    json.dump(meta, open(os.path.join(args.work, "meta.json"), "w"))
    gt_maps(graphs, sp["train"], S, cache, args.coord)
    P(f"GT importance maps cached for {len(sp['train'])} TRAIN tiles")
    ev = os.path.join(args.work, "eval")
    os.makedirs(os.path.join(ev, "rgb8"), exist_ok=True)
    os.makedirs(os.path.join(ev, "graph_gt"), exist_ok=True)
    for tid in sp["test"]:
        img = read_rgb(args.data_root, tid)
        cv2.imwrite(os.path.join(ev, "rgb8", tid + ".png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        G = adj_to_nx(read_adj(args.data_root, tid), img.shape[:2], args.coord, gsd=1.0)
        pickle.dump(G, open(os.path.join(ev, "graph_gt", tid + ".pkl"), "wb"))
    P(f"eval folder: {len(sp['test'])} test tiles -> {ev}  ({(time.time() - t0) / 60:.1f} min)")


def _graphs_for(args, meta, keys):
    from .data import gt_graphs
    cache = os.path.join(args.work, "cache")
    g = {}
    for k in keys:
        g.update(gt_graphs(args.data_root, meta["ids"][k], meta["coord"], cache, workers=args.workers))
    return g


# ------------------------------------------------------------------------------------------------ teacher
def cmd_train_teacher(args):
    from .data import load_tiles, road_masks
    from .teacher import train_teacher
    meta = _meta(args)
    graphs = _graphs_for(args, meta, ["train", "validation"])
    tr, va = meta["ids"]["train"], meta["ids"]["validation"]
    P(f"teacher: {len(tr)} train / {len(va)} validation tiles")
    out = os.path.join(args.work, "models", "teacher_unet_r34.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    best = train_teacher(load_tiles(args.data_root, tr), road_masks(graphs, tr, 3),
                         load_tiles(args.data_root, va), road_masks(graphs, va, 3), out,
                         device=args.device, epochs=args.epochs, log=P)
    P(f"teacher done, best val IoU {best:.4f} -> {out}")


# ------------------------------------------------------------------------------------------------ codec
def codec_path(args, alpha, q):
    return os.path.join(args.work, "models", f"{args.arch}_q{q}_a{alpha:g}.pt")


def cmd_train_codec(args):
    from .data import gt_maps, load_tiles
    from .train import train_codec
    meta = _meta(args)
    tr = meta["ids"]["train"]
    graphs = _graphs_for(args, meta, ["train"])
    Wgt = np.asarray(gt_maps(graphs, tr, meta["S"], os.path.join(args.work, "cache"), meta["coord"]))
    rgb = load_tiles(args.data_root, tr)
    os.makedirs(os.path.join(args.work, "models"), exist_ok=True)
    for q in args.qualities:
        out = codec_path(args, args.alpha, q)
        if os.path.exists(out):
            P(f"skip {out} (exists)")
            continue
        P(f"=== train {args.arch} q{q} alpha {args.alpha:g} ({len(tr)} tiles, {args.steps} steps)")
        train_codec(rgb, Wgt, args.arch, q, args.alpha, out, device=args.device, steps=args.steps,
                    extra={"S": meta["S"]}, log=P)
        P(f"saved {out}")


# ------------------------------------------------------------------------------------------------ arms
ARMS = [  # (name, model, map mode)
    ("control_uniform", "control", "uniform"),       # anchor: fixed s = 0, its bytes = budget for the others
    ("control_criticality", "control", "criticality"),
    ("critrd_uniform", "critrd", "uniform"),
    ("critrd_criticality", "critrd", "criticality"),
    ("critrd_road", "critrd", "road"),
    ("critrd_betweenness", "critrd", "betweenness"),
    ("critrd_shuffled", "critrd", "shuffled"),
    ("critrd_inverted", "critrd", "inverted"),
]


def _psnr(a, b, mask=None):
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    m = d.mean(2)
    if mask is not None:
        if mask.sum() == 0:
            return float("nan")
        m = m[mask]
    mse = m.mean()
    return 99.0 if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def encoder_graphs(args, meta, ids, teacher):
    from .pipeline import encoder_graph
    path = os.path.join(args.work, "cache", f"enc_graphs_{len(ids)}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    from .data import read_rgb
    out, t0 = {}, time.time()
    for i, tid in enumerate(ids, 1):
        prob, G, dt = encoder_graph(read_rgb(args.data_root, tid), teacher, args.device)
        out[tid] = (prob >= 0.5, G, dt)
        if i % 50 == 0:
            P(f"  encoder graphs {i}/{len(ids)} ({(time.time() - t0) / i:.2f} s/tile)")
    pickle.dump(out, open(path, "wb"))
    return out


def cmd_run_arms(args):
    import torch
    from .codec_io import BudgetError, RoadConnectCodec
    from .criticality import importance_map, road_raster
    from .data import read_rgb
    from .teacher import load_teacher
    from .train import load_codec
    meta = _meta(args)
    S = meta["S"]
    ids = meta["ids"]["test"][:args.limit] if args.limit else meta["ids"]["test"]
    teacher = load_teacher(os.path.join(args.work, "models", "teacher_unet_r34.pt"), args.device)
    enc = encoder_graphs(args, meta, ids, teacher)
    gtg = _graphs_for(args, meta, ["test"])
    arms = [a for a in ARMS if not args.arms or a[0] in args.arms]
    for q in args.qualities:
        models = {}
        for name, alpha in (("control", 0), ("critrd", 3)):
            m, ck = load_codec(codec_path(args, alpha, q), args.device)
            models[name] = RoadConnectCodec(m, q, device=args.device)
        root = os.path.join(args.work, "arms", args.arch, f"q{q}")
        for a in arms:
            os.makedirs(os.path.join(root, a[0]), exist_ok=True)
        csv_path = os.path.join(root, "rows.csv")
        done = set()
        if os.path.exists(csv_path):
            done = {(r["id"], r["arm"]) for r in csv.DictReader(open(csv_path))}
        fields = ["id", "arm", "q", "bytes", "bpp", "budget", "s", "contrast_q", "side_bytes", "trials",
                  "psnr", "psnr_road", "psnr_off", "encode_s", "map_s", "levels", "status"]
        fh = open(csv_path, "a", newline="")
        wr = csv.DictWriter(fh, fieldnames=fields)
        if not done:
            wr.writeheader()
        t0 = time.time()
        for i, tid in enumerate(ids, 1):
            img = read_rgb(args.data_root, tid)
            H, W = img.shape[:2]
            mask, G, map_s = enc[tid]
            corridor = road_raster(gtg[tid][1], (H, W), 4).astype(bool) if gtg[tid][1].n_edges else np.zeros((H, W), bool)
            budget = None
            for name, mdl, mode in arms:
                png = os.path.join(root, name, tid + ".png")
                if (tid, name) in done and os.path.exists(png):
                    if name == "control_uniform":
                        budget = os.path.getsize(os.path.join(root, name, tid + ".rcn")) \
                            if os.path.exists(os.path.join(root, name, tid + ".rcn")) else None
                    continue
                codec = models[mdl]
                Wm = None if mode == "uniform" else importance_map(
                    G, (H, W), road_mask=mask, radius=4, road_floor=0.3, scale=S, betweenness_mix=0.25, mode=mode)
                try:
                    if name == "control_uniform":
                        stream, info = codec.encode(img, 0, W=None, fixed_s=args.anchor_s)
                        budget = len(stream)
                        open(os.path.join(root, name, tid + ".rcn"), "wb").write(stream)
                    else:
                        if budget is None:
                            raise RuntimeError("anchor missing")
                        stream, info = codec.encode(img, budget, W=Wm)
                    rec = codec.decode(stream)
                    status = "ok"
                except BudgetError as e:
                    # the map's side bytes cannot fit: fall back to the same model without a map (recorded)
                    try:
                        stream, info = codec.encode(img, budget, W=None)
                        rec, status = codec.decode(stream), "fallback_uniform"
                    except BudgetError:
                        info, status = {}, "over_budget"
                        rec = np.full_like(img, 128)        # counted as a failed tile, not dropped
                    P(f"  {tid} {name}: {e} -> {status}")
                if rec is not None:
                    cv2.imwrite(png, cv2.cvtColor(rec, cv2.COLOR_RGB2BGR))
                wr.writerow(dict(id=tid, arm=name, q=q, bytes=info.get("bytes"), bpp=info.get("bpp"), budget=budget,
                                 s=info.get("s"), contrast_q=info.get("contrast_q"), side_bytes=info.get("side_bytes"),
                                 trials=info.get("trials"),
                                 psnr=None if rec is None else round(_psnr(img, rec), 4),
                                 psnr_road=None if rec is None else round(_psnr(img, rec, corridor), 4),
                                 psnr_off=None if rec is None else round(_psnr(img, rec, ~corridor), 4),
                                 encode_s=round(info.get("encode_s", 0), 3), map_s=round(map_s, 3),
                                 levels="/".join(map(str, info.get("level_hist", []))), status=status))
            fh.flush()
            if i % 20 == 0 or i == len(ids):
                P(f"  q{q} {i}/{len(ids)} tiles ({(time.time() - t0) / i:.1f} s/tile)")
        fh.close()
        del models
        torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------ judge
def _apls_folder(code_dir, pred_dir, gt_dir, ids, out_csv, workers):
    sys.path.insert(0, code_dir)
    import apls_eval
    apls_eval.GSD = 1.0                     # tiles are 1 m/px (the module default is 0.3 m)
    from multiprocessing import Pool
    jobs = [(t, os.path.join(gt_dir, t + ".pkl"), os.path.join(pred_dir, t + ".pkl"), 50.0, 4.0) for t in ids]
    with Pool(workers) as pool:
        rows = pool.map(apls_eval.job, jobs)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    v = [r["apls"] for r in rows if not np.isnan(r["apls"])]
    return float(np.mean(v)) if v else float("nan")


def cmd_judge(args):
    meta = _meta(args)
    ids = meta["ids"]["test"][:args.limit] if args.limit else meta["ids"]["test"]
    ev = os.path.join(args.work, "eval")
    folders = [("original", os.path.join(ev, "rgb8"))]
    for q in sorted(glob.glob(os.path.join(args.work, "arms", args.arch, "q*"))):
        for a in ARMS:
            folders.append((f"{os.path.basename(q)}_{a[0]}", os.path.join(q, a[0])))
    for name, d in folders:
        out = os.path.join(args.work, "judge", args.arch if name != "original" else "", name)
        if os.path.exists(os.path.join(out, "apls.csv")):
            continue
        n = sum(os.path.exists(os.path.join(d, t + ".png")) for t in ids)
        if n < len(ids):
            P(f"SKIP {name}: {n}/{len(ids)} tiles")
            continue
        os.makedirs(out, exist_ok=True)
        t0 = time.time()
        if not os.path.exists(os.path.join(out, "samroad", "summary.csv")):
            r = subprocess.run([sys.executable, os.path.join(args.code_dir, "run_samroad2.py"), "--input", d,
                                "--out", os.path.join(out, "samroad"), "--sam_dir", args.sam_dir,
                                "--sam_size", "0", "--gsd", "1.0", "--n_viz", "3", "--device", args.device],
                               capture_output=True, text=True)
            if r.returncode != 0:
                P(f"FAILED samroad {name}\n{r.stdout[-1500:]}\n{r.stderr[-2500:]}")
                continue
        m = _apls_folder(args.code_dir, os.path.join(out, "samroad", "graph"), os.path.join(ev, "graph_gt"),
                         ids, os.path.join(out, "apls.csv"), args.workers)
        P(f"{name:34} APLS {m:.4f}  ({time.time() - t0:.0f} s)")


# ------------------------------------------------------------------------------------------------ table
def _boot(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def cmd_table(args):
    meta = _meta(args)
    ids = meta["ids"]["test"][:args.limit] if args.limit else meta["ids"]["test"]
    jroot = os.path.join(args.work, "judge")

    def apls_of(name, sub=args.arch):
        p = os.path.join(jroot, sub, name, "apls.csv")
        if not os.path.exists(p):
            return None
        d = {r["name"]: float(r["apls"]) for r in csv.DictReader(open(p))}
        return d

    orig = apls_of("original", "")
    rows_out = []
    lines = []
    if orig:
        v = np.array([orig[t] for t in ids if not np.isnan(orig[t])])
        lines.append(f"original (uncompressed)  APLS {v.mean():.4f}  n={len(v)}")
    for qdir in sorted(glob.glob(os.path.join(args.work, "arms", args.arch, "q*"))):
        q = os.path.basename(qdir)
        rows = list(csv.DictReader(open(os.path.join(qdir, "rows.csv"))))
        by = {}
        for r in rows:
            by.setdefault(r["arm"], {})[r["id"]] = r
        ap = {a[0]: apls_of(f"{q}_{a[0]}") for a in ARMS}
        lines.append(f"\n{q}  ({args.arch})")
        lines.append(f"{'arm':22} {'bpp':>7} {'PSNR':>6} {'PSNRroad':>8} {'PSNRoff':>7} {'APLS':>6}  "
                     f"{'dAPLS vs control_uniform [95% CI]':>34}  {'dAPLS vs critrd_uniform [95% CI]':>34}")
        for a, _, _ in ARMS:
            if a not in by:
                continue
            R = by[a]
            ok = [t for t in ids if t in R and R[t]["status"] in ("ok", "fallback_uniform")]
            nfb = sum(R[t]["status"] != "ok" for t in ids if t in R)
            bpp = np.mean([float(R[t]["bpp"]) for t in ok]) if ok else float("nan")
            ps = np.nanmean([float(R[t]["psnr"]) for t in ok]) if ok else float("nan")
            pr = np.nanmean([float(R[t]["psnr_road"]) for t in ok if R[t]["psnr_road"] not in ("", "nan")]) if ok else float("nan")
            po = np.nanmean([float(R[t]["psnr_off"]) for t in ok]) if ok else float("nan")
            row = dict(q=q, arm=a, n=len(ok), fallbacks=nfb, bpp=round(bpp, 4), psnr=round(ps, 3), psnr_road=round(pr, 3),
                       psnr_off=round(po, 3))
            s = f"{a + ('' if not nfb else f' ({nfb} fb)'):22} {bpp:7.4f} {ps:6.2f} {pr:8.2f} {po:7.2f}"
            if ap[a]:
                keep = [t for t in ids if not np.isnan(orig.get(t, np.nan) if orig else 0) and t in ap[a]]
                A = np.array([ap[a][t] for t in keep])
                row["apls"] = round(float(A.mean()), 4)
                s += f" {A.mean():6.4f}"
                for ref in ("control_uniform", "critrd_uniform"):
                    if ap.get(ref) and ref != a:
                        d = A - np.array([ap[ref][t] for t in keep])
                        m, lo, hi = _boot(d)
                        sig = "*" if lo > 0 or hi < 0 else " "
                        s += f"  {m:+.4f} [{lo:+.4f}, {hi:+.4f}]{sig}      "
                        row[f"d_vs_{ref}"] = round(m, 4)
                        row[f"ci_vs_{ref}"] = f"[{lo:+.4f}, {hi:+.4f}]"
                    else:
                        s += " " * 36
            lines.append(s)
            rows_out.append(row)
    txt = "\n".join(lines)
    P(txt)
    os.makedirs(os.path.join(args.work, "results"), exist_ok=True)
    open(os.path.join(args.work, "results", f"table_{args.arch}.txt"), "w").write(txt + "\n")
    if rows_out:
        keys = sorted({k for r in rows_out for k in r}, key=lambda k: list(rows_out[0]).index(k) if k in rows_out[0] else 99)
        with open(os.path.join(args.work, "results", f"table_{args.arch}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows_out)
    P(f"\nsaved {args.work}/results/table_{args.arch}.txt and .csv  (* = 95% CI excludes 0; paired bootstrap 10k, seed 0)")


# ------------------------------------------------------------------------------------------------ invariants
def cmd_invariants(args):
    import torch
    from .codec_io import RoadConnectCodec
    from .criticality import importance_map
    from .data import read_rgb
    from .sideinfo import block_levels
    from .stepmod import delta_from_levels, f16, pad_to
    from .teacher import load_teacher
    from .train import load_codec
    from .pipeline import encoder_graph
    meta = _meta(args)
    q = args.qualities[0]
    m, _ = load_codec(codec_path(args, 3, q), args.device)
    codec = RoadConnectCodec(m, q, device=args.device)
    teacher = load_teacher(os.path.join(args.work, "models", "teacher_unet_r34.pt"), args.device)
    ids = meta["ids"]["validation"][:args.n]
    rng = np.random.default_rng(0)
    worst1, mono_ok, budget_ok, inv3_in, inv3_out, hist_diff = 0.0, True, True, [], [], []
    for tid in ids:
        img = read_rgb(args.data_root, tid)
        x, _ = pad_to(codec._to_tensor(img), 64)
        prep = codec.model.prepare(x)
        hw = prep["y"].shape[-2:]
        lv = rng.integers(0, 4, (x.shape[-2] // 64, x.shape[-1] // 64))
        d = delta_from_levels(torch.from_numpy(lv).to(args.device), f16(0.3), math.log(2), hw)
        yb, yh = codec.model.code_y(prep, d)
        yd = codec.model.decode_y(yb, prep["z_bytes"], prep["z_shape"], d)
        worst1 = max(worst1, (yh - yd).abs().max().item())
        sizes = [len(codec.model.code_y(prep, d * math.exp(s))[0]) for s in np.linspace(-2, 3, 8)]
        mono_ok &= all(a >= b for a, b in zip(sizes, sizes[1:]))
        prob, G, _ = encoder_graph(img, teacher, args.device)
        W = importance_map(G, prob.shape, road_mask=prob >= 0.5, scale=meta["S"], mode="criticality")
        st_u, iu = codec.encode(img, 0, W=None, fixed_s=0.0, return_recon=True)
        st_m, im_ = codec.encode(img, len(st_u), W=W, return_recon=True)
        budget_ok &= len(st_m) <= len(st_u)
        levels = block_levels(W, x.shape[-2:])
        marked = np.kron(levels >= 2, np.ones((64, 64), bool))[:img.shape[0], :img.shape[1]]
        if marked.any() and (~marked).any():
            se_u = ((iu["recon"].astype(float) - img) ** 2).mean(2)
            se_m = ((im_["recon"].astype(float) - img) ** 2).mean(2)
            inv3_in.append(se_m[marked].mean() < se_u[marked].mean())
            inv3_out.append(se_m[~marked].mean() > se_u[~marked].mean())
        hc = np.bincount(block_levels(W, x.shape[-2:]).ravel(), minlength=4)
        for mode in ("betweenness", "shuffled", "inverted"):
            Wm = importance_map(G, prob.shape, road_mask=prob >= 0.5, scale=meta["S"], mode=mode)
            hist_diff.append(int(np.abs(np.bincount(block_levels(Wm, x.shape[-2:]).ravel(), minlength=4) - hc).sum()))
    P(f"invariant 1  max |decoder - encoder latent| = {worst1:.2e}  ({'PASS' if worst1 < 1e-4 else 'FAIL'})")
    P(f"invariant 2  monotone in s: {mono_ok}; map stream within anchor budget: {budget_ok}")
    P(f"invariant 3  map lowers MSE where marked: {sum(inv3_in)}/{len(inv3_in)} tiles; "
      f"raises it elsewhere: {sum(inv3_out)}/{len(inv3_out)} tiles")
    P(f"invariant 7  level-histogram L1 difference vs criticality (betweenness/shuffled/inverted): "
      f"mean {np.mean(hist_diff):.2f} blocks, max {max(hist_diff) if hist_diff else 0}")


def main():
    ap = argparse.ArgumentParser(prog="critstep")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check-data", "prep", "train-teacher", "train-codec", "run-arms", "judge", "table", "invariants"):
        p = sub.add_parser(name)
        common(p)
        if name == "train-teacher":
            p.add_argument("--epochs", type=int, default=100)
        if name == "train-codec":
            p.add_argument("--alpha", type=float, required=True)
            p.add_argument("--steps", type=int, default=20000)
        if name in ("train-codec", "run-arms", "invariants"):
            p.add_argument("--qualities", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
        if name == "run-arms":
            p.add_argument("--arms", nargs="*", default=None)
            p.add_argument("--anchor_s", type=float, default=0.0, help="debug only; the spec anchor is s = 0")
        if name == "invariants":
            p.add_argument("--n", type=int, default=8)
        if name == "judge":
            p.add_argument("--code_dir", default=f"{HOME}/code")
            p.add_argument("--sam_dir", default=f"{HOME}/sam_road")
    args = ap.parse_args()
    {"check-data": cmd_check_data, "prep": cmd_prep, "train-teacher": cmd_train_teacher,
     "train-codec": cmd_train_codec, "run-arms": cmd_run_arms, "judge": cmd_judge, "table": cmd_table,
     "invariants": cmd_invariants}[args.cmd](args)


if __name__ == "__main__":
    main()
