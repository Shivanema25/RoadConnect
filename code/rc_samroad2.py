"""
RoadConnect: run the route-guided codec (package `routecodec`) and its built-in
road-aware baselines on a folder of tiles, with frozen SAM-Road as the road model
inside the ENCODER.

Policies (all JPEG 2000, same container, same byte rule):
  uniform       full-budget JPEG 2000, no road model used for bytes
  density       baseline 5: "Uniform road ROI" - enhance tiles with the most predicted road
  disagreement  baseline 6: enhance tiles where source and coarse road maps disagree most
  route         novel model: greedy route-proxy gain per byte, pair lookahead

No ground truth is read here. The road mask comes from SAM-Road on the ORIGINAL image
(encoder side). The decoder (routecodec.decode) uses no model.

Outputs, per policy p (folder layout matches judge2.sh):
  <base>/decoded/rc_<p>/bpp<t>/<name>.png   decoded image
  <base>/streams/rc_<p>/bpp<t>/<name>.rcp   the actual coded stream (bpp is measured on it)
  <base>/streams/rc_report_bpp<t>.csv        one row per tile x policy

Usage:
  python code/rc_samroad2.py --base data/full/AOI_3_Paris --bpp 0.10 --limit 3     # speed check
  python code/rc_samroad2.py --base data/full/AOI_3_Paris --bpp 0.10               # full run
  python code/rc_samroad2.py --base data/full/MASS --bpp 0.10 --sam_size 0         # 1 m/px data
Also writes <base>/decoded/rc_<p>/picks.csv (codec, target_bpp, name, bpp, psnr, feasible) for table_all2.py.
Resumable: tiles already in the report are skipped.
"""
import argparse, csv, glob, json, os, sys, time

import cv2
import numpy as np
import torch


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


class SamRoadPredictor:
    """routecodec predictor: HWC uint8 RGB -> HxW road probability in [0, 1].

    Same preprocessing as our judge (run_samroad2.py): resize to sam_size with INTER_AREA,
    SAM-Road patch inference (16x16 patches of 256 px), average road scores over overlaps,
    then resize the probability map back to the input size.
    """

    def __init__(self, sam_dir, config_name, ckpt, device="cuda", sam_size=400, chunk=256):
        sam_dir = os.path.abspath(os.path.expanduser(sam_dir))
        cwd = os.getcwd()
        os.chdir(sam_dir)                      # SAM-Road uses relative paths
        sys.path.insert(0, sam_dir)
        argv, sys.argv = sys.argv, [sys.argv[0], "--device", device]
        from utils import load_config         # noqa: E402 (SAM-Road repo)
        from model import SAMRoad
        from dataset import get_patch_info_one_img
        sys.argv = argv
        self.config = load_config(os.path.join("config", config_name))
        net = SAMRoad(self.config)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["state_dict"], strict=True)
        os.chdir(cwd)
        self.net = net.eval().to(device)
        self.device = device
        self.sam_size = sam_size
        self.chunk = chunk
        self.get_patch_info = get_patch_info_one_img

    @torch.no_grad()
    def _road(self, smalls):
        """smalls: list of SxSx3 uint8 -> list of SxS float32 road probability."""
        c = self.config
        S = smalls[0].shape[0]
        info = self.get_patch_info(0, S, c.SAMPLE_MARGIN, c.PATCH_SIZE, c.INFER_PATCHES_PER_EDGE)
        P = c.PATCH_SIZE
        patches = [torch.from_numpy(np.ascontiguousarray(im[y0:y1, x0:x1])).float()
                   for im in smalls for _, (x0, y0), (x1, y1) in info]
        scores = []
        for s in range(0, len(patches), self.chunk):
            batch = torch.stack(patches[s:s + self.chunk]).to(self.device)
            m, _ = self.net.infer_masks_and_img_features(batch)
            scores.append(m[..., 1].float())
        scores = torch.cat(scores)            # [n_img * n_patch, P, P]
        out = []
        for k in range(len(smalls)):
            fused = torch.zeros((S, S), device=self.device)
            count = torch.zeros((S, S), device=self.device)
            for j, (_, (x0, y0), (x1, y1)) in enumerate(info):
                fused[y0:y1, x0:x1] += scores[k * len(info) + j]
                count[y0:y1, x0:x1] += 1
            out.append((fused / count).cpu().numpy())
        return out

    def predict_batch(self, images):
        imgs = images.cpu().numpy() if torch.is_tensor(images) else np.asarray(images)
        H, W = imgs.shape[1:3]
        if H != W:
            raise ValueError("SAM-Road patching here assumes square tiles")
        S = self.sam_size or H
        smalls = [cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA) if S != H else im for im in imgs]
        probs = self._road(smalls)
        full = [cv2.resize(p, (W, H), interpolation=cv2.INTER_LINEAR) if S != H else p for p in probs]
        return np.clip(np.stack(full), 0.0, 1.0).astype(np.float32)

    def __call__(self, image):
        return self.predict_batch(np.asarray(image)[None])[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="data folder with rgb8/ (e.g. data/full/AOI_3_Paris)")
    ap.add_argument("--bpp", type=float, default=0.10)
    ap.add_argument("--policies", default="uniform,density,disagreement,route")
    ap.add_argument("--limit", type=int, default=0, help="only the first N tiles (speed check)")
    ap.add_argument("--sam_dir", default="~/roadconnect/sam_road")
    ap.add_argument("--config", default="toponet_vitb_256_spacenet.yaml")
    ap.add_argument("--ckpt", default="ckpts/spacenet_vitb_256_e10.ckpt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sam_size", type=int, default=400, help="400 for SpaceNet 0.3 m/px, 0 = native")
    # routecodec search settings (package defaults)
    ap.add_argument("--tile_size", type=int, default=128)
    ap.add_argument("--packet_ratio", type=float, default=10.0)
    ap.add_argument("--max_candidates", type=int, default=12)
    ap.add_argument("--base_fractions", default="0.55,0.75")
    ap.add_argument("--batch_size", type=int, default=8)
    args = ap.parse_args()

    from routecodec.codec import encode, decode, BudgetError
    from routecodec.road import RoadScorer

    base = os.path.abspath(os.path.expanduser(args.base))
    pngs = sorted(glob.glob(os.path.join(base, "rgb8", "*.png")))
    if args.limit:
        pngs = pngs[:args.limit]
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    tag = f"bpp{args.bpp:.2f}"
    fractions = tuple(float(f) for f in args.base_fractions.split(","))

    pred = SamRoadPredictor(args.sam_dir, args.config, args.ckpt, args.device, args.sam_size)
    print(f"{len(pngs)} tiles, policies {policies}, target {args.bpp} bpp", flush=True)

    rep_path = os.path.join(base, "streams", f"rc_report_{tag}.csv")
    os.makedirs(os.path.dirname(rep_path), exist_ok=True)
    fields = ["name", "policy", "target_bpp", "bpp", "bytes", "budget_bytes", "packets",
              "base_fraction", "reason", "proxy_score", "uniform_proxy", "source_scorable",
              "score_evals", "psnr", "seconds"]
    done = set()
    if os.path.exists(rep_path):
        with open(rep_path) as f:
            done = {(r["name"], r["policy"]) for r in csv.DictReader(f)}
    new_file = not os.path.exists(rep_path)
    rep = open(rep_path, "a", newline="")
    w = csv.DictWriter(rep, fieldnames=fields)
    if new_file:
        w.writeheader()

    t_all = time.time()
    for i, p in enumerate(pngs, 1):
        name = os.path.splitext(os.path.basename(p))[0]
        todo = [q for q in policies if (name, q) not in done]
        if not todo:
            continue
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        scorer = RoadScorer(img, pred)          # SAM-Road on the ORIGINAL only (encoder side)
        for q in todo:
            t0 = time.time()
            try:
                stream, r = encode(
                    img, args.bpp, scorer.score, scorer.guide, tile_size=args.tile_size,
                    base_fractions=fractions, packet_ratio=args.packet_ratio,
                    max_candidates=args.max_candidates, policy=q, seed=0, device="cpu",
                    score_batch=scorer.score_batch, batch_size=args.batch_size,
                    source_scorable=scorer.source_scorable,
                    source_probability=scorer.source_probability)
            except BudgetError as e:
                print(f"  INFEASIBLE {name} {q}: {e}", flush=True)
                w.writerow(dict(name=name, policy=q, target_bpp=args.bpp, reason="INFEASIBLE"))
                rep.flush()
                continue
            except Exception as e:  # one bad tile must not stop the overnight queue
                print(f"  ERROR {name} {q}: {type(e).__name__}: {e}", flush=True)
                continue
            dec = decode(stream)                # decoder uses no model
            assert dec.shape == img.shape
            bpp = len(stream) * 8 / (H * W)
            assert bpp <= args.bpp + 1e-9, (name, q, bpp)
            for sub in ("streams", "decoded"):
                os.makedirs(os.path.join(base, sub, f"rc_{q}", tag), exist_ok=True)
            with open(os.path.join(base, "streams", f"rc_{q}", tag, name + ".rcp"), "wb") as f:
                f.write(stream)
            cv2.imwrite(os.path.join(base, "decoded", f"rc_{q}", tag, name + ".png"),
                        cv2.cvtColor(dec, cv2.COLOR_RGB2BGR))
            w.writerow(dict(name=name, policy=q, target_bpp=args.bpp, bpp=round(bpp, 5),
                            bytes=len(stream), budget_bytes=r["budget_bytes"], packets=r["packet_count"],
                            base_fraction=r["base_fraction"], reason=r["reason"],
                            proxy_score=r["score"], uniform_proxy=r["uniform_score"],
                            source_scorable=scorer.source_scorable,
                            score_evals=r["task_score_evaluations"], psnr=round(psnr(img, dec), 3),
                            seconds=round(time.time() - t0, 1)))
            rep.flush()
        el = time.time() - t_all
        print(f"  {i}/{len(pngs)} {name}  ({el / i:.1f} s/tile so far)", flush=True)
    rep.close()

    # picks.csv per policy (same columns as the other baselines' picks.csv)
    with open(rep_path) as f:
        rows = list(csv.DictReader(f))
    for q in policies:
        sel = [r for r in rows if r["policy"] == q]
        if not sel:
            continue
        pk = os.path.join(base, "decoded", f"rc_{q}", "picks.csv")
        old = []
        if os.path.exists(pk):
            with open(pk) as f:
                old = [r for r in csv.DictReader(f) if abs(float(r["target_bpp"]) - args.bpp) > 1e-9]
        with open(pk, "w", newline="") as f:
            pw = csv.DictWriter(f, fieldnames=["codec", "target_bpp", "name", "bpp", "psnr", "feasible"])
            pw.writeheader()
            pw.writerows(old)
            for r in sel:
                ok = r["reason"] != "INFEASIBLE"
                pw.writerow(dict(codec=f"rc_{q}", target_bpp=args.bpp, name=r["name"],
                                 bpp=r["bpp"] if ok else "", psnr=r["psnr"] if ok else "", feasible=int(ok)))

    # short summary
    rows = [r for r in rows if r["reason"] != "INFEASIBLE"]
    print(f"\nreport: {rep_path}")
    print(f"{'policy':14}{'tiles':>6}{'mean bpp':>10}{'mean pkts':>10}{'mean proxy':>11}{'s/tile':>8}")
    for q in policies:
        s = [r for r in rows if r["policy"] == q]
        if not s:
            continue
        prox = [float(r["proxy_score"]) for r in s if r["proxy_score"] not in ("", "None")]
        print(f"{q:14}{len(s):6d}{np.mean([float(r['bpp']) for r in s]):10.4f}"
              f"{np.mean([int(r['packets']) for r in s]):10.2f}"
              f"{(np.mean(prox) if prox else float('nan')):11.4f}"
              f"{np.mean([float(r['seconds']) for r in s]):8.1f}")
    print("RC_DONE")


if __name__ == "__main__":
    main()
