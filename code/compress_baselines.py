"""
RoadConnect pilot, step 2: classical codec baselines at exact target bitrates.
For every tile and target BPP, pick the codec setting giving the LARGEST file that does
not exceed the budget, save the decoded image, and log exact bytes, BPP and PSNR.
Infeasible targets (codec can't get that small) are logged as feasible=0, never hidden.
Usage: python code/compress_baselines.py --city AOI_3_Paris --workers 6
"""
import argparse, csv, glob, io, os
from multiprocessing import Pool
import numpy as np
from PIL import Image

TARGETS = [0.05, 0.10, 0.15, 0.20]


def encode(img, codec, q):
    buf = io.BytesIO()
    if codec == "jpeg":
        img.save(buf, "JPEG", quality=int(q), subsampling=2, optimize=True)
    elif codec == "webp":
        img.save(buf, "WEBP", quality=int(q), method=6)
    elif codec == "jp2":
        img.save(buf, "JPEG2000", quality_mode="rates", quality_layers=[float(q)], irreversible=True)
    return buf.getvalue()


def fit_quality(img, codec, budget_bytes):
    if codec in ("jpeg", "webp"):
        lo, hi, best = 1, 95, None
        while lo <= hi:
            mid = (lo + hi) // 2
            data = encode(img, codec, mid)
            if len(data) <= budget_bytes:
                best, lo = (data, mid), mid + 1
            else:
                hi = mid - 1
        if best is None:
            return encode(img, codec, 1), 1, False
        return best[0], best[1], True
    w, h = img.size
    ratio = (w * h * 3) / budget_bytes
    for _ in range(30):
        data = encode(img, codec, ratio)
        if len(data) <= budget_bytes:
            return data, round(ratio, 2), True
        ratio *= 1.02
    return data, round(ratio, 2), False


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def job(args):
    png, out_root, codecs = args
    name = os.path.splitext(os.path.basename(png))[0]
    img = Image.open(png).convert("RGB")
    ref = np.asarray(img)
    h, w = ref.shape[:2]
    rows = []
    for codec in codecs:
        for t in TARGETS:
            budget = int(t * w * h / 8)
            data, setting, ok = fit_quality(img, codec, budget)
            dec = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
            d = os.path.join(out_root, codec, f"bpp{t:.2f}")
            os.makedirs(d, exist_ok=True)
            Image.fromarray(dec).save(os.path.join(d, name + ".png"))
            rows.append(dict(name=name, codec=codec, target_bpp=t, setting=setting,
                             bytes=len(data), bpp=round(len(data) * 8 / (w * h), 4),
                             feasible=int(ok), psnr=round(psnr(ref, dec), 2)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", default=os.path.expanduser("~/roadconnect/data/pilot"))
    ap.add_argument("--city", default="AOI_3_Paris")
    ap.add_argument("--codecs", default="jpeg,webp,jp2")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    src = os.path.join(args.pilot, args.city, "rgb8")
    out_root = os.path.join(args.pilot, args.city, "decoded")
    pngs = sorted(glob.glob(os.path.join(src, "*.png")))
    if args.limit:
        pngs = pngs[: args.limit]
    codecs = args.codecs.split(",")
    print(f"{len(pngs)} tiles x {len(codecs)} codecs x {len(TARGETS)} bitrates, {args.workers} workers")

    rows = []
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(job, [(p, out_root, codecs) for p in pngs]), 1):
            rows.extend(r)
            if i % 10 == 0 or i == len(pngs):
                print(f"  {i}/{len(pngs)} tiles")

    out_csv = os.path.join(args.pilot, args.city, "baselines.csv")
    with open(out_csv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    print(f"\n{'codec':6} {'target':>6} {'mean bpp':>9} {'PSNR':>6} {'feasible':>9}")
    for codec in codecs:
        for t in TARGETS:
            sel = [r for r in rows if r["codec"] == codec and r["target_bpp"] == t]
            print(f"{codec:6} {t:6.2f} {np.mean([r['bpp'] for r in sel]):9.4f} "
                  f"{np.mean([r['psnr'] for r in sel]):6.2f} "
                  f"{sum(r['feasible'] for r in sel):>5}/{len(sel)}")
    print(f"\nSaved {out_csv} and decoded images under {out_root}/<codec>/bpp<target>/")


if __name__ == "__main__":
    main()
