"""Paired difference vs a reference method, with 95% bootstrap CI (10,000 resamples of tiles, seed 0).
SpaceNet cities: per-tile APLS from apls.csv, test split only. MASS: per-tile clDice from mask.csv.
Usage: python code/paired_ci.py --ref rc_density --bpp 0.10
"""
import argparse, csv, os
import numpy as np

CITIES = ["AOI_2_Vegas", "AOI_3_Paris", "AOI_4_Shanghai", "AOI_5_Khartoum", "AOI_8_Mumbai", "MASS"]
METHODS = ["jp2", "mbt2018", "cheng2020-attn", "afp", "rc_density", "rc_disagreement", "qmap", "croi",
           "rc_uniform", "rc_route"]


def load(city, codec, bpp):
    for t in (f"{bpp:.2f}", f"{bpp:g}"):
        d = f"results/full/{city}/{codec}_bpp{t}"
        if os.path.isdir(d):
            break
    else:
        return None
    if city == "MASS":
        p, col = os.path.join(d, "mask.csv"), "cldice"
    else:
        p, col = os.path.join(d, "apls.csv"), "apls"
    if not os.path.exists(p):
        return None
    with open(p) as f:
        rows = list(csv.DictReader(f))
    if rows and col not in rows[0]:
        raise KeyError(f"{p}: no column '{col}', columns are {list(rows[0])}")
    if rows and "split" in rows[0] and any(r["split"] == "test" for r in rows):
        rows = [r for r in rows if r["split"] == "test"]
    return {r["name"]: float(r[col]) for r in rows if r[col] not in ("", "nan")}


def paired(a, b, rng, n_boot=10000):
    names = sorted(set(a) & set(b))
    d = np.array([a[n] - b[n] for n in names])
    if len(d) == 0:
        return None
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(n=len(d), delta=d.mean(), lo=lo, hi=hi, wins=int((d > 0).sum()), losses=int((d < 0).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="rc_density")
    ap.add_argument("--bpp", type=float, default=0.10)
    args = ap.parse_args()
    out_rows = []
    pooled = {m: ({}, {}) for m in METHODS}
    for city in CITIES:
        ref = load(city, args.ref, args.bpp)
        if ref is None:
            print(f"\n=== {city}: reference {args.ref} missing"); continue
        metric = "clDice" if city == "MASS" else "APLS"
        print(f"\n=== {city}  Δ{metric} vs {args.ref} at {args.bpp} bpp  (95% CI, paired bootstrap)")
        print(f"{'method':18}{'n':>5}{'Δ':>9}{'CI low':>9}{'CI high':>9}{'wins':>6}{'losses':>7}  significant?")
        for m in METHODS:
            if m == args.ref:
                continue
            a = load(city, m, args.bpp)
            if a is None:
                print(f"{m:18}  (missing)"); continue
            r = paired(a, ref, np.random.default_rng(0))
            sig = "yes, better" if r["lo"] > 0 else ("yes, worse" if r["hi"] < 0 else "no")
            print(f"{m:18}{r['n']:5d}{r['delta']:+9.4f}{r['lo']:+9.4f}{r['hi']:+9.4f}{r['wins']:6d}{r['losses']:7d}  {sig}")
            out_rows.append(dict(city=city, metric=metric, method=m, ref=args.ref, bpp=args.bpp, n=r["n"],
                                 delta=round(r["delta"], 4), ci_low=round(r["lo"], 4), ci_high=round(r["hi"], 4),
                                 wins=r["wins"], losses=r["losses"], significant=sig))
            if city.startswith("AOI_") and city != "AOI_8_Mumbai":
                pooled[m][0].update({f"{city}/{k}": v for k, v in a.items()})
                pooled[m][1].update({f"{city}/{k}": v for k, v in ref.items()})
    print(f"\n=== SpaceNet 3 pooled (4 cities, test tiles)  ΔAPLS vs {args.ref}")
    print(f"{'method':18}{'n':>5}{'Δ':>9}{'CI low':>9}{'CI high':>9}{'wins':>6}{'losses':>7}  significant?")
    for m in METHODS:
        if m == args.ref or not pooled[m][0]:
            continue
        r = paired(pooled[m][0], pooled[m][1], np.random.default_rng(0))
        sig = "yes, better" if r["lo"] > 0 else ("yes, worse" if r["hi"] < 0 else "no")
        print(f"{m:18}{r['n']:5d}{r['delta']:+9.4f}{r['lo']:+9.4f}{r['hi']:+9.4f}{r['wins']:6d}{r['losses']:7d}  {sig}")
        out_rows.append(dict(city="SN3_pooled", metric="APLS", method=m, ref=args.ref, bpp=args.bpp, n=r["n"],
                             delta=round(r["delta"], 4), ci_low=round(r["lo"], 4), ci_high=round(r["hi"], 4),
                             wins=r["wins"], losses=r["losses"], significant=sig))
    out = f"results/paired_ci_{args.ref}_bpp{args.bpp:.2f}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader(); w.writerows(out_rows)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
