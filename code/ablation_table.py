"""Ablation tables for the route-guided codec (SpaceNet 3, test tiles, 0.10 bpp by default).
Incremental: uniform -> +M1 -> +M2(+M5) -> +M3 -> +M4 (= full). Leave-one-out: full minus each module.
Δ = paired per-tile APLS difference, 95% bootstrap CI (10,000 resamples, seed 0), same as paired_ci.py.
Usage: python code/ablation_table.py --bpp 0.10
"""
import argparse, csv, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paired_ci import load, paired  # noqa: E402

CITIES = ["AOI_2_Vegas", "AOI_3_Paris", "AOI_4_Shanghai", "AOI_5_Khartoum"]
INCREMENTAL = [("I0", "Uniform JPEG 2000 (no modules)", "rc_uniform"),
               ("I1", "+ M1 damage-guided packets", "rc_disagreement"),
               ("I2", "+ M2 route scoring (with M5 re-scoring)", "rc_abl_nocost_nopair"),
               ("I3", "+ M3 cost awareness (gain per byte)", "rc_abl_nopair"),
               ("I4", "+ M4 pair lookahead (= full model)", "rc_route")]
LOO = [("Full", "Full model (M1-M5)", "rc_route"),
       ("-M1", "without M1 damage shortlist (density instead)", "rc_abl_densitylist"),
       ("-M2", "without M2 route scoring (= damage priority only)", "rc_disagreement"),
       ("-M3", "without M3 cost awareness", "rc_abl_nocost"),
       ("-M4", "without M4 pair lookahead", "rc_abl_nopair"),
       ("-M5", "without M5 re-scoring", "rc_abl_static")]


def pooled(codec, bpp):
    out = {}
    for c in CITIES:
        d = load(c, codec, bpp)
        if d is None:
            return None
        out.update({f"{c}/{k}": v for k, v in d.items()})
    return out


def report_stats(codec, bpp):
    """mean packets, % tiles where plain JPEG 2000 won (fallback), mean encode seconds, over all SN3 tiles."""
    pol = codec[3:]
    rows = []
    for c in CITIES:
        for f in (f"data/full/{c}/streams/rc_report_bpp{bpp:.2f}.csv",
                  f"data/full/{c}/streams/rc_ablation_report_bpp{bpp:.2f}.csv"):
            if os.path.exists(f):
                rows += [r for r in csv.DictReader(open(f)) if r["policy"] == pol and r["reason"] != "INFEASIBLE"]
    if not rows:
        return "", "", ""
    pk = np.mean([int(r["packets"]) for r in rows])
    fb = 100 * np.mean([r["reason"] == "uniform_won" for r in rows])
    sec = np.mean([float(r["seconds"]) for r in rows])
    return f"{pk:.2f}", f"{fb:.0f}%", f"{sec:.1f}"


def fmt(r):
    if r is None:
        return "–"
    star = "*" if (r["lo"] > 0 or r["hi"] < 0) else ""
    return f"{r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]{star}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bpp", type=float, default=0.10)
    a = ap.parse_args()
    rows_out = []
    data = {code: pooled(code, a.bpp) for _, _, code in INCREMENTAL + LOO}
    missing = [c for c, d in data.items() if d is None]
    if missing:
        print("missing runs:", sorted(set(missing)))

    print(f"\n=== Incremental ablation, SpaceNet 3 (4 cities, test tiles), {a.bpp:.2f} bpp")
    print(f"{'step':4} {'variant':42}{'APLS':>7}  {'Δ vs previous step [95% CI]':32}{'Δ vs uniform [95% CI]':32}{'pkts':>6}{'fallback':>9}{'s/tile':>7}")
    prev = None
    for sid, label, code in INCREMENTAL:
        d = data[code]
        if d is None:
            print(f"{sid:4} {label:42}  (missing)"); prev = None; continue
        dp = paired(d, data[prev], np.random.default_rng(0)) if prev and data.get(prev) else None
        du = paired(d, data["rc_uniform"], np.random.default_rng(0)) if code != "rc_uniform" and data["rc_uniform"] else None
        pk, fb, sec = report_stats(code, a.bpp)
        print(f"{sid:4} {label:42}{np.mean(list(d.values())):7.3f}  {fmt(dp):32}{fmt(du):32}{pk:>6}{fb:>9}{sec:>7}")
        rows_out.append(dict(table="incremental", step=sid, variant=label, codec=code, apls=round(np.mean(list(d.values())), 4),
                             delta_prev=fmt(dp), delta_uniform=fmt(du), packets=pk, fallback=fb, seconds=sec))
        prev = code

    print(f"\n=== Leave-one-out ablation, SpaceNet 3 (4 cities, test tiles), {a.bpp:.2f} bpp")
    print(f"{'id':4} {'variant':50}{'APLS':>7}  {'Δ vs full [95% CI]':32}{'pkts':>6}{'fallback':>9}{'s/tile':>7}")
    full = data["rc_route"]
    for sid, label, code in LOO:
        d = data[code]
        if d is None:
            print(f"{sid:4} {label:50}  (missing)"); continue
        df = paired(d, full, np.random.default_rng(0)) if code != "rc_route" and full else None
        pk, fb, sec = report_stats(code, a.bpp)
        print(f"{sid:4} {label:50}{np.mean(list(d.values())):7.3f}  {fmt(df):32}{pk:>6}{fb:>9}{sec:>7}")
        rows_out.append(dict(table="leave_one_out", step=sid, variant=label, codec=code, apls=round(np.mean(list(d.values())), 4),
                             delta_prev=fmt(df), delta_uniform="", packets=pk, fallback=fb, seconds=sec))
    print("\n* = 95% CI excludes 0 (real difference). fallback = % tiles where plain JPEG 2000 was sent.")
    out = f"results/ablation_bpp{a.bpp:.2f}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader(); w.writerows(rows_out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
