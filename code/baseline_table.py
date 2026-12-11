"""
One table for all baselines: rate (bpp, PSNR, feasible) + SAM-Road graph quality (APLS, broken, shortcut).

Reads
  results/baselines/<run>/apls.csv                    (run = original | <codec>_bpp<target>)
  data/pilot2/AOI_3_Paris/baselines.csv               (jpeg / webp / jp2, from compress_baselines.py)
  data/pilot2/AOI_3_Paris/decoded/<codec>/picks.csv   (afp + CompressAI models)
Writes results/baselines/table.csv and prints it.
A codec/target pair is INFEASIBLE if any tile could not fit the budget (feasible < n tiles);
its row is still printed so you can see by how much, but it must not be compared as a valid point.
"""
import argparse, csv, glob, os
from collections import defaultdict

import numpy as np

R = os.path.expanduser("~/roadconnect")
_ap = argparse.ArgumentParser()
_ap.add_argument("--base", default="data/pilot2/AOI_3_Paris", help="dataset folder with baselines.csv and decoded/")
_ap.add_argument("--res", default="results/baselines", help="folder with <run>/apls.csv")
_a = _ap.parse_args()
BASE = os.path.join(R, _a.base) if not os.path.isabs(_a.base) else _a.base
RES = os.path.join(R, _a.res) if not os.path.isabs(_a.res) else _a.res


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


rate = defaultdict(list)  # (codec, target) -> rows
for p in [os.path.join(BASE, "baselines.csv")] + glob.glob(os.path.join(BASE, "decoded/*/picks.csv")):
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            rate[(r["codec"], round(f(r["target_bpp"]), 2))].append(r)

rows = []
for run in sorted(os.listdir(RES)):
    p = os.path.join(RES, run, "apls.csv")
    if not os.path.exists(p):
        continue
    a = list(csv.DictReader(open(p)))
    if run == "original":
        codec, t, rr = "original", None, []
    else:
        codec, t = run.rsplit("_bpp", 1)
        t = round(float(t), 2)
        rr = rate.get((codec, t), [])

    def m(key, split=None):
        v = [f(r[key]) for r in a if split is None or r.get("split") == split]
        return round(float(np.nanmean(v)), 3) if v else float("nan")

    feas = sum(int(r["feasible"]) for r in rr) if rr else None
    rows.append(dict(
        codec=codec, target_bpp=t if t is not None else "-",
        mean_bpp=round(np.mean([f(r["bpp"]) for r in rr]), 4) if rr else 24.0,
        psnr=round(np.mean([f(r["psnr"]) for r in rr]), 2) if rr else "-",
        feasible=f"{feas}/{len(rr)}" if rr else "-",
        status="ok" if (not rr or feas == len(rr)) else "INFEASIBLE",
        apls_all=m("apls"), apls_test=m("apls", "test"), apls_val=m("apls", "validation"),
        broken=m("broken"), shortcut=m("shortcut"), n_tiles=len(a)))

order = {c: i for i, c in enumerate(["original", "jpeg", "webp", "jp2", "bmshj2018-hyperprior",
                                     "mbt2018-mean", "mbt2018", "cheng2020-attn", "afp"])}
rows.sort(key=lambda r: (order.get(r["codec"], 99), str(r["target_bpp"])))
with open(os.path.join(RES, "table.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

hdr = f"{'codec':22} {'target':>6} {'bpp':>7} {'PSNR':>6} {'feas':>6} {'APLS':>6} {'test':>6} {'val':>6} {'broken':>7} {'short':>6}  status"
print(hdr)
print("-" * len(hdr))
for r in rows:
    print(f"{r['codec']:22} {str(r['target_bpp']):>6} {r['mean_bpp']:>7} {str(r['psnr']):>6} {r['feasible']:>6} "
          f"{r['apls_all']:>6} {r['apls_test']:>6} {r['apls_val']:>6} {r['broken']:>7} {r['shortcut']:>6}  {r['status']}")
print(f"\nSaved {RES}/table.csv")
