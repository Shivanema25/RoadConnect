"""
Combine every city of every dataset into one long table plus one summary per dataset.

Reads data/full/<city>/{baselines.csv, decoded/<codec>/picks.csv} and results/full/<city>/<run>/{apls.csv, mask.csv}.
Datasets: AOI_2..AOI_5 = SpaceNet 3, AOI_7/AOI_8 = SpaceNet 5, MASS = Massachusetts.
Pooling is per tile (a city with more tiles weighs more). SpaceNet 3 APLS headline = test tiles only.
A codec x target is INFEASIBLE in a dataset if any tile anywhere could not fit the budget.
Writes results/full/all_runs.csv and results/full/summary_<dataset>.csv, prints the summaries.
Usage: python code/table_all2.py   (same as table_all.py, plus the routecodec runs rc_*)
"""
import csv, glob, os
from collections import defaultdict

import numpy as np

R = os.path.expanduser("~/roadconnect")
DATA, RES = os.path.join(R, "data", "full"), os.path.join(R, "results", "full")
ORDER = ["original", "jpeg", "webp", "jp2", "bmshj2018-hyperprior", "mbt2018-mean", "mbt2018", "cheng2020-attn", "afp",
         "rc_uniform", "rc_density", "rc_disagreement", "rc_route"]


def dataset_of(city):
    return "SN3" if city[:5] in ("AOI_2", "AOI_3", "AOI_4", "AOI_5") else "SN5" if city[:5] in ("AOI_7", "AOI_8") else "MASS"


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def read(p):
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


tiles = defaultdict(list)  # (dataset, codec, target) -> per-tile dicts
long_rows = []
for cdir in sorted(glob.glob(os.path.join(RES, "*"))):
    if not os.path.isdir(cdir):
        continue
    city = os.path.basename(cdir)
    ds = dataset_of(city)
    rate = {}
    for p in [os.path.join(DATA, city, "baselines.csv")] + glob.glob(os.path.join(DATA, city, "decoded", "*", "picks.csv")):
        for r in read(p):
            rate[(r["codec"], round(f(r["target_bpp"]), 2), r["name"])] = r
    for run in sorted(os.listdir(cdir)):
        if not os.path.isdir(os.path.join(cdir, run)):
            continue
        ap = {r["name"]: r for r in read(os.path.join(cdir, run, "apls.csv"))}
        mk = {r["name"]: r for r in read(os.path.join(cdir, run, "mask.csv"))}
        if not ap and not mk:
            continue
        codec, t = ("original", None) if run == "original" else (run.rsplit("_bpp", 1)[0], round(float(run.rsplit("_bpp", 1)[1]), 2))
        names = sorted(set(ap) | set(mk))
        per = []
        for n in names:
            rr = rate.get((codec, t, n), {})
            a, m = ap.get(n, {}), mk.get(n, {})
            per.append(dict(name=n, split=a.get("split", "test" if ds != "SN3" else "unknown"),
                            bpp=f(rr.get("bpp")) if rr else (24.0 if codec == "original" else float("nan")),
                            psnr=f(rr.get("psnr")), feasible=int(rr.get("feasible", 1)) if rr else 1,
                            apls=f(a.get("apls")), broken=f(a.get("broken")), shortcut=f(a.get("shortcut")),
                            iou=f(m.get("iou")), rel_f1=f(m.get("rel_f1")), cldice=f(m.get("cldice"))))
        tiles[(ds, codec, t)].extend(per)
        mean = lambda k, sel=per: round(float(np.nanmean([x[k] for x in sel])), 4) if sel and not np.all(np.isnan([x[k] for x in sel])) else ""
        test = [x for x in per if x["split"] == "test"]
        long_rows.append(dict(dataset=ds, city=city, codec=codec, target=t if t is not None else "-", n=len(per),
                              feasible=f"{sum(x['feasible'] for x in per)}/{len(per)}", bpp=mean("bpp"), psnr=mean("psnr"),
                              apls_all=mean("apls"), apls_test=mean("apls", test), broken=mean("broken"),
                              shortcut=mean("shortcut"), iou=mean("iou"), rel_f1=mean("rel_f1"), cldice=mean("cldice")))

key = lambda r: (r["dataset"], r["city"], ORDER.index(r["codec"]) if r["codec"] in ORDER else 99, str(r["target"]))
long_rows.sort(key=key)
with open(os.path.join(RES, "all_runs.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(long_rows[0].keys())); w.writeheader(); w.writerows(long_rows)

for ds in ("SN3", "SN5", "MASS"):
    rows = []
    for (d, codec, t), per in tiles.items():
        if d != ds:
            continue
        head = [x for x in per if x["split"] == "test"] if ds == "SN3" else per
        m = lambda k, sel: round(float(np.nanmean([x[k] for x in sel])), 3) if sel and not np.all(np.isnan([x[k] for x in sel])) else ""
        feas = sum(x["feasible"] for x in per)
        rows.append(dict(codec=codec, target=t if t is not None else "-", tiles=len(per),
                         bpp=m("bpp", per), psnr=m("psnr", per), feasible=f"{feas}/{len(per)}",
                         status="ok" if feas == len(per) else "INFEASIBLE",
                         apls=m("apls", head), broken=m("broken", head), shortcut=m("shortcut", head),
                         iou=m("iou", per), rel_f1=m("rel_f1", per), cldice=m("cldice", per)))
    if not rows:
        continue
    rows.sort(key=lambda r: (ORDER.index(r["codec"]) if r["codec"] in ORDER else 99, str(r["target"])))
    with open(os.path.join(RES, f"summary_{ds}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    cities = sorted({r["city"] for r in long_rows if r["dataset"] == ds})
    label = "APLS(test)" if ds == "SN3" else "APLS"
    print(f"\n=== {ds}: {', '.join(cities)}")
    print(f"{'codec':22}{'target':>7}{'tiles':>6}{'bpp':>8}{'PSNR':>7}{'feas':>9}{label:>11}{'broken':>8}{'IoU':>7}{'relF1':>7}{'clDice':>8}  status")
    for r in rows:
        print(f"{r['codec']:22}{str(r['target']):>7}{r['tiles']:>6}{str(r['bpp']):>8}{str(r['psnr']):>7}{r['feasible']:>9}"
              f"{str(r['apls']):>11}{str(r['broken']):>8}{str(r['iou']):>7}{str(r['rel_f1']):>7}{str(r['cldice']):>8}  {r['status']}")
print(f"\nSaved {RES}/all_runs.csv and summary_<dataset>.csv")
