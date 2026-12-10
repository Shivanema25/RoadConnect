"""
Leakage check for the colour map (colour_map_rngdet.npy).
The saved map was fitted on Paris TEST tiles (image pixels only, no road labels).
Here we refit the same affine map on Paris TRAIN tiles only and compare:
  - the coefficients (gains, bias)
  - the 8-bit images both maps produce on the 54 test+validation tiles of pilot2
If they match, the map is a property of the dataset's own preprocessing, not something tuned on test data.
CPU only, ~2-5 min.  Usage: python code/colour_leak_check.py
"""
import glob, json, os, re, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reproduce_prep import raw16, fit_affine, apply_affine
from rngdet_check import THEIRS, SAM

R = os.path.expanduser("~/roadconnect")
rng = np.random.default_rng(0)
split = json.load(open(os.path.join(SAM, "spacenet", "data_split.json")))
ids = lambda part: [int(n.rsplit("_", 1)[1]) for n in split[part] if n.startswith("AOI_3_Paris_")]

X, Y, used = [], [], 0
for k in ids("train"):
    p = os.path.join(THEIRS, f"AOI_3_Paris_{k}__rgb.png")
    try:
        raw = raw16(k)
    except IndexError:
        continue
    if not os.path.exists(p):
        continue
    theirs = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    small = cv2.resize(raw, (400, 400), interpolation=cv2.INTER_AREA)
    valid = np.flatnonzero(((theirs.sum(2) > 0) & (small.sum(2) > 0)).ravel())
    if len(valid) == 0:
        continue
    sel = rng.choice(valid, min(20000, len(valid)), replace=False)
    X.append(small.reshape(-1, 3)[sel]); Y.append(theirs.reshape(-1, 3)[sel].astype(np.float32))
    used += 1
print(f"Paris train tiles used for the refit: {used}")
M_train, r2 = fit_affine(np.concatenate(X), np.concatenate(Y))
M_saved = np.load(os.path.join(R, "colour_map_rngdet.npy"))
print(f"R^2 on train: {np.round(r2, 4).tolist()}")
print(f"gains  saved(test) {np.round(np.diag(M_saved[:3]), 4).tolist()}   refit(train) {np.round(np.diag(M_train[:3]), 4).tolist()}")
print(f"bias   saved(test) {np.round(M_saved[3], 2).tolist()}   refit(train) {np.round(M_train[3], 2).tolist()}")

diffs, big = [], []
for p in sorted(glob.glob(os.path.join(R, "data/pilot2/AOI_3_Paris/rgb8/*.png"))):
    k = int(re.search(r"(\d+)$", os.path.splitext(os.path.basename(p))[0]).group(1))
    raw = raw16(k)
    a = apply_affine(raw, M_saved).astype(np.int16)
    b = apply_affine(raw, M_train).astype(np.int16)
    d = np.abs(a - b)
    diffs.append(d.mean()); big.append((d > 1).mean())
print(f"54 eval tiles: mean |difference| {np.mean(diffs):.3f} grey levels, "
      f"pixels differing by >1 level: {100 * np.mean(big):.2f}%")
print("COLOUR_CHECK_DONE")
