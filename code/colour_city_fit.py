"""
Per-city colour map, fitted on TRAIN tiles only (no test pixels, no labels).
For each SpaceNet 3 city: fit the affine map raw16 -> SAM-Road's own 8-bit images (RNGDet++ 1 m PNGs),
save colour_maps/<city>.npy, and compare with the Paris map used in the pilot.
Usage: OMP_NUM_THREADS=4 python code/colour_city_fit.py [--cities AOI_2_Vegas,AOI_4_Shanghai,...]
"""
import argparse, glob, json, os

import cv2
import numpy as np
import tifffile

R = os.path.expanduser("~/roadconnect")
THEIRS = os.path.join(R, "sam_road", "rngdet_tmp", "RGB_1.0_meter")


def raw16(city, k):
    p = glob.glob(os.path.join(R, "data", "sn3", city, "PS-RGB", f"*_img{k}.tif"))
    return tifffile.imread(p[0]).astype(np.float32) if p else None


def fit_affine(X, Y):
    Xa = np.hstack([X, np.ones((len(X), 1), np.float32)])
    M, *_ = np.linalg.lstsq(Xa, Y, rcond=None)
    pred = Xa @ M
    r2 = 1 - ((Y - pred) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    return M, r2


def apply(img16, M):
    h, w, _ = img16.shape
    out = np.hstack([img16.reshape(-1, 3), np.ones((h * w, 1), np.float32)]) @ M
    out = np.clip(np.round(out), 0, 255).astype(np.uint8).reshape(h, w, 3)
    out[img16.sum(2) == 0] = 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", default="AOI_2_Vegas,AOI_3_Paris,AOI_4_Shanghai,AOI_5_Khartoum")
    ap.add_argument("--max_train", type=int, default=80)
    ap.add_argument("--max_test", type=int, default=20)
    args = ap.parse_args()
    split = json.load(open(os.path.join(R, "sam_road", "spacenet", "data_split.json")))
    M_paris = np.load(os.path.join(R, "colour_map_rngdet.npy"))
    os.makedirs(os.path.join(R, "colour_maps"), exist_ok=True)
    rng = np.random.default_rng(0)

    for city in args.cities.split(","):
        ids = lambda part: [int(n.rsplit("_", 1)[1]) for n in split[part] if n.startswith(city + "_")]
        train = ids("train")
        rng.shuffle(train)
        X, Y, used = [], [], 0
        for k in train:
            if used >= args.max_train:
                break
            p = os.path.join(THEIRS, f"{city}_{k}__rgb.png")
            raw = raw16(city, k)
            if raw is None or not os.path.exists(p):
                continue
            theirs = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            small = cv2.resize(raw, (theirs.shape[1], theirs.shape[0]), interpolation=cv2.INTER_AREA)
            valid = np.flatnonzero(((theirs.sum(2) > 0) & (small.sum(2) > 0)).ravel())
            if len(valid) == 0:
                continue
            sel = rng.choice(valid, min(20000, len(valid)), replace=False)
            X.append(small.reshape(-1, 3)[sel]); Y.append(theirs.reshape(-1, 3)[sel].astype(np.float32))
            used += 1
        if not X:
            print(f"{city}: NO train tiles with reference images -> cannot fit"); continue
        M, r2 = fit_affine(np.concatenate(X), np.concatenate(Y))
        np.save(os.path.join(R, "colour_maps", f"{city}.npy"), M)
        diffs = []
        for k in ids("test")[: args.max_test]:
            raw = raw16(city, k)
            if raw is not None:
                diffs.append(np.abs(apply(raw, M).astype(np.int16) - apply(raw, M_paris).astype(np.int16)).mean())
        print(f"{city}: {used} train tiles  R^2 {np.round(r2, 3).tolist()}  gains {np.round(np.diag(M[:3]), 4).tolist()}"
              f"  bias {np.round(M[3], 1).tolist()}  | vs Paris map on test: mean diff {np.mean(diffs):.2f} grey levels")
    print("Saved colour_maps/<city>.npy (train-only fits)")
    print("COLOUR_FIT_DONE")


if __name__ == "__main__":
    main()
