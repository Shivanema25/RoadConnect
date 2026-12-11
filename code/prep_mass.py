"""
Massachusetts Roads (Mnih 2013), official test split (49 tiles, 1500x1500, 1.0 m/px, 8-bit RGB, binary road masks)
-> data/full/MASS/{rgb8, mask_gt, overlay, manifest.csv, summary.csv}.

Colour: per-channel gains so the mean colour matches SAM-Road's SN3 training images (same rule as SN5),
fitted on Massachusetts TRAIN tiles only. Pure-white pixels are the dataset's no-data border -> set to black,
as in SpaceNet. SAM-Road runs at native size (already ~1 m/px), so judge with SAM_SIZE=0 GSD=1.0.
Usage: python code/prep_mass.py
"""
import csv, glob, json, os

import cv2
import numpy as np
import tifffile

R = os.path.expanduser("~/roadconnect")
M_DIR = os.path.join(R, "data", "massroads", "tiff")
OUT = os.path.join(R, "data", "full", "MASS")


def read_rgb(p):
    a = tifffile.imread(p)
    if a.ndim == 3 and a.shape[0] == 3:
        a = np.moveaxis(a, 0, -1)
    return a[..., :3].astype(np.uint8)


def valid(a):
    return ~np.all(a >= 250, axis=2) & (a.sum(2) > 0)


def main():
    maps = sorted(glob.glob(os.path.join(R, "colour_maps", "AOI_[2-5]_*.npy")))
    split = json.load(open(os.path.join(R, "sam_road", "spacenet", "data_split.json")))
    sn3 = []
    for m in maps:
        city = os.path.basename(m)[:-4]
        M = np.load(m)
        for k in [int(n.rsplit("_", 1)[1]) for n in split["train"] if n.startswith(city + "_")][:10]:
            p = glob.glob(os.path.join(R, "data", "sn3", city, "PS-RGB", f"*_img{k}.tif"))
            if p:
                raw = tifffile.imread(p[0])[::4, ::4].astype(np.float32)
                img = np.clip(np.hstack([raw.reshape(-1, 3), np.ones((raw.shape[0] * raw.shape[1], 1), np.float32)]) @ M, 0, 255)
                img = img.reshape(raw.shape)
                sn3.append(img[raw.sum(2) > 0])
    target = np.concatenate(sn3).mean(0)

    train = sorted(glob.glob(os.path.join(M_DIR, "train", "*.tif*")))
    rng = np.random.default_rng(0)
    px = []
    for p in rng.choice(train, min(40, len(train)), replace=False):
        a = read_rgb(p)[::4, ::4]
        px.append(a[valid(a)].astype(np.float64))
    raw_mean = np.concatenate(px).mean(0)
    gain = target / raw_mean
    print(f"SN3 train mean RGB {np.round(target, 1).tolist()}  Mass train mean {np.round(raw_mean, 1).tolist()}"
          f"  -> gains {np.round(gain, 4).tolist()}")
    os.makedirs(os.path.join(R, "colour_maps"), exist_ok=True)
    M = np.zeros((4, 3), np.float32); M[[0, 1, 2], [0, 1, 2]] = gain
    np.save(os.path.join(R, "colour_maps", "MASS.npy"), M)

    for sub in ("rgb8", "mask_gt", "overlay"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    rows = []
    for p in sorted(glob.glob(os.path.join(M_DIR, "test", "*.tif*"))):
        stem = os.path.basename(p).split(".")[0]
        lab = glob.glob(os.path.join(M_DIR, "test_labels", stem + ".tif*"))
        if not lab:
            print("no label for", stem); continue
        a = read_rgb(p)
        v = valid(a)
        img = np.clip(np.round(a.astype(np.float32) * gain), 0, 255).astype(np.uint8)
        img[~v] = 0
        m = tifffile.imread(lab[0])
        m = (m[..., 0] if m.ndim == 3 else m) > 0
        name = f"img{len(rows):03d}_{stem}"
        cv2.imwrite(os.path.join(OUT, "rgb8", name + ".png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(OUT, "mask_gt", name + ".png"), (m * 255).astype(np.uint8))
        if len(rows) < 5:
            ov = cv2.cvtColor(np.clip(img.astype(np.int32) * 3, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            ov[m] = (0, 0, 255)
            cv2.imwrite(os.path.join(OUT, "overlay", name + ".jpg"), ov)
        rows.append(dict(name=name, split="test", size=f"{a.shape[1]}x{a.shape[0]}", road_frac=round(float(m.mean()), 4),
                         nodata=round(float((~v).mean()), 3)))
    with open(os.path.join(OUT, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "split"]); w.writeheader()
        w.writerows({"name": r["name"], "split": "test"} for r in rows)
    sizes = sorted({r["size"] for r in rows})
    print(f"MASS: {len(rows)} test tiles, sizes {sizes}, mean road fraction {np.mean([r['road_frac'] for r in rows]):.3f}")
    open(os.path.join(OUT, ".done_prep"), "w").close()


if __name__ == "__main__":
    main()
