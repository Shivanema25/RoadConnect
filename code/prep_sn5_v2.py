"""
SpaceNet 5 (zero-shot cities: SAM-Road never saw them) -> same layout as prep_v2.py.

Colour: SN5's PS-RGB is an 8-bit display stretch, unlike SN3's raw 16-bit PS-RGB that SAM-Road was trained on.
So we rebuild SN3-style input from SN5's 16-bit pan-sharpened multispectral tiles (PS-MS, WorldView-3):
RGB = bands 5,3,2 (red, green, blue), then per-city gains that match the mean colour of SN3 training images
(SN5 digital numbers are scaled differently per city). Gains use SN3 train tiles and SN5 tiles outside the sample.
--check compares SN3 Paris PS-RGB with its own PS-MS bands 5,3,2 to show this is the same recipe.

Tiles: SN5 has no public test labels; all labelled tiles are in its 'train' archive and none was used to
train SAM-Road. We take a fixed random sample per city (seed 0) of tiles that have roads.

Usage: python code/prep_sn5.py --city AOI_7_Moscow --n 100 [--check]
"""
import argparse, csv, glob, os, pickle, re, sys

import cv2
import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_pilot import geo_transform, lines_from_geojson, build_graph

R = os.path.expanduser("~/roadconnect")
SN5 = os.path.join(R, "data/sn5/nfs/data/cosmiq/spacenet/competitions/SN5_roads/tiles_upload/train")
RGB_BANDS = [4, 2, 1]  # 0-based: WorldView-3 band 5 red, 3 green, 2 blue


def to_uint8(img16, M):
    h, w, _ = img16.shape
    out = np.hstack([img16.reshape(-1, 3).astype(np.float32), np.ones((h * w, 1), np.float32)]) @ M
    out = np.clip(np.round(out), 0, 255).astype(np.uint8).reshape(h, w, 3)
    out[img16.sum(2) == 0] = 0
    return out


def ms_rgb(path):
    a = tifffile.imread(path)
    if a.shape[0] in (4, 8) and a.shape[-1] not in (4, 8):  # bands first -> last
        a = np.moveaxis(a, 0, -1)
    return a[..., RGB_BANDS]


def check_recipe():
    rgb = sorted(glob.glob(os.path.join(R, "data/sn3/AOI_3_Paris/PS-RGB/*.tif")))
    ms = glob.glob(os.path.join(R, "data/sn3/AOI_3_Paris/PS-MS/*.tif"))
    if not ms:
        print("check: no SN3 PS-MS folder, skipped"); return
    for p in rgb[:3]:
        k = re.search(r"img(\d+)\.", p).group(1)
        q = [m for m in ms if m.endswith(f"_img{k}.tif")]
        if not q:
            continue
        a, b = tifffile.imread(p).astype(np.int32), ms_rgb(q[0]).astype(np.int32)
        print(f"check img{k}: PS-RGB vs PS-MS[5,3,2] shape {a.shape}/{b.shape}  "
              f"identical={np.array_equal(a, b)}  mean|diff|={np.abs(a - b).mean():.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(R, "data", "full"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        check_recipe()

    maps = sorted(glob.glob(os.path.join(R, "colour_maps", "AOI_[2-5]_*.npy")))
    if len(maps) < 4:
        raise SystemExit("need colour_maps/<SN3 city>.npy from colour_city_fit.py first")

    city_dir = os.path.join(SN5, args.city)
    tifs = sorted(glob.glob(os.path.join(city_dir, "PS-MS", "*.tif")))
    rng = np.random.default_rng(0)
    order = rng.permutation(len(tifs))

    # SN5 PS-MS digital numbers are scaled differently per city, so the SN3 map alone gives images that are
    # far too bright (Moscow) or too dark (Mumbai). Per-city gains instead match the mean colour of SAM-Road's
    # SN3 training images. Fitted on SN3 TRAIN tiles and on SN5 tiles OUTSIDE the evaluation sample: no labels,
    # no evaluation pixels.
    def mean_rgb(imgs):
        px = [im[im.sum(2) > 0] for im in imgs]
        px = [p for p in px if len(p)]
        return np.concatenate(px).astype(np.float64).mean(0)
    import json
    split = json.load(open(os.path.join(R, "sam_road", "spacenet", "data_split.json")))
    sn3 = []
    for m in maps:
        city3 = os.path.basename(m)[:-4]
        ks = [int(n.rsplit("_", 1)[1]) for n in split["train"] if n.startswith(city3 + "_")][:10]
        for k in ks:
            p = glob.glob(os.path.join(R, "data", "sn3", city3, "PS-RGB", f"*_img{k}.tif"))
            if p:
                raw = tifffile.imread(p[0])[::4, ::4]
                sn3.append(to_uint8(raw, np.load(m)))
    target = mean_rgb(sn3)
    fit_idx = order[-40:]  # tiles never in the evaluation sample (sample is drawn from the front of `order`)
    raw_mean = mean_rgb([ms_rgb(tifs[i])[::4, ::4] for i in fit_idx])
    M = np.zeros((4, 3), np.float32)
    M[[0, 1, 2], [0, 1, 2]] = target / raw_mean
    print(f"SN3 train mean RGB {np.round(target, 1).tolist()}  {args.city} raw mean {np.round(raw_mean, 1).tolist()}"
          f"  -> gains {np.round(target / raw_mean, 4).tolist()}")
    out = os.path.join(args.out, args.city)
    for sub in ("rgb8", "graph_gt", "mask_gt", "overlay"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    os.makedirs(os.path.join(R, "colour_maps"), exist_ok=True)
    np.save(os.path.join(R, "colour_maps", f"{args.city}.npy"), M)

    rows = []
    for i in order:
        if len(rows) >= args.n:
            break
        tif = tifs[i]
        k = re.search(r"chip(\d+)\.tif$", tif).group(1)
        gj = glob.glob(os.path.join(city_dir, "geojson_roads_speed", f"*_chip{k}.geojson"))
        if not gj:
            continue
        with tifffile.TiffFile(tif) as t:
            x0, y0, sx, sy = geo_transform(t)
        lines = []
        for c in lines_from_geojson(gj[0]):
            a = np.asarray(c, dtype=np.float64)[:, :2]
            lines.append(np.stack([(a[:, 0] - x0) / sx, (y0 - a[:, 1]) / sy], 1))
        G = build_graph(lines)
        if G.number_of_edges() == 0:
            continue
        raw = ms_rgb(tif)
        rgb = to_uint8(raw, M)
        name = f"chip{k}"
        cv2.imwrite(os.path.join(out, "rgb8", name + ".png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        pickle.dump(G, open(os.path.join(out, "graph_gt", name + ".pkl"), "wb"))
        mask = np.zeros(rgb.shape[:2], np.uint8)
        polys = [np.round(l).astype(np.int32).reshape(-1, 1, 2) for l in lines]
        cv2.polylines(mask, polys, False, 255, thickness=7)
        cv2.imwrite(os.path.join(out, "mask_gt", name + ".png"), mask)
        if len(rows) < 5:
            ov = cv2.cvtColor(np.clip(rgb.astype(np.int32) * 3, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.polylines(ov, polys, False, (0, 0, 255), 3)
            cv2.imwrite(os.path.join(out, "overlay", name + ".jpg"), ov)
        rows.append(dict(name=name, split="sn5_sample", nodes=G.number_of_nodes(), edges=G.number_of_edges(),
                         road_km=round(sum(d["length"] for *_, d in G.edges(data=True)) / 1000, 3),
                         mean_rgb=np.round(rgb[rgb.sum(2) > 0].mean(0), 1).tolist() if (rgb.sum(2) > 0).any() else []))

    with open(os.path.join(out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{args.city}: kept {len(rows)} tiles (sample of {len(tifs)}), "
          f"mean road {np.mean([r['road_km'] for r in rows]):.2f} km/tile, "
          f"mean RGB {np.round(np.mean([r['mean_rgb'] for r in rows if r['mean_rgb']], 0), 1).tolist()}")
    open(os.path.join(out, ".done_prep"), "w").close()
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
