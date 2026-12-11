"""Pilot v2: SAM-Road-compatible colours (fitted affine map, ~raw16/8) on tiles SAM-Road never trained on.
Writes the same layout as prep_pilot.py: rgb8/, graph_gt/, mask_gt/, overlay/, manifest.csv
Usage: python code/prep_v2.py --city AOI_3_Paris --splits test,validation
"""
import argparse, csv, glob, json, os, pickle, sys
import cv2
import networkx as nx
import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_pilot import geo_transform, lines_from_geojson, build_graph

R = os.path.expanduser("~/roadconnect")


def to_uint8_rngdet(img16, M):
    h, w, _ = img16.shape
    x = img16.reshape(-1, 3).astype(np.float32)
    out = np.hstack([x, np.ones((len(x), 1), np.float32)]) @ M
    out = np.clip(np.round(out), 0, 255).astype(np.uint8).reshape(h, w, 3)
    out[img16.sum(2) == 0] = 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="AOI_3_Paris")
    ap.add_argument("--splits", default="test,validation")
    ap.add_argument("--out", default=os.path.join(R, "data", "pilot2"))
    ap.add_argument("--n_overlays", type=int, default=5)
    ap.add_argument("--colour_map", default=os.path.join(R, "colour_map_rngdet.npy"),
                    help="affine raw16->8-bit map; per-city train-only fits are in colour_maps/<city>.npy")
    args = ap.parse_args()

    M = np.load(os.path.expanduser(args.colour_map))
    print(f"Colour map: {args.colour_map}")
    split = json.load(open(os.path.join(R, "sam_road", "spacenet", "data_split.json")))
    want = {}
    for s in args.splits.split(","):
        for n in split[s]:
            if n.startswith(args.city + "_"):
                want[int(n.rsplit("_", 1)[1])] = s
    city_dir = os.path.join(R, "data", "sn3", args.city)
    out = os.path.join(args.out, args.city)
    for sub in ("rgb8", "graph_gt", "mask_gt", "overlay"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    rows, skipped = [], 0
    for k in sorted(want):
        tif = glob.glob(os.path.join(city_dir, "PS-RGB", f"*_img{k}.tif"))
        gj = glob.glob(os.path.join(city_dir, "geojson_roads", f"*_img{k}.geojson"))
        if not tif or not gj:
            skipped += 1
            continue
        with tifffile.TiffFile(tif[0]) as t:
            img16 = t.asarray()
            x0, y0, sx, sy = geo_transform(t)
        lines = []
        for c in lines_from_geojson(gj[0]):
            a = np.asarray(c, dtype=np.float64)[:, :2]
            lines.append(np.stack([(a[:, 0] - x0) / sx, (y0 - a[:, 1]) / sy], 1))
        G = build_graph(lines)
        if G.number_of_edges() == 0:
            skipped += 1
            continue
        rgb = to_uint8_rngdet(img16, M)
        name = f"img{k}"
        cv2.imwrite(os.path.join(out, "rgb8", name + ".png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        pickle.dump(G, open(os.path.join(out, "graph_gt", name + ".pkl"), "wb"))
        mask = np.zeros(rgb.shape[:2], np.uint8)
        polys = [np.round(l).astype(np.int32).reshape(-1, 1, 2) for l in lines]
        cv2.polylines(mask, polys, False, 255, thickness=7)
        cv2.imwrite(os.path.join(out, "mask_gt", name + ".png"), mask)
        if len(rows) < args.n_overlays:
            ov = cv2.cvtColor(np.clip(rgb.astype(np.int32) * 3, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.polylines(ov, polys, False, (0, 0, 255), 3)
            cv2.imwrite(os.path.join(out, "overlay", name + ".jpg"), ov)
        rows.append(dict(name=name, split=want[k], nodes=G.number_of_nodes(), edges=G.number_of_edges(),
                         road_km=round(sum(d["length"] for *_, d in G.edges(data=True)) / 1000, 3),
                         nodata=round(float((img16.sum(2) == 0).mean()), 3)))

    with open(os.path.join(out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:  # split tags for apls_eval.py
        w = csv.DictWriter(f, fieldnames=["name", "split"])
        w.writeheader()
        w.writerows({"name": r["name"], "split": r["split"]} for r in rows)
    counts = {s: sum(r["split"] == s for r in rows) for s in args.splits.split(",")}
    print(f"Kept {len(rows)} tiles {counts}, skipped {skipped}")
    print(f"Mean road {np.mean([r['road_km'] for r in rows]):.2f} km/tile, mean no-data {np.mean([r['nodata'] for r in rows]):.0%}")
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
