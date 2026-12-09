"""
RoadConnect pilot, step 1: prepare tiles + ground-truth road graphs.
  - 16-bit PS-RGB GeoTIFF -> 8-bit RGB PNG (2-98 percentile stretch per channel)
  - road centerline GeoJSON (lon/lat) -> pixel coordinates -> networkx graph (edge length in metres)
  - road mask (for IoU later) + a few overlay images for a visual sanity check
Usage: python code/prep_pilot.py --city AOI_3_Paris --n 100
"""
import argparse, csv, glob, json, os, pickle, re
import cv2
import networkx as nx
import numpy as np
import tifffile

GSD = 0.3  # metres per pixel for SpaceNet 3 PS-RGB


def img_id(path):
    return int(re.search(r"img(\d+)\.", os.path.basename(path)).group(1))


def geo_transform(tif):
    page = tif.pages[0]
    scale = page.tags["ModelPixelScaleTag"].value
    tie = page.tags["ModelTiepointTag"].value
    i, j, x, y = tie[0], tie[1], tie[3], tie[4]
    sx, sy = scale[0], scale[1]
    return x - i * sx, y + j * sy, sx, sy


def to_uint8(img16):
    out = np.zeros(img16.shape, np.uint8)
    valid = img16.sum(axis=2) > 0
    for c in range(3):
        band = img16[..., c].astype(np.float32)
        vals = band[valid] if valid.any() else band.ravel()
        lo, hi = np.percentile(vals, (2, 98))
        out[..., c] = np.clip((band - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    out[~valid] = 0
    return out


def lines_from_geojson(path):
    with open(path) as f:
        gj = json.load(f)
    for feat in gj.get("features", []):
        g = feat.get("geometry") or {}
        if g.get("type") == "LineString":
            yield g["coordinates"]
        elif g.get("type") == "MultiLineString":
            yield from g["coordinates"]


def build_graph(lines_px):
    G = nx.Graph()
    for line in lines_px:
        pts = [(round(float(x), 1), round(float(y), 1)) for x, y in line]
        for a, b in zip(pts[:-1], pts[1:]):
            if a == b:
                continue
            length_m = float(np.hypot(a[0] - b[0], a[1] - b[1])) * GSD
            G.add_node(a, x=a[0], y=a[1])
            G.add_node(b, x=b[0], y=b[1])
            G.add_edge(a, b, length=length_m)
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/roadconnect/data/sn3"))
    ap.add_argument("--city", default="AOI_3_Paris")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default=os.path.expanduser("~/roadconnect/data/pilot"))
    ap.add_argument("--n_overlays", type=int, default=5)
    args = ap.parse_args()

    city_dir = os.path.join(args.root, args.city)
    out = os.path.join(args.out, args.city)
    for sub in ("rgb8", "graph_gt", "mask_gt", "overlay"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    tifs = sorted(glob.glob(os.path.join(city_dir, "PS-RGB", "*.tif")), key=img_id)
    print(f"{len(tifs)} PS-RGB tiles found in {city_dir}")

    rows, kept, skipped = [], 0, 0
    for tif_path in tifs:
        if kept >= args.n:
            break
        k = img_id(tif_path)
        gj = glob.glob(os.path.join(city_dir, "geojson_roads", f"*_img{k}.geojson"))
        if not gj:
            skipped += 1
            continue
        with tifffile.TiffFile(tif_path) as tif:
            img16 = tif.asarray()
            x0, y0, sx, sy = geo_transform(tif)

        lines_px = []
        for coords in lines_from_geojson(gj[0]):
            arr = np.asarray(coords, dtype=np.float64)[:, :2]
            lines_px.append(np.stack([(arr[:, 0] - x0) / sx, (y0 - arr[:, 1]) / sy], axis=1))
        G = build_graph(lines_px)
        if G.number_of_edges() == 0:
            skipped += 1
            continue

        rgb = to_uint8(img16)
        name = f"img{k}"
        cv2.imwrite(os.path.join(out, "rgb8", name + ".png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        with open(os.path.join(out, "graph_gt", name + ".pkl"), "wb") as f:
            pickle.dump(G, f)

        mask = np.zeros(rgb.shape[:2], np.uint8)
        polys = [np.round(l).astype(np.int32).reshape(-1, 1, 2) for l in lines_px]
        cv2.polylines(mask, polys, False, 255, thickness=7)
        cv2.imwrite(os.path.join(out, "mask_gt", name + ".png"), mask)

        if kept < args.n_overlays:
            ov = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.polylines(ov, polys, False, (0, 0, 255), thickness=3)
            for (x, y) in G.nodes:
                cv2.circle(ov, (int(x), int(y)), 4, (0, 255, 255), -1)
            cv2.imwrite(os.path.join(out, "overlay", name + ".jpg"), ov)

        rows.append(dict(name=name, nodes=G.number_of_nodes(), edges=G.number_of_edges(),
                         road_km=round(sum(d["length"] for *_, d in G.edges(data=True)) / 1000, 3),
                         components=nx.number_connected_components(G)))
        kept += 1
        if kept % 10 == 0:
            print(f"  {kept}/{args.n} done")

    with open(os.path.join(out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Kept {kept} tiles, skipped {skipped} (no labels / no roads). Output: {out}")
    print(f"Mean nodes {np.mean([r['nodes'] for r in rows]):.0f}, "
          f"mean road length {np.mean([r['road_km'] for r in rows]):.2f} km per tile")


if __name__ == "__main__":
    main()
