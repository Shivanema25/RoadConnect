# RoadConnect

**Topology-aware bit allocation for preserving road connectivity in low-bitrate aerial image compression**

At very low bitrates (0.05–0.20 bits per pixel) a compressed satellite tile can still look acceptable, yet a road-extraction model run on it loses bridges, breaks junctions and invents shortcuts. RoadConnect spends a small, strictly counted byte budget on the image regions whose loss breaks the most routes, rather than spreading bits uniformly or by visual error.

> **Status (9 Dec 2026):** research pilot in progress. The measurement pipeline is complete; the method is being iterated. See [Results so far](#results-so-far) for honest current numbers, including what does not work yet.

---

## Contents

- [Idea](#idea)
- [Results so far](#results-so-far)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Data](#data)
- [Running the pipeline](#running-the-pipeline)
- [Evaluation protocol](#evaluation-protocol)
- [Roadmap](#roadmap)
- [Team](#team)
- [Acknowledgements and third-party code](#acknowledgements-and-third-party-code)

---

## Idea

1. **Base layer:** compress the tile with a low-bitrate codec using most of the budget (default 80 %).
2. **Find broken topology:** run a frozen road extractor (*extractor A*, SAM-Road) on the original and on the base-decoded tile, and mark 65×65 px grid cells where the two road graphs disagree.
3. **Find broken routes:** sample 200 source→target routes on the original graph; a route is *disrupted* if it disconnects or its length changes by more than 25 % on the base graph.
4. **Score cells by routes repaired per byte:** each disrupted route shares its credit among its disagreeing cells; score = credit / exact encoded patch size.
5. **Greedy selection with diminishing returns** until the remaining budget is used.
6. **Strict accounting:** total = base stream + 4-byte header + per patch (2-byte cell index + 2-byte length + payload). Nothing is free.

Ground-truth road labels are **never** used during encoding. They are used only for evaluation.

Controls at the **identical total byte budget**: `uniform` (all bytes to the codec), `base` (no patches), `random`, `mse` (largest pixel error), `density` (most road pixels, i.e. ordinary ROI coding) and `disagree` (graph disagreement without route weighting).

---

## Results so far

All numbers: 54 Paris tiles (SpaceNet 3) that SAM-Road never trained on, 1300×1300 px at 0.3 m/px. APLS computed with our re-implementation (`code/apls_eval.py`); cross-check against the official implementation is pending.

### 1. Compression damages road topology

JPEG 2000, judged by extractor A (SAM-Road):

| bpp | uncompressed | 0.05 | 0.10 | 0.15 | 0.20 |
|---|---|---|---|---|---|
| APLS | 0.410 | **0.203** | 0.333 | 0.377 | 0.374 |

At 0.05 bpp (about 10.5 KB per tile) road-network quality halves; by 0.15 bpp it has nearly recovered.

### 2. RoadConnect v1 (WebP patches) at 0.05 bpp

| Method (same budget) | APLS (extractor A) |
|---|---|
| uniform | **0.203** |
| base only | 0.182 |
| mse | 0.181 |
| roadconnect | 0.172 |
| random | 0.170 |
| disagree | 0.164 |
| density | 0.134 |

**v1 does not beat uniform.** A diagnostic (`code/rc_variants.py`) explains why:

| Patches inserted at the same cells | density | roadconnect |
|---|---|---|
| WebP q40, hard edges (v1) | 0.134 | 0.172 |
| WebP q40, feathered edges | 0.149 | 0.183 |
| perfect pixels, hard edges | 0.257 | **0.265** |
| perfect pixels, feathered edges | 0.255 | 0.251 |

- With good patches, spatial allocation beats uniform by about 30 %.
- RoadConnect's selection beats density selection in every variant.
- The bottleneck is **patch coding quality** on these dark, low-contrast tiles, not seams. RoadConnect v2 targets this.

### 3. Other findings

- **Preprocessing matters a lot:** SAM-Road expects raw 16-bit values ÷ 8 (no contrast stretch, area resizing to ~1 m/px). Matching this doubled its APLS (0.19 → 0.41). The fitted map is `colour_map_rngdet.npy`.
- **AFP-GIC** (base codec) bottoms out at ~0.29 bpp at native resolution; with resolution scaling (encode at 0.35–0.65×, bicubic upsampling) it covers 0.048–0.23 bpp and beats JPEG 2000 by 0.4–0.9 dB PSNR from 0.10 bpp up.
- **Extractor B** (DeepLabV3+, independent judge) needs a per-image 2–98 % stretch; APLS 0.215 uncompressed and effectively blind at 0.05 bpp, so it judges 0.10–0.15 bpp.

---

## Repository layout

```
code/
  prep_v2.py             build pilot tiles (SAM-Road colours) + ground-truth road graphs
  compress_baselines.py  JPEG / WebP / JPEG 2000 at exact target bitrates
  afp_smoke.py, afp_scale.py, afp_batch.py
                         AFP-GIC tests and resumable rate ladder (scale x quality)
  run_samroad.py         extractor A (SAM-Road) -> road graphs
  run_segB.py            extractor B (DeepLabV3+) -> road graphs
  apls_eval.py           APLS, broken-route rate, false-shortcut rate
  roadconnect.py         RoadConnect v1 + all control methods (base / select steps)
  rc_variants.py         seam / patch-quality diagnostic
  colour_test.py, rngdet_check.py, reproduce_prep.py, segB_check.py
                         preprocessing investigation scripts
  prep_pilot.py          pilot v1 (superseded: wrong colours)
results/                 logs and CSV result tables (images are not stored in git)
logs/                    logs from the 8 Dec session (extractor B training, first pilot)
data/pilot2/**/*.csv     tile manifests, splits, codec byte counts, AFP-GIC ladder
colour_map_rngdet.npy    raw16 -> SAM-Road colour map
WORKLOG.md               change diary
```

Large artefacts (datasets, decoded images, graphs, model weights) live on the training machine and are not committed.

---

## Setup

Tested on one NVIDIA B200 (183 GB), Python 3.12, PyTorch 2.11 + CUDA 12.8. Blackwell GPUs need PyTorch ≥ 2.7, so do not install the older versions pinned by upstream repos.

```bash
git clone https://github.com/Shivanema25/RoadConnect.git roadconnect && cd roadconnect

# environment for road extraction / evaluation
python3 -m venv --system-site-packages venv && source venv/bin/activate
pip install numpy pillow opencv-python-headless tifffile imagecodecs networkx scikit-image \
            shapely geopandas tqdm matplotlib awscli huggingface_hub gdown \
            lightning torchmetrics addict rtree python-igraph tcod wandb imageio scikit-learn \
            segmentation-models-pytorch

# SAM-Road (extractor A)
git clone https://github.com/htcr/sam_road.git
git clone https://github.com/htcr/segment-anything-road.git sam_road/sam
git -C sam_road/sam checkout 6fdee8f2727f4506cfbbe553e23b895e27956588
pip install -e sam_road/sam --no-deps
mkdir -p sam_road/sam_ckpts sam_road/ckpts
curl -L -o sam_road/sam_ckpts/sam_vit_b_01ec64.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
python -c "from huggingface_hub import hf_hub_download as d; d('congrui/sam_road','spacenet_vitb_256_e10.ckpt', local_dir='sam_road/ckpts')"
python -c "import json; print('split ok', len(json.load(open('sam_road/spacenet/data_split.json'))['test']))"

# separate environment for AFP-GIC (base codec)
python3 -m venv --system-site-packages venv_afp && source venv_afp/bin/activate
pip install huggingface_hub compressai timm einops lpips pytorch-msssim DISTS-pytorch addict \
            python-log-indenter pandas scikit-image tifffile opencv-python-headless
git clone https://github.com/yifeipet/AFP_GIC.git     # weights download on first use
```

If your shell sets `PIP_USER=1`, add `export PIP_USER=0` to each venv's `bin/activate`.

---

## Data

| Dataset | Use | Source |
|---|---|---|
| SpaceNet 3 Roads (Paris, Vegas, Shanghai, Khartoum) | main benchmark | `s3://spacenet-dataset/spacenet/SN3_roads/` (public, `--no-sign-request`) |
| SpaceNet 5 | unseen-city test | `s3://spacenet-dataset/spacenet/SN5_roads/` |
| Massachusetts Roads | extractor B training / external check | Mnih (2013) |
| RNGDet++ 1 m SpaceNet split | SAM-Road's train/test split and reference images | linked from the SAM-Road README |

Expected layout: `data/sn3/AOI_3_Paris/{PS-RGB,geojson_roads,...}`.

To avoid train/test leakage, evaluation uses only tiles in SAM-Road's `test` and `validation` splits.

---

## Running the pipeline

Run one heavy job at a time on a single-GPU, 16 GB-RAM machine. Use `nohup ... &` for anything longer than a few minutes.

```bash
source venv/bin/activate

# 1. pilot tiles (54 unseen Paris tiles) + ground-truth graphs
python code/prep_v2.py

# 2. extractor A on uncompressed tiles (reference) + APLS
python code/run_samroad.py --input data/pilot2/AOI_3_Paris/rgb8 --out results/v2/samroad/orig
python code/apls_eval.py --pred results/v2/samroad/orig/graph --gt data/pilot2/AOI_3_Paris/graph_gt \
       --split_csv data/pilot2/AOI_3_Paris/summary.csv

# 3. codec baselines at 0.05 / 0.10 / 0.15 / 0.20 bpp
python code/compress_baselines.py --pilot data/pilot2 --codecs jp2

# 4. RoadConnect at one target
T=0.05
python code/roadconnect.py base --target $T
python code/run_samroad.py --input data/pilot2/AOI_3_Paris/rc/base_$T --out results/v2/samroad/rcbase_$T --n_viz 0
python code/roadconnect.py select --target $T
for m in base random mse density disagree roadconnect; do
  python code/run_samroad.py --input data/pilot2/AOI_3_Paris/rc/final_$T/$m --out results/v2/rc_$T/$m --n_viz 0
  python code/apls_eval.py --pred results/v2/rc_$T/$m/graph --gt data/pilot2/AOI_3_Paris/graph_gt \
         --split_csv data/pilot2/AOI_3_Paris/summary.csv
done

# 5. independent judge (extractor B)
python code/run_segB.py --input data/pilot2/AOI_3_Paris/rgb8 --out results/v2/segB/orig

# 6. AFP-GIC rate ladder (venv_afp)
source venv_afp/bin/activate
python code/afp_batch.py --input data/pilot2/AOI_3_Paris/rgb8 --out data/pilot2/AOI_3_Paris/decoded/afp
```

---

## Evaluation protocol

- **Equal budgets:** every method is compared at the same total bytes, and every header and coordinate byte is counted. Targets a codec cannot reach are reported as infeasible, never hidden.
- **Two extractors:** A (SAM-Road) is used for selection; B (DeepLabV3+, trained on Massachusetts + SpaceNet, Paris held out) is used as an independent judge.
- **Metrics:** APLS (primary), broken-route rate, false-shortcut rate; PSNR for image fidelity. "vs B-orig" scores measure routes kept relative to extractor B on the uncompressed tile.
- **Leakage control:** only tiles outside SAM-Road's training split; unseen-city evaluation planned on SpaceNet 5.

---

## Roadmap

- [x] Pipeline, baselines, both extractors, AFP-GIC rate ladder
- [x] Preprocessing fix and leak-free pilot
- [x] RoadConnect v1 + seam / patch-quality diagnostic
- [ ] RoadConnect v2: better patch coding (contrast-boosted / residual / higher-quality patches)
- [ ] Main table at 0.05 / 0.10 / 0.15 bpp, both judges, AFP-GIC base
- [ ] Vegas / Shanghai / Khartoum test tiles, SpaceNet 5 unseen city
- [ ] Official APLS cross-check, per-tile statistics, ablations (budget split, patch size)
- [ ] Paper

---

## Team

- **Shiva** ([@Shivanema25](https://github.com/Shivanema25))
- **Bhoomi Rathi** ([@Bhoomirathi28](https://github.com/Bhoomirathi28))


---

## Acknowledgements and third-party code

This repository contains only our own scripts; upstream projects are cloned separately under their own licences.

- **SAM-Road:** Hetang et al., *Segment Anything Model for Road Network Graph Extraction*, CVPR Workshops 2024. [github.com/htcr/sam_road](https://github.com/htcr/sam_road)
- **AFP-GIC:** Pei, Liu and Ling, *Adaptive Fused Prior Transfer for Controllable Generative Image Compression*, IEEE Access 2026. [github.com/yifeipet/AFP_GIC](https://github.com/yifeipet/AFP_GIC)
- **SpaceNet** datasets (CosmiQ Works / SpaceNet LLC, CC BY-SA 4.0) and the APLS metric (Van Etten et al.)
- **Massachusetts Roads:** V. Mnih, PhD thesis, University of Toronto, 2013
- **segmentation_models_pytorch** (DeepLabV3+), **CompressAI**, **NetworkX**, **OpenCV**, **Pillow**

No licence has been chosen for this code yet.
