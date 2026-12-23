# RoadConnect

**Compressing aerial images so that road networks stay connected.**

Most image codecs are tuned for how an image looks to people. RoadConnect asks a different question: when a satellite or aerial image is compressed to a fixed byte budget, how much of the *road network* can a road-extraction model still recover? We measure this with **APLS** (Average Path Length Similarity), which penalises broken or false connections between places on the map, not just missing pixels.

The repository holds two lines of work:

1. **Route-guided JPEG 2000 codec** with 8 baseline codecs, at a 0.10 bpp target on SpaceNet 3 (0.3 m/px), plus its ablations.
2. **CritStep**, a learned codec that spends more bits on road segments the network depends on, evaluated at 6 rate points on SpaceNet 3 (1 m/px), plus its ablations.

All numbers in this README come from the files in `results/` and `critstep/results/`.

---

## Contents

- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Evaluation protocol](#evaluation-protocol)
- [Part 1: Route-guided JPEG 2000 codec and baselines](#part-1-route-guided-jpeg-2000-codec-and-baselines)
- [Part 2: CritStep](#part-2-critstep)
- [Reproducing CritStep](#reproducing-critstep)
- [Limitations and next steps](#limitations-and-next-steps)
- [Team and acknowledgements](#team-and-acknowledgements)

---

## Repository layout

```
RoadConnect/
├── code/                    # baseline codecs, judge wrappers, APLS / mask evaluation, statistics
│   └── critstep_pkg/        # CritStep (Part 2)
│       ├── critstep/        # Python package (see table below)
│       └── critstep_queue.sh
├── critstep/                # CritStep outputs: result tables, per-tile APLS, run log
│   ├── results/             # table_mbt2018-mean.txt / .csv
│   ├── judge/               # per-tile APLS for every arm and rate point (apls.csv)
│   ├── meta.json            # split ids and the importance-map scale S
│   └── queue.log            # full log of the run
├── results/                 # Part 1 result tables (matched rate, rate sweep, ablations)
├── data/                    # Part 1 per-tile results and ablation outputs
├── logs/                    # Part 1 run logs
├── colour_maps/             # colour statistics used by the SAM-Road preprocessing
├── colour_map_rngdet.npy
└── docs/                    # figures used in this README
```

Model checkpoints, decoded images and caches are kept on the lab machine and are excluded by `.gitignore`.

---

## Setup

One Python virtual environment is used for everything.

```bash
cd ~/roadconnect
python -m venv venv && . venv/bin/activate
pip install torch torchvision compressai scikit-image scipy networkx opencv-python
```

**Judge.** Road graphs are extracted with the official [SAM-Road](https://github.com/htcr/sam_road) code and its SpaceNet checkpoint `spacenet_vitb_256_e10.ckpt`, cloned into `~/roadconnect/sam_road`.

**Data.**

| Dataset | Used for | Notes |
| --- | --- | --- |
| SpaceNet 3 (Vegas, Paris, Shanghai, Khartoum) | Parts 1 and 2 | SAM-Road split: 2040 train, 127 validation, 382 test tiles |
| SpaceNet 5 Mumbai | Part 1 | 100 tiles; Moscow excluded (APLS 0.011 even uncompressed) |
| Massachusetts Roads | Part 1 | 49 tiles at 1 m/px, masks only, so scored with IoU and clDice |

For CritStep, the SpaceNet 1 m/px tiles and GT graphs go in `sam_road/spacenet/RGB_1.0_meter/` (download link in the SAM-Road README).

---

## Evaluation protocol

- **Matched rate.** Every method being compared is coded to the same budget. In CritStep, each tile gets exactly the same number of bytes in every arm.
- **Judge.** The frozen SAM-Road model extracts a road graph from each decoded image. No codec, teacher or judge saw the test tiles during training.
- **Main metric.** APLS against the ground-truth graph (`code/apls_eval.py`). Image quality is reported as PSNR; Massachusetts uses road IoU and clDice.
- **Statistics.** Paired bootstrap of per-tile differences: 10,000 resamples, seed 0, 95% confidence interval. A result marked * has a CI that excludes 0.

---

## Part 1: Route-guided JPEG 2000 codec and baselines

The route-guided codec starts from a JPEG 2000 base layer and adds enhancement packets where they repair the most important routes in the predicted road graph. It has five modules:

| Module | What it does |
| --- | --- |
| M1 | shortlist candidate patches by predicted damage |
| M2 | score candidates by route importance |
| M3 | rank by gain per byte (cost awareness) |
| M4 | look ahead over adjacent patch pairs |
| M5 | re-score after each accepted patch |

### Matched-rate results (SpaceNet 3, 0.10 bpp, 382 test tiles, SAM-Road judge)

| Method | APLS |
| --- | --- |
| Clean RGB (reference, not ranked) | 0.534 |
| Uniform full-budget JPEG 2000 | **0.486** |
| Route-guided enhancement packets (ours) | 0.481 |
| Disagreement per byte | 0.480 |
| Road-density per byte | 0.479 |
| Minnen 2018 (mean-scale hyperprior) | 0.477 |
| Cheng 2020 | 0.474 |
| Qmap | 0.466 |
| AFP-GIC | 0.353 |
| Customizable ROI | 0.283 |

### Ablation

| Setting | APLS |
| --- | --- |
| I0: base codec | 0.486 |
| I1: + M1 | 0.480 |
| I2: + M1 + M2 | 0.479 |
| I3: + M1 to M3 | 0.481 |
| I4: + M1 to M4 | 0.481 |

Leave-one-out: removing M1 raises APLS by +0.005*, so the damage shortlist hurts. Removing M3 lowers it by 0.002*. M2, M4 and M5 have no measurable effect.

**Result:** at 0.10 bpp the route-guided codec is not better than plain JPEG 2000. Full tables, including SN5 Mumbai and Massachusetts, are in `results/`.

---

## Part 2: CritStep

CritStep starts from a learned codec, CompressAI's mbt2018-mean (Minnen et al. 2018), and lets the encoder change the quantisation step size block by block. Blocks that hold road segments the network depends on get a finer step, and the rest get a coarser one. The rate controller keeps the total size exactly at the budget.

![CritStep architecture](docs/critstep_architecture.png)

### How it works

1. **Road teacher.** Our own UNet with a ResNet-34 encoder, trained on the TRAIN tiles only, predicts a road probability map. No SAM-family model is used on the encoder side.
2. **Road graph.** The map is thresholded, skeletonised and turned into a graph (node spacing 50 px).
3. **Edge criticality.** For each edge e, c(e) is how much the graph's own APLS drops when e is cut. The combined score is c(e) + 0.25 × betweenness(e).
4. **Importance map → block levels.** Scores are drawn along the edges, pooled per 64 × 64 px block and quantised to 4 levels. They are sent as 2-bit side information, about 14 bytes per tile.
5. **Step map.** log Δ = s − a · level / 3, with a = ln 2. Each latent is coded as y / Δ with the model's own probability model.
6. **Rate control.** A bisection on s returns the largest stream that fits the byte budget.
7. **Training (CritRD).** The codec is fine-tuned with a distortion term weighted towards road pixels (α = 3), and with random step maps so it learns to handle any map.

Code, in `code/critstep_pkg/critstep/`:

| File | Role |
| --- | --- |
| `criticality.py` | road graph, edge criticality, betweenness, importance map, control maps |
| `sideinfo.py` | block levels and 2-bit side information |
| `stepmod.py` | step-modulated CompressAI codec (training forward and real entropy coding) |
| `codec_io.py` | RCN2 bitstream format, rate control, decoder |
| `teacher.py` | UNet-ResNet34 road teacher |
| `train.py` | codec fine-tuning (control and CritRD) |
| `data.py` | tiles, GT graphs, GT importance maps |
| `pipeline.py` | encoder side: teacher → graph → map |
| `cli.py` | all commands (see [Reproducing CritStep](#reproducing-critstep)) |

### Arms compared (all at the same bytes per tile)

| Arm | Model | Step map |
| --- | --- | --- |
| `control_uniform` (baseline) | mbt2018-mean fine-tuned on aerial tiles (α = 0) | none |
| `control_criticality` | same | criticality |
| `critrd_uniform` | CritRD (α = 3) | none |
| `critrd_criticality` (**CritStep**) | CritRD | criticality |
| `critrd_betweenness` | CritRD | betweenness only |
| `critrd_shuffled` | CritRD | criticality values shuffled across edges |
| `critrd_road` | CritRD | every road edge equal |
| `critrd_inverted` | CritRD | criticality order reversed |

### Results: CritStep vs baseline

SpaceNet 3, 382 test tiles at 1 m/px. Uncompressed APLS = 0.526.

![APLS vs bpp](docs/critstep_rate_apls.png)

| Rate | bpp | APLS baseline | APLS CritStep | Δ APLS [95% CI] | Relative |
| --- | --- | --- | --- | --- | --- |
| q1 | 0.042 | 0.1093 | 0.1196 | +0.0102 [+0.0038, +0.0171]* | +9.3% |
| q2 | 0.068 | 0.1666 | 0.1698 | +0.0033 [−0.0036, +0.0101] | +2.0% |
| q3 | 0.106 | 0.2006 | 0.2207 | +0.0202 [+0.0121, +0.0287]* | +10.1% |
| q4 | 0.157 | 0.2635 | 0.2695 | +0.0060 [−0.0034, +0.0148] | +2.3% |
| q5 | 0.235 | 0.3229 | 0.3239 | +0.0010 [−0.0089, +0.0108] | +0.3% |
| q6 | 0.339 | 0.3631 | 0.3843 | +0.0212 [+0.0097, +0.0336]* | +5.8% |

CritStep is ahead at all 6 rates (mean +0.0103 APLS), significantly at q1, q3 and q6. PSNR stays within 0.4 dB of the baseline.

### Module ablation (mean APLS over the 6 rates)

| Setting | Road-weighted training (M1) | Criticality step map (M2) | Mean APLS | Δ vs baseline |
| --- | --- | --- | --- | --- |
| Baseline | – | – | 0.2377 | – |
| M1 only | ✓ | – | 0.2393 | +0.0017 |
| M2 only | – | ✓ | 0.2442 | +0.0065 |
| CritStep (M1 + M2) | ✓ | ✓ | 0.2480 | +0.0103 |

Most of the gain comes from the step map. The training change alone adds very little.

### Map-type ablation

![Map types](docs/critstep_map_types.png)

All maps are compared against the same CritRD model with no map. Graph-aware maps help, and inverting the emphasis removes most of the gain. However, **criticality does not beat betweenness or a shuffle of its own values**. With the current evidence, the supported claim is that graph-aware step maps help, not that criticality specifically does.

### Sanity checks

| Check | Result |
| --- | --- |
| Decoder latents equal encoder latents | max difference 3.8e-05 on GPU (limit 1e-4), exactly 0 on CPU |
| Stream never exceeds the budget; larger s never gives more bytes | holds on every tested tile |
| At equal bytes, the map lowers error where it marks and raises it elsewhere | 7 of 7 tiles |
| A bridge edge is more critical than any cycle edge | holds (0.471 > 0.22) |
| Fast criticality equals brute-force self-APLS | max difference 5.6e-17 |
| GT coordinate convention | 100% of GT vertices on the road mask (other conventions 19% and 13%) |
| Control maps keep the criticality map's level histogram | **not exact**: about 9 of 49 blocks differ on average |

---

## Reproducing CritStep

Everything runs from one resumable script. If it stops, starting it again skips finished work.

```bash
cd ~/roadconnect && . venv/bin/activate
nohup bash code/critstep_pkg/critstep_queue.sh > /dev/null 2>&1 &
tail -f critstep/queue.log
```

The queue runs these steps, which can also be called one at a time:

```bash
export PYTHONPATH=code/critstep_pkg
python -m critstep.cli check-data       # file counts + GT overlay images
python -m critstep.cli prep             # GT graphs, criticality, scale S, eval folder
python -m critstep.cli train-teacher    # road teacher on TRAIN tiles
python -m critstep.cli train-codec --alpha 0 --qualities 1 2 3 4 5 6   # control
python -m critstep.cli train-codec --alpha 3 --qualities 1 2 3 4 5 6   # CritRD
python -m critstep.cli invariants --qualities 1
python -m critstep.cli run-arms --qualities 1 2 3 4 5 6
python -m critstep.cli judge            # SAM-Road + APLS at 1 m/px
python -m critstep.cli table            # results/table_mbt2018-mean.txt
```

On one NVIDIA B200 the full run takes about 6 hours: about 6 minutes for the teacher, about 3.3 minutes per codec model, and about 0.9 s per tile to encode all 8 arms.

---

## Limitations and next steps

- **Criticality vs simpler maps.** The control maps do not mark exactly the same number of blocks per level as the criticality map. Next: rank-match their levels, and run direct paired tests of criticality against betweenness and shuffled.
- **Scope.** One backbone (mbt2018-mean), one dataset for CritStep (SpaceNet 3), one judge (SAM-Road), one training seed.
- **Rates.** The highest rate tested is 0.34 bpp, where APLS is still well below uncompressed (0.384 vs 0.526). Next: add q7 and q8.
- **Not comparable across parts.** Part 1 uses 0.3 m/px tiles and Part 2 uses 1 m/px tiles, so their APLS numbers cannot be compared directly.
- **Not yet extracted.** Broken and false path rates, encode time per arm, clDice and road IoU for CritStep.

---

## Team and acknowledgements

- Shiva Nema ([@Shivanema25](https://github.com/Shivanema25))
- Bhoomi Rathi ([@Bhoomirathi28](https://github.com/Bhoomirathi28))

Mentor: Sajjan.

Built on [SAM-Road](https://github.com/htcr/sam_road) (judge and data split), [CompressAI](https://github.com/InterDigitalInc/CompressAI) (learned codecs), [SpaceNet](https://spacenet.ai/) and the Massachusetts Roads dataset.
