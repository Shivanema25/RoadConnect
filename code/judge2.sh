#!/bin/sh
# Judge every codec x bitrate of one dataset folder with frozen SAM-Road, then score:
#   APLS / broken / shortcut  (if graph_gt/ exists: SpaceNet)      -> <run>/apls.csv
#   road IoU / relaxed F1 / clDice (if mask_gt/ exists: all)        -> <run>/mask.csv
# Runs already judged (apls.csv present) only get the missing mask.csv: SAM-Road is not re-run.
# Env: CITY, BASE (data folder), OUT (results folder), SAM_SIZE (400 = SpaceNet, 0 = native for 1 m/px), GSD
cd ~/roadconnect || exit 1
. venv/bin/activate
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
CITY=${CITY:?set CITY}
B=${BASE:-data/full/$CITY}
OUT=${OUT:-results/full/$CITY}
SAM_SIZE=${SAM_SIZE:-400}
GSD=${GSD:-0.3}
N=$(ls $B/rgb8/*.png 2>/dev/null | wc -l)
HAS_GRAPH=$(ls $B/graph_gt/*.pkl 2>/dev/null | wc -l)
mkdir -p $OUT
echo "city $CITY base $B out $OUT tiles $N graphs $HAS_GRAPH sam_size $SAM_SIZE gsd $GSD"

judge() {  # $1 = folder of decoded PNGs, $2 = run name
  R=$OUT/$2
  n=$(ls "$1"/*.png 2>/dev/null | wc -l)
  if [ "$n" -lt "$N" ]; then echo "SKIP $2: only $n of $N tiles"; return; fi
  if [ ! -f "$R/samroad/summary.csv" ]; then
    echo "### $2  $(date +%H:%M)"
    python code/run_samroad2.py --input "$1" --out "$R/samroad" --city $CITY --n_viz 3 --sam_size $SAM_SIZE --gsd $GSD \
      || { echo "FAILED samroad $2"; return; }
  fi
  if [ "$HAS_GRAPH" -gt 0 ] && [ ! -f "$R/apls.csv" ]; then
    python code/apls_eval.py --pred "$R/samroad/graph" --gt $B/graph_gt --split_csv "$R/samroad/summary.csv" \
      --out "$R/apls.csv" || echo "FAILED apls $2"
  fi
  if [ ! -f "$R/mask.csv" ]; then
    python code/mask_eval.py --pred "$R/samroad/road_mask" --gt $B/mask_gt --gsd $GSD --out "$R/mask.csv" \
      || echo "FAILED mask $2"
  fi
}

judge $B/rgb8 original
for c in ${CODECS:-jpeg webp jp2 bmshj2018-hyperprior mbt2018-mean mbt2018 cheng2020-attn afp}; do
  for t in 0.05 0.10 0.15 0.20; do
    judge $B/decoded/$c/bpp$t ${c}_bpp$t
  done
done
echo JUDGE2_DONE $CITY $(date +%H:%M)
