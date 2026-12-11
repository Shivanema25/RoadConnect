#!/bin/sh
# Judge every baseline with the SAME frozen extractor (SAM-Road) and the SAME metric (apls_eval.py).
# One run at a time, resumable (finished runs are skipped).
#
# Paris pilot (default):  nohup sh code/judge_baselines.sh > results/judge.log 2>&1 &
# Any SpaceNet 3 city:    CITY=AOI_2_Vegas BASE=data/full/AOI_2_Vegas OUT=results/full/AOI_2_Vegas \
#                         nohup sh code/judge_baselines.sh > results/judge_vegas.log 2>&1 &
# Only some codecs:       CODECS="jpeg webp" ...
cd ~/roadconnect || exit 1
. venv/bin/activate
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
CITY=${CITY:-AOI_3_Paris}
B=${BASE:-data/pilot2/$CITY}
GT=$B/graph_gt
OUT=${OUT:-results/baselines}
N=$(ls $B/rgb8/*.png 2>/dev/null | wc -l)
mkdir -p $OUT
echo "city $CITY  base $B  out $OUT  tiles $N"

judge() {  # $1 = folder of decoded PNGs, $2 = run name
  if [ -f "$OUT/$2/apls.csv" ]; then echo "skip $2 (done)"; return; fi
  n=$(ls "$1"/*.png 2>/dev/null | wc -l)
  if [ "$n" -lt "$N" ]; then echo "SKIP $2: only $n of $N tiles in $1"; return; fi
  echo "### $2  $(date +%H:%M)"
  python code/run_samroad.py --input "$1" --out "$OUT/$2/samroad" --city $CITY --n_viz 3 || { echo "FAILED samroad $2"; return; }
  python code/apls_eval.py --pred "$OUT/$2/samroad/graph" --gt $GT \
      --split_csv "$OUT/$2/samroad/summary.csv" --out "$OUT/$2/apls.csv" || echo "FAILED apls $2"
}

judge $B/rgb8 original
for c in ${CODECS:-jpeg webp jp2 bmshj2018-hyperprior mbt2018-mean mbt2018 cheng2020-attn afp}; do
  for t in 0.05 0.10 0.15 0.20; do
    judge $B/decoded/$c/bpp$t ${c}_bpp$t
  done
done
python code/baseline_table.py --base $B --res $OUT
echo JUDGE_DONE $(date +%H:%M)
