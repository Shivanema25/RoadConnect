#!/bin/sh
# Judge every baseline with the SAME frozen extractor (SAM-Road) and the SAME metric (apls_eval.py),
# on the 54 Paris test+validation tiles of pilot2. One run at a time (GPU), resumable (finished runs are skipped).
#
# Usage:  cd ~/roadconnect && nohup sh code/judge_baselines.sh > results/judge_baselines.log 2>&1 &
# Only some codecs:  CODECS="jpeg webp" nohup sh code/judge_baselines.sh > results/judge_jw.log 2>&1 &
cd ~/roadconnect || exit 1
. venv/bin/activate
B=data/pilot2/AOI_3_Paris
GT=$B/graph_gt
OUT=results/baselines
mkdir -p $OUT

judge() {  # $1 = folder of decoded 1300x1300 PNGs, $2 = run name
  if [ -f "$OUT/$2/apls.csv" ]; then echo "skip $2 (done)"; return; fi
  n=$(ls "$1"/*.png 2>/dev/null | wc -l)
  if [ "$n" -lt 54 ]; then echo "SKIP $2: only $n tiles in $1"; return; fi
  echo "### $2  $(date +%H:%M)"
  python code/run_samroad.py --input "$1" --out "$OUT/$2/samroad" --n_viz 3 || { echo "FAILED samroad $2"; return; }
  python code/apls_eval.py --pred "$OUT/$2/samroad/graph" --gt $GT \
      --split_csv "$OUT/$2/samroad/summary.csv" --out "$OUT/$2/apls.csv" || echo "FAILED apls $2"
}

judge $B/rgb8 original
for c in ${CODECS:-jpeg webp jp2 bmshj2018-hyperprior mbt2018-mean mbt2018 cheng2020-attn afp}; do
  for t in 0.05 0.10 0.15 0.20; do
    judge $B/decoded/$c/bpp$t ${c}_bpp$t
  done
done
python code/baseline_table.py
echo JUDGE_DONE $(date +%H:%M)
