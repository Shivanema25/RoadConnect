#!/bin/sh
# Baselines 7 (QmapCompression) and 8 (Customizable ROI) on every city, then judge + table + commit.
# Runs next to overnight_rc.sh (different output folders: decoded/qmap, decoded/croi).
# Resumable: finished tiles are skipped.
# Usage:  cd ~/roadconnect && nohup sh code/roi_queue.sh > results/roi_queue.log 2>&1 &
cd ~/roadconnect || exit 1
. venv/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

LOCK=results/.roi_queue.lock
if ! mkdir $LOCK 2>/dev/null; then echo "roi_queue already running (or stale lock: rmdir $LOCK)"; exit 1; fi
trap 'rmdir $LOCK 2>/dev/null' EXIT
trap 'exit 1' INT TERM
echo "== start $(date '+%d %b %H:%M')"

python -c "import timm" 2>/dev/null || pip install -q timm
Q=third_party/QmapCompression; C=third_party/CustomROI
[ -d $Q ] || git clone -q --depth 1 https://github.com/micmic123/QmapCompression $Q
[ -d $C ] || git clone -q --depth 1 https://github.com/hccavgcyv/Customizable-ROI-Based-Deep-Image-Compression $C
python -c "import gdown" 2>/dev/null || pip install -q gdown
if [ ! -f $Q/results/pretrained_dist/snapshots/2M_itrs.pt ]; then
  timeout 900 gdown -q 1TgCHlA4J2r_566XyfELl-BbANygVf9_u -O third_party/qmap_pretrained.zip \
    && python -m zipfile -e third_party/qmap_pretrained.zip $Q/results/
fi
for pair in 0.0013:1SuGikGZrREzwE0ZHj_gkNfShQ0eT3Y4Z 0.0035:1KG-pO5euLsAZ5WQA6YRnzxOHUXc4lphP \
            0.025:1EAbChYFtiBwQUL-QaplQ3NS06bZsLEk9 0.0483:1p42iDVt_n4AKEtVYsT2QOIdcvdFjjQgg \
            0.0932:1TlTVXUFTcAuAF_ma9SYCAtt_rLzpWqbl; do
  lam=${pair%%:*}; id=${pair#*:}; f=$C/ckpt_lambda$lam.pth.tar
  [ -s $f ] || timeout 900 gdown -q $id -O $f || echo "   CustomROI lambda $lam: download FAILED"
done
DO_Q=1; DO_C=1
[ -f $Q/results/pretrained_dist/snapshots/2M_itrs.pt ] || { echo "QMAP WEIGHTS MISSING - skipping baseline 7"; DO_Q=0; }
ls $C/ckpt_lambda*.pth.tar >/dev/null 2>&1 || { echo "CUSTOM-ROI WEIGHTS MISSING - skipping baseline 8"; DO_C=0; }
ls -la $Q/results/pretrained_dist/snapshots/ $C/ckpt_lambda*.pth.tar 2>&1 | tail -n 8

CITIES="$(ls -d data/full/AOI_3_* data/full/AOI_5_* data/full/AOI_2_* data/full/AOI_4_* data/full/AOI_8_* data/full/MASS 2>/dev/null)"
echo "cities: $CITIES"

# smoke test on 1 Paris tile with the REAL weights; stop if it fails (nothing else is touched)
P=$(ls -d data/full/AOI_3_* | head -n 1); PC=$(basename $P)
if [ $DO_Q = 1 ]; then
  python code/qmap_road.py --base $P --res results/full/$PC --limit 1 > results/qmap_smoke.log 2>&1 \
    || { echo "QMAP SMOKE TEST FAILED:"; tail -n 15 results/qmap_smoke.log; DO_Q=0; }
  tail -n 6 results/qmap_smoke.log
fi
if [ $DO_C = 1 ]; then
  python code/croi_road.py --base $P --res results/full/$PC --limit 1 > results/croi_smoke.log 2>&1 \
    || { echo "CROI SMOKE TEST FAILED:"; tail -n 15 results/croi_smoke.log; DO_C=0; }
  tail -n 10 results/croi_smoke.log
fi
[ $DO_Q = 0 ] && [ $DO_C = 0 ] && { echo "nothing to run"; exit 1; }

CODECS=""
[ $DO_Q = 1 ] && CODECS="$CODECS qmap"
[ $DO_C = 1 ] && CODECS="$CODECS croi"
for d in $CITIES; do
  c=$(basename $d)
  if [ "$c" = MASS ]; then SS=0; G=1.0; else SS=400; G=0.3; fi
  if [ $DO_Q = 1 ]; then
    echo "### $c qmap  $(date +%H:%M)"
    python code/qmap_road.py --base $d --res results/full/$c --gsd $G > results/qmap_$c.log 2>&1 || echo "FAILED qmap $c"
    tail -n 5 results/qmap_$c.log
  fi
  if [ $DO_C = 1 ]; then
    echo "### $c croi  $(date +%H:%M)"
    python code/croi_road.py --base $d --res results/full/$c --gsd $G > results/croi_$c.log 2>&1 || echo "FAILED croi $c"
    tail -n 5 results/croi_$c.log
  fi
  echo "### $c judge  $(date +%H:%M)"
  CITY=$c BASE=$d OUT=results/full/$c SAM_SIZE=$SS GSD=$G CODECS="$CODECS" sh code/judge2.sh > results/judge2_roi_$c.log 2>&1
  grep FAILED results/judge2_roi_$c.log | head -n 5; tail -n 1 results/judge2_roi_$c.log
done

python code/table_all2.py > results/table_all2.txt 2>&1; grep -E "===|qmap|croi" results/table_all2.txt
for f in code/roi_common.py code/qmap_road.py code/croi_road.py code/roi_queue.sh results/table_all2.txt \
    results/full/all_runs.csv results/full/summary_*.csv results/roi_queue.log results/qmap_*.log results/croi_*.log \
    results/judge2_roi_*.log results/full/*/qmap_*/apls.csv results/full/*/qmap_*/mask.csv \
    results/full/*/croi_*/apls.csv results/full/*/croi_*/mask.csv \
    data/full/*/decoded/qmap/picks.csv data/full/*/decoded/croi/picks.csv; do
  [ -f "$f" ] && git add -f "$f"
done
if git diff --cached --quiet; then
  echo "nothing to commit"
elif git diff --cached --name-only | grep -vE "\.(csv|log|txt|py|sh)$"; then
  echo "unexpected file types staged, not committing"; git reset -q
else
  for try in 1 2 3; do   # overnight_rc.sh may be committing at the same moment
    git -c user.name="Shiva Nema" -c user.email="nemashiva2007@gmail.com" commit -q \
      -m "Baselines 7 (QmapCompression) and 8 (Customizable ROI) with predicted road masks; all cities" \
      -m "Co-authored-by: Bhoomi Rathi <bhoomirathi28@gmail.com>" && { echo "committed $(git log --oneline -1)"; break; }
    sleep 60
  done
  git push -q && echo "pushed" || echo "PUSH FAILED (commit saved locally)"
fi
echo "ROI_QUEUE_DONE $(date '+%d %b %H:%M')"
