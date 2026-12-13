#!/bin/sh
# Overnight queue for the remaining baselines (RoadConnect).
#   0. waits until no other RoadConnect job is running (one GPU job at a time)
#   1. installs + unit-tests the mentor's routecodec package (only if not installed yet)
#   2. downloads official code + weights of baselines 7 (QmapCompression) and 8 (Customizable ROI)
#      into third_party/ (no running yet: both need a road-mask adapter tested first)
#   3. at 0.10 bpp, every city: rc_uniform, rc_density (#5 road ROI), rc_disagreement (#6), rc_route (novel)
#      encode -> decode -> judge with SAM-Road (APLS + IoU/clDice), then combined table + commit + push
#   4. same for 0.05, 0.15, 0.20 bpp (rate sweep), table + commit + push again
# Every step resumes: finished tiles/runs are skipped if the queue is restarted.
# Usage:  cd ~/roadconnect && nohup sh code/overnight_rc.sh > results/overnight_rc.log 2>&1 &
cd ~/roadconnect || exit 1
. venv/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

LOCK=results/.overnight_rc.lock
if ! mkdir $LOCK 2>/dev/null; then
  echo "overnight_rc already running (or a stale lock: rmdir $LOCK)"; exit 1
fi
trap 'rmdir $LOCK 2>/dev/null' EXIT
trap 'exit 1' INT TERM

echo "== start $(date '+%d %b %H:%M')"
while pgrep -f "run_all_sn3[.]sh|run_city[.]sh|night_queue[.]sh|run_mass[.]sh|judge2[.]sh|judge_baselines[.]sh|lic_baselines[.]py|afp_batch[.]py|run_samroad2?[.]py|rc_samroad2?[.]py" >/dev/null; do
  echo "   another job is running, waiting  $(date +%H:%M)"; sleep 120
done

# ---- 1. routecodec --------------------------------------------------------------
if ! python -c "import routecodec" 2>/dev/null; then
  echo "== installing routecodec  $(date +%H:%M)"
  tar xzf code/routecodec.tar.gz || { echo "FAILED: code/routecodec.tar.gz missing"; exit 1; }
  pip install -q -e routecodec_pkg --no-deps --no-build-isolation || { echo "FAILED: pip install routecodec"; exit 1; }
fi
( cd routecodec_pkg 2>/dev/null && python -m unittest discover -s tests 2>&1 | tail -n 1 )

# ---- 2. downloads for baselines 7 and 8 (non-fatal) ----------------------------------
mkdir -p third_party
echo "== downloading QmapCompression + Customizable ROI  $(date +%H:%M)"
[ -d third_party/QmapCompression ] || git clone -q --depth 1 https://github.com/micmic123/QmapCompression third_party/QmapCompression
[ -d third_party/CustomROI ] || git clone -q --depth 1 https://github.com/hccavgcyv/Customizable-ROI-Based-Deep-Image-Compression third_party/CustomROI
pip install -q gdown >/dev/null 2>&1
if [ ! -f third_party/QmapCompression/results/pretrained_dist/snapshots/2M_itrs.pt ]; then
  timeout 900 gdown -q 1TgCHlA4J2r_566XyfELl-BbANygVf9_u -O third_party/qmap_pretrained.zip \
    && python -m zipfile -e third_party/qmap_pretrained.zip third_party/QmapCompression/results/ \
    || echo "   QmapCompression weights: download FAILED (will do by hand)"
fi
for pair in 0.0013:1SuGikGZrREzwE0ZHj_gkNfShQ0eT3Y4Z 0.0035:1KG-pO5euLsAZ5WQA6YRnzxOHUXc4lphP \
            0.025:1EAbChYFtiBwQUL-QaplQ3NS06bZsLEk9 0.0483:1p42iDVt_n4AKEtVYsT2QOIdcvdFjjQgg \
            0.0932:1TlTVXUFTcAuAF_ma9SYCAtt_rLzpWqbl; do
  lam=${pair%%:*}; id=${pair#*:}; f=third_party/CustomROI/ckpt_lambda$lam.pth.tar
  [ -s $f ] || timeout 900 gdown -q $id -O $f || echo "   CustomROI lambda $lam: download FAILED"
done
ls -la third_party/QmapCompression/results/*/snapshots/ third_party/CustomROI/*.pth.tar 2>&1 | tail -n 8

# ---- 3./4. routecodec policies: encode + judge, city by city ----------------------------
CODECS="rc_uniform rc_density rc_disagreement rc_route"
CITIES="$(ls -d data/full/AOI_3_* data/full/AOI_5_* data/full/AOI_2_* data/full/AOI_4_* data/full/AOI_8_* data/full/MASS 2>/dev/null)"
echo "cities: $CITIES"

commit_push() {  # $1 = message
  python code/table_all2.py > results/table_all2.txt 2>&1; tail -n 30 results/table_all2.txt
  for f in code/rc_samroad2.py code/table_all2.py code/overnight_rc.sh \
      results/full/all_runs.csv results/full/summary_*.csv results/table_all2.txt results/*.log \
      results/full/*/rc_*/apls.csv results/full/*/rc_*/mask.csv results/full/*/rc_*/samroad/summary.csv \
      data/full/*/decoded/rc_*/picks.csv data/full/*/streams/rc_report_*.csv; do
    [ -f "$f" ] && git add -f "$f"   # one missing path must not cancel the others
  done
  if git diff --cached --quiet; then echo "nothing to commit"; return; fi
  if git diff --cached --name-only | grep -vE "\.(csv|log|txt|py|sh)$"; then
    echo "unexpected file types staged, not committing"; git reset -q; return
  fi
  git -c user.name="Shiva Nema" -c user.email="nemashiva2007@gmail.com" commit -q -m "$1" \
    -m "Co-authored-by: Bhoomi Rathi <bhoomirathi28@gmail.com>" && echo "committed $(git log --oneline -1)"
  git push -q && echo "pushed" || echo "PUSH FAILED (commit saved locally)"
}

run_rate() {  # $1 = bpp
  for d in $CITIES; do
    c=$(basename $d)
    if [ "$c" = MASS ]; then SS=0; G=1.0; else SS=400; G=0.3; fi
    echo "### $c  $1 bpp  encode  $(date +%H:%M)"
    python code/rc_samroad2.py --base $d --bpp $1 --sam_size $SS > results/rc_${c}_bpp$1.log 2>&1
    grep -E "INFEASIBLE|ERROR" results/rc_${c}_bpp$1.log | head -n 5
    tail -n 7 results/rc_${c}_bpp$1.log
    echo "### $c  $1 bpp  judge  $(date +%H:%M)"
    CITY=$c BASE=$d OUT=results/full/$c SAM_SIZE=$SS GSD=$G CODECS="$CODECS" sh code/judge2.sh \
      > results/judge2_rc_$c.log 2>&1
    grep FAILED results/judge2_rc_$c.log | head -n 5; tail -n 1 results/judge2_rc_$c.log
  done
}

run_rate 0.10
commit_push "routecodec runs at 0.10 bpp: uniform, road ROI (density), disagreement, route-guided; all cities"
echo "== 0.10 bpp DONE  $(date '+%d %b %H:%M')"

for t in 0.05 0.15 0.20; do
  run_rate $t
  commit_push "routecodec runs at $t bpp (rate sweep)"
  echo "== $t bpp DONE  $(date '+%d %b %H:%M')"
done
echo "OVERNIGHT_RC_DONE $(date '+%d %b %H:%M')"
