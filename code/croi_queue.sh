#!/bin/sh
# Baseline 8 (Customizable ROI) on every city, then judge + table + commit.
# Waits for roi_queue.sh (QmapCompression) to finish, so at most two GPU jobs run at once (16 GB RAM quota).
# Resumable. Usage:  cd ~/roadconnect && nohup sh code/croi_queue.sh > results/croi_queue.log 2>&1 &
cd ~/roadconnect || exit 1
. venv/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
LOCK=results/.croi_queue.lock
if ! mkdir $LOCK 2>/dev/null; then echo "croi_queue already running (or stale lock: rmdir $LOCK)"; exit 1; fi
trap 'rmdir $LOCK 2>/dev/null' EXIT
trap 'exit 1' INT TERM
echo "== start $(date '+%d %b %H:%M')"
while pgrep -f "qmap_road[.]py" >/dev/null; do
  echo "   waiting for the QmapCompression queue  $(date +%H:%M)"; sleep 300
done

C=third_party/CustomROI
ls $C/ckpt_lambda*.pth.tar || { echo "CUSTOM-ROI WEIGHTS MISSING"; exit 1; }
CITIES="$(ls -d data/full/AOI_3_* data/full/AOI_5_* data/full/AOI_2_* data/full/AOI_4_* data/full/AOI_8_* data/full/MASS 2>/dev/null)"
P=$(ls -d data/full/AOI_3_* | head -n 1); PC=$(basename $P)
python code/croi_road2.py --base $P --res results/full/$PC --limit 1 > results/croi_smoke.log 2>&1 \
  || { echo "CROI SMOKE TEST FAILED:"; tail -n 15 results/croi_smoke.log; exit 1; }
grep -E "loaded|croi |CROI" results/croi_smoke.log

for d in $CITIES; do
  c=$(basename $d)
  if [ "$c" = MASS ]; then SS=0; G=1.0; else SS=400; G=0.3; fi
  echo "### $c croi  $(date +%H:%M)"
  python code/croi_road2.py --base $d --res results/full/$c --gsd $G > results/croi_$c.log 2>&1 || echo "FAILED croi $c"
  tail -n 5 results/croi_$c.log
  echo "### $c judge  $(date +%H:%M)"
  CITY=$c BASE=$d OUT=results/full/$c SAM_SIZE=$SS GSD=$G CODECS="croi" sh code/judge2.sh > results/judge2_croi_$c.log 2>&1
  grep FAILED results/judge2_croi_$c.log | head -n 5; tail -n 1 results/judge2_croi_$c.log
done

python code/table_all2.py > results/table_all2.txt 2>&1; grep -E "===|qmap|croi" results/table_all2.txt
for f in code/croi_road2.py code/croi_queue.sh results/table_all2.txt results/full/all_runs.csv results/full/summary_*.csv \
    results/croi_queue.log results/croi_*.log results/judge2_croi_*.log \
    results/full/*/croi_*/apls.csv results/full/*/croi_*/mask.csv data/full/*/decoded/croi/picks.csv; do
  [ -f "$f" ] && git add -f "$f"
done
if git diff --cached --quiet; then
  echo "nothing to commit"
elif git diff --cached --name-only | grep -vE "\.(csv|log|txt|py|sh)$"; then
  echo "unexpected file types staged, not committing"; git reset -q
else
  for try in 1 2 3; do
    git -c user.name="Shiva Nema" -c user.email="nemashiva2007@gmail.com" commit -q \
      -m "Baseline 8 (Customizable ROI) with predicted road masks; all cities" \
      -m "Co-authored-by: Bhoomi Rathi <bhoomirathi28@gmail.com>" && { echo "committed $(git log --oneline -1)"; break; }
    sleep 60
  done
  git push -q && echo "pushed" || echo "PUSH FAILED (commit saved locally)"
fi
echo "CROI_QUEUE_DONE $(date '+%d %b %H:%M')"
