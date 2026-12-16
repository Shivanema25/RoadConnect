#!/bin/sh
# Ablations of the route-guided codec on SpaceNet 3 (4 cities), 0.10 bpp, then judge + tables + commit + push.
# Waits until no other RoadConnect job runs. Two encoder lanes in parallel (about 4 GB RAM each).
# Resumable. Usage:  cd ~/roadconnect && nohup sh code/ablation_queue.sh > results/ablation_queue.log 2>&1 &
cd ~/roadconnect || exit 1
. venv/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
LOCK=results/.ablation_queue.lock
if ! mkdir $LOCK 2>/dev/null; then echo "ablation_queue already running (or stale lock: rmdir $LOCK)"; exit 1; fi
trap 'rmdir $LOCK 2>/dev/null' EXIT
trap 'exit 1' INT TERM
echo "== start $(date '+%d %b %H:%M')"
while pgrep -f "overnight_rc[.]sh|night_queue[.]sh|run_city[.]sh|judge2[.]sh|rc_samroad2[.]py|qmap_road[.]py|croi_road2[.]py|lic_baselines[.]py|afp_batch[.]py" >/dev/null; do
  echo "   another job is running, waiting  $(date +%H:%M)"; sleep 300
done

V="rc_abl_nocost_nopair rc_abl_nopair rc_abl_nocost rc_abl_static rc_abl_densitylist"
lane() {  # encode the given cities one after another
  for c in "$@"; do
    d=$(ls -d data/full/$c* | head -n 1); n=$(basename $d)
    echo "### $n ablation encode  $(date +%H:%M)"
    python code/rc_ablate.py --base $d --bpp 0.10 > results/ablation_$n.log 2>&1 || echo "FAILED ablation $n"
    grep -E "INFEASIBLE|ERROR" results/ablation_$n.log | head -n 5
    tail -n 8 results/ablation_$n.log
  done
}
lane AOI_2_Vegas AOI_3_Paris &
lane AOI_4_Shanghai AOI_5_Khartoum &
wait

for c in AOI_2_Vegas AOI_3_Paris AOI_4_Shanghai AOI_5_Khartoum; do
  d=$(ls -d data/full/$c* | head -n 1); n=$(basename $d)
  echo "### $n judge  $(date +%H:%M)"
  CITY=$n BASE=$d OUT=results/full/$n SAM_SIZE=400 GSD=0.3 CODECS="$V" sh code/judge2.sh > results/judge2_ablation_$n.log 2>&1
  grep FAILED results/judge2_ablation_$n.log | head -n 5; tail -n 1 results/judge2_ablation_$n.log
done

python code/ablation_table.py --bpp 0.10 2>&1 | tee results/ablation_table.txt
for f in code/rc_ablate.py code/ablation_table.py code/ablation_queue.sh code/paired_ci.py results/ablation_table.txt \
    results/ablation_bpp0.10.csv results/ablation_queue.log results/ablation_*.log results/judge2_ablation_*.log \
    results/paired_ci_*.csv results/full/*/rc_abl_*/apls.csv results/full/*/rc_abl_*/mask.csv \
    data/full/*/streams/rc_ablation_report_*.csv; do
  [ -f "$f" ] && git add -f "$f"
done
if git diff --cached --quiet; then
  echo "nothing to commit"
elif git diff --cached --name-only | grep -vE "\.(csv|log|txt|py|sh)$"; then
  echo "unexpected file types staged, not committing"; git reset -q
else
  for try in 1 2 3; do
    git -c user.name="Shiva Nema" -c user.email="nemashiva2007@gmail.com" commit -q \
      -m "Ablations of the route-guided codec (incremental + leave-one-out), SpaceNet 3, 0.10 bpp; paired CIs" \
      -m "Co-authored-by: Bhoomi Rathi <bhoomirathi28@gmail.com>" && { echo "committed $(git log --oneline -1)"; break; }
    sleep 60
  done
  git push -q && echo "pushed" || echo "PUSH FAILED (commit saved locally)"
fi
echo "ABLATION_QUEUE_DONE $(date '+%d %b %H:%M')"
