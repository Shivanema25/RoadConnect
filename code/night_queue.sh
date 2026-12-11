#!/bin/sh
# Overnight follow-up queue. Waits for the SpaceNet 3 and SpaceNet 5 queues, then:
#   1. Massachusetts: all 8 baselines + road IoU / clDice
#   2. road IoU / relaxed F1 / clDice for every SpaceNet city (masks already exist; SAM-Road is not re-run)
#   3. one combined table (results/full/all_runs.csv, summary_SN3/SN5/MASS.csv, table_all.txt)
#   4. commit the CSVs, logs and scripts (no images) and push, Shiva as author, Bhoomi as co-author
# Usage: cd ~/roadconnect && nohup sh code/night_queue.sh > results/night_queue.log 2>&1 &
cd ~/roadconnect || exit 1
. venv/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "waiting for SpaceNet queues  $(date +%H:%M)"
while pgrep -f "run_all_sn3.sh|run_city.sh" >/dev/null; do sleep 120; done
echo "SpaceNet queues finished  $(date +%H:%M)"

sh code/run_mass.sh > results/run_MASS.log 2>&1
tail -n 1 results/run_MASS.log

for d in data/full/AOI_*; do
  c=$(basename $d)
  CITY=$c BASE=$d OUT=results/full/$c SAM_SIZE=400 GSD=0.3 sh code/judge2.sh > results/judge2_$c.log 2>&1
  tail -n 1 results/judge2_$c.log
done

python code/table_all.py > results/table_all.txt 2>&1
cat results/table_all.txt

git add code/*.py code/*.sh
git add -f results/full/all_runs.csv results/full/summary_*.csv results/table_all.txt results/*.log \
  results/full/*/table.csv results/full/*/*/apls.csv results/full/*/*/mask.csv \
  data/full/*/baselines.csv data/full/*/manifest.csv data/full/*/decoded/*/picks.csv \
  data/full/*/decoded/*/ladder.csv colour_maps/*.npy 2>/dev/null
if git diff --cached --quiet; then
  echo "nothing to commit"
else
  git diff --cached --name-only | grep -vE "\.(csv|log|txt|py|sh|npy)$" && { echo "unexpected file types staged, not committing"; git reset -q; }
  git -c user.name="Shiva Nema" -c user.email="nemashiva2007@gmail.com" commit -q \
    -m "Baselines on all datasets: SpaceNet 3 (4 cities), SpaceNet 5 (Moscow, Mumbai), Massachusetts; APLS + IoU/clDice; combined tables" \
    -m "Co-authored-by: Bhoomi Rathi <bhoomirathi28@gmail.com>" && echo "committed $(git log --oneline -1)"
  git push && echo "pushed" || echo "PUSH FAILED (commit is saved locally; run git push tomorrow)"
fi
echo "NIGHT_DONE $(date +%H:%M)"
