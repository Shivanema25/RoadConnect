#!/bin/bash
# CritStep full run on SpaceNet (SAM-Road split, 1 m/px). Every step resumes / skips finished work,
# so the script can simply be started again after a disconnect or crash.
#   start:  nohup bash code/critstep_pkg/critstep_queue.sh > /dev/null 2>&1 &
#   watch:  tail -f ~/roadconnect/critstep/queue.log
cd ~/roadconnect || exit 1
. venv/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH=$HOME/roadconnect/code/critstep_pkg
mkdir -p critstep
LOG=$HOME/roadconnect/critstep/queue.log
exec >> "$LOG" 2>&1
exec 9> "$HOME/roadconnect/critstep/.queue.lock"
flock -n 9 || { echo "$(date '+%F %T') another critstep_queue is already running, exit"; exit 1; }

QUALITIES=${QUALITIES:-"1 2 3 4 5 6"}
CS="python -m critstep.cli"
step() { echo; echo "===== $(date '+%F %T') $*"; "$@" || { echo "FAILED: $*"; exit 1; }; }

# one GPU job at a time: wait for any other experiment that is still running
while pgrep -f "python .*(rc_samroad2|qmap_road|croi_road2|rc_ablate|run_samroad2|lic_baselines)[.]py" > /dev/null; do
  echo "$(date '+%T') waiting for another GPU job to finish"; sleep 300
done

step $CS prep
step $CS train-teacher
for q in $QUALITIES; do
  step $CS train-codec --alpha 0 --qualities $q
  step $CS train-codec --alpha 3 --qualities $q
  [ "$q" = "$(echo $QUALITIES | cut -d' ' -f1)" ] && step $CS invariants --qualities $q
  step $CS run-arms --qualities $q
  step $CS judge
  step $CS table
done
echo "CRITSTEP_DONE $(date '+%F %T')"
