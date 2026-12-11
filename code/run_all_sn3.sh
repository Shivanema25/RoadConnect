#!/bin/sh
# Overnight queue: colour maps (train-only) for all 4 cities, then the full pipeline city by city.
# Paris full = the same 54 test+val tiles as the pilot, re-run with its train-only colour map for consistency.
# Usage:  cd ~/roadconnect && nohup sh code/run_all_sn3.sh > results/run_all_sn3.log 2>&1 &
cd ~/roadconnect || exit 1
. venv/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "start $(date +%H:%M)"
python code/colour_city_fit.py || exit 1
for c in ${CITIES:-AOI_5_Khartoum AOI_3_Paris AOI_2_Vegas AOI_4_Shanghai}; do
  sh code/run_city.sh $c > results/run_$c.log 2>&1
  tail -1 results/run_$c.log
done
echo "ALL_SN3_DONE $(date +%H:%M)"
