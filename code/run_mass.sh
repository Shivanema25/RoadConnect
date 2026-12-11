#!/bin/sh
# Massachusetts Roads test split: same 8 baselines x 4 bitrates, scored with road IoU / relaxed F1 / clDice.
# Resumable: finished steps leave data/full/MASS/.done_<step>.
# Usage: nohup sh code/run_mass.sh > results/run_MASS.log 2>&1 &
cd ~/roadconnect || exit 1
. venv/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
D=data/full/MASS
mkdir -p $D results/full/MASS
step() {
  name=$1; shift
  if [ -f $D/.done_$name ]; then echo "== $name: already done"; return 0; fi
  echo "== $name  $(date +%H:%M)"
  if "$@"; then touch $D/.done_$name; echo "== $name OK  $(date +%H:%M)"; else echo "== $name FAILED"; exit 1; fi
}
step prep python code/prep_mass.py
N=$(ls $D/rgb8/*.png | wc -l)
echo "tiles: $N"
step classic python code/compress_baselines.py --pilot data/full --city MASS --codecs jpeg,webp,jp2 --workers 4
step lic python code/lic_baselines.py --pilot data/full --city MASS --verify 0
step afp python code/afp_batch.py --input $D/rgb8 --out $D/decoded/afp
step afp_pick python code/pick_rungs2.py --ladder_dir $D/decoded/afp --codec afp --expect $N
CITY=MASS BASE=$D OUT=results/full/MASS SAM_SIZE=0 GSD=1.0 sh code/judge2.sh
echo "MASS_DONE $(date +%H:%M)"
