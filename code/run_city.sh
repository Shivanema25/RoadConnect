#!/bin/sh
# Full baseline pipeline for one SpaceNet 3 city (test + validation tiles), one step at a time.
# Each finished step leaves a marker in data/full/<city>/.done_<step>, so a rerun resumes where it stopped.
#   prep (train-only colour map) -> JPEG/WebP/JPEG2000 -> 4 CompressAI models -> AFP-GIC ladder + picks
#   -> SAM-Road + APLS for every codec x bitrate -> table
# Usage:  nohup sh code/run_city.sh AOI_2_Vegas > results/run_AOI_2_Vegas.log 2>&1 &
CITY=$1
[ -z "$CITY" ] && { echo "usage: sh code/run_city.sh <AOI_x_City>"; exit 1; }
cd ~/roadconnect || exit 1
. venv/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
D=data/full/$CITY
RES=results/full/$CITY
mkdir -p $D $RES

step() {  # $1 = name, rest = command
  name=$1; shift
  if [ -f $D/.done_$name ]; then echo "== $name: already done"; return 0; fi
  echo "== $name  $(date +%H:%M)"
  if "$@"; then touch $D/.done_$name; echo "== $name OK  $(date +%H:%M)"; else echo "== $name FAILED"; exit 1; fi
}

MAP=colour_maps/$CITY.npy
[ -f $MAP ] || { echo "missing $MAP: run code/colour_city_fit.py first"; exit 1; }
step prep python code/prep_v2.py --city $CITY --splits test,validation --out data/full --colour_map $MAP
N=$(ls $D/rgb8/*.png | wc -l)
echo "tiles: $N"
step classic python code/compress_baselines.py --pilot data/full --city $CITY --codecs jpeg,webp,jp2 --workers 4
step lic python code/lic_baselines.py --pilot data/full --city $CITY --verify 0
step afp python code/afp_batch.py --input $D/rgb8 --out $D/decoded/afp
step afp_pick python code/pick_rungs.py --ladder_dir $D/decoded/afp --codec afp --expect $N
CITY=$CITY BASE=$D OUT=$RES sh code/judge_baselines.sh
echo "CITY_DONE $CITY $(date +%H:%M)"
