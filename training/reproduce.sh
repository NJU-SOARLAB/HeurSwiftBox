#!/usr/bin/env bash
# Refit the SBX8 family with public data. Files in models/ are never modified.
set -euo pipefail
cd "$(dirname "$0")/.."
target=${1:-swiftbox}
case $target in
  swiftbox|pocket|nano|all) ;;
  *) echo "Usage: bash training/reproduce.sh {swiftbox|pocket|nano|all}" >&2;exit 2;;
esac
export SB_WORK=${SB_WORK:-$PWD/work} SB_DATA=${SB_DATA:-$PWD/data}
export SB_COCO=0 SB_COCO_FROM=0 SB_COCO_LIMIT=0
export PYTHONPATH="$PWD/build:$PWD/training:$PWD/tools:$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=${SB_BLAS_THREADS:-1} OMP_NUM_THREADS=${OMP_NUM_THREADS:-12}
jobs=${SB_JOBS:-9}
mkdir -p "$SB_WORK"
for split in 2007/train 2007/val 2007/test 2012/trainval;do
  required="$SB_DATA/VOCdevkit/VOC${split%/*}/ImageSets/Main/${split#*/}.txt"
  [[ -f $required ]] || { echo "Missing $required" >&2; exit 1; }
done
for required in train2017.zip annotations/instances_train2017.json;do
  [[ -r $SB_DATA/$required ]] || { echo "Missing $SB_DATA/$required" >&2; exit 1; }
done
sh training/build.sh
cmake -S . -B "$SB_WORK/engine" -DSB_TESTS=OFF -DSB_CLI=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$SB_WORK/engine" --target swiftbox_lib -j 2
runtime="$SB_WORK/engine/libswiftbox.so"
source training/stages.sh
stage gate python -u training/filter.py
stage dedup python -u training/extra.py

refit() (
  local key=$1 dest=$SB_WORK k=24 bits=4 trees=166 steps=80 rate=.20
  case "$key" in
    swiftbox) k=48;bits=5;trees=150;rate=.205;;
    nano) k=10;trees=68;steps=48;rate=.285;;
  esac
  export SB_WORK="$dest/fit-$key"
  mkdir -p "$SB_WORK"
  cp "$dest/filter.npz" "$dest/extra-ids.npy" "$SB_WORK/"
  # The deduplication pass already indexed this exact image archive.
  cp "$dest/train2017-instances.npz" "$dest"/train2017-offsets-*.npy "$SB_WORK/"
  if [[ ${SB_RESUME:-0} != 1 ]];then
    rm -f "$SB_WORK"/{cs,ds,csw}-edge.npy
  fi
  stage vocabulary python -u training/vocabulary.py --k "$k" --bits "$bits"
  local common=(--density 0 --iou .55 --filter filter --words vs --jobs "$jobs")
  local fit=(--name fsf --power .48 --low .62 --ignore .44 --lam .081 --global-gain 1.27 --root 1.47 --bg .7 --rounds 50 --scale-weight 70 --short --jobs 8)
  stage fsf python -u training/samples.py --name fsf --split 12trainval "${common[@]}" --batch 42 --n 160 --bg 10 --pos 3 --flip --size 304
  stage cs python -u training/samples.py --name cs --split 07train "${common[@]}" --batch 42 --n 160 --eval
  stage ds python -u training/samples.py --name ds --split dev "${common[@]}" --batch 42 --n 160 --eval
  stage s6 python -u training/experiment.py --name fsf --power .48 --low .63 --ignore .46 --lam .11 --global-gain 1.35 --root 1.6 --bg .7 --rounds 40 --short --jobs 9 --save s6
  stage hard1 python -u training/mine.py --positives --jobs "$jobs"
  stage extra python -u training/samples.py --name coextra --split extra "${common[@]}" --n 92 --pool 840 --size 304 --batch 80 --cap 10 --bg 4 --pos 3
  stage a9 python -u training/experiment.py "${fit[@]}" --save a9 --extra hard1:1.2 coextra:.69
  stage hardwide python -u training/mine.py --wide --positives --source a9 --save hardwide --jobs "$jobs" --per-image 6
  stage fswide python -u training/samples.py --name fswide --split 12trainval "${common[@]}" --wide --batch 32 --n 260 --pool 2450 --bg 7 --pos 3
  stage csw python -u training/samples.py --name csw --split 07train "${common[@]}" --wide --batch 20 --n 324 --pool 3020 --eval
  if [[ $key == swiftbox ]]; then
    # End the first solver process before allocating a second full feature matrix.
    stage mix-pair-base python -u training/paired_fit.py base
    stage mix-pair-focused python -u training/paired_fit.py focused
    stage mix-pair python -u training/paired_fit.py blend
    stage sparse-pair python -u training/compact.py --source mix --save final --cache fsf --bits 3 --ternary --samples 49152 --jobs 7 --loops 10 --reg .17 --zero-limit .61
  else
    stage mix python -u training/experiment.py "${fit[@]}" --save mix --trees 172 --lr .195 --extra hard1:1.2 coextra:.69 hardwide:1.45 fswide:.96
    stage ternary python -u training/compact.py --source mix --save final --cache fsf --bits 3 --ternary --samples 49152 --jobs 7 --loops 8 --reg .19
  fi
  stage forest python -u training/experiment.py --name fsf --save final --resume --cal-wide csw --trees "$trees" --lr "$rate" --short --jobs 7
  stage encode python training/export.py final --steps "$steps" --trees "$trees"
  if [[ $key == swiftbox ]]; then
    "${CXX:-c++}" -std=c++17 -O3 -ffast-math -DNDEBUG -fPIC -shared -Iinclude -Isrc \
      -DSB_CALIBRATION_VIEWS src/core.cpp -o "$SB_WORK/views.so"
    stage calibrate-pair python -u training/calibrate.py "$SB_WORK/final-v8.sbx" "$SB_WORK/adjusted.sbx" --library "$SB_WORK/views.so" --reg 90 --cross-library "$SB_WORK/views.so" --cross-weight .5 --jobs "$jobs"
    stage localize python -u training/localize.py "$SB_WORK/adjusted.sbx" "$dest/$key.sbx" --library "$runtime" --jobs "$jobs"
  else
    stage adjust python -u training/calibrate.py "$SB_WORK/final-v8.sbx" "$dest/$key.sbx" --library "$runtime" --jobs "$jobs"
  fi
  sha256sum "$dest/$key.sbx"
  stage validation python -u tools/eval_voc.py --lib "$runtime" --model "$dest/$key.sbx" --split dev --jobs "$jobs" --preset quality --short --save "$dest/dev-$key"
)
if [[ "$target" == all ]];then
  for key in nano pocket swiftbox;do refit "$key";done
else
  refit "$target"
fi
