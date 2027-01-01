#!/usr/bin/env bash
# Refit the experimental 80-class engine on Linux. No val2017 images are used.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=${SB_WORK:-$PWD/work}
export SB_WORK="$dest/fit-coco80"
export SB_DATA=${SB_DATA:-$PWD/data}
export SB_COCO=1 SB_COCO_FROM=0 SB_COCO_LIMIT=60000
export OPENBLAS_NUM_THREADS=${SB_BLAS_THREADS:-1} OMP_NUM_THREADS=${OMP_NUM_THREADS:-12}
base_path="$PWD/build:$PWD/training:$PWD/tools:$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH="$PWD/build/coco:$base_path"
for file in train2017.zip annotations/instances_train2017.json; do
  [[ -f "$SB_DATA/$file" ]] || { echo "Missing $SB_DATA/$file" >&2; exit 1; }
done
mkdir -p "$SB_WORK"
sh training/build.sh
source training/stages.sh
# A previous 20-class fit may already have indexed this training archive.
for index in "$dest/train2017-instances.npz" "$dest"/train2017-offsets-*.npy;do
  if [[ -s $index ]];then cp "$index" "$SB_WORK/";fi
done
stage gate python -u training/filter.py --split cofit --val codev --images 9800 --size 288 --name fco --eval-count 1000 --jobs 9
stage vocabulary python -u training/vocabulary.py --images 6800 --patches 88 --k 32 --bits 5 --whiten .82 --size 288

# Use prefixes of the original JPEG order, independent of the label sets.
opts=(--words vs --n 160 --size 288 --density 0 --iou .55 --filter fco --steps 80 --pool 1450 --gate .96 --offset -1.55)
common=("${opts[@]}" --batch 64 --jobs 10)
stage f80 python -u training/samples.py --name f80 --split cofit "${common[@]}" --bg 4 --pos 2 --cap 10
stage c80 python -u training/samples.py --name c80 --eval --split cocal "${common[@]}"
stage d80 python -u training/samples.py --name d80 --eval --split codev "${common[@]}"
SB_COCO_FROM=60000 SB_COCO_LIMIT=84000 stage f81 python -u training/samples.py --name f81 --split cofit "${common[@]}" --bg 4 --pos 2 --cap 10
cal=(--name f80 --cal c80 --val d80 --cal-split cocal --split codev --top 5 --short --jobs 9)
stage c2 python -u training/experiment.py "${cal[@]}" --save c2 --extra f81:1 --trees 175 --rounds 50 --power .54 --low .63 --ignore .42 --lam .085 --root 1.45 --global-gain 1.1 --bg .7
stage hardc python -u training/mine.py --source c2 --filter fco --split cofit --save hardc --vocab vs --gate .96 --offset -1.55 --jobs 10 --per-image 4 --positives --limit 36000
stage c5 python -u training/experiment.py "${cal[@]}" --save c5 --trees 180 --extra f81:1 hardc:1.4 --rounds 55 --power .46 --low .6 --ignore .43 --lam .084 --root 1.37 --global-gain 1.2 --bg .75 --scale-weight 108

# Use the remaining training partition at five grid scales. Mine difficult
# candidates on the middle block, leaving both calibration and dev IDs out.
stage cw python -u training/samples.py --name cw --eval --split cocal "${common[@]}" --wide --n 324 --pool 3020
SB_COCO_FROM=84000 SB_COCO_LIMIT=0 stage f82 python -u training/samples.py --name f82 --split cofit "${common[@]}" --bg 4 --pos 2 --cap 10 --wide --n 235 --pool 2200
SB_COCO_FROM=60000 SB_COCO_LIMIT=84000 stage hw python -u training/mine.py --source c5 --filter fco --split cofit --save hw --vocab vs --gate .96 --offset -1.55 --jobs 9 --per-image 4 --positives --wide
stage c7 python -u training/experiment.py "${cal[@]}" --save c7 --trees 180 --power .46 --low .6 --ignore .43 --lam .084 --root 1.37 --global-gain 1.2 --bg .75 --scale-weight 108 --rounds 55 --extra f81:1 hardc:1.4 f82:1.14 hw:1.3 --jobs 8
stage ternary python -u training/compact.py --cache f80 --source c7 --save qt --bits 3 --ternary --zero-limit .60 --loops 8 --samples 36700 --jobs 8 --reg .18
stage forest python -u training/experiment.py "${cal[@]}" --save qt --trees 180 --cal-wide cw --resume --jobs 8
stage encode python training/export.py qt --steps 80 --trees 180
cmake -S . -B "$SB_WORK/engine" -DSB_EXTRA=ON -DSB_TESTS=OFF -DSB_CLI=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$SB_WORK/engine" --target swiftbox80_lib -j 2
runtime="$SB_WORK/engine/libswiftbox80.so"
stage adjust python -u training/calibrate.py "$SB_WORK/qt-v8.sbx" "$dest/coco80.sbx" --library "$runtime"
sha256sum "$dest/coco80.sbx"
stage validation python -u tools/eval_voc.py --lib "$runtime" --model "$dest/coco80.sbx" --split codev --preset quality --short --save "$dest/dev-coco80"
