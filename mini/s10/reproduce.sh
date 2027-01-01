#!/usr/bin/env bash
# Reference fitting pipeline. The shipped C and Wasm files are read-only here.
set -euo pipefail
cd "$(dirname "$0")/../.."
export SB_WORK=${SB_WORK:-$PWD/work/compact-fit} SB_DATA=${SB_DATA:-$PWD/data}
export SB_COCO=0 SB_COCO_LIMIT=0 SB_COCO_FROM=0
export PYTHONPATH="$PWD/build:$PWD/training:$PWD/tools:$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=${SB_BLAS_THREADS:-1} OMP_NUM_THREADS=${OMP_NUM_THREADS:-12}
mkdir -p build/mini "$SB_WORK"
if ! python -c 'import _sb' 2>/dev/null;then sh training/build.sh;fi
"${CC:-cc}" -std=c11 -O3 -march=native -ffast-math -fPIC -shared mini/s10/sample.c -o build/mini/s10_sample.tmp.so
"${CXX:-c++}" -std=c++17 -O3 -march=native -ffast-math -fopenmp -fPIC -shared mini/s10/rounding.cpp -o build/mini/s10_round.tmp.so
mv build/mini/s10_sample.tmp.so build/mini/s10_sample.so
mv build/mini/s10_round.tmp.so build/mini/s10_round.so
if [[ ! -f $SB_WORK/extra-ids.npy ]];then python -u training/extra.py;fi
python -u mini/s10/fit.py
python -u mini/s10/quantize.py
python -u mini/s10/calibration.py
for name in s10 duo;do
    cmp "$SB_WORK/$name.c" "mini/release/$name.c"
    sha256sum "$SB_WORK/$name.c"
done
cmp "$SB_WORK/scores.json" mini/s10/scores.json
