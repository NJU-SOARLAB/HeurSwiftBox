#!/usr/bin/env bash
# Refit the standalone C files in a cache separate from the shipped models.
set -euo pipefail
cd "$(dirname "$0")/.."
export SB_DATA=${SB_DATA:-$PWD/data}
export SB_WORK=${SB_WORK:-$PWD/work}/compact-fit
export SB_COCO=0 PYTHONPATH="$PWD/build:$PWD/training:$PWD/tools:$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=${SB_BLAS_THREADS:-1} OMP_NUM_THREADS=${OMP_NUM_THREADS:-12}
mkdir -p "$SB_WORK"
sh training/build.sh
fit_s10() {
  bash mini/s10/reproduce.sh
}
fit_c100() {
  python -u mini/c100/fit.py
}
fit_pin() {
  python -u mini/pin/fit.py
  cmp "$SB_WORK/pin.S" mini/pin/detector.S
}
fit_seed() {
  python -u mini/seed/fit.py --out "$SB_WORK/seed.c"
}
fit_fold() {
  python -u mini/fold/train.py
}
fit_sweep() {
  python -u mini/sweep/train.py
}
fit_byte() {
  python -u mini/byte/train.py --jobs 8
  python mini/byte/pack.py --out "$SB_WORK/byte.c"
  python mini/byte/pack.py --fixed --out "$SB_WORK/c320.c"
}
fit_lite() {
  python mini/lite/materialize.py
  python -u mini/lite/cache.py
  python -u mini/lite/learn.py --mine
  python -u mini/lite/learn.py --tag l2 --base lfit:1 lflip:1 lhard:2 --rounds 65 --lam .035 --power .5 --low .59 --ignore .42 --bg .72
  python -u mini/lite/quant.py --source l2 --levels 3 9 --norm abs --offset .055
  python -u mini/lite/pack.py --level 3 --out "$SB_WORK/trit.c"
  python -u mini/lite/pack.py --level 9 --out "$SB_WORK/lite.c"
}
case ${1:-all} in
  s10|duo) fit_s10;;
  c100|pin|seed|fold|sweep|byte|lite) "fit_$1";;
  all) fit_c100;fit_pin;fit_seed;fit_fold;fit_sweep;fit_byte;fit_lite;fit_s10;;
  *) echo "Expected c100, pin, seed, fold, sweep, byte, lite, s10, duo or all" >&2; exit 2;;
esac
python mini/pack_source.py "$SB_WORK"
fail=0
for file in "$SB_WORK"/*.c;do
   original="mini/release/${file##*/}"
   if [[ -e "$original" ]] ;then
     wc -c "$file"
     cmp "$file" "$original" || fail=1
   fi
done
exit "$fail"
