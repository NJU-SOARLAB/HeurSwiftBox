#!/bin/sh
# Development-only C++ helpers for fitting and quantization. Not needed by the detector.
set -eu
cd "$(dirname "$0")/.."
output=build
flags=''
if [ "${SB_COCO:-0}" = 1 ]; then output=build/coco; flags=-DSB_COCO80; fi
mkdir -p "$output"
ext=$(python -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))')
# Build to temporary paths; a running experiment may have the old code mapped.
cxx=${CXX:-c++}
"$cxx" $flags -Wall -Wextra -shared -fPIC -std=c++17 -O3 -march=native -ffast-math \
  -fvisibility=hidden -Isrc -Iinclude $(python -m pybind11 --includes) training/bind.cpp \
  -o "$output/_sb.tmp$ext"
mv "$output/_sb.tmp$ext" "$output/_sb$ext"
for module in boost rounding; do
  name=$module
  if [ "$module" = boost ]; then name=learn; fi
  "$cxx" -O3 -ffast-math -march=native -fopenmp -std=c++17 -shared -fPIC \
    "training/$module.cpp" -o "build/$name.tmp.so"
  mv "build/$name.tmp.so" "build/$name.so"
done
