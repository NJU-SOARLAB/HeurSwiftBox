#!/usr/bin/env bash
# Single-file Wasm per engine, with no imported functions or system calls.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
build_engine() {
  local target=$1
  shift
  local flags=(-target wasm32-wasi "${SB_OPT:--Oz}" -flto -ffast-math -DNDEBUG -fno-exceptions -fno-rtti -fno-threadsafe-statics -DSB_BROWSER -fno-stack-protector -mbulk-memory -fno-unroll-loops "$@")
  local file
  for file in src/core.cpp web/bridge.cpp web/heap.cpp; do
    python -m ziglang c++ "${flags[@]}" -std=c++17 -Iinclude -Isrc -c "$file" -o "$out/${file##*/}.o"
  done
  python -m ziglang cc "${flags[@]}" -Wl,--no-entry -nostdlib -Wl,--export-memory -Wl,-z,stack-size=1048576 \
    -Wl,--export=sb_buffer -Wl,--export=sb_open -Wl,--export=sb_run -Wl,--export=sb_results \
    -Wl,--export=sb_dimensions -Wl,--export=sb_label -Wl,--strip-all \
    "$out"/{core,bridge,heap}.cpp.o -o "$out/raw.wasm"
  if [[ -n ${WASM_OPT:-} ]];then
    "$WASM_OPT" --enable-simd --enable-bulk-memory --enable-bulk-memory-opt \
       --enable-sign-ext --enable-nontrapping-float-to-int --enable-mutable-globals --enable-reference-types --enable-multivalue \
       --closed-world -Oz --converge "$out/raw.wasm" -o "$out/optimized.wasm"
    mv "$out/optimized.wasm" "build/$target.wasm"
  else
    mv "$out/raw.wasm" "build/$target.wasm"
  fi
  wc -c "build/$target.wasm"
}
build_engine swiftbox -msimd128
if [[ ${1:-} = --extra ]]; then
  build_engine swiftbox80 -DSB_COCO80=1 -msimd128
  build_engine swiftbox-scalar
  build_engine swiftbox80-scalar -DSB_COCO80=1
fi
