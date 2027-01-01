#!/bin/sh
# All data used during inference is already in each source. Compiler output
# includes memory and the single d function. No host arithmetic is imported.
set -eu
cd "$(dirname "$0")/.."
mkdir -p build/mini
for name in c100 pin seed byte c320 lite trit grain fold sweep weave; do
   cp "mini/release/$name.c" "build/mini/$name.c"
   sh mini/compile.sh "build/mini/$name.c"
   if [ -n "${WASM_OPT:-}" ]; then
      set -- --all-features -Oz
      case "$name" in sweep|weave) set -- "$@" --converge;; esac
      "$WASM_OPT" "$@" "build/mini/$name.wasm" -o "mini/release/$name.wasm"
   else
      cp "build/mini/$name.wasm" "mini/release/$name.wasm"
   fi
done
# Repack the same rANS symbols from printable to binary for each Wasm build.
python mini/s10/package.py --out build/mini
for name in s10 duo; do
   cmp "mini/release/$name.c" "build/mini/$name.c"
   "${CC:-cc}" -std=c11 -O3 -ffp-contract=off -fno-math-errno -fPIC -shared "mini/release/$name.c" -lm -o "build/mini/$name.so"
   cp "build/mini/$name.wasm" "build/mini/$name-scalar.wasm" mini/release/
done
python mask/combine.py
"${CC:-cc}" -std=c11 -O3 -ffp-contract=off -fno-math-errno -fPIC -shared mask/release/duomask.c -lm -o build/mini/duomask.so
wc -c mini/release/*.c mini/release/*.wasm
