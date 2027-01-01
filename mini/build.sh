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
# For S10 the compiler repacks the same rANS symbols from printable to binary.
python mini/s10/package.py --out build/mini
cmp mini/release/s10.c build/mini/s10.c
"${CC:-cc}" -std=c11 -O3 -ffp-contract=off -fno-math-errno -fPIC -shared mini/release/s10.c -lm -o build/mini/s10.so
cp build/mini/s10.wasm mini/release/s10.wasm
wc -c mini/release/*.c mini/release/*.wasm
