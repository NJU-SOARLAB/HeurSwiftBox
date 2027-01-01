#!/bin/sh
# Build the native examples and Python bindings from a Linux checkout.
set -eu
cd "$(dirname "$0")/.."
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSB_EXTRA=ON "$@"
cmake --build build --parallel "${JOBS:-4}"
if [ "${SB_STRIP:-0}" = 1 ]; then
    for target in swiftbox swiftbox-80 swiftbox-mini swiftbox-nano libswiftbox.so libswiftbox80.so; do
        if [ -f "build/$target" ]; then
            strip --strip-unneeded "build/$target"
        fi
    done
fi
ctest --test-dir build --output-on-failure
mkdir -p build/mini
for source in mini/release/*.c mask/release/duomask.c; do
    name=${source##*/}
    "${CC:-cc}" -std=c11 -O3 -ffp-contract=off -fno-math-errno -fPIC -shared \
        "$source" -lm -o "build/mini/${name%.c}.so"
done
if [ "$(uname -sm)" = "Linux x86_64" ] && command -v objcopy >/dev/null; then
    sh mini/pin/build.sh
    sh mini/seed/build.sh
fi
