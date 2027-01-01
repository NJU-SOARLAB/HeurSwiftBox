#!/bin/sh
# Freestanding Wasm, no linked libraries. The same C file can be compiled
# into a host library for regression tests.
set -eu
file=$1
name=${file%.c}
stack=65536
case "${name##*/}" in
  sweep|weave|s10) stack=393216;;
esac
"${CC:-cc}" -std=c11 -O3 -ffp-contract=off -fno-math-errno -Wall -Wextra -fPIC -shared "$file" -o "$name.so"
python -m ziglang cc -std=c11 -Oz -ffp-contract=off -fno-math-errno -flto -mbulk-memory -target wasm32-freestanding -nostdlib \
 -fno-stack-protector -fno-sanitize=all -Wl,--no-entry -Wl,--strip-all -Wl,--export=d \
 -Wl,--export-memory -Wl,-z,stack-size="$stack" -Wl,--initial-memory=$((stack+65536)) "$file" -o "$name.wasm"
wc -c "$file" "$name.wasm"
