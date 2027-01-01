#!/bin/sh
# Optional, Linux x86-64. The binary is for counting the complete code
# section. Tests load the regular linked ELF shared library.
set -eu
cd "$(dirname "$0")/../.."
mkdir -p build/mini
cc -c mini/pin/detector.S -o build/mini/pin-x64.o
cc -nostdlib -shared -Wl,-z,noexecstack build/mini/pin-x64.o -o build/mini/pin-x64.so
if readelf -r build/mini/pin-x64.o | grep -q R_X86; then
  echo 'Unexpected external reference in the standalone section' >&2; exit 1
fi
objcopy -j .text -O binary build/mini/pin-x64.o build/mini/pin-x64.bin
wc -c build/mini/pin-x64.bin
