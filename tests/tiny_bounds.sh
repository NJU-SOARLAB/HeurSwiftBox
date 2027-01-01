#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
for src in mini/release/*.c mask/release/duomask.c;do
    name=${src##*/}
    width=576 height=320 slots=20
    flags=()
    case $name in
        c100.c) width=512;flags+=(-DMARGINS);;
        pin.c) width=512;height=512;flags+=(-DPACKED);;
        seed.c) flags+=(-DCHAR_INPUT);;
        c320.c) width=568;;
        sweep.c|weave.c) slots=60;;
        s10.c|duo.c|duomask.c) width=512;height=384;slots=60;flags+=(-DWORKSPACE=4194304);;
        byte.c|lite.c|trit.c) width=0;;
    esac
    "${CC:-cc}" -O1 -std=c11 -ffp-contract=off -fno-math-errno -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all \
      "-DFIXED=$width" "-DHEIGHT=$height" "-DSLOTS=$slots" "${flags[@]}" tests/tiny_bounds.c "$src" -lm -o "$out/test"
    "$out/test"
    echo "PASS $name"
done
