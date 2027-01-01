"""Emit the portable S10 C submission and its self-contained Wasm counterpart.

The single C string is authoritative. Rebuilding the Wasm decodes every trit,
then encodes the same trits in radix 256. The header stays byte-for-byte intact.
"""

import argparse
import ast
from pathlib import Path
import os
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "mini"), str(ROOT / "tools")]
from amalgamate import CPP, remove_costly_definitions
from dictionary import fmt
from emit import literal
from pack_source import compact

RELEASE = ROOT / "mini/release"
HEADER = 560
COEFFICIENTS = 1168 * 20
TOTAL = 8
LOWER = 100000 * TOTAL
SOURCE_NAMES = dict(
    grid="D",
    words="E",
    anchors="I",
    level="l",
    patch="J",
    obj="G",
    gate="M",
    geom="O",
    describe="P",
    norm="g0",
    peak="G",
    flip="F0",
    map="m",
    dic="a",
    out="o",
    sd="D",
    step="H0",
    scratch="y0",
)


def encode(codes, radix, seed=0):
    """Reverse rANS. -1 and +1 have unit frequency. Zero gets the rest."""
    state = LOWER + seed
    out = bytearray()
    for t in reversed(codes):
        f = 1 if t else TOTAL - 2
        while state >= LOWER // TOTAL * radix * f:
            state, digit = divmod(state, radix)
            out.append(digit)
        state, residual = divmod(state, f)
        state = state * TOTAL + residual + (2 if not t else int(t > 0))
    while state:
        state, digit = divmod(state, radix)
        out.append(digit)
    return bytes(reversed(out))


def decode(data, radix):
    state = pos = 0
    trits = []
    for _ in range(COEFFICIENTS):
        while state < LOWER:
            if pos >= len(data) or data[pos] >= radix:
                raise ValueError("invalid S10 payload")
            state = state * radix + data[pos]
            pos += 1
        state, symbol = divmod(state, TOTAL)
        trits.append(2 * symbol - 1 if symbol < 2 else 0)
        if symbol >= 2:
            state = state * (TOTAL - 2) + symbol - 2
    if pos != len(data):
        raise ValueError("excess digits")
    return trits


def printable(header, codes):
    if len(header) != HEADER or not all(35 <= t <= 126 for t in header):
        raise ValueError("invalid S10 header")
    if len(codes) != COEFFICIENTS or set(codes) != {-1, 0, 1}:
        raise ValueError("invalid ternary template")

    # Alternative terminal states trade only the number of string escapes.
    def pack(i):
        stream = encode(codes, 92, i * 967)
        return header + bytes(v + 35 for v in stream)

    data = min(map(pack, range(120)), key=lambda b: len(quoted(b)))
    if decode(bytes(v - 35 for v in data[HEADER:]), 92) != list(codes):
        raise AssertionError("printable encoding did not round-trip")
    return data


def binary(data):
    trits = decode(bytes(v - 35 for v in data[HEADER:]), 92)
    stream = encode(trits, 256)
    if trits != decode(stream, 256):
        raise AssertionError("binary encoding did not round-trip")
    return data[:HEADER] + stream


def quoted(data):
    # An octal escape protects the second question mark from C11 trigraphs.
    return literal(data).replace("??", "?\\077")


def read_table(file):
    strings = re.findall(rb'"(?:\\.|[^"\\])*"', file.read_bytes())
    if len(strings) != 1:
        raise ValueError("expected one C string")
    return ast.literal_eval("b" + strings[0].decode("ascii"))


def emit(data, output, packed=False, readable=False, calibration=False):
    flags = [f"-DLOWER={LOWER}", f"-DTOTAL={TOTAL}", f"-DZEROS={TOTAL - 2}"]
    if packed:
        flags.append("-DS10_PACKED")
    if calibration:
        flags.append("-DS10_CALIBRATION")
    program = subprocess.check_output(
        [
            os.environ.get("CC", "cc"),
            "-E",
            "-P",
            "-xc",
            "-std=c11",
            *flags,
            str(HERE / "detector.c.in"),
        ],
        text=True,
    )
    if not readable and not packed and not calibration:
        program = program.replace("(352 * 4)", "1408")
        program = fmt([SOURCE_NAMES.get(t, t) for t in CPP.findall(program)])
        output.write_text(program)
        compact(output)
        program = output.read_text()
        short = remove_costly_definitions(program).rstrip()
        if len(short) < len(program):
            program = short
    if program.count("@DATA@") != 1:
        raise AssertionError("missing table placeholder")
    output.write_text(program.replace("@DATA@", quoted(data)), encoding="ascii")
    if read_table(output) != data:
        raise AssertionError("C string changed")


def wasm(data, out, stage):
    src = stage / "binary.c"
    raw = stage / "raw.wasm"
    emit(binary(data), src, packed=True)
    flags = "-std=c11 -Oz -ffp-contract=off -fno-math-errno -flto -fno-honor-nans -fno-signed-zeros -mbulk-memory -target wasm32-freestanding -nostdlib -fno-stack-protector -fno-sanitize=all -Wl,--no-entry -Wl,--strip-all -Wl,--export=d -Wl,--export-memory -Wl,-z,stack-size=393216"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "ziglang",
            "cc",
            *flags.split(),
            str(src),
            "-o",
            str(raw),
        ],
        check=True,
    )
    subprocess.run(
        [
            os.environ.get("WASM_OPT") or "wasm-opt",
            "--all-features",
            "-Oz",
            "--converge",
            str(raw),
            "-o",
            str(out),
        ],
        check=True,
    )


def rebuild(target, data, source_only=False, check=False):
    with tempfile.TemporaryDirectory() as temp:
        stage = Path(temp)
        c = stage / "s10.c"
        emit(data, c)
        files = [c]
        if not source_only:
            module = stage / "s10.wasm"
            wasm(data, module, stage)
            files.append(module)
        for path in files:
            print(path.name, path.stat().st_size, "bytes")
            dest = target / path.name
            if check and path.read_bytes() != dest.read_bytes():
                raise ValueError(f"rebuild differs for {dest}")
        if not check:
            target.mkdir(exist_ok=True, parents=True)
            for path in files:
                (target / path.name).write_bytes(path.read_bytes())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=RELEASE)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--source-only", action="store_true")
    ap.add_argument(
        "--readable", type=Path, help="also emit the unminified algorithm and table"
    )
    a = ap.parse_args()
    data = read_table(RELEASE / "s10.c")
    if a.readable:
        emit(data, a.readable, readable=True)
    rebuild(a.out, data, a.source_only, a.check)
