"""Emit and verify the byte-counted S10 and Duo detectors.

The C literal contains all fitted data. Wasm uses a 40-byte bitmap for 320
center values, signed header fields and the same trits in binary radix.
"""

import argparse
import ast
from pathlib import Path
import json
import os
import re
import struct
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
MODELS = {"s10": 8, "duo": 16}
HEADER = 620
COEFFICIENTS = 1168 * 20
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
SLOPES = (
    "PEAK",
    "BEST",
    "MEAN",
    "SPREAD",
    "SUPPORT",
    "GATE",
    "RAW",
    "NORM",
    "RATIO",
    "SUM",
)


def encode(codes, radix, seed=0, total=8):
    """Reverse rANS. Each sign gets a count of one, zero gets the rest."""
    state = 100000 * total + seed
    out = bytearray()
    for t in reversed(codes):
        f = 1 if t else total - 2
        while state >= 100000 * radix * f:
            state, digit = divmod(state, radix)
            out.append(digit)
        state, residual = divmod(state, f)
        state = state * total + residual + (2 if not t else int(t > 0))
    while state:
        state, digit = divmod(state, radix)
        out.append(digit)
    return bytes(reversed(out))


def decode(data, radix, total=8):
    state = pos = 0
    trits = []
    for _ in range(COEFFICIENTS):
        while state < 100000 * total:
            if pos >= len(data) or not 0 <= data[pos] < radix:
                raise ValueError("invalid entropy data")
            state = state * radix + data[pos]
            pos += 1
        state, symbol = divmod(state, total)
        trits.append(2 * symbol - 1 if symbol < 2 else 0)
        if symbol >= 2:
            state = state * (total - 2) + symbol - 2
    if pos != len(data):
        raise ValueError("excess digits")
    return trits


def printable(header, codes, name="s10"):
    if len(header) != HEADER or not all(35 <= t <= 126 for t in header):
        raise ValueError("invalid header")
    if len(codes) != COEFFICIENTS or set(codes) != {-1, 0, 1}:
        raise ValueError("invalid ternary template")
    total = MODELS[name]

    # A different terminal state can avoid backslashes in the literal.
    def pack(i):
        stream = encode(codes, 92, i * 967, total)
        return header + bytes(v + 35 for v in stream)

    data = min(map(pack, range(120)), key=lambda b: len(quoted(b)))
    if decode(bytes(v - 35 for v in data[HEADER:]), 92, total) != list(codes):
        raise AssertionError("printable encoding did not round-trip")
    return data


def binary(data, name="s10"):
    total = MODELS[name]
    if len(data) <= HEADER or not all(35 <= t <= 126 for t in data):
        raise ValueError("malformed printable table")
    trits = decode(bytes(v - 35 for v in data[HEADER:]), 92, total)
    stream = encode(trits, 256, total=total)
    if trits != decode(stream, 256, total):
        raise AssertionError("binary encoding did not round-trip")
    header = bytearray(40)
    for i, v in enumerate(data[:320]):
        if v != 80:
            header[i // 8] |= 1 << (i % 8)
            header.append((v - 80) & 255)

    def append(first, last, bias):
        header.extend((v - bias) & 255 for v in data[first:last])

    append(320, 352, 35)
    append(352, 384, 80)
    append(384, 500, 35)
    for c in range(20):
        header.extend(struct.pack("<h", 90 * data[500 + c] + data[520 + c] - 7235))
    append(540, 560, 127)
    append(560, 620, 80)
    result = bytes(header) + stream
    if unpack_header(result) != data[:HEADER]:
        raise AssertionError("binary header did not round-trip")
    return result


def unpack_header(payload):
    cursor = 40
    raw = bytearray()
    for i in range(320):
        nonzero = (payload[i // 8] >> (i % 8)) & 1
        raw.append((80 + payload[cursor]) % 256 if nonzero else 80)
        cursor += nonzero
    for size, shift in ((32, 35), (32, 80), (116, 35)):
        raw.extend((v + shift) % 256 for v in payload[cursor : cursor + size])
        cursor += size
    biases = [v + 4050 for v in struct.unpack_from("<20h", payload, cursor)]
    raw.extend(v // 90 + 35 for v in biases)
    raw.extend(v % 90 + 35 for v in biases)
    cursor += 40
    raw.extend((v + 127) % 256 for v in payload[cursor : cursor + 20])
    raw.extend((v + 80) % 256 for v in payload[cursor + 20 : cursor + 80])
    return bytes(raw)


def quoted(data):
    return literal(data).replace("??", "?\\077")


def read_table(file):
    strings = re.findall(rb'"(?:\\.|[^"\\])*"', file.read_bytes())
    if len(strings) != 1:
        raise ValueError("expected one C string")
    return ast.literal_eval("b" + strings[0].decode("ascii"))


def coefficients(scores):
    # The shared regression uses the mean class margin. Inference already
    # has the sum, so fold division by 20 into its coefficient.
    if len(scores) != len(SLOPES):
        raise ValueError("unexpected number of calibration slopes")
    for i, (key, value) in enumerate(zip(SLOPES, scores)):
        value = round(float(value), 3)
        if i in (2, 3, 4):
            value *= -1
        if i == 9:
            value /= 20
        code = format(value, ".7g")
        if "." not in code and "e" not in code:
            code += "."
        code = re.sub(r"^(-?)0\.", r"\1.", code)
        yield f"-D{key}={code}f"


def emit(
    data,
    output,
    name="s10",
    *,
    packed=False,
    simd=False,
    readable=False,
    calibration=False,
    scores=None,
    four_scales=False,
):
    total = MODELS[name]
    head = 40 + sum(v.bit_count() for v in data[:40]) if packed else 320
    flags = [
        f"-DLOWER={100000 * total}",
        f"-DTOTAL={total}",
        f"-DZEROS={total - 2}",
        f"-DHEAD={head}",
        f"-DOBJECT={head + 32}",
        f"-DST={head + 64}",
        f"-DBIAS={head + 160}",
        f"-DINTERCEPT={head + 180}",
        f"-DINTERCEPT2={head + 200}",
        f"-DCAL={head + 220}",
        f"-DDATA={head + 240}",
    ]
    if four_scales:
        flags.append("-DS10_FOUR_SCALES")
    if packed:
        flags.append("-DS10_PACKED")
    if simd:
        flags.append("-DS10_SIMD")
    if calibration:
        flags.append("-DS10_CALIBRATION")
    else:
        if scores is None:
            scores = json.loads((HERE / "scores.json").read_text())[name]
        flags.extend(coefficients(scores))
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
        program = program.replace("(352 * 5)", "1760")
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


def wasm(data, out, stage, name="s10", *, simd=True, scores=None, mask=""):
    src = stage / "binary.c"
    obj, raw = stage / "program.o", stage / "raw.wasm"
    emit(binary(data, name), src, name, packed=True, simd=simd, scores=scores)
    if mask:
        with src.open("a", encoding="ascii") as f:
            f.write("\n" + mask)
    flags = """
        -std=c11 -Oz -g0 -ffp-contract=off -fno-math-errno -flto=thin -fno-honor-nans
        -fno-signed-zeros -fno-slp-vectorize -fno-vectorize -mbulk-memory
        -target wasm32-freestanding -nostdlib -fno-stack-protector -fno-sanitize=all
    """.split()
    if simd:
        flags.append("-msimd128")
    # Place the read-only data close to zero for short Wasm immediates.
    # The zero address stays reserved. SIMD runs on independent channels.
    ld = """
        --no-entry --strip-all --export=d --export-memory --global-base=1 -z stack-size=524288
        --lto-O2 -mllvm -vectorize-slp=false -mllvm -vectorize-loops=false
    """.split()
    zig = [sys.executable, "-m", "ziglang"]
    if mask:
        ld.append("--export=m")
    subprocess.run([*zig, "cc", *flags, "-c", src, "-o", obj], check=True)
    subprocess.run([*zig, "wasm-ld", *ld, obj, "-o", raw], check=True)
    subprocess.run(
        [
            os.environ.get("WASM_OPT") or "wasm-opt",
            "--all-features",
            "-Oz",
            "--converge",
            raw,
            "-o",
            out,
        ],
        check=True,
    )


def rebuild(target, data, source_only=False, check=False, name="s10", scores=None):
    with tempfile.TemporaryDirectory() as temp:
        stage = Path(temp)
        c = stage / f"{name}.c"
        emit(data, c, name, scores=scores)
        files = [c]
        if not source_only:
            for simd, suffix in ((True, ""), (False, "-scalar")):
                module = stage / f"{name}{suffix}.wasm"
                wasm(data, module, stage, name, simd=simd, scores=scores)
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
    ap.add_argument("--model", choices=MODELS, help="By default rebuild both variants")
    ap.add_argument(
        "--readable", type=Path, help="Emit unminified C for --model, default S10"
    )
    a = ap.parse_args()
    for key in [a.model] if a.model else MODELS:
        data = read_table(RELEASE / (key + ".c"))
        if a.readable and key == (a.model or "s10"):
            emit(data, a.readable, key, readable=True)
        rebuild(a.out, data, a.source_only, a.check, key)
