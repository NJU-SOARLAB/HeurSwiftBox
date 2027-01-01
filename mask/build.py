"""Build and byte-check the standalone SwiftMask programs."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "mini"))
from pack_source import compact
from amalgamate import CPP
from dictionary import fmt

NAMES = dict(
    clip="c",
    bucket="d",
    pixels="p",
    offset="k",
    result="g",
    cols="w",
    rows="h",
    left="x",
    top="y",
    width="a",
    height="b",
    label="Q",
    seeds="o",
    prior="r",
    count="n",
    inside="t",
    iteration="k",
    state="z",
    hist="H",
    u="A",
    v="B",
    shift="e",
    front="A",
    back="B",
    bin="f",
    vote="g",
    weight="L",
)
CC = os.environ.get("CC", "cc")


def generate(dest):
    # Preprocess only our own headerless C file. The release remains valid C11.
    source = subprocess.check_output(
        [CC, "-std=c11", "-E", "-P", str(HERE / "kernel.c")], text=True
    )
    tokens = [NAMES.get(token, token) for token in CPP.findall(source)]
    text = fmt(tokens).rstrip()
    if CPP.findall(text) != tokens:
        raise RuntimeError("C token stream changed")
    dest.write_text(text, encoding="ascii")
    compact(dest)


def compile_wasm(path):
    wasm = path.with_suffix(".wasm")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "ziglang",
            "cc",
            "-std=c11",
            "-Oz",
            "-ffp-contract=off",
            "-fno-math-errno",
            "-flto",
            "-mbulk-memory",
            "-target",
            "wasm32-freestanding",
            "-nostdlib",
            "-fno-stack-protector",
            "-fno-sanitize=all",
            "-Wl,--no-entry",
            "-Wl,--strip-all",
            "-Wl,--export=m",
            "-Wl,--export-memory",
            "-Wl,-z,stack-size=65536",
            str(path),
            "-o",
            str(wasm),
        ],
        check=True,
    )
    if opt := os.environ.get("WASM_OPT"):
        subprocess.run(
            [opt, "--all-features", "-Oz", "--converge", str(wasm), "-o", str(wasm)],
            check=True,
        )
    return wasm


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--source-only", action="store_true")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "swiftmask.c"
        generate(path)
        files = [path]
        if not args.source_only:
            files.append(compile_wasm(path))
        for f in files:
            output = HERE / "release" / f.name
            print(f.name, f.stat().st_size, "B")
            if args.check:
                if output.read_bytes() != f.read_bytes():
                    raise SystemExit(f"{f.name} is different")
            else:
                output.parent.mkdir(exist_ok=True)
                output.write_bytes(f.read_bytes())


if __name__ == "__main__":
    main()
