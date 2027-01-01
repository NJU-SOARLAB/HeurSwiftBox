"""Pack Duo and SwiftMask as a self-contained C file or one Wasm module."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mini/s10"))
import package

RELEASE = ROOT / "mask/release"
DETECTOR = ROOT / "mini/release/duo.c"


def expand(source):
    code = subprocess.check_output(
        [os.environ.get("CC", "cc"), "-std=c11", "-E", "-P", source], text=True
    )
    return package.CPP.findall(code)


def combine(out, check=False, source_only=False):
    # Expand both local macro dictionaries before making a shared one. The
    # mask's static colour bucket helper and the detector entry point are
    # both called d. Only rename the former. Both define U and F identically.
    kernel = expand(RELEASE / "swiftmask.c")
    types = package.CPP.findall("typedef float F;typedef unsigned char U;")
    if kernel[: len(types)] != types or "Y" in kernel or kernel.count("d") != 3:
        raise ValueError("unexpected mask helper names")
    tail = ["Y" if k == "d" else k for k in kernel[len(types) :]]
    tokens = expand(DETECTOR) + tail
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        c = stage / "duomask.c"
        c.write_text(package.fmt(tokens), encoding="ascii")
        package.compact(c)
        text = package.remove_costly_definitions(c.read_text()).rstrip()
        if len(text) < c.stat().st_size:
            c.write_text(text, encoding="ascii")
        if expand(c) != tokens:
            raise ValueError("C stream changed after merging")
        files = [c]
        if not source_only:
            data = package.read_table(DETECTOR)
            for simd, suffix in ((True, ""), (False, "-scalar")):
                module = stage / f"duomask{suffix}.wasm"
                package.wasm(
                    data, module, stage, "duo", simd=simd, mask=package.fmt(tail)
                )
                files.append(module)
        for f in files:
            n = f.stat().st_size
            print(f.name, n, "bytes")
            if n >= 10000:
                raise ValueError("combined program exceeds the 10,000-byte budget")
            if check:
                if f.read_bytes() != (out / f.name).read_bytes():
                    raise ValueError(f"rebuild differs for {f.name}")
            else:
                out.mkdir(exist_ok=True, parents=True)
                (out / f.name).write_bytes(f.read_bytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=RELEASE)
    p.add_argument("--check", action="store_true")
    p.add_argument("--source-only", action="store_true")
    a = p.parse_args()
    combine(a.out, a.check, a.source_only)
