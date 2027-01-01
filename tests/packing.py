"""Check compressed model boundaries, literal source builds and display-threshold invariance."""

import argparse, struct, sys, tempfile, subprocess, os
from pathlib import Path
import numpy as np, cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "training")]
from entropy import checksum
from swiftbox import Detector, _library


def check_boundaries(model, lib):
    blob = model.read_bytes()
    assert blob[:4] == b"SBX8"
    n, depth = struct.unpack_from("<II", blob, 36 + 48 * 2)
    # The first packed field contains the proposal trees' leaf values.
    scale = 36 + 48 * 2 + 10 + 2 + n * depth * 3
    freq = scale + n * 2
    state = freq + 2 * ((1 << 6) - 1)

    def damaged(start, replacement):
        return blob[:start] + replacement + blob[start + len(replacement) :]

    bad = [
        blob[:-1],
        blob[:-36],
        blob[:scale],
        blob[: freq - 1],
        blob + b"\0",
        blob[: state + 3],
        blob[: state + 8],
        damaged(freq, b"\x00\x00"),
        damaged(freq, b"\x01\x10"),
        damaged(state, b"\0" * 4),
        damaged(state, b"\xff" * 4),
        damaged(scale, b"\x00\x7c"),
        damaged(36, b"\x00\x7c"),
        damaged(16, struct.pack("<I", 3)),
        damaged(32, struct.pack("<I", 0x100)),
        damaged(20, struct.pack("<I", 9)),
        damaged(28, struct.pack("<I", 0)),
    ]
    for sample in bad:
        payload = sample[12:]
        data = struct.pack("<4sII", b"SBX8", len(payload), checksum(payload)) + payload
        h = lib.sb_create(data, len(data))
        if h:
            lib.sb_destroy(h)
            raise AssertionError(f"{model} accepted damaged payload")
    return len(bad)


def main(args, tmp):
    photos = [
        cv2.imread(str(ROOT / "examples" / name))
        for name in ["cyclist.webp", "cat.png"]
    ]
    photos += [
        np.random.default_rng(195).integers(0, 256, (h, w, 3), np.uint8)
        for w, h in [(576, 320), (318, 452), (321, 725)]
    ]
    if args.voc:
        from data import dataset

        photos += [im.pixels() for im in dataset("dev")[: args.voc]]
    for suffix in ("", "80"):
        full = args.lib_dir / f"libswiftbox{suffix}.so"
        lib = _library(full)
        tiny = tmp / f"portable{suffix}.so"
        subprocess.run(
            [
                os.getenv("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-ffast-math",
                "-fPIC",
                "-shared",
                str(ROOT / f"portable/swiftbox{suffix}.cpp"),
                "-o",
                str(tiny),
            ],
            check=True,
        )
        for name in ("coco80",) if suffix else ("swiftbox", "pocket", "nano"):
            m = ROOT / f"models/{name}.sbx"
            count = check_boundaries(m, lib)
            with (
                Detector(m, "quality", 0, library=tiny) as a,
                Detector(m, "quality", 0, library=full) as b,
            ):
                assert a.backend == "portable" and a.names == b.names
                for frame in photos:
                    original = a.detect(frame)
                    if b.backend == "portable":
                        assert original == b.detect(frame)
                    a.options.threshold = 0.4
                    selected = a.detect(frame)
                    assert selected == [
                        q for q in original if q.score >= a.options.threshold
                    ]
                    a.options.threshold = 0
            print(
                name,
                "malformed rejected",
                count,
                "portable build OK",
                "reference",
                b.backend,
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--lib-dir",
        type=Path,
        default=ROOT / "build",
        help="Use SB_PORTABLE=ON for exact single-file parity checks",
    )
    p.add_argument("--voc", type=int, default=0)
    with tempfile.TemporaryDirectory() as d:
        main(p.parse_args(), Path(d))
