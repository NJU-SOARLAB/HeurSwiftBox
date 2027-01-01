"""Measure S10's grid and box corrections on VOC 2007 val without refitting."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import package

ROOT = package.ROOT
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "python")]
os.environ["SB_COCO"] = "0"
from data import dataset, evaluate
from swiftbox_mini import MiniDetector, RASTERS


def trial(folder, table, four_scales, corrections):
    filename = f"grid{4 if four_scales else 5}-sides{int(corrections)}"
    source = folder / (filename + ".c")
    if not corrections:
        table = table[:560] + bytes([80]) * 60 + table[620:]
    package.emit(table, source, readable=True, four_scales=four_scales)
    lib = source.with_suffix(".so")
    subprocess.run(
        [
            os.environ.get("CC", "cc"),
            "-std=c11",
            "-O3",
            "-ffp-contract=off",
            "-fno-math-errno",
            "-shared",
            "-fPIC",
            str(source),
            "-lm",
            "-o",
            str(lib),
        ],
        check=True,
    )
    return lib


def run(folder, jobs):
    cv2.setNumThreads(1)
    images = dataset("dev")
    source = package.RELEASE / "s10.c"
    table = package.read_table(source)
    designs = [(four, offsets) for four in (True, False) for offsets in (False, True)]
    libs = [trial(folder, table, *pair) for pair in designs]
    local = threading.local()
    w, h = RASTERS["s10"]
    labels = np.arange(60, dtype="f") % 20

    def one(im):
        if not hasattr(local, "models"):
            local.models = [MiniDetector("s10", 0, library=path) for path in libs]
        rgba = cv2.cvtColor(im.pixels(), cv2.COLOR_BGR2RGBA)
        pix = cv2.resize(rgba, (w, h), interpolation=cv2.INTER_AREA)
        sizes = np.asarray([im.width / w, im.height / h] * 2, dtype="f")
        group = []
        for model in local.models:
            out = model.raw(pix)
            assert np.isfinite(out).all() and np.all(out[:, 2:4] > out[:, :2])
            data = np.column_stack((out[:, :4] * sizes, labels, out[:, 4]))
            group.append(data[data[:, 5] > 0])
        # The 60 offsets only move edges. They cannot affect any rank.
        for a, b in ((0, 1), (2, 3)):
            assert np.array_equal(group[a][:, 4:], group[b][:, 4:])
        return group

    assert len(images) == 2510
    with ThreadPoolExecutor(jobs) as pool:
        predictions = list(zip(*pool.map(one, images)))
    rows = []
    for (four, offsets), output in zip(designs, predictions):
        score = evaluate(images, output, verbose=False)
        strict = evaluate(images, output, overlap=0.75, verbose=False)
        grid = [48, 64, 80, 96] if four else [36, 52, 68, 84, 100]
        rows.append(
            dict(
                widths=grid,
                candidates=352 * len(grid),
                side_corrections=offsets,
                map07=score["map07"],
                integral_ap=score["map"],
                map07_at_75=strict["map07"],
            )
        )
    return dict(
        split="VOC 2007 val",
        images=len(images),
        raster=[w, h],
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        protocol="Frozen S10 coefficients including the score calibration. Vary grid widths and disable the 60 edge offsets by setting each to zero. All four variants use the release ranking rule. The four-scale row changes both widths and candidate count. The validation split was used for model selection.",
        rows=rows,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--save", type=Path)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        result = run(Path(directory), args.jobs)
    text = json.dumps(result, indent=2) + "\n"
    if args.save:
        args.save.write_text(text)
    print(text)
