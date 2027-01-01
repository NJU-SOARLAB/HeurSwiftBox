"""Fit the 20 category priors on deduplicated VOC 2012 segmentation training images."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse, json, os, re, subprocess, sys, tempfile, threading

import cv2, numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from mask_data import annotation, items
from swiftmask import Segmenter
from eval_masks import scores

cv2.setNumThreads(1)
CODES = np.arange(54, 96, 2)
LITERAL = re.compile(r'"(?:\\.|[^"\\])*"(?=\[label )')
DEFAULT = 79


def c_literal(arr):
    return json.dumps(bytes(arr.tolist()).decode("ascii"))


def perturbed(box, w, h, rng):
    x, y, X, Y = box[:4]
    d = np.tile([X - x, Y - y], 2)
    xy = box[:4] + (rng.normal(0.0, 0.13, 4) + [-0.04, -0.04, 0.04, 0.04]) * d
    return np.clip(
        xy,
        [0, 0, x + 0.55 * d[0], y + 0.55 * d[1]],
        [X - 0.55 * d[0], Y - 0.55 * d[1], w, h],
    )


def run(args):
    source = (HERE / "kernel.c").read_text()
    assert len(LITERAL.findall(source)) == 1
    # All 21 possible priors in one compile. Only a single literal changes.
    candidates = LITERAL.sub(lambda _: c_literal(CODES), source)
    records = items("2012", "train")
    local = threading.local()

    def row(order_item):
        order, item = order_item
        if not hasattr(local, "runner"):
            local.runner = Segmenter(program)
        im, ids, idx = annotation(item)
        engine = local.runner.prepare(im.pixels())
        rng = np.random.default_rng(60419 + order)
        part = np.zeros((20, len(CODES)))
        for key, box in zip(ids, im.gt):
            total = int(np.count_nonzero(idx == key))
            jitter = perturbed(box, im.width, im.height, rng)
            for trial in range(len(CODES)):
                a = scores(engine.segment(box[:4], trial), key, idx, total)[0]
                b = scores(engine.segment(jitter, trial), key, idx, total)[0]
                part[int(box[4]), trial] += 0.64 * a + 0.36 * b
        return part

    with tempfile.TemporaryDirectory() as folder:
        program = Path(folder) / "candidates.so"
        subprocess.run(
            [
                os.environ.get("CC", "cc"),
                "-std=c11",
                "-O3",
                "-ffp-contract=off",
                "-fno-math-errno",
                "-fPIC",
                "-shared",
                "-xc",
                "-",
                "-lm",
                "-o",
                str(program),
            ],
            input=candidates,
            text=True,
            check=True,
        )
        with ThreadPoolExecutor(args.jobs) as tp:
            result = np.sum(list(tp.map(row, enumerate(records))), axis=0)
    # Shrink rare labels towards a neutral prompt. Use the neutral prior for
    # a hand-drawn region, or a category outside the twenty VOC labels.
    result -= 14.0 * ((CODES - DEFAULT) / 64) ** 2
    table = np.append(CODES[np.argmax(result, axis=1)], DEFAULT)
    text = c_literal(table)
    print("VOC12 train excluding all VOC07", len(records), "images")
    print(table.tolist())
    print(text)
    if args.check and text != LITERAL.search(source)[0]:
        raise SystemExit("Category priors differ from this build")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--check", action="store_true")
    run(p.parse_args())
