"""Learn 20 distinct two-byte rules. Share bits for the taps and the box dimensions."""

import argparse, sys, subprocess, ctypes as C
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "mini/byte"), str(ROOT / "mini")]
from train import labels, dataset, WORK
from emit import literal, minify


def features(record):
    im = cv2.resize(record.pixels(), (576, 320), interpolation=cv2.INTER_AREA)
    m = im.reshape(8, 40, 8, 72, 3).sum((1, 3), dtype="f") / 2880
    # Training uses quantized cell means, runtime accumulates the original values.
    return m[:, :, [2, 0]].reshape(64, 2).T.copy().astype("u1")


def fit(jobs):
    images = dataset("fit")
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(jobs) as pool:
        pix = np.ascontiguousarray(np.stack(list(pool.map(features, images))))
    ann = labels(images)
    offsets = [c * 64 + y * 8 + x for c in range(2) for y in range(5) for x in range(5)]
    pairs = np.asarray([(a, b) for a in offsets for b in offsets if a != b], np.int32)
    metric = np.zeros((20, len(pairs), 64, 2), np.float32)
    path = WORK / "seedsearch.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            "-fopenmp",
            "-march=native",
            "-DCHANNELS=2",
            str(ROOT / "mini/byte/search.cpp"),
            "-o",
            str(path),
        ],
        check=True,
    )
    f = C.CDLL(str(path)).search_rules
    f.argtypes = [C.c_void_p, C.c_int] * 3 + [C.c_void_p, C.c_int]
    f.restype = None
    f(
        pix.ctypes.data,
        len(pix),
        ann.ctypes.data,
        len(ann),
        pairs.ctypes.data,
        len(pairs),
        metric.ctypes.data,
        jobs,
    )
    return pairs, metric[:, :, :, 1]


def export(pairs, metric):
    codes = pairs % 64 * 2 + pairs // 64
    best = None
    for shift in range(35, 54):
        a, b = (codes + shift).T
        for expr, v in [
            ("*e^e[1]", a ^ b),
            ("*e+e[1]", a + b),
            ("*e*e[1]", a * b),
            ("*e", a),
            ("e[1]", b),
            ("2**e+e[1]", 2 * a + b),
        ]:
            rows = metric[:, np.arange(len(codes)), v % 64]
            # A rule may be allocated to only one category.
            _, ix = linear_sum_assignment(rows, maximize=True)
            quality = rows[np.arange(20), ix].sum()
            if best is None or quality > best[0]:
                best = quality, shift, expr, codes[ix] + shift
    _, shift, expr, table = best
    data = literal(table.ravel().tolist()).replace("??", "?\\?")
    text = (
        (HERE / "body.c.in")
        .read_text()
        .replace("@BIAS@", str(shift))
        .replace("@SHAPE@", expr)
        .replace("@DATA@", data)
    )
    return minify(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=WORK / "seed.c")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    a.out.write_bytes(export(*fit(a.jobs)).encode("ascii"))
