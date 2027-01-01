"""Regress support, geometry and competition statistics on VOC 2007 train."""

import argparse
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import tempfile
import threading

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from fit import H, W, J, WORK, dataset, image, iou, path
import package


def assemble(head, weights):
    """Pack the fixed fields using only printable levels, then the ternary stream."""
    shift = weights["bias"] + 4050
    header = np.r_[
        head[:320] * 80 + 80,
        head[320:352] * 4 + 35,
        head[352:] * 24 + 80,
        weights["num"] + 35,
        weights["units"] + 35,
        shift // 90 + 35,
        shift % 90 + 35,
        np.full(20, 80),  # intercept slots, unused during calibration
    ]
    assert weights["q"].shape == (20, 1168)
    return package.printable(
        bytes(np.rint(header).astype("B")), weights["q"].ravel().tolist()
    )


def compile_recorder(data, folder):
    source = folder / "record.c"
    package.emit(data, source, calibration=True)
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
    fn = C.CDLL(str(lib)).record
    fn.argtypes = [C.c_void_p] * 4
    fn.restype = None
    return fn


def collect(ims, fn):
    local = threading.local()
    labels = np.arange(60) % 20

    def one(im):
        if not hasattr(local, "work"):
            local.work = np.empty(4 << 20, "B")
        pixels = image(im)
        boxes = np.empty((60, 5), "f")
        features = np.empty((60, 14), "f")
        fn(
            pixels.ctypes.data,
            boxes.ctypes.data,
            local.work.ctypes.data,
            features.ctypes.data,
        )
        boxes[:, :4] *= [im.width / W, im.height / H] * 2
        overlap = iou(boxes, im.gt)
        overlap[labels[:, None] != im.gt[None, :, 4]] = 0
        return features, overlap.max(1, initial=0)

    with ThreadPoolExecutor(J) as pool:
        outputs = []
        for i, entry in enumerate(pool.map(one, ims), 1):
            if i % 500 == 0:
                print("calibration photos", i, flush=True)
            outputs.append(entry)
    x, t = map(np.concatenate, zip(*outputs))
    return x, np.clip((t - 0.5) / 0.13 + 0.5, 0, 1)


def solve(x, target):
    labels = np.arange(len(x)) % 20
    mean = x.mean(0, dtype="d")
    sd = x.std(0, dtype="d").clip(min=0.01)
    design = (x - mean) / sd

    def value(w):
        v = w[:-20]
        b = w[-20:]
        score = design @ v + b[labels]
        err = expit(score) - target
        diff = b - b.mean()
        obj = (
            np.logaddexp(0.0, score).sum()
            - score @ target
            + 35 * (v @ v)
            + 6 * np.sum(diff * diff)
        )
        grad = np.r_[
            design.T @ err + 70 * v,
            np.bincount(labels, weights=err, minlength=20) + 12 * diff,
        ]
        return obj, grad

    with threadpool_limits(1):
        result = minimize(
            value,
            np.zeros(x.shape[1] + 20),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 130, "ftol": 1e-8},
        )
    if not np.isfinite(result.fun):
        raise ValueError("invalid score fit")
    w = result.x[:-20] / sd
    return w, result.x[-20:] - (mean @ w)


def calibrate(data):
    with tempfile.TemporaryDirectory() as folder:
        fn = compile_recorder(data, Path(folder))
        x, y = collect(dataset("07train"), fn)
    weights, bias = solve(x, y)
    # The shared slopes are folded into arithmetic in detector.c.in.
    # Only the per-category intercepts need an index at inference.
    print("slopes", weights.round(5))
    print("class intercepts", bias.round(5))
    offsets = np.rint(bias * 16 + 127).clip(35, 126).astype("B")
    return data[:540] + offsets.tobytes() + data[560:]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=WORK / "s10.c")
    args = ap.parse_args()
    head = np.load(path("head"))
    weights = np.load(path("ternary", ".npz"))
    package.emit(calibrate(assemble(head, weights)), args.out)
    print(args.out, args.out.stat().st_size)
