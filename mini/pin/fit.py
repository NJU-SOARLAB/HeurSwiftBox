"""Fit 20 contrast rules with an image-dependent choice of two bounding boxes per class."""

import os, ctypes as C, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from emit import minify
from data import dataset, WORK

# This shared box multiplier and direction mask were selected on VOC 2007 val.
# Each valid code gives two distinct legal boxes with moving X and Y centers.
M = 33683964
SIDE = 4


def features(im):
    a = cv2.resize(im.pixels(), (512, 512), interpolation=cv2.INTER_AREA)
    m = a.reshape(8, 64, 8, 64, 3).sum((1, 3), dtype="i")
    z = np.empty((8, 8, 4), "i")
    z[:, :, :3] = m[:, :, ::-1]
    z[:, :, 3] = 1044480
    return z.ravel()[::-1].copy()


def collect():
    ims = dataset("fit")
    rows = []
    for n, im in enumerate(ims):
        for x, y, X, Y, k, diff in im.gt:
            if not diff:
                rows.append(
                    [
                        n,
                        k,
                        x * 256 / im.width,
                        y * 256 / im.height,
                        X * 256 / im.width,
                        Y * 256 / im.height,
                    ]
                )
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(6) as pool:
        x = np.stack(list(pool.map(features, ims)))
    return x, np.array(rows, dtype="f")


def fit():
    path = WORK / "pinsearch.so"
    subprocess.run(
        [
            os.getenv("CXX", "c++"),
            "-std=c++17",
            "-O3",
            "-fopenmp",
            "-fPIC",
            "-shared",
            "-march=native",
            str(HERE / "search.cpp"),
            "-o",
            str(path),
        ],
        check=True,
    )
    x, gt = collect()
    configs = np.array([[M, SIDE, 0]], "u4")
    pairs = np.arange(1, 256, dtype="i")
    scores = np.zeros((len(configs), len(pairs)), "f")
    taps = np.zeros(scores.shape + (20,), "u1")
    f = C.CDLL(str(path)).find
    f.argtypes = [C.c_void_p, C.c_int] * 4 + [C.c_void_p, C.c_void_p, C.c_int]
    f.restype = None
    f(
        x.ctypes.data,
        len(x),
        gt.ctypes.data,
        len(gt),
        configs.ctypes.data,
        len(configs),
        pairs.ctypes.data,
        len(pairs),
        scores.ctypes.data,
        taps.ctypes.data,
        8,
    )
    i = scores.argmax()
    return int(pairs[i]), taps[0, i].astype(int)


def export(p, t):
    assert len(t) == len(set(t)) == 20
    assert not (np.any(t % 4 == 0) or np.any((t ^ p) % 4 == 0))
    # An affine offset and a mask keep every literal printable and one byte long.
    alphabet = {
        (j + 33) | 96: chr(j) for j in range(126, 31, -1) if j not in (34, 63, 92)
    }
    data = "".join(alphabet[int(v) ^ p] for v in t)
    for j, a in enumerate(t):
        b = (ord(data[j]) + 33) | 96
        assert b == a ^ p
        for key in (b, b ^ SIDE):
            x, y, X, Y = ((int(key) * M) & 0xFFFFFFFF).to_bytes(4, "little")
            assert x < X and y < Y
    for template, out in [("body.c.in", "pin.c"), ("entry.S.in", "pin.S")]:
        s = (HERE / template).read_text()
        for k, v in [
            ("DATA", data),
            ("RECT", M),
            ("SIDE", SIDE),
            ("PAIR", p),
            ("TAPS", ",".join(map(str, t))),
        ]:
            s = s.replace("@" + k + "@", str(v))
        if out.endswith(".c"):
            s = minify(s)
        (WORK / out).write_bytes(s.encode("ascii"))
        print(out, len(s), "bytes")


if __name__ == "__main__":
    export(*fit())
