"""Recreate the complete C100 source from training photographs."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
from data import WORK, dataset

# Chosen on VOC 2007 val. The executable C literal is one byte per class.
MULTIPLIER = 7173
SYMBOLS = np.array([i for i in range(33, 127) if chr(i) not in '?\\"'], dtype=int)
cv2.setNumThreads(1)


def red_counts(im):
    pic = cv2.resize(im.pixels(), (512, 320), interpolation=cv2.INTER_AREA)
    return np.sum(pic[:, :, 2].reshape(20, -1) >= 128, axis=1, dtype="i") * 128


def affinity(rows):
    """Soft localization credit for each of the 4096 possible margin tuples."""
    keys = np.arange(4096)
    boxes = ((keys[:, None] >> np.arange(0, 12, 3)) & 7).astype("f")
    boxes[:, 2:] = 16 - boxes[:, 2:]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    ids, first = np.unique(rows[:, 0].astype("i"), return_index=True)
    weights = np.empty((len(rows), len(boxes)), "f")
    for start in range(0, len(rows), 100):
        t = rows[start : start + 100, None, 2:]
        w = (
            np.minimum(t[..., 2], boxes[:, 2]) - np.maximum(t[..., 0], boxes[:, 0])
        ).clip(0)
        h = (
            np.minimum(t[..., 3], boxes[:, 3]) - np.maximum(t[..., 1], boxes[:, 1])
        ).clip(0)
        overlap = (
            w * h / (area + (t[..., 2] - t[..., 0]) * (t[..., 3] - t[..., 1]) - w * h)
        )
        weights[start : start + len(t)] = np.clip((overlap - 0.42) / 0.16, 0, 1)
    best = np.maximum.reduceat(weights, first, axis=0)
    keep = best.max(1) > 0
    return ids[keep], best[keep]


def utility(x, ids, target, offset):
    # One carry from the 20-bit score changes the margin tuple. Bias the
    # search towards examples that the resulting rule would rank highly.
    n = len(x)
    h = x[None, :] + (offset[:, None] % 128) * 8192
    indexes = h[:, ids] >> 20
    hist = np.bincount((x >> 10) & 1023, minlength=1024)
    cdf = np.r_[0, np.cumsum(np.tile(hist, 2))]
    r = 2048 - ((offset % 128) * 8)
    rank = cdf[r, None] - cdf[r[:, None] - 1024 + ((h[:, ids] >> 10) & 1023)]
    assert rank.min() >= 1 and rank.max() <= n
    factor = ((n / (rank + 0.007 * n)) ** 0.74).astype("f")
    total = np.zeros(len(offset), "f")
    for shift in np.unique(indexes):
        key = ((offset >> 7) + shift) % 4096
        total += ((factor * (indexes == shift)) * target[:, key].T).sum(1)
    return total


def fit():
    images = dataset("fit")
    rows = []
    for i, im in enumerate(images):
        for x, y, X, Y, cat, difficult in im.gt:
            if not difficult:
                rows.append(
                    [
                        i,
                        cat,
                        x * 16 / im.width,
                        y * 16 / im.height,
                        X * 16 / im.width,
                        Y * 16 / im.height,
                    ]
                )
    gt = np.asarray(rows, "f")
    with ThreadPoolExecutor(4) as pool:
        measurements = np.stack(list(pool.map(red_counts, images))).T
    codes = SYMBOLS * MULTIPLIER
    output = []
    for cat, features in enumerate(measurements):
        ids, locations = affinity(gt[gt[:, 1] == cat])
        weights = np.zeros(len(codes))
        # XOR toggles bit seven. A bright pixel either adds or subtracts 128.
        for sign in (-1, 1):
            pick = (codes & 128) == (128 if sign < 0 else 0)
            weights[pick] = utility(features * sign, ids, locations, codes[pick])
        output.append(chr(SYMBOLS[weights.argmax()]))
    return "".join(output)


if __name__ == "__main__":
    with threadpool_limits(1):
        taps = fit()
    source = (
        'void d(int*o,int*i){for(int j=163840;j--;)o[j>>13]+="'
        + taps
        + '"[j>>13]*'
        + str(MULTIPLIER)
        + "u^(i[j]&128);}"
    )
    output = WORK / "c100.c"
    output.write_bytes(source.encode("ascii"))
    print(output, len(source), "bytes")
