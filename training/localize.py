"""Learn two shared side displacements on VOC training photos and encode them in SBX8."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
import sys
import threading

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "build")]
import _sb
from data import dataset, iou
from entropy import checksum
from swiftbox import Detector
from threadpoolctl import threadpool_limits

cv2.setNumThreads(1)
SIGNS = np.array([-1, -1, 1, 1], "f")
UNITS = np.repeat([768, 4096, 1024], [60, 136, 6])
STAGES = ((0.50, 0.85), (0.59, 1.0))


def collect(images, model, library, jobs):
    local = threading.local()

    def one(im):
        if not hasattr(local, "run"):
            local.run = Detector(model, "quality", 0.004, library=library)
        boxes = local.run.detect(im.pixels())[:160]
        return np.array(
            [[b.x0, b.y0, b.x1, b.y1, b.label, b.score] for b in boxes],
            dtype="f",
        ).reshape(-1, 6)

    with ThreadPoolExecutor(jobs) as pool:
        return list(pool.map(one, images))


def examples(images, detections):
    """Pair with the best same-class training instance before refinement."""
    data = []
    for i, (im, box) in enumerate(zip(images, detections, strict=True)):
        if not len(box) or not len(im.gt):
            continue
        valid = box[:, 5] >= 0.004
        b = box[valid].copy()
        size = np.array([im.width, im.height] * 2, dtype="f")
        b[:, :4] = np.clip(b[:, :4], 0, size)
        ol = iou(b, im.gt)
        ol[b[:, 4:5] != im.gt[None, :, 4]] = 0
        take = ol.max(1) > 0
        if take.any():
            data.append((i, b[take], im.gt[ol[take].argmax(1), :4]))
    if not data:
        raise ValueError("no matching training boxes")
    indices, regions, truth = zip(*data)
    count = np.array([len(v) for v in regions])
    return np.repeat(indices, count), np.concatenate(regions), np.concatenate(truth)


def target(box, truth):
    extent = box[:, 2:4] - box[:, :2]
    inside = np.minimum(box[:, 2:4], truth[:, 2:]) - np.maximum(
        box[:, :2], truth[:, :2]
    )
    inter = np.maximum(inside, 0).prod(1)
    overlap = inter / (extent.prod(1) + (truth[:, 2:] - truth[:, :2]).prod(1) - inter)
    moves = (truth - box[:, :4]) * SIGNS / np.tile(extent, (1, 2))
    return overlap, np.clip(moves, -0.35, 0.45)


def profiles(images, which, boxes, jobs):
    starts = np.searchsorted(which, np.arange(len(images) + 1))
    out = np.empty((len(boxes), 4, 142), dtype="f")

    def one(i):
        a, b = starts[i : i + 2]
        if a < b:
            out[a:b] = _sb.profiles(images[i].pixels(), boxes[a:b])

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, np.unique(which)))
    return out


def weights(features, moves, labels, scores, gain):
    """Shrink class offsets and fit one regularized residual for all four sides."""
    wt = scores**0.58
    bias = np.zeros((20, 4), dtype="d")
    for c in range(20):
        take = labels == c
        w = wt[take].astype("d")
        bias[c] = (w @ moves[take]) / (w.sum() + 5)
        bias[c, 0] = bias[c, 2] = 0.5 * (bias[c, 0] + bias[c, 2])
    x = features.reshape(-1, 142).astype("d")
    y = (moves - bias[labels]).ravel()
    w = np.repeat(wt.astype("d"), 4)
    mu = np.average(x, weights=w, axis=0)
    offset = np.average(y, weights=w)
    x -= mu
    left = x.T * w
    gram = left @ x
    rhs = left @ (y - offset)
    diag = np.maximum(0.00001, np.diag(gram)) * 0.43
    coef = np.linalg.solve(gram + np.diag(diag), rhs)
    anchors = bias[:, [0, 1, 3]] + gain * (offset - mu @ coef)
    v = np.r_[anchors.ravel(), coef * gain]
    if not np.isfinite(v).all():
        raise ValueError("localization fit diverged")
    return np.rint(v * UNITS).clip(-127, 127).astype("i")


def update(rows, limits, features, codes):
    values = (codes / UNITS).astype("f")
    bias = values[:60].reshape(20, 3)[rows[:, 4].astype("i")]
    correction = bias[:, [0, 1, 0, 2]] + features @ values[60:]
    extent = np.tile(rows[:, 2:4] - rows[:, :2], (1, 2))
    xy = np.clip(
        rows[:, :4] + SIGNS * extent * np.clip(correction, -0.21, 0.30), 0, limits
    )
    okay = (xy[:, 2:] > xy[:, :2]).all(1)
    rows[okay, :4] = xy[okay]


def fit(images, detections, jobs, stages=STAGES):
    which, rows, truth = examples(images, detections)
    sizes = np.array([[im.width, im.height] * 2 for im in images], dtype="f")[which]
    labels = rows[:, 4].astype("i")
    result = []
    for step, (lo, gain) in enumerate(stages):
        overlap, moves = target(rows, truth)
        take = overlap >= lo
        if take.sum() < 1:
            raise ValueError("no localization examples at this IoU")
        # The second fit sees the quantized first pass, as it will at inference.
        features = profiles(images, which, rows, jobs)
        with threadpool_limits(1):
            code = weights(
                features[take], moves[take], labels[take], rows[take, 5], gain
            )
        update(rows, sizes, features, code)
        result.append(code)
        print(
            "localization stage",
            step + 1,
            "matches",
            take.sum(),
            "bytes",
            code.size,
            flush=True,
        )
    return np.array(result)


def attach(model, codes):
    if model[:4] != b"SBX8" or struct.unpack_from("<I", model, 12)[0] != 1:
        raise ValueError("expected a 20-category SBX8 model")
    body = bytearray(model[12:])
    flags = struct.unpack_from("<I", body, 20)[0]
    if not flags & 128 or flags & 256:
        raise ValueError("need score calibration and no existing border correction")
    if codes.shape != (2, 202) or np.max(np.abs(codes)) > 127:
        raise ValueError("invalid localization parameters")
    struct.pack_into("<I", body, 20, flags | 256)
    body.extend((codes + 128).astype("B").tobytes())
    return struct.pack("<4sII", b"SBX8", len(body), checksum(body)) + body


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--library", type=Path)
    ap.add_argument("--jobs", type=int, default=9)
    args = ap.parse_args()
    ims = dataset("07train")
    outputs = collect(ims, args.model, args.library, args.jobs)
    codes = fit(ims, outputs, args.jobs)
    args.output.write_bytes(attach(args.model.read_bytes(), codes))
    print(args.output, args.output.stat().st_size, "bytes")
