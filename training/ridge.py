"""Regularized least squares, applied to image statistics and multi-class targets."""

import argparse
import os
import time

import _sb
import numpy as np
from data import NAMES, WORK, dataset, evaluate
from samples import load


def backend():
    if os.environ.get("SB_CPU"):
        return np
    try:
        import cupy

        if cupy.cuda.runtime.getDeviceCount():
            return cupy
    except (ImportError, RuntimeError, OSError):
        pass
    return np


def host(x):
    if isinstance(x, np.ndarray):
        return x
    return x.get()


def labels(t, power=0.4, bg_weight=1.0, soft=0.32):
    ids = t[:, 4].astype(int)
    present = ids >= 0
    w = np.ones(len(t), np.float32)
    y = np.zeros((len(t), len(NAMES)), np.float32)
    gain = (
        np.clip((t[:, 5] - 0.36) / soft, 0.0, 1.0)
        if soft
        else (t[:, 5] >= 0.5).astype(np.float32)
    )
    y[present, ids[present]] = gain[present]
    counts = y.sum(0)
    w[present] = np.power(counts.mean() / np.maximum(counts[ids[present]], 1.0), power)
    w[~present] = bg_weight
    return y, w


def moments(x, y, weight, xp=None, batch=16384):
    """Uncentered moments, then analytically remove the intercept."""
    if xp is None:
        xp = backend()
    d = x.shape[1]
    xx = xp.zeros((d, d), np.float32)
    xy = xp.zeros((d, y.shape[1]), np.float32)
    sw = float(np.sum(weight, dtype=np.float64))
    cx = xp.zeros(d, np.float32)
    cy = xp.zeros(y.shape[1], np.float32)
    for a in range(0, len(x), batch):
        j = slice(a, a + batch)
        xj = xp.asarray(np.asarray(x[j])).astype(xp.float32, copy=False)
        yj = xp.asarray(y[j], dtype=xp.float32)
        wj = xp.asarray(weight[j])
        cx += wj @ xj
        cy += wj @ yj
        root = xp.sqrt(wj[:, None])
        xj *= root
        xx += xj.T @ xj
        xy += xj.T @ (yj * root)
    cx /= sw
    cy /= sw
    xx /= sw
    xy /= sw
    xx -= cx[:, None] * cx[None, :]
    xy -= cx[:, None] * cy[None, :]
    return xx, xy, cx, cy


def solve(stats, lam, xp=None, gain=None):
    if xp is None:
        xp = backend()
    xx, xy, cx, cy = stats
    scale = xp.sqrt(xp.maximum(1.0e-6, xp.diag(xx)))
    if gain is not None:
        scale *= xp.asarray(gain)
    cov = xx / (scale[None, :] * scale[:, None])
    d = len(cx)
    cov.ravel()[:: d + 1] += lam
    beta = xp.linalg.solve(cov, xy / scale[:, None]) / scale[:, None]
    intercept = cy - cx @ beta
    return host(beta), host(intercept)


def predict(x, w, b, xp=None, batch=16384):
    if xp is None:
        xp = backend()
    mat = xp.asarray(w, dtype=xp.float32)
    bias = xp.asarray(b, dtype=xp.float32)
    out = np.empty((len(x), w.shape[1]), np.float32)
    for a in range(0, len(x), batch):
        j = slice(a, a + batch)
        out[j] = host(
            xp.asarray(np.asarray(x[j])).astype(xp.float32, copy=False) @ mat + bias
        )
    return out


def nms(t, scores, n, threshold=0.37, maxclass=6, limit=100):
    starts = np.searchsorted(t[:, -2], np.arange(n + 1)).astype(np.int32)
    a = _sb.reduce(t, scores, starts, threshold, maxclass, limit)
    return np.split(a[:, :6], np.searchsorted(a[:, -1], np.arange(1, n)))


def measure(images, t, scores, verbose=True):
    preds = nms(t, scores, len(images))
    return evaluate(images, preds, verbose=verbose)


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="fit-root")
    p.add_argument("--val", default="dev-root")
    p.add_argument("--split", default="dev")
    p.add_argument("--save", default="root")
    p.add_argument("--power", type=float, default=0.4)
    p.add_argument("--bg", type=float, default=1.0)
    p.add_argument("--soft", type=float, default=0.32)
    p.add_argument("--lams", type=float, nargs="+", default=[0.25, 0.03, 0.75])
    args = p.parse_args()
    t0 = time.monotonic()
    xp = backend()
    print("matrix backend", xp.__name__)
    x, t = load(args.name)
    y, w = labels(t, args.power, args.bg, args.soft)
    print("fitting", x.shape)
    stats = moments(x, y, w, xp)
    print("moments", float(xp.max(stats[0])), round(time.monotonic() - t0, 2))
    valid, lab = load(args.val)
    records = dataset(args.split)[: int(lab[-1, -2]) + 1]
    best = -1
    for i, value in enumerate(args.lams):
        mat, inter = solve(stats, value, xp)
        scr = predict(valid, mat, inter, xp)
        print("scores", scr.min(), scr.mean(), scr.max())
        metrics = measure(records, lab, scr, verbose=i == 0)
        score = metrics["map07"]
        print(
            "lam",
            value,
            "mAP07",
            score,
            "mAP",
            metrics["map"],
            "elapsed",
            round(time.monotonic() - t0, 2),
        )
        if score > best:
            best = score
            np.savez(WORK / (args.save + ".npz"), W=mat, b=inter, lam=value)
            np.save(WORK / (args.save + "-scores.npy"), scr)


if __name__ == "__main__":
    run()
