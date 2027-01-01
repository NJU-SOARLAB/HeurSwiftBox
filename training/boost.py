"""Confidence-rated AdaBoost with a fixed depth, shared-split weak learner."""

import argparse
import ctypes as ct
import time
from pathlib import Path

import numpy as np
from context import check
from data import WORK, dataset


def thresholds(x, target):
    levels = np.arange(1, 64) / 64
    # Cover both the rare positives and the background in each set of bins.
    candidates = np.random.default_rng(258).choice(
        len(x), min(30000, len(x)), replace=False
    )
    positives = np.flatnonzero(target > 0.3)
    if not len(positives):
        raise ValueError("no positives")
    alt = np.random.default_rng(98).choice(positives, len(candidates), replace=True)
    sample = x[np.r_[candidates, alt]]
    return np.ascontiguousarray(np.quantile(sample, levels, axis=0).T, np.float32)


def train(
    x, y, trees=120, depth=4, frac=0.65, jobs=10, lr=0.18, reg=3.0, seed=42, weight=None
):
    lib = ct.CDLL(str(Path(__file__).resolve().parents[1] / "build" / "learn.so"))
    ptr = ct.c_void_p
    lib.train_boost.argtypes = [
        ct.c_int,
        ct.c_int,
        ptr,
        ptr,
        ptr,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_float,
        ct.c_float,
        ct.c_int,
        ptr,
        ptr,
        ptr,
        ptr,
    ]
    lib.train_boost.restype = None
    n, d = x.shape
    assert 1 <= depth <= 6 and 0 < frac <= 1 and n > 1 and jobs > 0
    cuts = thresholds(x, y)
    y = np.ascontiguousarray(y, dtype=np.float32)
    w = (
        np.ones_like(y)
        if weight is None
        else np.ascontiguousarray(weight, dtype=np.float32)
    )
    assert y.shape == w.shape == (n,)
    binned = np.asarray(
        [np.searchsorted(cuts[k], x[:, k], side="left") for k in range(d)], np.uint8
    )
    fi = np.zeros((trees, depth), np.int32)
    th = np.zeros_like(fi)
    val = np.zeros((trees, 2**depth), np.float32)
    s0 = np.zeros(1, np.float32)
    lib.train_boost(
        n,
        d,
        binned.ctypes.data,
        y.ctypes.data,
        w.ctypes.data,
        trees,
        depth,
        max(1, int(frac * d)),
        jobs,
        lr,
        reg,
        seed,
        fi.ctypes.data,
        th.ctypes.data,
        val.ctypes.data,
        s0.ctypes.data,
    )
    return dict(feat=fi, cut=cuts[fi, th], leaf=val, intercept=s0)


def score(a, model, limit=None):
    pred = np.full(len(a), float(model["intercept"][0]), np.float32)
    for f, t, v in zip(
        model["feat"][:limit], model["cut"][:limit], model["leaf"][:limit]
    ):
        node = np.zeros(len(a), np.uint8)
        for j in range(len(f)):
            node |= (a[:, f[j]] > t[j]).astype(np.uint8) << j
        pred += v[node]
    return pred * 2


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="ctx0")
    p.add_argument("--save", default="boost0")
    p.add_argument("--trees", type=int, default=140)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.2)
    p.add_argument("--reg", type=float, default=2.0)
    p.add_argument("--frac", type=float, default=0.7)
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--smooth", type=float, default=0.14)
    cfg = p.parse_args()
    a = np.load(WORK / (cfg.name + "-fit.npz"))
    b = np.load(WORK / (cfg.name + "-dev.npz"))
    x = a["x"]
    target = a["y"]
    y = (
        np.clip((target - 0.5) / cfg.smooth + 0.5, 0.0, 1.0)
        if cfg.smooth
        else (target > 0.5).astype(np.float32)
    )
    start = time.monotonic()
    mdl = train(x, y, cfg.trees, cfg.depth, cfg.frac, cfg.jobs, cfg.lr, cfg.reg)
    print(
        "fitted",
        sum(i.nbytes for i in mdl.values()),
        "bytes",
        time.monotonic() - start,
        flush=True,
    )
    np.savez(WORK / (cfg.save + ".npz"), stats=a["stats"], **mdl)
    x = b["x"]
    im = dataset("dev")
    pack = (im, b["t"], x, b["ix"], b["k"])
    for n in sorted(set([cfg.trees // 4, cfg.trees // 2, cfg.trees])):
        v = score(x, mdl, n)
        print("trees", n, "elapsed", round(time.monotonic() - start, 2))
        res, _ = check(pack, v, verbose=n == cfg.trees)
        if n == cfg.trees:
            np.save(WORK / (cfg.save + "-pred.npy"), v)
