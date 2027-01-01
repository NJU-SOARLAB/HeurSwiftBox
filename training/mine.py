"""One pass of hard background mining using a previously trained linear template."""

import multiprocessing as mp
import os
import time

import _sb
import numpy as np
from data import WORK, dataset, iou
from filter import make_refine
from threadpoolctl import threadpool_limits


def init(records, refine, book, weights, stats, cfg):
    global IM, REF, BOOK, W, B, CFG
    IM, REF, BOOK, CFG = records, refine, book, cfg
    W = weights["W"] * stats[:, 1]
    B = (weights["b"] - stats[:, 0]) * stats[:, 1]


def mine(lo):
    hi = min(lo + 48, len(IM))
    xx = []
    yy = []
    for i in range(lo, hi):
        sample = IM[i]
        if CFG.wide:
            flip = i % 2 == 1
            size = (424, 520, 632, 368, 468, 688, 548)[i * 5 % 7]
            pool, count, cutoff, positive = 2700, 286, 1.55, 0.63
        else:
            flip = (i % 3) == 2
            size = (288, 240, 336)[i % 3]
            pool, count, cutoff, positive = 1750, 190, 1.45, 0.61
        gt = sample.boxes(flip)
        scene = _sb.Scene(sample.pixels(flip), size, 0)
        regs = scene.refine(REF, pool, count, 0.55)
        from symmetry import fold

        x = fold(scene.encode(regs, BOOK))
        predicted = x @ W + B
        z = np.max(predicted, axis=1)
        match = iou(regs, gt)
        hard = np.flatnonzero(match.max(axis=1, initial=0) < 0.39)
        picked = []
        if len(hard):
            for k in hard[np.argsort(-z[hard])]:
                if z[k] < cutoff and len(picked) >= 2:
                    break
                if picked and iou(regs[[k]], regs[picked]).max() > 0.50:
                    continue
                picked.append(k)
                if len(picked) >= CFG.per_image:
                    break
        y = np.zeros((len(picked), 12), np.float32)
        y[:, 4] = -1
        y[:, :4] = regs[picked, :4]
        y[:, 5] = match[picked].max(1, initial=0)
        y[:, 10] = i
        y[:, 11] = 2
        xx.append(x[picked].astype(np.float16))
        yy.append(y)
        if CFG.positives:
            for j in np.flatnonzero(gt[:, 5] == 0):
                ok = np.flatnonzero(match[:, j] > positive)
                if not len(ok):
                    continue
                cat = int(gt[j, 4])
                hardpos = ok[predicted[ok, cat].argmin()]
                xx.append(x[[hardpos]].astype(np.float16))
                y = np.zeros((1, 12), np.float32)
                y[:, :4] = regs[hardpos, :4]
                y[0, 4] = cat
                y[0, 5] = match[hardpos, j]
                y[0, 10] = i
                y[0, 11] = 3
                yy.append(y)
    path = str(WORK / f"{CFG.save}-{lo}")
    z = np.concatenate(xx)
    z.tofile(path + ".part")
    return path, np.concatenate(yy)


def run(cfg):
    import shutil

    t = time.monotonic()
    records = dataset(cfg.split)[: cfg.limit or None]
    vocab = np.load(WORK / (cfg.vocab + ".npz"))
    book = _sb.Dictionary(vocab["pca"], vocab["centres"], vocab["invstd"])
    f = dict(np.load(WORK / (cfg.filter + ".npz")))
    f["gate"][:4] *= cfg.gate
    ref = make_refine(f, 80, cfg.offset, 0.0)
    weights = dict(np.load(WORK / (cfg.source + ".npz")))
    stats = np.load(WORK / (cfg.source + "-head.npz"))["stats"]
    path = str(WORK / cfg.save)
    chunks = []
    with (
        threadpool_limits(limits=1),
        mp.get_context("fork").Pool(
            cfg.jobs, init, (records, ref, book, weights, stats, cfg)
        ) as pool,
        open(path + ".f16", "wb") as file,
    ):
        for j, (sub, y) in enumerate(pool.imap(mine, range(0, len(records), 48))):
            with open(sub + ".part", "rb") as f:
                shutil.copyfileobj(f, file, 1 << 20)
            os.unlink(sub + ".part")
            chunks.append(y)
            if j % 30 == 0:
                print("chunk", j, "elapsed", round(time.monotonic() - t, 1), flush=True)
    labs = np.concatenate(chunks)
    np.save(path + ".npy", labs)
    print(
        "samples",
        len(labs),
        "positives",
        sum(labs[:, 4] >= 0),
        "elapsed",
        time.monotonic() - t,
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=9)
    p.add_argument("--save", default="hard1")
    p.add_argument("--split", default="12trainval")
    p.add_argument("--vocab", default="vs")
    p.add_argument("--source", default="s6")
    p.add_argument("--filter", default="filter")
    p.add_argument("--per-image", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--gate", type=float, default=0.75)
    p.add_argument("--offset", type=float, default=-1.0)
    p.add_argument("--positives", action="store_true")
    p.add_argument(
        "--wide",
        action="store_true",
        help="Mine a second set of hard windows at larger scales",
    )
    run(p.parse_args())
