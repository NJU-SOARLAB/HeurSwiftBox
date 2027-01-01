"""Two-stage objectness: linear shortlist followed by colour/edge consensus."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import _sb
import numpy as np
from boost import train
from data import WORK, dataset, iou
from proposal import collect, fit


def make_refine(model, trees=10000, bias=0, mix=0):
    weights = np.load(WORK / (model + ".npz")) if isinstance(model, str) else model
    return _sb.Refine(
        weights["gate"],
        weights["feat"][:trees],
        weights["cut"][:trees],
        weights["leaf"][:trees],
        float(weights["intercept"][0]),
        float(bias),
        float(mix),
    )


def run(cfg):
    t0 = time.monotonic()
    if not cfg.load:
        samples = dataset(cfg.split)
        a = collect(samples[: cfg.images], cfg.size, cfg.density, 60, 10, cfg.jobs)
        select = np.r_[0:14, 19:21, 26:28, 33:35, 40, 45, 47]
        a[:, np.setdiff1d(np.arange(_sb.OBJ_DIM), select)] = 0
        gate = fit(a)
        gate[np.setdiff1d(np.arange(_sb.OBJ_DIM), select)] = 0
        gate[:4] *= cfg.scale
        gate[4:7] *= 0.8
        del a

        def draw(item):
            i, im = item
            scene = _sb.Scene(im.pixels(), cfg.size, cfg.density)
            return scene.draw(im.gt, gate, cfg.pool, 60, i + 150)

        with ThreadPoolExecutor(cfg.jobs) as executor:
            data = np.concatenate(
                list(executor.map(draw, enumerate(samples[: cfg.images])))
            )
        print(
            "candidate data", data.shape, "elapsed", time.monotonic() - t0, flush=True
        )
        x = data[:, :-2].copy()
        ov = data[:, -2]
        y = np.clip((ov - 0.435) / 0.305, 0.0, 1.0)
        print("targets", y.mean(), "IoU>0.5", np.mean(ov > 0.5))
        mdl = train(
            x,
            y,
            trees=cfg.trees,
            depth=cfg.depth,
            jobs=cfg.jobs,
            lr=0.23,
            reg=3.0,
            frac=0.65,
        )
        mdl["gate"] = gate
        np.savez(WORK / (cfg.name + ".npz"), **mdl)
        print("trained", time.monotonic() - t0)
    else:
        mdl = np.load(WORK / (cfg.name + ".npz"))
    rec = dataset(cfg.val)[: cfg.eval_count]
    keys = [(cfg.size, cfg.density, cfg.pool, cfg.trees, 0.55, 0.0, 0.0)]
    if cfg.sweep:
        keys += [
            (288, 0, pool, n, thresh, bias, mix)
            for pool, n, thresh, bias, mix in [
                (800, 45, 0.55, 0, 0),
                (1600, 45, 0.55, 0, 0),
                (1600, 90, 0.50, -1.0, 0),
                (1600, 90, 0.62, -1.0, 0),
                (1600, 90, 0.55, 1.0, 0),
                (2800, 90, 0.55, 0.0, 0),
                (4000, 90, 0.55, 0.0, 0),
            ]
        ]
        keys += [(288, 1, 2300, 90, 0.55, 0.0, 0.0), (224, 0, 1100, 60, 0.52, 0.0, 0.0)]
    for size, den, num, nt, thresh, bias, mix in keys:
        filt = make_refine(mdl, nt, bias, mix)

        def measure(im):
            scene = _sb.Scene(im.pixels(), size, den)
            gt = im.gt[im.gt[:, 5] == 0]
            a = time.monotonic()
            box = scene.refine(filt, num, 240, thresh)
            t = time.monotonic() - a
            ov = iou(box, gt)
            sc = np.sqrt((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])) / max(
                im.width, im.height
            )
            return (
                t,
                sc,
                np.stack(
                    [ov[:n].max(axis=0, initial=0.0) for n in [20, 80, 160, 240]], 1
                ),
            )

        with ThreadPoolExecutor(cfg.jobs) as executor:
            times, sizes, hits = zip(*executor.map(measure, rec))
        sc = np.concatenate(sizes)
        r = np.concatenate(hits)
        print(
            (size, den, num, nt, thresh, bias, mix),
            str(round(np.median(times) * 1000, 2)) + "ms",
            "R50",
            np.round((r > 0.5).mean(0) * 100, 1),
            "SML@160",
            np.round(
                [
                    np.mean(r[m, 2] > 0.5) * 100
                    for m in (sc < 0.12, (sc >= 0.12) & (sc < 0.32), sc >= 0.32)
                ],
                1,
            ),
            "R65",
            round(100 * np.mean(r[:, 2] > 0.65), 1),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--val", default="dev")
    p.add_argument("--split", default="fit")
    p.add_argument("--images", type=int, default=7400)
    p.add_argument("--name", default="filter")
    p.add_argument("--size", type=int, default=288)
    p.add_argument("--density", type=int, default=0)
    p.add_argument("--scale", type=float, default=0.75)
    p.add_argument("--pool", type=int, default=1600)
    p.add_argument("--trees", type=int, default=90)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--eval-count", type=int, default=1050)
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--load", action="store_true")
    run(p.parse_args())
