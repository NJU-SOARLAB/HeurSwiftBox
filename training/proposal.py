"""Fit and measure a cheap, class-agnostic box ranker. No pretrained inputs."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import _sb
import cv2
import numpy as np
from data import WORK, dataset, iou
from threadpoolctl import threadpool_limits

cv2.setNumThreads(1)


def collect(records, size, density, n_bg, n_fg, jobs):
    def task(item):
        i, im = item
        return _sb.Scene(im.pixels(), size, density).sample(im.gt, n_bg, n_fg, 257 + i)

    t = time.monotonic()
    with ThreadPoolExecutor(jobs) as pool:
        s = np.concatenate(list(pool.map(task, enumerate(records))))
    print(
        "sampled", s.shape, "in", round(time.monotonic() - t, 2), "seconds", flush=True
    )
    return s


def fit(samples):
    x = samples[:, :-2].copy()
    fg = samples[:, -1] > 0
    y = np.clip((samples[:, -2] - 0.3) / 0.42, 0.0, 1.0)
    weight = np.where(
        fg, samples[:, -1] * 0.5 / np.sum(samples[:, -1]), 0.5 / np.sum(~fg)
    )
    weight = weight.astype(np.float32)
    print("positive windows", fg.sum(), "background windows", sum(~fg))
    with threadpool_limits(5):
        mean = weight @ x
        scale = np.sqrt(np.maximum(1.0e-9, weight @ ((x - mean) ** 2)))
        scale[-1] = 1
        # Feature-normalized ridge. No gradient optimization.
        lam = 0.010
        gram = (x.T * weight) @ x
        alpha = np.linalg.solve(gram + lam * np.diag(scale**2), x.T @ (weight * y))
    return alpha.astype(np.float32)


def report(records, size, density, weights, threshold, jobs, n=300):
    cuts = [10, 25, 50, 100, 200, 300, 500, 1000]
    cuts = [k for k in cuts if k <= n]

    def measure(im):
        img = im.pixels()
        gt = im.gt[im.gt[:, 5] == 0]
        s = _sb.Scene(img, size, density)
        det = s.propose(weights, n, threshold)
        hit = iou(det, gt)
        pix = np.sqrt((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])) / max(
            im.width, im.height
        )
        r = np.stack([np.max(hit[:k], axis=0, initial=0) for k in cuts], 1)
        return r, pix

    t = time.monotonic()
    with ThreadPoolExecutor(jobs) as pool:
        results = list(pool.map(measure, records))
    hits, scale = map(np.concatenate, zip(*results))
    print(
        "recall at IoU .50, size",
        size,
        "density",
        density,
        "nms",
        threshold,
        "elapsed",
        round(time.monotonic() - t, 3),
    )
    print(f"{'count':10s}", " ".join(f"{k:6d}" for k in cuts))
    for name, mask, ov in [
        ("all", scale > 0, 0.5),
        ("small", scale < 0.12, 0.5),
        ("medium", (scale >= 0.12) & (scale < 0.32), 0.5),
        ("large", scale >= 0.32, 0.5),
        ("all@.65", scale > 0, 0.65),
    ]:
        print(
            f"{name:10s}",
            " ".join("%6.2f" % v for v in np.mean(hits[mask] > ov, axis=0) * 100),
        )
    print(flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="fit")
    p.add_argument("--val", default="dev")
    p.add_argument("--size", type=int, default=288)
    p.add_argument("--density", type=int, default=1)
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--load", action="store_true")
    p.add_argument("--name", default="proposal.npy")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--limit-val", type=int, default=0)
    p.add_argument("--full-sweep", action="store_true")
    args = p.parse_args()
    if args.load:
        weights = np.load(WORK / args.name)
    else:
        s = collect(
            dataset(args.train)[: args.limit or None],
            args.size,
            args.density,
            64,
            10,
            args.jobs,
        )
        weights = fit(s)
        np.save(WORK / args.name, weights)
    print("ranker", weights)
    records = dataset(args.val)[: args.limit_val or None]
    report(records, args.size, args.density, weights, 0.55, args.jobs)
    if args.full_sweep:
        for shape, density, nms in [
            (288, 0, 0.55),
            (288, 1, 0.42),
            (288, 1, 0.68),
            (352, 1, 0.55),
            (224, 0, 0.50),
        ]:
            report(records, shape, density, weights, nms, args.jobs)


if __name__ == "__main__":
    main()
