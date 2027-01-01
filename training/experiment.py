"""Train a complete experiment without using the VOC test split for selection."""

import json
import time
from pathlib import Path

import boost
import context
import margin
import numpy as np
from data import NAMES, WORK, dataset, evaluate
from ridge import measure, predict
from samples import Shards, load


def prepare(name, split, mat, bias, top, stats=None):
    x, t = load(name)
    score = predict(x, mat, bias)
    im = dataset(split)[: int(t[-1, -2]) + 1]
    if stats is None:
        stats = context.calc_stats(im, score)
    edge = context.edge_cache(name, x)
    features, ix, k = context.design(im, t, score, stats, edge, top)
    return (im, t, features, ix, k), stats, score


def voted(pack, score, threshold=0.37, cut=0.31, power=1.5):
    images, t, x, ix, k = pack
    n = len(images)
    size = len(k) // n // len(NAMES)
    assert size * n * len(NAMES) == len(k)
    p = 1 / (1 + np.exp(-np.clip(score, -25, 25)))
    det = (
        np.column_stack([t[ix, :4], k, p]).astype("f").reshape(n * len(NAMES), size, 6)
    )
    order = np.argsort(-det[:, :, 5], axis=1, kind="stable")
    det = det[np.arange(len(det))[:, None], order]
    b = det[:, :, :4]
    s = (
        np.minimum(b[:, :, None, 2:], b[:, None, :, 2:])
        - np.maximum(b[:, :, None, :2], b[:, None, :, :2])
    ).clip(min=0.0)
    area = (b[:, :, 2] - b[:, :, 0]) * (b[:, :, 3] - b[:, :, 1])
    it = s[:, :, :, 0] * s[:, :, :, 1]
    ov = it / np.maximum(1.0e-7, area[:, :, None] + area[:, None, :] - it)
    keep = np.zeros(ov.shape[:2], bool)
    for j in range(size):
        keep[:, j] = ~(keep & (ov[:, j, :] > threshold)).any(axis=1)
    if cut < 1.0:
        coef = np.where(ov > cut, det[:, None, :, 5] ** power, 0.0)
        det[:, :, :4] = (coef @ b) / np.maximum(
            1.0e-30, coef.sum(axis=2, keepdims=True)
        )
    det[~keep, 5] = -1.0
    return [row[row[:, 5] > 0.0] for row in det.reshape(n, -1, 6)]


def fit_head(fit, test, stats, cfg, wide=None):
    a = fit[2]
    target = context.targets(fit[0], fit[1], fit[3], fit[4])
    weight = None
    if wide is not None:
        # Use identical class statistics for both sets of windows. The
        # resulting score forest is shared by every view at inference.
        high = context.targets(wide[0], wide[1], wide[3], wide[4])
        weight = np.r_[np.ones(len(a), "f"), np.full(len(high), cfg.wide_weight, "f")]
        target = np.concatenate([target, high])
        a = np.concatenate([a, wide[2]])
    y = (
        np.clip((target - 0.5) / cfg.smooth + 0.5, 0.0, 1.0)
        if cfg.smooth
        else (target > 0.5).astype(np.float32)
    )
    mdl = boost.train(
        a,
        y,
        trees=cfg.trees,
        depth=cfg.depth,
        lr=cfg.lr,
        reg=cfg.reg,
        frac=0.7,
        jobs=cfg.jobs,
        weight=weight,
    )
    np.savez(WORK / (cfg.save + "-head.npz"), stats=stats, **mdl)
    scores = boost.score(test[2], mdl)
    if cfg.cache_head:
        np.savez(
            WORK / (cfg.save + "-design.npz"),
            x=test[2],
            ix=test[3],
            k=test[4],
            t=test[1],
            scores=scores,
        )
    detections = voted(test, scores)
    metrics = evaluate(test[0], detections, verbose=not cfg.short)
    stats07 = np.round(np.asarray(metrics["per_class_ap07"]) * 100, 1)
    for th in (0.2, 0.3, 0.45):
        point = evaluate(test[0], detections, min_score=th, verbose=False)
        print(
            "t=%.2f P %.2f R %.2f"
            % (th, 100 * point["precision"], 100 * point["recall"]),
            flush=True,
        )
    print(
        "validation AP07={:.3f} AP={:.3f}".format(
            metrics["map07"] * 100, metrics["map"] * 100
        ),
        stats07,
        flush=True,
    )
    return metrics


def run(cfg):
    t0 = time.monotonic()
    if cfg.resume:
        q = np.load(WORK / (cfg.save + ".npz"))
        mat, bias = q["W"], q["b"]
    else:
        x, t = load(cfg.name)
        if cfg.skip:
            start = np.searchsorted(t[:, -2], cfg.skip)
            x = x[start:]
            t = t[start:]
        if cfg.extra:
            parts = [x]
            labs = [t]
            weights = [np.ones(len(t), np.float32)]
            for spec in cfg.extra:
                path, wt = spec.split(":")
                a, l = load(path)
                parts.append(a)
                labs.append(l)
                weights.append(np.full(len(l), float(wt), np.float32))
            x = Shards(parts)
            t = np.concatenate(labs)
        y, w = margin.output(t, cfg)
        if cfg.extra:
            w *= np.concatenate(weights)
        for step, (mat, bias) in margin.fit(x, y, w, cfg):
            pass
        np.savez(WORK / (cfg.save + ".npz"), W=mat, b=bias)
        del x, t
    if cfg.calibrate_bits:
        from export import quantized

        ncls = len(NAMES)
        original = np.concatenate([mat[:768], mat[816:]])
        _, recon = quantized(original.T.reshape(ncls, -1, 64), cfg.calibrate_bits)
        decoded = recon.reshape(ncls, -1).T
        sample, _ = load(cfg.name)
        mean = np.asarray(sample[:8192], np.float32).mean(0)
        bias = bias + np.concatenate([mean[:768], mean[816:]]) @ (original - decoded)
        mat = np.concatenate([decoded[:768], mat[768:816], decoded[768:]])
    print("fit", cfg.save, round(time.monotonic() - t0, 1))
    fit, stats, raw = prepare(cfg.cal, cfg.cal_split, mat, bias, cfg.top)
    print("calibrating", len(fit[2]), round(time.monotonic() - t0, 1), flush=True)
    test, _, raw = prepare(cfg.val, cfg.split, mat, bias, cfg.top, stats)
    if cfg.cache_head:
        np.save(WORK / (cfg.save + "-scores.npy"), raw)
    metric = measure(test[0], test[1], raw, verbose=False)
    print(
        "uncalibrated AP07={:.3f}, AP={:.3f}".format(
            metric["map07"] * 100, metric["map"] * 100
        )
    )
    wide = None
    if cfg.cal_wide:
        wide, _, _ = prepare(cfg.cal_wide, cfg.cal_split, mat, bias, cfg.top, stats)
    m = fit_head(fit, test, stats, cfg, wide)
    Path(WORK / (cfg.save + "-validation.json")).write_text(
        json.dumps(dict(args=vars(cfg), metrics=m), indent=2) + "\n"
    )
    print("elapsed", round(time.monotonic() - t0, 1), flush=True)


def options():
    p = margin.options()
    p.set_defaults(rounds=[55], lam=0.055, name="fs", val="ds", save="s1")
    p.add_argument("--calibrate-bits", type=int)
    p.add_argument("--extra", nargs="+")
    p.add_argument("--cal", default="cs")
    p.add_argument(
        "--cal-wide", help="Optional second set of calibration windows at larger scales"
    )
    p.add_argument("--wide-weight", type=float, default=0.72)
    p.add_argument("--cal-split", default="07train")
    p.add_argument("--trees", type=int, default=160)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--smooth", type=float, default=0.14)
    p.add_argument("--lr", type=float, default=0.20)
    p.add_argument("--reg", type=float, default=2.0)
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--cache-head", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--short", action="store_true")
    return p


if __name__ == "__main__":
    run(options().parse_args())
