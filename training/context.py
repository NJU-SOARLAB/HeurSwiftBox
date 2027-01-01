"""Estimate candidate quality from geometric and class-specific evidence."""

import argparse
import time

import _sb
import numpy as np
from data import NAMES, WORK, dataset, evaluate, iou
from ridge import nms
from samples import load


def calc_stats(images, raw):
    stat = []
    vals = [[] for _ in NAMES]
    for im in images:
        for x, y, X, Y, c, d in im.gt:
            if d:
                continue
            vals[int(c)].append(
                [
                    (X - x) / (X - x + Y - y),
                    np.sqrt((X - x) * (Y - y) / im.width / im.height),
                    (Y + y) / im.height - 1,
                ]
            )
    for c, part in enumerate(vals):
        r, s, y = np.asarray(part or [[0.5, 0.25, 0.0]]).T
        stat.append(
            [
                raw[:, c].mean(),
                1 / (raw[:, c].std() + 1.0e-8),
                r.mean(),
                1 / max(0.045, r.std()),
                s.mean(),
                1 / max(0.055, s.std()),
                len(r) / len(images),
                y.mean(),
            ]
        )
    return np.asarray(stat, np.float32)


def design(images, t, raw, stats, edge, top):
    sz = np.array([(im.width, im.height) for im in images], np.float32)
    starts = np.searchsorted(t[:, -2], np.arange(len(images) + 1)).astype(np.int32)
    design = _sb.design(t, raw, stats, edge, sz, starts, top)
    ind = design[:, 0].astype(np.int32)
    ids = design[:, 1].astype(np.int32)
    return design[:, 2:].copy(), ind, ids


def targets(images, t, ind, ids):
    full = np.zeros((len(t), len(NAMES)), np.float32)
    starts = np.searchsorted(t[:, -2], np.arange(len(images) + 1))
    for i, im in enumerate(images):
        if len(im.gt) == 0:
            continue
        sl = slice(starts[i], starts[i + 1])
        scores = iou(t[sl], im.gt)
        for j, box in enumerate(im.gt):
            k = int(box[4])
            full[sl, k] = np.maximum(full[sl, k], scores[:, j])
    return full[ind, ids]


def edge_cache(name, x):
    path = WORK / (name + "-edge.npy")
    if not path.exists():
        a = np.asarray(x[:, 768:816], np.float32)
        np.save(path, a)
    return np.load(path)


def features(name, model, split, stats=None, top=8):
    x, t = load(name)
    scores = np.load(WORK / (model + "-scores.npy"))
    images = dataset(split)[: int(t[-1, -2]) + 1]
    if stats is None:
        stats = calc_stats(images, scores)
    edge = edge_cache(name, x)
    feats, ix, ids = design(images, t, scores, stats, edge, top)
    return (images, t, feats, ix, ids), stats


def check(pack, p, thresh=0.37, verbose=False):
    images, t, x, ix, k = pack
    sc = np.full((len(t), len(NAMES)), -99.0, np.float32)
    sc[ix, k] = p
    result = nms(t, sc, len(images), thresh, 6, 70)
    result = [row[row[:, 5] > -90] for row in result]
    m = evaluate(images, result, verbose=verbose)
    print(f"AP07={m['map07'] * 100:.2f} AP={m['map'] * 100:.2f}", flush=True)
    return m, result


def run(cfg):
    from sklearn.ensemble import ExtraTreesRegressor

    t0 = time.monotonic()
    fit, stats = features(cfg.cal, cfg.fit_model, cfg.fit_split, top=cfg.top)
    test, _ = features(cfg.val, cfg.val_model, cfg.val_split, stats, cfg.top)
    a = fit[2]
    target = targets(fit[0], fit[1], fit[3], fit[4])
    b = test[2]
    print(
        a.shape,
        b.shape,
        "positive candidates",
        sum(target > 0.5),
        "elapsed",
        round(time.monotonic() - t0, 2),
    )
    np.savez(WORK / (cfg.save + "-fit.npz"), x=a, y=target, stats=stats)
    np.savez(WORK / (cfg.save + "-dev.npz"), x=b, ix=test[3], k=test[4], t=test[1])
    print("baseline")
    check(test, b[:, 0])
    response = np.clip((target - 0.34) / 0.32, 0, 1)
    for i, (d, n) in enumerate([(12, 60), (16, 40)]):
        print("extra", d, n, flush=True)
        model = ExtraTreesRegressor(
            n_estimators=n,
            max_depth=d,
            min_samples_leaf=18,
            max_features=0.5,
            random_state=5405,
            n_jobs=10,
        )
        model.fit(a, response)
        p = model.predict(b)
        print(
            "elapsed",
            round(time.monotonic() - t0, 2),
            "nodes",
            sum(tree.tree_.node_count for tree in model.estimators_),
        )
        print("importance", np.argsort(-model.feature_importances_)[:24])
        check(test, p, verbose=i == 0)
        np.save(WORK / (cfg.save + f"-extra{i}.npy"), p)
        for t in [0.23, 0.45]:
            print("nms", t)
            check(test, p, t)


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--cal", default="cal-words")
    p.add_argument("--val", default="dev-words")
    p.add_argument("--fit-model", default="calmar-70")
    p.add_argument("--val-model", default="mar-70")
    p.add_argument("--fit-split", default="07train")
    p.add_argument("--val-split", default="dev")
    p.add_argument("--save", default="ctx0")
    p.add_argument("--top", type=int, default=8)
    return p


if __name__ == "__main__":
    run(options().parse_args())
