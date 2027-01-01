"""Fit linear detectors by solving regularized systems on active target intervals."""

import argparse
import time

import algebra
import numpy as np
from data import NAMES, WORK, dataset
from ridge import backend, host, measure, predict
from samples import load


def output(t, cfg):
    index = t[:, 4].astype(int)
    # Samples in the band between definite background and foreground are optional.
    pos = (index >= 0) & (t[:, 5] >= cfg.low)
    w = np.where(pos, 1.0, cfg.bg).astype(np.float32)
    counts = np.bincount(index[pos], minlength=len(NAMES))
    w[pos] *= (counts.mean() / np.maximum(1, counts[index[pos]])) ** cfg.power
    if cfg.scale_weight:
        # Tiny positive boxes can collapse into a handful of cells. Keep
        # their labels, but reduce their influence on the large-view template.
        wh = np.maximum(1.0, t[:, 2:4] - t[:, :2])
        extent = np.sqrt(wh[:, 0] * wh[:, 1])
        w[pos] *= np.clip(extent[pos] / cfg.scale_weight, 0.12, 1.5)
    if cfg.ignore > 0:
        w[(~pos) & (t[:, 5] > cfg.ignore)] *= 0.02
    y = np.zeros((len(t), len(NAMES)), np.float32)
    y[pos, index[pos]] = 1.0
    return y, w


def preprocess(x, xp, cfg):
    n, d = x.shape
    # Samples are randomly ordered within images. Estimate each column scale on
    # a fixed evenly spaced subset, independent of validation/test images.
    sub = np.asarray(x[:: max(1, n // 15000)], np.float32)
    mu = sub.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(sub.std(axis=0), 1.0e-3)
    scale[:768] /= cfg.root
    scale[768:816] /= cfg.geom
    if d > 816:
        scale[816 : 816 + (d - 816) // 3] /= cfg.global_gain
        scale[816 + (d - 816) // 3 :] /= cfg.local_gain
    return xp.asarray(mu), xp.asarray(scale)


def factor(xp, gram):
    if xp is np:
        from scipy.linalg import cho_factor, cho_solve

        fact = cho_factor(gram, lower=True)
        return lambda target: cho_solve(fact, target, check_finite=False)
    from cupyx import errstate
    from cupyx.scipy.linalg import solve_triangular

    with errstate(linalg="raise"):
        chol = xp.linalg.cholesky(gram)

    def solve(rhs):
        tmp = solve_triangular(chol, rhs, lower=True, check_finite=False)
        return solve_triangular(chol, tmp, lower=True, trans="T", check_finite=False)

    return solve


def fit(x, Y, w, cfg, xp=None, *, normalize=preprocess):
    if xp is None:
        xp = backend()
    t0 = time.monotonic()
    n, d = x.shape
    print("examples", n, d, "backend", xp.__name__, flush=True)
    mu, scale = normalize(x, xp, cfg)
    zz = xp.empty((n, d), xp.float16)
    y = xp.asarray(Y, xp.float32)
    ws = xp.sqrt(xp.asarray(w, xp.float32))[:, None]
    W = ws * ws
    for i in range(0, n, 8192):
        sl = slice(i, i + 8192)
        z = xp.asarray(np.asarray(x[sl])).astype(xp.float32, copy=False)
        zz[sl] = (z - mu) / scale * ws[sl]
    s = float(w.sum())
    # The intercept is unregularized; centre by subtracting a rank-one term.
    centre = algebra.dot(zz, ws, True).ravel() / s
    gram = algebra.dot(zz, zz, True) / s - centre[:, None] * centre[None, :]
    gram.ravel()[:: d + 1] += cfg.lam
    if xp is not np:
        xp.cuda.Stream.null.synchronize()
    print("moment matrix", round(time.monotonic() - t0, 2), flush=True)
    solve = factor(xp, gram)
    del gram
    t = y.copy()
    for j in range(max(cfg.rounds)):
        bias = (W.T @ t) / s
        values = (t - bias) * ws
        rhs = algebra.dot(zz, values, True) / s
        coef = solve(rhs)
        intercept = bias - centre @ coef
        scores = algebra.dot(zz, coef) / ws.clip(min=1.0e-6) + intercept
        # Alternate two closed-form operations: least squares and projecting
        # targets onto the allowed half-lines. Already-separated examples do
        # not have to match a fixed score. Hard negatives keep their penalty.
        t = xp.where(y > 0.5, xp.maximum(scores, 1.0), xp.minimum(scores, 0.0))
        if (j + 1) in cfg.rounds:
            margin = xp.mean((scores - t) ** 2)
            print(
                "round",
                j + 1,
                "violations",
                float(margin),
                "elapsed",
                round(time.monotonic() - t0, 2),
                flush=True,
            )
            mat = coef / scale[:, None]
            yield j + 1, (host(mat), host(intercept.ravel() - mu @ mat))


def run(cfg):
    x, t = load(cfg.name)
    if cfg.skip:
        start = np.searchsorted(t[:, -2], cfg.skip)
        x = x[start:]
        t = t[start:]
    y, w = output(t, cfg)
    sol = {}
    for step, (mat, inter) in fit(x, y, w, cfg):
        sol[step] = (mat, inter)
        np.savez(WORK / f"{cfg.save}-{step}.npz", W=mat, b=inter)
    if cfg.val:
        valid, lab = load(cfg.val)
        records = dataset(cfg.split)[: int(lab[-1, -2]) + 1]
        allweights = np.concatenate([item[0] for item in sol.values()], axis=1)
        allbias = np.concatenate([item[1] for item in sol.values()])
        preds = predict(valid, allweights, allbias)
        for step, scr in zip(sol, np.split(preds, len(sol), axis=1)):
            np.save(WORK / f"{cfg.save}-{step}-scores.npy", scr)
            print(
                "scores",
                step,
                tuple(round(float(n), 3) for n in [scr.min(), scr.mean(), scr.max()]),
                flush=True,
            )
            metrics = measure(records, lab, scr, verbose=step == max(sol))
            print(
                "round",
                step,
                "AP07={:.3f} AP={:.3f}".format(
                    metrics["map07"] * 100, metrics["map"] * 100
                ),
                flush=True,
            )


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="fit-words")
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--val", default="dev-words")
    p.add_argument("--split", default="dev")
    p.add_argument("--save", default="mar")
    p.add_argument("--power", type=float, default=0.4)
    p.add_argument("--scale-weight", type=float, default=0.0)
    p.add_argument("--bg", type=float, default=1.0)
    p.add_argument("--low", type=float, default=0.55)
    p.add_argument("--ignore", type=float, default=0.35)
    p.add_argument("--lam", type=float, default=0.2)
    p.add_argument("--root", type=float, default=1.0)
    p.add_argument("--geom", type=float, default=1.0)
    p.add_argument("--global-gain", type=float, default=1.0)
    p.add_argument("--local-gain", type=float, default=1.0)
    p.add_argument("--rounds", type=int, nargs="+", default=[1, 5, 20, 60])
    return p


if __name__ == "__main__":
    run(options().parse_args())
