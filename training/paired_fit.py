"""Blend two regularized margin fits before the single ternary encoding step."""

import argparse
from types import SimpleNamespace
import numpy as np

from data import WORK
from margin import output, fit
from samples import Shards, load

# All windows use the same descriptor coordinates and class order. The second
# fit penalizes background more strongly. Standardize each class by its local
# descriptor spread before interpolating the two solutions.
SOURCES = (
    ("fsf", 1.0),
    ("hard1", 1.2),
    ("coextra", 0.69),
    ("hardwide", 1.45),
    ("fswide", 0.96),
)


def solve(windows, labels, factors, *, power, low, ignore, bg, rounds, lam):
    cfg = SimpleNamespace(
        power=power,
        low=low,
        ignore=ignore,
        bg=bg,
        rounds=[rounds],
        lam=lam,
        scale_weight=70,
        root=1.47,
        global_gain=1.27,
        local_gain=1.0,
        geom=1.0,
    )
    y, weights = output(labels, cfg)
    (result,) = fit(windows, y, factors * weights, cfg)
    return result[1]


def combine(a, b, fraction=0.72):
    wa, ba = a
    wb, bb = b
    scale = wa[816:].std(0) / wb[816:].std(0)
    return (
        (1 - fraction) * wa + fraction * wb * scale,
        (1 - fraction) * ba + fraction * bb * scale,
    )


def train(stage):
    parts, labels, weights = [], [], []
    for name, value in SOURCES:
        x, t = load(name)
        parts.append(x)
        labels.append(t)
        weights.append(np.full(len(t), value, "f"))
    x = Shards(parts)
    t = np.concatenate(labels)
    weights = np.concatenate(weights)
    if stage == "base":
        return solve(
            x,
            t,
            weights,
            power=0.12,
            low=0.56,
            ignore=0.435,
            bg=2.0,
            rounds=130,
            lam=0.061,
        )
    return solve(
        x, t, weights, power=0.30, low=0.57, ignore=0.43, bg=4.6, rounds=167, lam=0.064
    )


def read(stage):
    with np.load(WORK / ("pair-" + stage + ".npz")) as fit:
        return fit["W"], fit["b"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["base", "focused", "blend"])
    args = ap.parse_args()
    if args.stage == "blend":
        w, b = combine(read("base"), read("focused"))
        name = "mix"
    else:
        w, b = train(args.stage)
        name = "pair-" + args.stage
    np.savez(WORK / (name + ".npz"), W=w, b=b)
