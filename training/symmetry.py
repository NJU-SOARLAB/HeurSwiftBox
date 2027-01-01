"""Pair the two halves of a horizontal reflection for a compact detection model."""

import numpy as np
from ridge import host

# Horizontal reversal permutes unsigned bins and signed bins differently.
PERM = np.array([0, 7, 6, 5, 4, 3, 2, 1, 12, 11, 10, 9, 8, 15, 14, 13, *range(16, 24)])
PARITY = np.r_[np.ones(16), -np.ones(16)].astype("f")


def diagonalize(x, scale, whiten):
    pos = np.arange(384).reshape(4, 4, 24)
    a = pos[:, :2].ravel()
    b = pos[:, 3:1:-1][:, :, PERM].ravel()
    mean = x.mean(0, dtype="d").astype("f")
    mean[a] = mean[b] = 0.5 * (mean[a] + mean[b])
    x -= mean
    x *= scale
    cov = x.T @ x / len(x)
    u, v = cov[np.ix_(a, a)] + cov[np.ix_(b, b)], cov[np.ix_(a, b)] + cov[np.ix_(b, a)]
    q = np.empty((384, 32), "f")
    for p, sl in [(1, slice(16)), (-1, slice(16, 32))]:
        s, e = np.linalg.eigh(0.5 * (u + p * v))
        h = e[:, -16:] * (s[-16:] + 0.0003) ** (-whiten * 0.5) * np.sqrt(0.5)
        q[a, sl] = h
        q[b, sl] = h * p
    proj = q * scale[:, None]
    bias = -mean @ proj
    bias[16:] = 0
    return np.vstack([bias, proj]), mean


def paired_kmeans(x, k, iters, xp, rng):
    assert k % 2 == 0
    mid = k // 2
    sg = xp.asarray(PARITY)
    data = xp.asarray(x)
    c = data[rng.choice(len(x), mid, replace=False)].copy()
    for j in range(iters):
        code = xp.vstack([c, c * sg])
        sim = data @ code.T - (code * code).sum(1) * 0.5
        ids = sim.argmax(1)
        member = xp.zeros((k, len(x)), dtype="f")
        member[ids, xp.arange(len(x))] = 1.0
        mass = member.sum(1)
        mass = mass[:mid] + mass[mid:]
        tot = member @ data
        n = xp.maximum(1, mass[:, None])
        c = xp.where(n > 8, (tot[:mid] + tot[mid:] * sg) / n, c)
        if j % 10 == 0:
            print(
                "step",
                j,
                "min group",
                float(mass.min()),
                "error",
                float(((data - code[ids]) ** 2).mean()),
                flush=True,
            )
    code = xp.vstack([c, c * sg])
    res = member @ ((data - code[ids]) ** 2)
    inv = 1 / xp.sqrt(0.9 * (res[:mid] + res[mid:]) / n + 0.1)
    return host(code), host(xp.vstack([inv, inv]))


def fold(x):
    n = len(x)
    if not n:
        return np.empty((0, 816 + (x.shape[1] - 1584) // 2), "f")
    out = np.empty((n, 816 + (x.shape[1] - 1584) // 2), "f")
    r = x[:, :1536].reshape(n, 8, 8, 24)
    ro = out[:, :768].reshape(n, 8, 4, 24)
    np.add(r[:, :, :4], np.take(r[:, :, 7:3:-1], PERM, axis=-1), out=ro)
    out[:, 768:816] = x[:, 1536:1584]
    f = x[:, 1584:].reshape(n, 6, 2, -1, 32)
    y = out[:, 816:].reshape(n, 6, -1, 32)
    for i in range(6):
        r = i if i < 2 else i ^ 1
        if i == 1:
            y[:, i] = f[:, i, 0] + f[:, r, 1]
        else:
            y[:, i] = f[:, i, 0] + f[:, r, 1] * PARITY
    return out
