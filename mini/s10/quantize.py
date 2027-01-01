"""Covariance-aware ternary coding with 96 channel scales and 20 class scales."""

import ctypes as C
import numpy as np
import algebra
from ridge import backend, host
from fit import K, R, D, J, BUILD, path, p, ptr, I

xp = backend()
qa = C.CDLL(str(BUILD / "s10_round.so"))
qa.round_q.argtypes = [I] * 4 + [ptr] * 6 + [C.c_float, I, C.c_float]
qa.round_q.restype = None
qa.scales.argtypes = [I] * 4 + [ptr] * 7
qa.scales.restype = None


def data(mix):
    def read(name):
        x = np.load(path(name + "-x"), mmap_mode="r")
        t = np.load(path(name + "-t"), mmap_mode="r")
        # Take every fourth row from each source.
        ix = np.arange(len(t), step=4)
        return xp.asarray(x[ix]), t[ix]

    xs = []
    ts = []
    wt = []
    for name, f in mix:
        x, t = read(name)
        xs.append(x)
        ts.append(t)
        wt.append(np.full(len(t), f, "f"))
    return xp.concatenate(xs), np.concatenate(ts), np.concatenate(wt)


def gram(mat, wgt, sets, hinge=0.15):
    """Give confusing negatives more influence than well-separated examples."""
    x, t, weight = sets
    X = x.astype("f")
    y = algebra.dot(x, xp.asarray(mat[:-1])) + xp.asarray(mat[-1])
    weights = xp.asarray(weight)
    label = xp.asarray(np.where(t[:, 5] > 0.58, t[:, 4], -1))
    weights[(xp.asarray(t[:, 5]) > 0.421) & (label < 0)] *= 0.03
    _, d = x.shape
    mu = np.zeros((20, d), "f")
    G = np.zeros((20, d, d), "f")
    for i in range(20):
        active = xp.maximum(0.0, xp.minimum(1.0, 1.0 + y[:, i] / hinge))
        beta = weights * xp.where(label == i, 1.0, wgt + (1 - wgt) * active)
        mean = (beta @ X) / beta.sum()
        a = ((X - mean) * xp.sqrt(beta)[:, None]).astype("e")
        G[i] = host(algebra.dot(a, a, True) / beta.sum())
        mu[i] = host(mean)
    return mu, G


def ternary(mat, mom, zero=0.108, penalty=0.059, count=7, initial=1.6, mix=0.55):
    mu, G = mom
    G = G.copy()
    for row in G:
        row.flat[:: D + 1] *= 1 + penalty
        row.flat[:: D + 1] += 1.0e-8
    w = np.ascontiguousarray(mat[:-1].T, "f")
    # The 16 root channels repeat over all cells. Geometry gets 16 scales.
    # The last 64 scales repeat over the ten words for each moment.
    g = np.r_[
        np.arange(R * R * 32) % 16,
        16 + np.arange(16),
        32 + np.arange(K * 64) % 32 + np.repeat([0, 32], K * 32),
    ].astype("i")
    n = 96
    sigma = np.sqrt(np.mean(w**2, axis=0)).clip(min=1.0e-8)
    units = (
        np.rint(np.sqrt(np.mean((w / sigma) ** 2, axis=1)) * 32).clip(1, 90).astype("f")
        / 32
    )
    basis = np.array(
        [np.sqrt(np.mean((w[:, g == i] / units[:, None]) ** 2)) for i in range(n)]
    )
    num = np.rint(np.sqrt(basis * initial * 16384)).clip(1, 90).astype("f")
    scales = num**2 / 16384
    ratio = w / (units[:, None] * scales[g])
    q = np.where(abs(ratio) > 0.5 + zero, np.sign(ratio), 0).astype("i")
    # Alternate coordinate moves on {-1,0,+1}, class gains, and a small
    # shared linear system for all channel gains. Round actual stored scales.
    for it in range(count):
        qa.round_q(
            D,
            20,
            J,
            8 if not it else 4,
            p(g),
            p(G),
            p(w),
            p(scales),
            p(units),
            p(q),
            zero,
            it,
            mix,
        )
        if it + 1 == count:
            break
        gram = np.zeros((20, n, n), "d")
        rhs = np.zeros((20, n), "d")
        qa.scales(D, 20, J, n, p(g), p(G), p(w), p(units), p(q), p(gram), p(rhs))
        scale = np.linalg.solve(
            gram.sum(0) + np.eye(n) * 1e-5, rhs.sum(0) + scales * 1.0e-5
        )
        num = (
            np.rint(np.sqrt(scale.clip(min=1e-8) * 16384))
            .clip(min=1, max=90)
            .astype("f")
        )
        scales = num**2 / 16384
    v = (q * units[:, None] * scales[g]).astype("f").T
    b = np.rint((mat[-1] + np.sum(mu * (mat[:-1] - v).T, 1)) * 4096).clip(-4050, 4049)
    res = w - v.T
    error = float(np.sqrt(np.mean(np.einsum("ij,ijk,ik->i", res, G, res))))
    density = (q != 0).mean()
    radix = max(3, min(36, round(2 / density)))
    bits = np.log2(radix) * q.size - np.log2(radix - 2) * (q == 0).sum()
    print(
        "density",
        zero,
        round(density, 4),
        "bytes",
        round(bits / np.log2(92)),
        "radix",
        radix,
        "rmse",
        round(error, 5),
    )
    return dict(
        m=np.ascontiguousarray(np.vstack([v, b / 4096]), "f"),
        q=q,
        num=num.astype("i"),
        units=np.rint(units * 32).astype("i"),
        bias=b.astype("i"),
        radix=radix,
        loss=error,
        zero=zero,
    )


def run():
    sets = data([("init", 1.0), ("mine", 1.02), ("extra", 1.0)])
    mat = np.load(path("templates"))
    moments = gram(mat, 0.38, sets)
    coded = ternary(mat, moments)
    np.savez(path("ternary", ".npz"), **coded)
    # Higher cost for a nonzero trit leaves room for the mask kernel.
    sparse = ternary(mat, moments, zero=0.219)
    np.savez(path("duo", ".npz"), **sparse)


if __name__ == "__main__":
    run()
