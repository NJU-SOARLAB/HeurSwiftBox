import numpy as np


def quantize(mat, b, x, groups, levels, reg=0.04, iters=18, den=16384.0, gain=1.0):
    w = mat.astype("d")
    n = int(groups.max() + 1)
    mu = x.mean(0, dtype="d")
    z = x - mu.astype("f")
    cov = np.array(z.T @ z / len(z), "d")
    cov.flat[:: len(w) + 1] += reg * np.diag(cov) + 1.0e-7
    lo, hi = -(levels // 2), (levels - 1) // 2
    sigma = np.array([np.sqrt(np.mean(w[g == groups] ** 2)) for g in range(n)])
    scale = sigma * (1.63 / hi**0.65)

    def project(v):
        return np.rint(np.sqrt(v.clip(min=1.0e-9) * den)).clip(1, 89)

    def codes(v):
        return np.rint(v).clip(lo, hi)

    # The initial scale also controls the fraction of zero coefficients.
    units = project(scale * gain)
    coeff = codes(w * den / (units[groups, None] ** 2))
    rng = np.random.default_rng(1275)
    best = None
    for it in range(iters):
        steps = (units[groups, None] ** 2) / den
        wq = coeff * steps
        error = cov @ (w - wq)
        for i in rng.permutation(len(w)):
            row = codes((wq[i] + error[i] / cov[i, i]) / steps[i])
            shift = (row - coeff[i]) * steps[i]
            error -= cov[:, i, None] * shift
            wq[i] += shift
            coeff[i] = row
        loss = float(np.mean(np.sum((w - wq) * error, axis=0)))
        if best is None or loss < best[0]:
            best = loss, units.copy(), coeff.copy()
        A = np.eye(n)[groups].T[:, :, None] * coeff[None]
        bases = A.reshape(n, -1)
        gram = bases @ np.asarray(cov @ A).reshape(n, -1).T
        target = bases @ (cov @ w).ravel()
        units = project(np.linalg.solve(gram + 1.0e-8 * np.eye(n), target))
    loss, units, coeff = best
    q = coeff * units[groups, None] ** 2 / den
    bias = np.rint((mu @ (w - q) + b) * den).clip(-4050, 4049)
    return dict(
        W=q.astype("f"),
        b=(bias / den).astype("f"),
        unit=units.astype(int),
        coeff=coeff.astype(int),
        bias=bias.astype(int),
        rmse=loss**0.5,
    )
