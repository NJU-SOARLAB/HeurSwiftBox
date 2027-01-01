"""Fit S10 on VOC 2012, hard negatives and a deduplicated COCO training sample.

Run through mini/s10/reproduce.sh. All caches contain training features, not
runtime dependencies. The inference kernel is shared through features.h.
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor as Pool
import ctypes as C, cv2, numpy as np, os, threading, time
from types import SimpleNamespace as NS

from data import dataset, iou, WORK
import margin
from ridge import backend

cv2.setNumThreads(1)

K, L, N, R = 10, 4, 352, 4
J = int(os.environ.get("SB_JOBS", "8"))
HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[1] / "build/mini"
FOLDER = WORK / "s10"
FOLDER.mkdir(parents=True, exist_ok=True)
D = 1168
BOD = R - 1
W, H = 512, 384


def path(key, ext=".npy"):
    return FOLDER / (key + ext)


lib = C.CDLL(str(BUILD / "s10_sample.so"))
ptr = C.c_void_p
I = C.c_int
lib.create.argtypes = [ptr, ptr]
lib.create.restype = ptr
lib.drop.argtypes = [ptr]
lib.drop.restype = None
lib.draw.argtypes = [ptr, ptr, I, I, ptr, ptr, ptr, ptr]
lib.draw.restype = None
lib.regions.argtypes = [ptr, ptr, I, ptr, ptr]
lib.regions.restype = None


def p(a):
    if a is None:
        return None
    assert a.flags.c_contiguous
    return a.ctypes.data


def image(im, flip=False):
    return cv2.cvtColor(
        cv2.resize(im.pixels(flip), (W, H), interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2RGBA,
    )


def truth(im, flip=False):
    g = im.boxes(flip)
    g = g[g[:, 5] == 0].copy()
    g[:, :4] *= [W / im.width, H / im.height] * 2
    return g


sizes = np.array([[n, n * 3 // 4] for n in range(48, 48 + L * 16, 16)], "i")


def rects(b):
    # The first word of each C proposal is a float. The other five are
    # integral center x, center y, horizontal step, vertical step and level.
    info = b.view("i")
    xy = info[:, 1:3]
    wh = info[:, 3:5] * BOD
    scale = np.array([W, H], "f") / sizes[info[:, 5]]
    return np.column_stack([(xy - wh) * scale, (xy + wh) * scale]).astype("f")


def candidates():
    return np.array(
        [
            [0, x, y, a, b, t]
            for t, (w, h) in enumerate(sizes)
            for a in range(1, w // (BOD * 2) + 1)
            for b in range(1, h // (BOD * 2) + 1)
            if a <= b * 4 and b <= a * 3
            for y in range(b * BOD, h - b * BOD + 1, b + 1)
            for x in range(a * BOD, w - a * BOD + 1, a + 1)
        ],
        "i",
    )


class Engine:
    def __init__(self, head=None):
        a = np.zeros(1, "i")
        if head is not None:
            assert head.dtype == "f" and len(head) == (K + 2) * 32
        self.address = lib.create(p(a), p(head))
        self.size = a[0]
        assert self.address

    def __del__(self):
        if getattr(self, "address", 0):
            lib.drop(self.address)

    def patches(self, im, ix, n=145):
        pos = np.random.default_rng(33 + ix).integers(1 << 29, size=(n, 3), dtype="i")
        out = np.empty((n, 32), "f")
        lib.draw(self.address, p(im), 0, n, p(pos), p(out), None, None)
        return out

    def edges(self, im, b):
        out = np.empty((len(b), 32), "f")
        lib.draw(self.address, p(im), 1, len(b), None, p(out), p(b), None)
        return out

    def propose(self, im):
        assert im.shape == (H, W, 4)
        b = np.empty((N * L, 6), "i")
        lib.draw(self.address, p(im), 3, 0, None, None, p(b), None)
        if np.any(b[:, 0].view("f") <= -1e4):
            raise RuntimeError("empty proposal")
        return b

    def reg(self, b, m=None):
        if m is not None:
            assert m.dtype == "f" and m.shape == (D + 1, 20)
        out = np.empty((len(b), D if m is None else 20), "f")
        lib.regions(self.address, p(b), len(b), p(out), p(m))
        return out


def draw(ims, limit=3100):
    """Collect random appearances and labeled proposal quality on training photos."""
    rng = np.random.default_rng(6671)
    local = threading.local()
    t = time.time()
    windows = candidates()
    print("space", len(windows), np.bincount(windows[:, -1]))

    def one(i):
        if not hasattr(local, "e"):
            local.e = Engine()
        im = ims[i]
        a = image(im)
        g = truth(im)
        cand = picks(g, np.random.default_rng(i + 479), 13)
        u = np.random.default_rng(i + 144).choice(len(windows), 115, replace=False)
        b = np.concatenate([windows[u], cand])
        f = local.e.edges(a, b)
        patches = local.e.patches(a, i)
        return patches, f, iou(rects(b), g).max(1, initial=0)

    with Pool(J) as tp:
        rows = list(tp.map(one, rng.choice(len(ims), limit, replace=False)))
    patches, f, z = [np.concatenate(group) for group in zip(*rows)]
    print("dictionary", patches.shape, f.shape, round(time.time() - t, 2))
    np.savez(path("raw", ext=".npz"), v=patches, f=f, z=z)


def picks(g, rng, n):
    """Snap each annotation and a few perturbed copies to integer grid windows."""
    if not len(g):
        return np.zeros((0, 6), "i")
    wh = g[:, 2:4] - g[:, :2]
    center = (g[:, 2:4] + g[:, :2]) * 0.5
    scales = rng.integers(L, size=(len(g), n))
    scales[:, 0] = L - 1
    size = sizes[scales]
    fac = size / np.array([W, H])
    sd = rng.normal(0, 1, size=(len(g), n, 4))
    sd[:, 0] = 0
    mid = (center[:, None, :] + wh[:, None, :] * sd[:, :, :2] * 0.083) * fac
    dims = (wh[:, None, :] * np.exp(0.135 * sd[:, :, 2:])) * fac
    ab = np.rint(dims / (BOD * 2)).astype("i").clip(1, size // (BOD * 2))
    xy = np.rint(mid).astype("i").clip(ab * BOD, size - ab * BOD)
    return (
        np.concatenate([scales[:, :, None] * 0, xy, ab, scales[:, :, None]], axis=-1)
        .reshape(-1, 6)
        .astype("i")
    )


def mirror():
    """Reflect direction indices and odd spatial responses in a local patch."""
    idx = np.arange(32)
    sg = np.ones(32)
    idx[:8] = (-idx[:8]) % 8
    for k in range(8, 32):
        if k in [24, 25, 26, 27]:
            sg[k] = -1 if k == 24 else 1
            continue
        sg[k] = (-1 if k % 8 == 4 else 1) * (1 if 16 <= k < 24 else -1)
        if k % 8 < 4:
            idx[k] = (k // 8) * 8 + (-k % 4)
    return idx.astype("i"), sg.astype("f")


def dictionary(raw, niter=45):
    """Symmetric k-means, with both orientations sharing one stored centroid."""
    xp = backend()
    rng = np.random.default_rng(2583)
    a = xp.asarray(raw)
    idx, sg = mirror()
    f = xp.asarray(idx)
    g = xp.asarray(sg)
    b = a[:, f] * g
    u = a[rng.choice(len(a), K, replace=False)]
    points = xp.arange(K)[None, :]
    for j in range(niter):
        centers = xp.stack([u, u[:, f] * g], axis=1).reshape(-1, 32)
        score = xp.argmax(a @ centers.T - 0.5 * xp.sum(centers**2, axis=1), axis=1)
        choice = (score[:, None] // 2 == points).astype("f")
        x = xp.where((score[:, None] % 2) == 0, a, b)
        mass = choice.sum(0)[:, None].clip(min=1)
        if j == niter - 1:
            break
        u = (choice.T @ x) / mass
        if j == niter - 2:
            u = xp.rint(u * 80).clip(-45, 45) / 80
    sigma = xp.sqrt((choice.T @ (x - u[score // 2]) ** 2) / mass)
    sd = xp.rint(4 / sigma.clip(min=0.06)) / 4
    if xp is not np:
        u, sd = u.get(), sd.get()
    return u, sd


def fitgate(x, z):
    """Ridge fit to soft objectness with equal positive and negative mass."""
    fg = z > 0.47
    w = np.where(fg, 1.0 / fg.sum(), 1.0 / (~fg).sum()).astype("f")
    q = np.clip((z - 0.32) / 0.42, 0.0, 1.0)
    scale = x.std(0).clip(min=0.001)
    scale[-1] = 1
    a = np.linalg.solve(
        (x.T * w) @ x + 0.015 * np.diag(scale**2), x.T @ (w * q)
    ).astype("f")
    a[25:27] *= 0.8
    a[28:31] *= 0.7
    return a


def prepare():
    raw = np.load(path("raw", ext=".npz"))
    c, sd = dictionary(raw["v"])
    print("SD", sd.mean(0).round(2))
    q = fitgate(raw["f"], raw["z"])
    coeff = np.rint(q * 24).clip(-45, 45) / 24
    print("gate", coeff.round(3))
    np.savez(path("dict", ext=".npz"), c=c, sd=sd, gate=coeff)
    vec = np.r_[c.ravel(), np.rint(sd.mean(0) * 4) / 4, coeff].astype("f")
    assert np.isfinite(vec).all()
    np.save(path("head"), vec)


def sample(ims, m=None, flip=False, cap=0):
    """Select proposal misses, confident background confusions and jittered positives."""
    head = np.load(path("head"))
    local = threading.local()

    def one(i):
        if not hasattr(local, "e"):
            local.e = Engine(head)
        e = local.e
        im = ims[i]
        a = image(im, flip)
        g = truth(im, flip)
        b = e.propose(a)
        coord = rects(b)
        rng = np.random.default_rng(719 + i + int(flip) * 1000000)
        ol = iou(coord, g)
        best = ol.max(1, initial=0)
        if m is not None:
            raw = e.reg(b, m)
            score = raw / (0.16 + np.abs(raw).mean(1, keepdims=True)) + 0.5 * b[
                :, 0:1
            ].view("f")
            bg = best < 0.445
            pick = [
                np.argmax(score - 9 * (~bg[:, None]), axis=0),
                np.argsort(-(score.max(1) - 9 * (~bg)))[:9],
            ]
        else:
            zz = b[:, 0].view("f")
            prob = np.exp(zz * 3)
            prob /= prob.sum()
            pick = [rng.choice(len(b), 18 if not cap else 6, replace=False, p=prob)]
        if len(g):
            pick.append(np.argpartition(-ol, 4, axis=0)[:4].ravel())
        v = np.unique(np.concatenate(pick))
        chosen = np.concatenate([b[v], picks(g, rng, 6 if not cap else 3)])
        if len(g):
            ov = iou(rects(chosen), g)
            vals = ov.max(1)
            labels = g[ov.argmax(1), 4]
        else:
            vals = np.zeros(len(chosen))
            labels = np.full(len(chosen), -1)
        if cap and len(chosen) > cap:
            v = rng.permutation(len(chosen))
            pos = v[vals[v] >= 0.60][: cap // 2]
            v = np.r_[pos, v[~np.isin(v, pos)]][:cap]
            chosen = chosen[v]
            vals = vals[v]
            labels = labels[v]
        result = e.reg(chosen)
        return (
            result.astype("e"),
            np.column_stack([rects(chosen), labels, vals]).astype("f"),
            (ol.max(0) > 0.5).sum(),
            len(g),
        )

    t = time.time()
    rows = []
    with Pool(J) as tp:
        for i, u in enumerate(tp.map(one, range(len(ims)))):
            rows.append(u)
            if i % 2000 == 0:
                print("training", i, round(time.time() - t, 2), flush=True)
    x, y = [np.concatenate(a) for a in list(zip(*rows))[:2]]
    print(
        "training shape",
        x.shape,
        "coverage",
        sum(r[2] for r in rows) / sum(r[3] for r in rows),
        round(time.time() - t, 2),
    )
    return x, y


def cache(name, x, t):
    for suffix, array in [("-t", t), ("-x", x)]:
        out = path(name + suffix)
        with out.with_suffix(".tmp").open("wb") as f:
            np.save(f, array)
        out.with_suffix(".tmp").replace(out)


def fit(
    mix,
    tag,
    lam=0.065,
    rounds=55,
    root=1.12,
    low=0.622,
    bg=0.7,
    scale=74,
    power=0.46,
    ignore=0.441,
):
    X = []
    T = []
    wt = []
    for name, factor in mix:
        a = np.load(path(name + "-x"), mmap_mode="r")
        t = np.load(path(name + "-t"))
        X.append(a)
        T.append(t)
        wt.append(np.full(len(a), factor, "f"))
    x = np.concatenate(X)
    t = np.concatenate(T)
    wt = np.concatenate(wt)
    cfg = NS(
        low=low,
        ignore=ignore,
        bg=bg,
        power=power,
        scale_weight=scale,
        lam=lam,
        rounds=[rounds],
    )

    def pre(x, xp, cfg):
        z = x[:: max(1, len(x) // 32768)].astype("f")
        mu = z.mean(0)
        sd = np.maximum(0.001, z.std(0))
        sd[: R * R * 32] /= root
        return xp.asarray(mu), xp.asarray(sd)

    y, w = margin.output(t, cfg)
    for _, (m, b) in margin.fit(x, y, wt * w, cfg, normalize=pre):
        pass
    model = np.ascontiguousarray(np.vstack([m, b]), "f")
    np.save(path(tag), model)
    return model


def block(ims, name, m=None, flip=False, cap=0):
    # Fix batch boundaries to keep the per-photo random perturbations
    # independent of the number and scheduling of extraction threads.
    if path(name + "-x").is_file():
        return
    codes = []
    for i in range(0, len(ims), 2200):
        code = name + "-part" + str(i)
        if not path(code + "-x").is_file():
            print("collect", name, i, len(ims), flush=True)
            x, y = sample(ims[i : i + 2200], m, flip, cap)
            cache(code, x, y)
        codes.append(code)
    for suffix in ("-t", "-x"):
        xs = [np.load(path(code + suffix), mmap_mode="r") for code in codes]
        buf = np.lib.format.open_memmap(
            str(path(name + suffix)) + ".tmp",
            mode="w+",
            shape=(sum(map(len, xs)), *xs[0].shape[1:]),
            dtype=xs[0].dtype,
        )
        off = 0
        for a in xs:
            buf[off : off + len(a)] = a
            off += len(a)
        buf.flush()
        os.replace(str(path(name + suffix)) + ".tmp", path(name + suffix))
        del buf, xs
    for code in codes:
        for suffix in ("-x", "-t"):
            path(code + suffix).unlink()


def fit_data():
    train = dataset("12trainval")
    if not path("head").is_file():
        draw(train, 3100)
        prepare()
    block(train, "init")
    if not path("s1").is_file():
        fit(
            [("init", 1.0)],
            "s1",
            bg=1.35,
            power=0.33,
            root=1.24,
            low=0.60,
            lam=0.061,
            rounds=75,
        )
    block(train, "mine", np.load(path("s1")), True)
    import extra

    block(extra.read(), "extra", cap=11)
    return fit(
        [("init", 1.0), ("mine", 1.02), ("extra", 1.25)],
        "templates",
        bg=1.75,
        power=0.38,
        low=0.59,
        ignore=0.40,
        root=1.55,
        lam=0.057,
        scale=62,
        rounds=124,
    )


if __name__ == "__main__":
    fit_data()
