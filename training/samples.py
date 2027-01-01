"""Repeatable region sampling and feature cache for SwiftBox."""

import argparse
import multiprocessing as mp
import os
import time

import _sb
import cv2
import numpy as np
from data import WORK, dataset, iou

cv2.setNumThreads(1)


def train_regions(gt, proposals, w, h, rng, bg=14, pos=4):
    # Mix exact objects, random perturbations of each ground truth, actual
    # proposed windows, and negatives drawn uniformly over the proposal list.
    valid = gt[
        (gt[:, 5] == 0)
        & ((gt[:, 2] - gt[:, 0]) > w * 0.022)
        & ((gt[:, 3] - gt[:, 1]) > h * 0.022)
    ]
    b = proposals[:, :4]
    hit = iou(b, gt)
    best = hit.max(axis=1, initial=0)
    negatives = np.flatnonzero(best < 0.42)
    if len(negatives) > bg:
        negatives = rng.choice(negatives, bg, replace=False)
    near = np.flatnonzero(best >= 0.42)
    max_near = min(len(near), 2 + 3 * len(valid))
    if len(near) > max_near:
        near = rng.choice(near, max_near, replace=False)
    if not len(valid):
        regs = b[negatives]
    else:
        boxes = np.repeat(valid[:, :4], pos, axis=0)
        noise = rng.normal(0, 1, size=(len(boxes), 4)).astype(np.float32)
        noise[::pos] = 0.0
        wh = boxes[:, 2:4] - boxes[:, :2]
        xy = (boxes[:, 2:] + boxes[:, :2]) * 0.5 + noise[:, :2] * 0.078 * wh
        shift = 0.5 * wh * np.exp(noise[:, 2:] * 0.148)
        boxes[:, :2] = xy - shift
        boxes[:, 2:] = xy + shift
        boxes[:, 0::2] = boxes[:, 0::2].clip(0, w)
        boxes[:, 1::2] = boxes[:, 1::2].clip(0, h)
        regs = np.vstack([b[negatives], b[near], boxes])
    t = np.zeros((len(regs), 10), np.float32)
    t[:, :4] = regs
    t[:, 4] = -1
    if len(valid):
        ol = iou(regs, valid)
        nearest = ol.argmax(axis=1)
        target = valid[nearest]
        t[:, 5] = ol[np.arange(len(ol)), nearest]
        t[:, 4] = np.where(t[:, 5] >= 0.4, target[:, 4], -1)
        wh = np.maximum(1, regs[:, 2:4] - regs[:, :2])
        t[:, 6:] = (target[:, :4] - t[:, :4]) / np.tile(wh, (1, 2))
    return t


def build_regions(i, im, cfg, flip=False):
    # Vary the descriptor spacing on a second sweep. Grid dimensions here
    # control sampling density. The underlying image always spans >=320 px.
    size = (
        (376, 440, 520, 612, 724)[(i * 123 + int(flip)) % 5] if cfg.wide else cfg.size
    )
    scene = _sb.Scene(im.pixels(flip), size, cfg.density)
    b = (
        scene.refine(cfg.refine, cfg.pool, cfg.n, cfg.iou)
        if cfg.refine is not None
        else scene.propose(cfg.proposal, cfg.n, cfg.iou)
    )
    if cfg.eval:
        regs = b
    else:
        regs = train_regions(
            im.boxes(flip),
            b,
            im.width,
            im.height,
            np.random.default_rng((30337 if cfg.wide else 101) + i + 1000000 * flip),
            cfg.bg,
            cfg.pos,
        )
    if not cfg.eval and cfg.cap and len(regs) > cfg.cap:
        # Keep a small, deterministic mixture of positives, near misses and
        # background, avoiding dominance by a few crowded COCO photographs.
        rr = np.random.default_rng(i + 3100 + int(flip) * 950003)
        order = rr.permutation(len(regs))
        y = regs[order, 5]
        q = order[y >= 0.54]
        m = order[(y < 0.54) & (y >= 0.30)]
        keep = np.concatenate([q[: max(2, cfg.cap // 2)], m[: max(1, cfg.cap // 6)]])
        rest = order[~np.isin(order, keep)]
        regs = regs[np.concatenate([keep, rest])[: cfg.cap]]
    return scene, regs


def describe(scene, regs, cfg):
    if cfg.codebook is not None:
        from symmetry import fold

        return fold(scene.encode(regs, cfg.codebook))
    return scene.root(regs)


def start_worker(images, cfg):
    global IMAGES, CFG
    IMAGES, CFG = images, cfg


def process(rng):
    a, b = rng
    X = []
    T = []
    for i in range(a, b):
        im = IMAGES[i]
        for flip in [False, True] if CFG.flip else [False]:
            scene, regs = build_regions(i, im, CFG, flip)
            feat = describe(scene, regs, CFG)
            X.append(feat.astype(np.float16))
            T.append(
                np.column_stack(
                    (
                        regs,
                        np.full((len(regs), 1), i, np.float32),
                        np.full((len(regs), 1), float(flip), np.float32),
                    )
                )
            )
    xx = np.concatenate(X)
    tt = np.concatenate(T)
    # One writer per shard. Concat in dataset order below.
    sub = CFG.prefix.parent / (CFG.prefix.name + f"_{a:06}")
    xx.tofile(str(sub) + ".f16")
    np.save(str(sub) + ".npy", tt)
    return str(sub), len(xx), xx.shape[1]


def prepare(cfg):
    if cfg.split == "extra":
        from extra import read

        samples = read()[: cfg.limit or None]
    else:
        samples = dataset(cfg.split)[: cfg.limit or None]
    if not cfg.filter:
        cfg.proposal = np.load(WORK / cfg.proposal_path)
        cfg.proposal[:4] *= cfg.bias
        cfg.proposal[4:7] *= cfg.center
    cfg.refine = None
    if cfg.filter:
        from filter import make_refine

        f = dict(np.load(WORK / (cfg.filter + ".npz")))
        f["gate"][:4] *= cfg.gate
        cfg.refine = make_refine(f, cfg.steps, cfg.offset, 0.0)
    cfg.codebook = None
    if cfg.words:
        weights = np.load(WORK / (cfg.words + ".npz"))
        cfg.codebook = _sb.Dictionary(
            weights["pca"], weights["centres"], weights["invstd"]
        )
    cfg.prefix = WORK / cfg.name
    chunks = [
        (i, min(len(samples), i + cfg.batch)) for i in range(0, len(samples), cfg.batch)
    ]
    t = time.monotonic()
    prefix = str(cfg.prefix)
    (WORK / (cfg.name + "-edge.npy")).unlink(missing_ok=True)
    labs = []
    import shutil

    with (
        mp.get_context("fork").Pool(cfg.jobs, start_worker, (samples, cfg)) as pool,
        open(prefix + ".f16", "wb") as out,
    ):
        num = 0
        for j, (path, n, d) in enumerate(pool.imap(process, chunks)):
            with open(path + ".f16", "rb") as f:
                shutil.copyfileobj(f, out, length=2 << 20)
            labs.append(np.load(path + ".npy"))
            os.unlink(path + ".npy")
            os.unlink(path + ".f16")
            num += n
            if j % 20 == 0 or j == len(chunks) - 1:
                print(
                    cfg.name,
                    j + 1,
                    "/",
                    len(chunks),
                    "regions",
                    num,
                    "dimension",
                    d,
                    "elapsed",
                    round(time.monotonic() - t, 2),
                    flush=True,
                )
    labs = np.concatenate(labs)
    assert len(labs) == num
    np.save(prefix + ".npy", labs)


def load(name):
    path = str(WORK / name)
    t = np.load(path + ".npy")
    x = np.memmap(path + ".f16", mode="r", dtype=np.float16).reshape(len(t), -1)
    return x, t


class Shards:
    """Read ascending batches across feature caches without materializing a copy."""

    def __init__(self, parts):
        if not parts or len(set(a.shape[1] for a in parts)) != 1:
            raise ValueError("incompatible feature caches")
        self.parts = parts
        self.offsets = np.cumsum([0] + [len(a) for a in parts])
        self.shape = (int(self.offsets[-1]), parts[0].shape[1])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        start, end, step = key.indices(len(self))
        if step <= 0:
            raise ValueError("expected ascending slices")
        chunks = []
        for a, begin, stop in zip(self.parts, self.offsets, self.offsets[1:]):
            first = max(start, begin)
            first += (start - first) % step
            last = min(end, stop)
            if first < last:
                chunks.append(a[first - begin : last - begin : step])
        if len(chunks) == 1:
            return chunks[0]
        if len(chunks) == 0:
            return self.parts[0][:0]
        return np.concatenate(chunks)


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--filter")
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--pool", type=int, default=1450)
    p.add_argument("--offset", type=float, default=-1.0)
    p.add_argument("--gate", type=float, default=0.75)
    p.add_argument("--words")
    p.add_argument("--name", required=True)
    p.add_argument("--split", default="fit")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--flip", action="store_true")
    p.add_argument("--batch", type=int, default=60)
    p.add_argument("--cap", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--size", type=int, default=288)
    p.add_argument(
        "--wide",
        action="store_true",
        help="Use five additional grid scales in rotation",
    )
    p.add_argument("--density", type=int, default=1)
    p.add_argument("--n", type=int, default=180)
    p.add_argument("--iou", type=float, default=0.51)
    p.add_argument("--bias", type=float, default=0.7)
    p.add_argument("--center", type=float, default=0.8)
    p.add_argument("--bg", type=int, default=14)
    p.add_argument("--pos", type=int, default=4)
    p.add_argument("--proposal-path", default="proposal.npy")
    return p


if __name__ == "__main__":
    prepare(options().parse_args())
