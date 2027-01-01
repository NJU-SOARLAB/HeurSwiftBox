"""Optional training-only augmentation from 20 classes shared with COCO train2017."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os, cv2, numpy as np
from data import VOC_NAMES, DATA, WORK
import coco_data

cv2.setNumThreads(1)
aliases = dict(
    aeroplane="airplane",
    diningtable="dining_table",
    motorbike="motorcycle",
    pottedplant="potted_plant",
    sofa="couch",
    tvmonitor="tv",
)
lookup = np.full(80, -1, int)
for j, name in enumerate(VOC_NAMES):
    lookup[coco_data.COCO_NAMES.index(aliases.get(name, name))] = j


def compatible(records):
    out = []
    for photo in records:
        keys = lookup[photo.gt[:, 4].astype(int)]
        ok = keys >= 0
        if not ok.any():
            continue
        a = photo.gt[ok].copy()
        a[:, 4] = keys[ok]
        wh = a[:, 2:4] - a[:, :2]
        side = np.sqrt(wh.prod(1) / (photo.width * photo.height))
        if not np.any((a[:, 5] == 0) & (side >= 0.135)):
            continue
        photo.gt = a
        out.append(photo)
    return out


def signature(image):
    a = cv2.cvtColor(
        cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
    ).astype("f")
    freq = cv2.dct(a)[:8, :8].ravel()
    return np.packbits(freq > np.median(freq)).view("u8")[0]


def dedup(candidates):
    root = DATA / "VOCdevkit/VOC2007"
    # Reference images are only used for duplicate exclusion. No reference
    # bounding boxes or classes enter this filter.
    ids = sum(
        [
            (root / "ImageSets/Main" / f"{split}.txt").read_text().split()
            for split in ("val", "test")
        ],
        [],
    )

    def read(q):
        im = cv2.imread(
            str(root / "JPEGImages" / (q + ".jpg")),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )
        return signature(im), signature(im[:, ::-1])

    with ThreadPoolExecutor(7) as pool:
        refs = np.asarray(list(pool.map(read, ids)), dtype="u8").ravel()
        values = np.asarray(
            list(pool.map(lambda x: signature(x.pixels()), candidates)), dtype="u8"
        )
    hits = np.empty(len(values), np.uint8)
    for i in range(0, len(values), 128):
        hits[i : i + 128] = np.bitwise_count(values[i : i + 128, None] ^ refs).min(1)
    return hits


def export(limit=46000):
    samples = compatible(coco_data.read("cofit"))
    print("eligible", len(samples), flush=True)
    distances = dedup(samples)
    print(
        "excluded",
        int((distances <= 7).sum()),
        "d<=3",
        int((distances <= 3).sum()),
        flush=True,
    )
    selected = [r for r, d in zip(samples, distances) if d > 7]
    if len(selected) > limit:
        # Favor classes with few available training images, keeping the
        # labels and bounding boxes from the original COCO annotations.
        counts = np.bincount(
            np.concatenate([r.gt[:, 4].astype(int) for r in selected]), minlength=20
        )
        rel = np.array(
            [(counts[r.gt[:, 4].astype(int)] ** -0.75).max() for r in selected]
        )
        choice = np.sort(
            np.random.default_rng(22427).choice(
                len(selected), limit, p=rel / rel.sum(), replace=False
            )
        )
        selected = [selected[i] for i in choice]
    print(
        "selected",
        len(selected),
        "boxes per class",
        np.bincount(np.concatenate([r.gt[:, 4].astype(int) for r in selected])),
    )
    np.save(WORK / "extra-ids.npy", [int(r.name) for r in selected])


def read():
    ids = set(np.load(WORK / "extra-ids.npy").tolist())
    photos = compatible([r for r in coco_data.read("cofit") if int(r.name) in ids])
    assert len(ids) == len(photos)
    return photos


if __name__ == "__main__":
    export()
