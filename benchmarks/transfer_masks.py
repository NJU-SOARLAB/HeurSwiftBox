"""Instance masks and single-target localization on independent images and frames."""

from functools import lru_cache

import numpy as np
from PIL import Image as PIL

from suite import COCO_IDS, DATA, factory
from masks import cached_masker
from open_images import recover
from score import paired
from transfer import birds, labels, photos_for


def instance_rows(name, key):
    """Keep all ranked detections of the mapped classes, including empty masks."""
    photos = photos_for(key)
    prepare = cached_masker(name)
    relevant = set(labels(key))

    @lru_cache(None)
    def predictor():
        return factory(name)()

    for photo, boxes in zip(photos, paired(photos, name, key), strict=True):
        image_id = int(photo.name)
        rows = []
        get = None
        for i, row in enumerate(boxes[:100]):
            cat = COCO_IDS[int(row[4])]
            if cat not in relevant:
                continue
            if get is None:
                get = recover(photo, boxes, prepare, predictor)
            rows.append(
                dict(
                    image_id=image_id,
                    category_id=cat,
                    score=float(row[5]),
                    segmentation=get(i),
                )
            )
        yield image_id, rows


def box_overlap(target, detected, width, height):
    # A handful of the published CUB extents cross a raster border.
    x, y, w, h = target
    right, bottom = min(x + w, width), min(y + h, height)
    u, v, U, V = map(float, detected[:4])
    hit = max(min(right, U) - max(x, u), 0) * max(min(bottom, V) - max(y, v), 0)
    return hit / ((right - x) * (bottom - y) + (U - u) * (V - v) - hit)


def localization(name, task):
    """CUB has one primary bird annotation. It cannot measure every false positive."""
    photos = photos_for("cub")
    prepare = cached_masker(name) if task == "mask" else None
    label = COCO_IDS.index(16)
    overlaps = []
    found = 0
    for im, boxes in zip(photos, paired(photos, name, "cub"), strict=True):
        # Rank first, then look at the annotation. A missing bird counts as zero.
        candidates = np.flatnonzero(boxes[:, 4] == label)
        if len(candidates) == 0:
            overlaps.append(0.0)
            continue
        found += 1
        i = int(candidates[0])
        path, rect = birds()[im.name]
        if task == "box":
            overlaps.append(box_overlap(rect, boxes[i], im.width, im.height))
        else:
            assert max(im.width, im.height) <= 1600
            pred = prepare(im.pixels(), boxes)(i).full() != 0
            with PIL.open(DATA / "birds/segmentations" / path.with_suffix(".png")) as f:
                # ID 1218 is LA with a fully opaque alpha channel. The
                # consensus votes live in luminance for every test image.
                assert f.mode in ("L", "LA")
                truth = np.asarray(f.getchannel("L")) >= 128
            assert truth.shape == pred.shape and truth.any()
            overlaps.append(int((truth & pred).sum()) / int((truth | pred).sum()))

    scores = np.asarray(overlaps)
    assert (
        np.isfinite(scores).all() and 0 <= scores.min() <= scores.max() <= 1.0 + 1e-10
    )
    metrics = dict(
        mIoU=float(scores.mean()),
        dice=float((2 * scores / (1 + scores)).mean()),
        IoU50=float((scores >= 0.5).mean()),
        IoU75=float((scores >= 0.75).mean()),
        coverage=found / len(photos),
    )
    return [
        dict(
            split="cub",
            task=task,
            view="common",
            model=name,
            photos=len(photos),
            gt=len(photos),
            protocol="target",
            classes=1,
            scope=1,
            metrics=metrics,
            by_class=[dict(label="bird", gt=len(photos), metrics=metrics)],
        )
    ]
