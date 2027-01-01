"""Automatic masks from the same frozen boxes. No clicks or ground-truth prompts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np
from pycocotools import mask as rle
from PIL import Image as PIL

from suite import (
    COCO_IDS,
    COCO_TO_VOC,
    INTERNAL,
    MASK,
    WORK,
    detector_files,
    digest,
    directory,
    factory,
    images,
    read_image,
    results,
    write_json,
)
from reference import SEG_NETS
from extras import PETS, pet_species, photos_for
from swiftmask import GENERIC, Segmenter
from score import V_IDS, catalog, curve, paired
from data import ap_curve


def mask_program(name):
    if name not in INTERNAL:
        return None
    return detector_files(name)[0] if name == "duo" else MASK


def swift_masks(engine, bgr, boxes):
    engine.prepare(bgr)
    assert min(engine.raster) >= 320

    def mask(i):
        label = int(COCO_TO_VOC[int(boxes[i, 4])])
        return engine.segment(boxes[i, :4], GENERIC if label < 0 else label)

    return mask


def cached_masker(name):
    """Recompute NN prototypes. Validate output ordering before reusing a cached rank."""
    if name in SEG_NETS:
        predict = factory(name)()

        def prepare(bgr, boxes):
            new, mask, side = predict(bgr)
            if side < 320 or not np.array_equal(new, boxes):
                raise ValueError(f"Boxes or scores changed since {name} inference")
            return mask
    else:
        if name not in INTERNAL:
            raise ValueError(name)
        engine = Segmenter(mask_program(name), wasm=True)

        def prepare(bgr, boxes):
            return swift_masks(engine, bgr, boxes)

    return prepare


def encoder(prepare, entry, key):
    photo, boxes = entry
    bgr = read_image(photo)
    assert bgr.shape[:2] == (photo.height, photo.width)
    get = prepare(bgr, boxes)
    raster = np.zeros((photo.height, photo.width), dtype="u1", order="F")
    rows = []
    for i, (_, _, _, _, label, score) in enumerate(boxes[:100]):
        cat = COCO_IDS[int(label)]
        if key == "penn" and cat != 1:
            continue
        mask = get(i)
        x, y, X, Y = mask.xyxy
        roi = raster[y:Y, x:X]
        roi[:] = mask.bits
        packed = rle.encode(raster)
        rows.append([cat, float(score), packed["counts"].decode("ascii")])
        roi.fill(0)
    return [int(photo.name), photo.height, photo.width, rows]


def folder(name, key):
    return WORK / "mask-rle" / name / ("coco" if key == "rem" else key)


def mask_key(name, key):
    parts = [
        directory(name, key) / "manifest.json",
        Path(__file__),
        Path(__file__).with_name("reference.py"),
    ]
    if mask_program(name):
        parts.append(mask_program(name))
    return digest(*parts)


def cache_masks(name, key, jobs, chunk=64):
    if key not in ("penn", "coco"):
        raise KeyError(key)
    photos = images(key) if key == "coco" else photos_for(key)
    preds = list(paired(photos, name, key))
    target = folder(name, key)
    target.mkdir(parents=True, exist_ok=True)
    record = dict(
        name=name, key=key, images=len(photos), digest=mask_key(name, key), parts={}
    )
    local = threading.local()

    def run(entry):
        if not hasattr(local, "prepare"):
            local.prepare = cached_masker(name)
        return encoder(local.prepare, entry, key)

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for pos in range(0, len(photos), chunk):
            part = photos[pos : pos + chunk]
            path = target / f"{record['digest'][:16]}-{pos:05d}-{len(part)}.json.gz"
            if not path.is_file():
                rows = list(pool.map(run, zip(part, preds[pos : pos + chunk])))
                tmp = path.with_suffix(".part")
                tmp.write_bytes(
                    gzip.compress(
                        json.dumps(rows, separators=(",", ":")).encode(),
                        compresslevel=1,
                        mtime=0,
                    )
                )
                tmp.replace(path)
            record["parts"][path.name] = digest(path)
            if pos % (4 * chunk) == 0 or pos + len(part) == len(photos):
                print(
                    name,
                    key,
                    pos + len(part),
                    "/",
                    len(photos),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    write_json(target / "manifest.json", record)


def mask_rows(name, key):
    target = folder(name, key)
    record = json.loads((target / "manifest.json").read_bytes())
    if record["digest"] != mask_key(name, key):
        raise ValueError("Mask dependency changed")
    for part, expected in record["parts"].items():
        path = target / part
        if digest(path) != expected:
            raise ValueError(part)
        for identity, h, w, rows in json.loads(gzip.decompress(path.read_bytes())):
            yield (
                identity,
                [
                    dict(
                        image_id=identity,
                        category_id=cat,
                        score=score,
                        segmentation=dict(size=[h, w], counts=data.encode("ascii")),
                    )
                    for cat, score, data in rows
                ],
            )


def voc_masks(name):
    from mask_data import annotation, items

    stored = dict(results(name, "voc07"))
    prepare = cached_masker(name)
    gt = np.zeros(20, "i")
    by_category = [[] for _ in range(20)]
    photos = items("2007", "test")
    for item in photos:
        im, ids, idx = annotation(item)
        areas = np.bincount(idx.ravel(), minlength=256)[ids]
        labels = im.gt[:, 4].astype(int)
        gt += np.bincount(labels, minlength=20).astype("i")
        boxes = stored[im.name]
        get = prepare(im.pixels(), boxes)
        used = [set(), set()]
        for i, box in enumerate(boxes):
            label = int(COCO_TO_VOC[int(box[4])])
            if label < 0:
                continue
            best = -1
            ov = 0
            if np.any(labels == label):
                mask = get(i)
                x, y, X, Y = mask.xyxy
                truth = idx[y:Y, x:X][mask.bits != 0]
                hist = np.bincount(truth, minlength=256)
                inter = hist[ids] * (labels == label)
                # Neither side of the union includes the unannotated VOC boundary.
                iou = inter / np.maximum(1, areas + len(truth) - hist[255] - inter)
                best = int(iou.argmax())
                ov = float(iou[best])
            row = [float(box[5])]
            for threshold, taken in zip((0.50, 0.75), used):
                match = ov > threshold and best not in taken
                if match:
                    taken.add(best)
                row.append(int(match))
            by_category[label].append(row)
    acc = {}
    for label, cat in enumerate(V_IDS):
        n = int(gt[label])
        arr = np.array(by_category[label]).reshape(-1, 3)
        arr = arr[np.argsort(-arr[:, 0], kind="stable")]
        metrics = {}
        for j, iou in enumerate((50, 75), 1):
            ap, integral = ap_curve(arr[:, j], 1 - arr[:, j], n)
            metrics[f"AP{iou}"] = ap if n else None
            metrics[f"integral{iou}"] = integral if n else None
        acc[cat] = dict(
            gt=n, metrics=metrics, curve=curve((arr[:, 0], arr[:, 1].astype(bool)))
        )
    assert len(photos) == 210 and sum(gt) == 607
    return catalog(acc, {"common": V_IDS}, "voc07", name, "mask", len(photos), "voc11")


def pets(name):
    # Focus on a single foreground region. Only the top cat OR dog is used,
    # chosen without consulting the species label. A miss contributes zero.
    photos = photos_for("pets")
    labels = pet_species()
    prepare = cached_masker(name)
    rows = []
    for im, boxes in zip(photos, paired(photos, name, "pets"), strict=True):
        cat = labels[im.name]
        with PIL.open(PETS / "annotations/trimaps" / (im.name + ".png")) as f:
            truth = np.array(f)
        assert truth.shape == (im.height, im.width) and np.isin(truth, [1, 2, 3]).all()
        ranks = np.flatnonzero(np.isin(boxes[:, 4], [15, 16]))
        if not len(ranks):
            rows.append([cat, 0, 0, 0, 0, 0])
            continue
        i = int(ranks[0])
        bgr = read_image(im)
        # Restore a mask only after applying the same large-image cap as predict.py.
        if bgr.shape[:2] != (im.height, im.width):
            detector = factory(name)()
            new, _, _ = detector(bgr)
            test = new.copy()
            test[:, :4] *= [im.width / bgr.shape[1], im.height / bgr.shape[0]] * 2
            assert np.allclose(test, boxes)
            boxes = new
        mask = prepare(bgr, boxes)(i).full()
        if mask.shape != truth.shape:
            mask = cv2.resize(
                mask, (im.width, im.height), interpolation=cv2.INTER_NEAREST_EXACT
            )
        fg = truth == 1
        present = (mask > 0) & (truth != 3)
        intersection = np.count_nonzero(fg & present)
        count = np.count_nonzero(fg) + np.count_nonzero(present)
        iou = intersection / max(1, count - intersection)
        correct = int(COCO_IDS[int(boxes[i, 4])] == cat)
        rows.append(
            [
                cat,
                correct * iou,
                correct * 2 * intersection / max(1, count),
                iou,
                correct,
                1,
            ]
        )

    def describe(a):
        return dict(
            mIoU=float(a[:, 1].mean()),
            dice=float(a[:, 2].mean()),
            IoU50=float((a[:, 1] >= 0.5).mean()),
            fgIoU=float(a[:, 3].mean()),
            species=float(a[:, 4].mean()),
            coverage=float(a[:, 5].mean()),
        )

    arr = np.array(rows)
    by = []
    for label, cat in (("cat", 17), ("dog", 18)):
        subset = arr[arr[:, 0] == cat]
        by.append(dict(label=label, gt=len(subset), metrics=describe(subset)))
    return [
        dict(
            split="pets",
            task="mask",
            view="common",
            model=name,
            photos=len(photos),
            gt=len(photos),
            protocol="trimap",
            classes=2,
            scope=2,
            metrics=describe(arr),
            by_class=by,
        )
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--splits", nargs="+", default=["penn", "coco"])
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    for name in args.models:
        for key in args.splits:
            cache_masks(name, key, args.jobs)
