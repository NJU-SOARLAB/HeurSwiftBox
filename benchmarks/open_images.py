"""Transfer evaluation on Open Images V5 validation, restricted to mapped common labels.

Follow the Open Images evaluation protocol (hierarchy, verified negatives,
group-of regions and missing masks). Use the CVDF rasters for mask IoU.
This is a subset diagnostic, not an official challenge submission.
"""

import csv
import json
from collections import defaultdict, Counter
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image as PIL
from pycocotools import mask as rle

from suite import DATA, COCO_IDS, COCO_NAMES, SHARED, read_image, factory
from data import ap_curve
from extras import photo
from score import catalog, curve, paired

BASE = DATA / "openimages"
# Aircraft also covers helicopters. Never compare it directly with airplane.
ALIASES = dict(
    cow="cattle",
    potted_plant="houseplant",
    dining_table="kitchen_&_dining_room_table",
    tv="television",
)


def records(name):
    with (BASE / name).open(newline="") as stream:
        yield from csv.DictReader(stream)


@lru_cache(None)
def validation():
    ids = sorted(
        row["ImageID"] for row in records("validation-images-with-rotation.csv")
    )
    assert len(set(ids)) == len(ids) == 41620
    return [photo(i, BASE / "validation" / (i + ".jpg")) for i in ids]


def maps():
    names = {
        row["DisplayName"].lower().replace(" ", "_"): row["LabelName"]
        for row in records("oidv7-class-descriptions-boxable.csv")
    }
    targets = {}
    for i, label in zip(COCO_IDS, COCO_NAMES):
        if i in SHARED and label != "airplane":
            targets[names[ALIASES.get(label, label)]] = i
    up = defaultdict(set)
    down = defaultdict(set)

    def walk(node, parents):
        name = node["LabelName"]
        family = parents | {name}
        up[name].update(targets[x] for x in family if x in targets)
        if name in targets:
            for x in family:
                down[x].add(targets[name])
        for child in node.get("Subcategory", []):
            walk(child, family)

    walk(json.loads((BASE / "bbox_labels_600_hierarchy.json").read_text()), set())
    assert len(targets) == 19 and all(
        cat in up[x] and cat in down[x] for x, cat in targets.items()
    )
    return up, down


def rectangle(row, prefix=""):
    return tuple(float(row[prefix + key]) for key in ("XMin", "YMin", "XMax", "YMax"))


@lru_cache(None)
def annotations():
    up, down = maps()
    verified = defaultdict(set)
    truth = defaultdict(lambda: defaultdict(list))
    for row in records("validation-annotations-human-imagelabels-boxable.csv"):
        cls = row["LabelName"]
        verified[row["ImageID"]].update((up if int(row["Confidence"]) else down)[cls])
    masks = defaultdict(list)
    for row in records("validation-annotations-object-segmentation.csv"):
        if up[row["LabelName"]]:
            masks[row["ImageID"], row["LabelName"]].append(
                (rectangle(row, "Box"), row["MaskPath"])
            )
    for row in records("validation-annotations-bbox.csv"):
        ident, cls = row["ImageID"], row["LabelName"]
        if not up[cls]:
            continue
        rect = rectangle(row)
        group = int(row["IsGroupOf"])
        candidates = masks[ident, cls]
        mask = None
        if not group and candidates:
            match = min(
                range(len(candidates)),
                key=lambda i: sum(abs(a - b) for a, b in zip(rect, candidates[i][0])),
            )
            if max(abs(a - b) for a, b in zip(rect, candidates[match][0])) <= 1e-6:
                mask = candidates.pop(match)[1]
        for cat in up[cls]:
            verified[ident].add(cat)
            truth[ident][cat].append((rect, group, mask))
    if any(masks.values()):
        raise ValueError("unmatched Open Images mask")
    return verified, truth


def box_overlaps(pred, truth, group=False):
    if not len(truth):
        return np.zeros((len(pred), 0))
    truth = np.asarray(truth)
    left = np.maximum(pred[:, None, :2], truth[None, :, :2])
    right = np.minimum(pred[:, None, 2:], truth[None, :, 2:])
    hit = np.maximum(0, right - left).prod(2)
    area = (pred[:, 2:] - pred[:, :2]).prod(1)[:, None]
    if not group:
        area = area + (truth[:, 2:] - truth[:, :2]).prod(1)[None, :] - hit
    return hit / np.maximum(area, 1e-12)


def match(overlaps, unlabeled, groups, threshold, segment):
    # First claim each individual instance once. Ignore unlabelled masks and
    # count a group once for detection or not at all for segmentation.
    outcomes = np.zeros(len(overlaps), dtype="i1")
    for matrix, mode in ((overlaps, "gt"), (unlabeled, "skip"), (groups, "group")):
        if not matrix.shape[1]:
            continue
        used = set()
        for i, c in enumerate(matrix.argmax(1)):
            if outcomes[i] or matrix[i, c] < threshold:
                continue
            if mode == "gt":
                if c not in used:
                    outcomes[i] = 1
            elif mode == "skip" or segment or c in used:
                outcomes[i] = -1
            else:
                outcomes[i] = 1
            used.add(c)
    return outcomes


def restore(path, photo):
    with PIL.open(BASE / "masks" / path) as fg:
        src = np.asarray(fg, dtype="u1")
    dst = cv2.resize(
        (src > 0).astype("u1"),
        (photo.width, photo.height),
        interpolation=cv2.INTER_NEAREST_EXACT,
    )
    return rle.encode(np.asfortranarray(dst))


def original_rle(bits, im):
    if bits.shape != (im.height, im.width):
        bits = cv2.resize(
            bits, (im.width, im.height), interpolation=cv2.INTER_NEAREST_EXACT
        )
    return rle.encode(np.asfortranarray(bits, dtype=np.uint8))


def recover(im, stored, prepare, predict):
    # Most CVDF photos fit the input cap, but some still have full camera
    # resolution. Rebuild exact model-space coordinates rather than inverting
    # already-rounded float32 boxes. Ranking and labels must match exactly.
    bgr = read_image(im)
    h, w = bgr.shape[:2]
    if (w, h) == (im.width, im.height):
        get = prepare(bgr, stored)
    else:
        new, get, side = predict()(bgr)
        restored = new.copy()
        restored[:, :4] *= [im.width / w, im.height / h] * 2
        if side < 320 or not np.array_equal(restored, stored):
            raise ValueError("Detector reproduction failed on " + im.name)
        if get is None:
            get = prepare(bgr, new)
    return lambda i: original_rle(get(i).full(), im)


def score_open(name, task):
    from masks import cached_masker

    segment = task == "mask"
    verified, truth = annotations()
    photos = validation()
    prep = cached_masker(name) if segment else None

    @lru_cache(None)
    def predictor():
        return factory(name)()

    counts = Counter()
    for groups in truth.values():
        for label, entries in groups.items():
            counts[label] += (
                sum(path is not None for _, _, path in entries)
                if segment
                else len(entries)
            )
    ids = sorted(k for k in counts if counts[k])
    traces = defaultdict(list)
    relevant = 0
    for im, boxes in zip(photos, paired(photos, name, "oid"), strict=True):
        categories = verified.get(im.name, set()).intersection(ids)
        if not categories:
            continue
        relevant += 1
        cats = np.array(COCO_IDS)[boxes[:, 4].astype(int)]
        get = None
        for cat in categories:
            ix = np.flatnonzero(cats == cat)
            if not len(ix):
                continue
            objs = truth.get(im.name, {}).get(cat, [])
            groups = [rect for rect, group, _ in objs if group]
            individual = [rect for rect, group, _ in objs if not group]
            pred = boxes[ix, :4] / [im.width, im.height, im.width, im.height]
            group = box_overlaps(pred, groups, group=True)
            skip = np.zeros((len(ix), 0))
            if segment:
                present = [path for _, _, path in objs if path is not None]
                missing = [r for r, g, path in objs if not g and path is None]
                skip = box_overlaps(pred, missing)
                if present:
                    if get is None:
                        get = recover(im, boxes, prep, predictor)
                    gt = [restore(path, im) for path in present]
                    proposed = [get(i) for i in ix]
                    overlap = rle.iou(proposed, gt, [0] * len(gt))
                else:
                    overlap = np.zeros((len(ix), 0))
            else:
                overlap = box_overlaps(pred, individual)
            flags = [match(overlap, skip, group, t, segment) for t in (0.5, 0.75)]
            traces[cat].extend(zip(boxes[ix, 5].tolist(), *flags))
    acc = {}
    for cat in ids:
        ordered = np.array(traces[cat], dtype=float).reshape(-1, 3)
        ordered = ordered[np.argsort(-ordered[:, 0], kind="stable")]
        entry = dict(metrics={}, gt=counts[cat])
        for j, t in enumerate((50, 75), 1):
            valid = ordered[ordered[:, j] >= 0]
            tp = valid[:, j]
            _, area = ap_curve(tp, 1 - tp, counts[cat])
            entry["metrics"][f"AP{t}"] = area
            if j == 1:
                entry["curve"] = curve((valid[:, 0], tp.astype(bool)))
        acc[cat] = entry
    rows = catalog(acc, {"common": ids}, "oid", name, task, len(photos), "oid")
    rows[0]["verified_images"] = relevant
    if segment:
        rows[0]["mask_input"] = "detector_raster"
    return rows
