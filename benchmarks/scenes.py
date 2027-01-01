"""Instance masks on KITTI and per-pixel transfer to the ADE20K scene parsing labels."""

import numpy as np
from PIL import Image as PIL

from suite import DATA, COCO_IDS, COCO_NAMES, INTERNAL, SHARED
from score import paired
from masks import cached_masker
from extras import photos_for
from pycocotools import mask as rle

# Semantic mappings exclude ambiguous categories like plant and table. Armchairs
# and swivel chairs join chair. Television receivers and monitors join tv.
ADE = {
    13: "person",
    21: "car",
    20: "chair",
    31: "chair",
    76: "chair",
    24: "couch",
    77: "boat",
    81: "bus",
    90: "tv",
    144: "tv",
    91: "airplane",
    99: "bottle",
    117: "motorcycle",
    128: "bicycle",
    8: "bed",
    48: "sink",
    51: "refrigerator",
    66: "toilet",
    68: "book",
    70: "bench",
    84: "truck",
    119: "oven",
    125: "microwave",
    136: "vase",
    137: "traffic_light",
    149: "clock",
}


def kitti_rows(name, key):
    photos = photos_for(key)
    get_masks = cached_masker(name)
    labels = {1, 2, 3, 4, 6, 7, 8}
    for photo, boxes in zip(photos, paired(photos, name, key), strict=True):
        predict = get_masks(photo.pixels(), boxes)
        ident = int(photo.name)
        rows = []
        for i, row in enumerate(boxes[:100]):
            label = COCO_IDS[int(row[4])]
            if label not in labels:
                continue
            mask = rle.encode(np.asfortranarray(predict(i).full()))
            rows.append(
                dict(
                    image_id=ident,
                    category_id=label,
                    score=float(row[5]),
                    segmentation=mask,
                )
            )
        yield ident, rows


def summarize(matrix, categories):
    per = []
    for cat in categories:
        gt = int(matrix[cat, :].sum())
        pred = int(matrix[:, cat].sum())
        tp = int(matrix[cat, cat])
        metrics = dict(
            mIoU=tp / max(1, gt + pred - tp),
            dice=2 * tp / max(1, gt + pred),
            pxPrecision=tp / max(1, pred),
            pxRecall=tp / max(1, gt),
        )
        per.append(
            dict(
                label=COCO_NAMES[COCO_IDS.index(cat)],
                metrics=metrics,
                gt=gt,
                tp=tp,
                fp=pred - tp,
            )
        )
    assert all(x["gt"] for x in per)
    return dict(
        by_class=per,
        gt=sum(x["gt"] for x in per),
        metrics={
            key: float(np.mean([p["metrics"][key] for p in per]))
            for key in per[0]["metrics"]
        },
    )


def semantic(name):
    photos = photos_for("ade")
    get_masks = cached_masker(name)
    mapping = np.zeros(256, "u1")
    for raw, label in ADE.items():
        mapping[raw] = COCO_IDS[COCO_NAMES.index(label)]
    labels = sorted(set(map(int, mapping)) - {0})
    views = {"common": [i for i in labels if i in SHARED]}
    if name not in INTERNAL or name == "coco80":
        views["full"] = labels
    matrices = {k: np.zeros((128, 128), np.int64) for k in views}
    for photo, boxes in zip(photos, paired(photos, name, "ade"), strict=True):
        with PIL.open(
            DATA / "ADEChallengeData2016/annotations/validation" / (photo.name + ".png")
        ) as file:
            truth = np.array(file)
        assert truth.shape == (photo.height, photo.width)
        # Raw zero is void. Other labelled categories are valid background
        # for a mapped class, so a hallucinated chair there counts as a FP.
        gt = mapping[truth].astype("u2") * 128
        gt[truth == 0] = 127 * 128
        winner = {k: np.zeros(truth.shape, "u1") for k in views}
        candidates = [
            (i, COCO_IDS[int(box[4])])
            for i, box in enumerate(boxes[:100])
            if box[5] >= 0.25
        ]
        selected = [(i, label) for i, label in candidates if label in labels]
        if selected:
            predict = get_masks(photo.pixels(), boxes)
            # Lowest first. A higher-scoring instance wins at overlapping pixels.
            for i, cat in reversed(selected):
                mask = predict(i)
                x, y, X, Y = mask.xyxy
                for k, v in views.items():
                    if cat in v:
                        winner[k][y:Y, x:X][mask.bits > 0] = cat
        for k, matrix in matrices.items():
            delta = np.bincount((gt + winner[k]).ravel(), minlength=128**2).reshape(
                128, 128
            )
            delta[127] = 0
            matrix += delta
    return [
        dict(
            split="ade",
            task="mask",
            view=k,
            model=name,
            photos=len(photos),
            protocol="semantic",
            classes=len(v),
            scope=len(v),
            threshold=0.25,
            **summarize(matrices[k], v),
        )
        for k, v in views.items()
    ]
