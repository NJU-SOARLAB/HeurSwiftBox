"""VOC input and evaluation. All boxes are half-open, [left, top, right, bottom)."""

import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VOC_NAMES = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
NAMES = VOC_NAMES
if os.getenv("SB_COCO") == "1":
    from coco_data import COCO_NAMES as NAMES
DATA = Path(os.getenv("SB_DATA", "data"))
WORK = Path(os.getenv("SB_WORK", "work"))
WORK.mkdir(parents=True, exist_ok=True)


@dataclass
class Image:
    name: str
    path: str
    width: int
    height: int
    gt: np.ndarray  # n x 6 in pixels, class_id (0-based), difficult

    def pixels(self, flip=False):
        import cv2

        im = cv2.imread(self.path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if im is None or im.shape[:2] != (self.height, self.width):
            raise ValueError(self.path)
        return np.ascontiguousarray(im[:, ::-1]) if flip else im

    def boxes(self, flip=False):
        g = self.gt.copy()
        if flip:
            g[:, [0, 2]] = self.width - g[:, [2, 0]]
        return g


def read_split(year, split):
    folder = DATA / "VOCdevkit" / ("VOC" + year)
    items = (folder / "ImageSets" / "Main" / (split + ".txt")).read_text().split()
    samples = []
    for name in items:
        tree = ET.parse(folder / "Annotations" / (name + ".xml"))
        gt = []
        for obj in tree.findall("object"):
            x0, y0, x1, y1 = (
                int(float(obj.findtext("bndbox/" + k)))
                for k in ("xmin", "ymin", "xmax", "ymax")
            )
            gt.append(
                [
                    x0 - 1,
                    y0 - 1,
                    x1,
                    y1,
                    NAMES.index(obj.findtext("name")),
                    int(obj.findtext("difficult", "0")),
                ]
            )
        path = folder / "JPEGImages" / (name + ".jpg")
        samples.append(
            Image(
                f"voc{year}:{name}",
                str(path),
                int(tree.findtext("size/width")),
                int(tree.findtext("size/height")),
                np.array(gt, np.float32).reshape(-1, 6),
            )
        )
    return samples


def dataset(key):
    # A distinct 2007 validation partition is never part of 'fit'.
    if "+" in key:
        return sum((dataset(k) for k in key.split("+")), [])
    if key in ("cofit", "cocal", "codev", "coval"):
        from coco_data import read

        return read(key)
    if key == "fit":
        return dataset("07train+12trainval")
    if key == "full":
        return dataset("07trainval+12trainval")
    if key == "dev":
        return dataset("07val")
    if key == "test":
        return dataset("07test")
    if key[:2] not in ("07", "12") or key[2:] not in (
        "train",
        "trainval",
        "val",
        "test",
    ):
        raise ValueError("invalid VOC partition: " + key)
    return read_split("20" + key[:2], key[2:])


def iou(a, b):
    """All pairs. [n,4+] x [m,4+] -> [n,m]."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    s = (rb - lt).clip(min=0)
    area = s[:, :, 0] * s[:, :, 1]

    def sizes(t):
        return (t[:, 2] - t[:, 0]) * (t[:, 3] - t[:, 1])

    return area / np.maximum(1e-10, sizes(a)[:, None] + sizes(b)[None, :] - area)


def ap_curve(tp, fp, total):
    """VOC 2007 eleven-point AP and the integral under the interpolated PR curve."""
    rec = np.cumsum(tp) / max(total, 1)
    prec = np.cumsum(tp) / np.maximum(1, np.cumsum(tp + fp))
    p = np.maximum.accumulate(np.r_[prec, 0.0][::-1])[::-1]
    ap07 = np.mean(p[np.searchsorted(rec, np.arange(11) / 10)])
    ap = np.sum(p[:-1] * np.diff(np.r_[0.0, rec]))
    return float(ap07), float(ap)


def evaluate(
    images,
    dets,
    overlap=0.50,
    min_score=-np.inf,
    names=NAMES,
    verbose=True,
    details=False,
):
    """Input per image: [x0,y0,x1,y1,class,rank_score]. Detections on difficult objects are ignored."""
    assert len(images) == len(dets)
    k = len(names)
    n = np.zeros(k, int)
    entries = [[] for _ in names]
    for im, pred in zip(images, dets):
        gt = im.gt
        np.add.at(n, gt[gt[:, 5] == 0, 4].astype(np.int32), 1)
        if not len(pred):
            continue
        pred = np.asarray(pred)
        pred = pred[pred[:, 5] >= min_score]
        if not len(pred):
            continue
        pred = pred[np.argsort(-pred[:, 5], kind="stable")]
        assigned = set()
        scores = iou(pred, gt)
        scores[gt[None, :, 4] != pred[:, None, 4]] = -1.0
        for j, p in enumerate(pred):
            c, s = int(p[4]), float(p[5])
            g = int(np.argmax(scores[j])) if len(gt) else -1
            hit = g >= 0 and scores[j, g] > overlap
            if hit and gt[g, 5]:
                continue
            tp = hit and g not in assigned
            entries[c].append((s, int(tp)))
            if hit:
                assigned.add(g)
    aps, full, nt, nf = [], [], [], []
    if verbose:
        print(
            f"{'class':12s} {'GT':>5} {'pred':>6} {'TP':>6} {'AP07':>6} {'AP':>6} {'Prec.':>6} {'Recall':>6}"
        )
    traces = []
    for c in range(k):
        d = np.asarray(entries[c], dtype=np.float64).reshape(-1, 2)
        d = d[np.argsort(-d[:, 0], kind="stable")]
        traces.append(d)
        ap07, auc = ap_curve(d[:, 1], 1 - d[:, 1], n[c])
        aps.append(ap07)
        full.append(auc)
        tp = int(d[:, 1].sum())
        nt.append(tp)
        nf.append(len(d) - tp)
        if verbose:
            print(
                f"{names[c]:12s} {n[c]:5d} {len(d):6d} {tp:6d} {ap07 * 100:6.2f} {auc * 100:6.2f} {100 * tp / max(len(d), 1):6.2f} {100 * tp / max(n[c], 1):6.2f}"
            )
    valid = n > 0
    metrics = dict(
        map07=float(np.mean(np.array(aps)[valid])),
        map=float(np.mean(np.array(full)[valid])),
        precision=float(sum(nt) / max(sum(nt) + sum(nf), 1)),
        recall=float(sum(nt) / max(n.sum(), 1)),
        totals=n.tolist(),
        tp=nt,
        fp=nf,
        per_class_ap07=aps,
        per_class_ap=full,
    )
    if verbose:
        print(
            f"mAP07={metrics['map07'] * 100:.3f} mAP={metrics['map'] * 100:.3f} P={metrics['precision'] * 100:.2f} R={metrics['recall'] * 100:.2f}"
        )
    return (metrics, traces) if details else metrics


if __name__ == "__main__":
    keys = sys.argv[1:] or ("fit", "dev")
    for key in keys:
        images = dataset(key)
        boxes = np.concatenate([im.gt for im in images])
        ratio = (boxes[:, 2] - boxes[:, 0]) / (boxes[:, 3] - boxes[:, 1])
        print(key, len(images), len(boxes), "difficult", int(boxes[:, 5].sum()))
        print(
            "ratios",
            np.round(
                np.percentile(ratio, [1, 5, 10, 20, 35, 50, 65, 80, 90, 95, 99]), 3
            ),
        )
        print(
            "counts",
            dict(
                zip(NAMES, np.bincount(boxes[boxes[:, 5] == 0, 4].astype(int)).tolist())
            ),
        )
