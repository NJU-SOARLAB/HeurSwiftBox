"""PASCAL VOC instance masks, preserving palette IDs and ignoring the void boundary."""

from pathlib import Path
import sys
import numpy as np
from PIL import Image as PNG

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from data import DATA, Image, NAMES


def items(year, split):
    if year not in ("2007", "2012") or split not in ("train", "val", "test"):
        raise ValueError("unknown VOC segmentation partition")
    root = DATA / "VOCdevkit" / ("VOC" + year)
    names = (root / "ImageSets" / "Segmentation" / (split + ".txt")).read_text().split()
    # VOC 2012's segmentation lists include VOC 2007 test images. Drop every
    # 2007 item, across all splits, before subsampling or fitting anything.
    return [(root, n) for n in names if year == "2007" or not n.startswith("2007_")]


def annotation(item):
    root, name = item
    with PNG.open(root / "SegmentationObject" / (name + ".png")) as im:
        idx = np.array(im)
    with PNG.open(root / "SegmentationClass" / (name + ".png")) as im:
        classes = np.array(im)
    if idx.ndim != 2 or classes.shape != idx.shape:
        raise ValueError("palette masks required")
    keys = []
    targets = []
    for key in np.unique(idx):
        if key in (0, 255):
            continue
        y, x = np.where(idx == key)
        cats = classes[y, x]
        cats = cats[(cats > 0) & (cats < 255)]
        if not len(cats):
            raise ValueError(f"empty semantic label in {name} object {key}")
        label = np.bincount(cats).argmax() - 1
        if not 0 <= label < len(NAMES):
            raise ValueError("unexpected class ID")
        targets.append([x.min(), y.min(), x.max() + 1, y.max() + 1, label, 0])
        keys.append(int(key))
    h, w = idx.shape
    image = Image(
        f"{root.name.lower()}:{name}",
        str(root / "JPEGImages" / (name + ".jpg")),
        w,
        h,
        np.array(targets, "f").reshape(-1, 6),
    )
    return image, keys, idx
