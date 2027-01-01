"""External transfer sets. Only test files and explicitly named public evaluation splits."""

import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np
from PIL import Image as PIL
from pycocotools import mask as rle
from suite import COCO_IDS, COCO_NAMES, DATA, VOC_NAMES, VOC_TO_COCO, Image
import transfer

ART = ("clipart", "watercolor", "comic")
EXTRAS = ("penn", "drone", "dronetest", "night", *ART, "pets")
DRONE = {1: 1, 2: 1, 3: 2, 4: 3, 6: 8, 9: 6, 10: 4}
# No generic Table -> dining table mapping. Keep the photos as negatives.
DARK = dict(
    Bicycle=2,
    Boat=9,
    Bottle=44,
    Bus=6,
    Car=3,
    Cat=17,
    Chair=62,
    Cup=47,
    Dog=18,
    Motorbike=4,
    People=1,
    Table=None,
)
PENN = DATA / "PennFudanPed"
PETS = DATA / "pets"


def art_labels(key):
    return [
        COCO_IDS[VOC_TO_COCO[i]]
        for i, name in enumerate(VOC_NAMES)
        if key == "clipart"
        or name in ("bicycle", "bird", "car", "cat", "dog", "person")
    ]


def artwork(key):
    path = DATA / key
    ids = (path / "ImageSets/Main/test.txt").read_text().split()
    if len(ids) != (500 if key == "clipart" else 1000):
        raise ValueError(key)
    labels = art_labels(key)
    photos = []
    for name in ids:
        doc = ET.parse(path / "Annotations" / (name + ".xml"))
        gt = []
        for obj in doc.findall("object"):
            cat = COCO_IDS[VOC_TO_COCO[VOC_NAMES.index(obj.findtext("name"))]]
            x, y, X, Y = [
                float(obj.findtext("bndbox/" + k))
                for k in ("xmin", "ymin", "xmax", "ymax")
            ]
            gt.append(
                [
                    x - 1,
                    y - 1,
                    X,
                    Y,
                    labels.index(cat),
                    int(obj.findtext("difficult", "0")),
                ]
            )
        image = photo(name, path / "JPEGImages" / (name + ".jpg"))
        if (image.width, image.height) != tuple(
            int(doc.findtext("size/" + d)) for d in ("width", "height")
        ):
            raise ValueError("XML dimension mismatch: " + name)
        image.gt = np.array(gt, dtype="f").reshape(-1, 6)
        photos.append(image)
    return photos


def photo(name, path):
    with PIL.open(path) as f:
        w, h = f.size
    return Image(str(name), str(path), w, h, None)


@lru_cache(None)
def pet_species():
    return {
        t[0]: 17 if t[2] == "1" else 18
        for t in (
            line.split()
            for line in (PETS / "annotations/test.txt").read_text().splitlines()
            if line.strip()
        )
    }


def dark_list():
    rows = (DATA / "night/Groundtruth/imageclasslist.txt").read_text().splitlines()[1:]
    return [
        (t[0], list(DARK)[int(t[1]) - 1])
        for t in map(str.split, rows)
        if t and t[4] == "3"
    ]


def drone_path(key):
    return DATA / (
        "VisDrone2019-DET-val" if key == "drone" else "VisDrone2019-DET-test-dev"
    )


def photos_for(key):
    if key in transfer.SIZES:
        return transfer.photos_for(key)
    if key == "oid":
        from open_images import validation

        return validation()
    if key == "ade":
        paths = sorted((DATA / "ADEChallengeData2016/images/validation").glob("*.jpg"))
        assert len(paths) == 2000
        return [photo(p.stem, p) for p in paths]
    if key in ART:
        return artwork(key)
    if key == "pets":
        out = [photo(name, PETS / "images" / (name + ".jpg")) for name in pet_species()]
        assert len(out) == 3669
        return out
    if key == "penn":
        paths = sorted((PENN / "PNGImages").glob("*.png"))
        assert len(paths) == 170
    elif key == "kitti":
        paths = sorted((DATA / "kitti/training/image_2").glob("*.png"))
        assert len(paths) == 200
    elif key in ("drone", "dronetest"):
        paths = sorted((drone_path(key) / "images").glob("*.jpg"))
        assert len(paths) == (548 if key == "drone" else 1610)
    elif key == "night":
        base = DATA / "dark/ExDark"
        paths = [base / folder / name for name, folder in dark_list()]
        assert len(paths) == 2563
    else:
        raise KeyError(key)
    return [photo(i, p) for i, p in enumerate(paths, 1)]


def boxes(key, path):
    from pathlib import Path

    stem = Path(path).stem
    if key == "penn":
        with PIL.open(PENN / "PedMasks" / (stem + "_mask.png")) as f:
            mask = np.array(f)
        for instance in np.unique(mask):
            if instance == 0:
                continue
            enc = rle.encode(np.asfortranarray(mask == instance, dtype=np.uint8))
            yield 1, rle.toBbox(enc).tolist(), 0, enc
    elif key == "kitti":
        classes = {24: 1, 25: 1, 26: 3, 27: 8, 28: 6, 31: 7, 32: 4, 33: 2}
        with PIL.open(DATA / "kitti/training/instance" / Path(path).name) as f:
            mask = np.asarray(f)
        for value in np.unique(mask):
            label, instance = divmod(int(value), 256)
            if label not in classes:
                continue
            enc = rle.encode(np.asfortranarray(mask == value, dtype=np.uint8))
            yield classes[label], rle.toBbox(enc).tolist(), int(instance == 0), enc
    elif key == "night":
        ann = (
            DATA
            / "darkgt/ExDark_Annno"
            / Path(path).parent.name
            / (Path(path).name + ".txt")
        )
        for line in ann.read_text().splitlines()[1:]:
            if not line.strip():
                continue
            fields = line.split()
            cat = DARK[fields[0]]
            if cat:
                yield cat, list(map(float, fields[1:5])), 0, None
    elif key in ("drone", "dronetest"):
        for line in (
            (drone_path(key) / "annotations" / (stem + ".txt")).read_text().splitlines()
        ):
            if not line.strip():
                continue
            x, y, w, h, score, cls = map(int, line.split(",")[:6])
            if score and cls in DRONE:
                yield DRONE[cls], [x, y, w, h], 0, None
            elif not score:
                # COCO-style crowd overlap for every compared category.
                for cat in sorted(set(DRONE.values())):
                    yield cat, [x, y, w, h], 1, None
            elif cls == 5:
                # Unmapped vans are ambiguous negatives for car and truck.
                for cat in (3, 8):
                    yield cat, [x, y, w, h], 1, None
    else:
        raise KeyError(key)


def coco_gt(key):
    ann = []
    photos = []
    for image in photos_for(key):
        ident = int(image.name)
        photos.append(dict(id=ident, width=image.width, height=image.height))
        objects = (
            transfer.targets(key, image)
            if key in transfer.SIZES
            else boxes(key, image.path)
        )
        for cat, rect, ignore, mask in objects:
            x, y, w, h = rect
            x1, y1 = max(x, 0), max(y, 0)
            x2, y2 = min(image.width, x + w), min(image.height, y + h)
            if x1 >= x2 or y1 >= y2:
                continue
            box = [x1, y1, x2 - x1, y2 - y1]
            area = box[2] * box[3] if mask is None else int(rle.area(mask))
            obj = dict(
                id=len(ann) + 1,
                category_id=cat,
                image_id=ident,
                bbox=box,
                area=area,
                iscrowd=ignore,
            )
            if mask is not None:
                obj["segmentation"] = mask
            ann.append(obj)
    if key == "penn":
        # The current archive adds 78 IDs to the 345 in the original paper.
        assert len(ann) == 423
    return dict(
        images=photos,
        annotations=ann,
        categories=[dict(id=k, name=v) for k, v in zip(COCO_IDS, COCO_NAMES)],
    )
