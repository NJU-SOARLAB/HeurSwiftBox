"""Adverse weather, thermal, artwork, dense crowd and video transfer splits."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import json
from xml.etree import ElementTree as ET

import numpy as np
from pycocotools import mask as rle

from suite import DATA
from fetch import PEOPLE

DAWN = {"fog": 300, "rain": 200, "sand": 323, "snow": 204}
ROAD = dict(person=1, bicycle=2, car=3, motorcycle=4, bus=6, truck=8)
# Only mapped categories, without the Roboflow supercategory. The two
# aerial variants reuse a scene; score just the tiled test partition.
ODINW = {
    "aerial": ("AerialMaritimeDrone/tiled", 32, {"car": 3, "boat": 9}),
    "thermal": ("thermalDogsAndPeople", 20, {"person": 1, "dog": 18}),
    "vehicles": (
        "VehiclesOpenImages/416x416",
        126,
        {"Car": 3, "Motorcycle": 4, "Bus": 6, "Truck": 8},
    ),
}
SIZES = {
    **DAWN,
    **{k: count for k, (_, count, _) in ODINW.items()},
    "peopleart": 1567,
    "crowd": 4370,
    "mots": 2862,
    "cub": 5794,
    "nyu": 654,
}
BOXES = (*DAWN, *ODINW, "peopleart", "crowd", "nyu", "cub")
MASKS = ("mots", "nyu", "cub")
SOURCES = {
    **{k: "https://data.mendeley.com/datasets/766ygrbt8y/3" for k in DAWN},
    **{
        k: "https://huggingface.co/GLIPModel/GLIP/tree/66ee3ae9a3b8cee0cf78f10ef5fc9a3725db02a1/odinw_35"
        for k in ODINW
    },
    "peopleart": "https://github.com/BathVisArtData/PeopleArt",
    "crowd": "https://www.crowdhuman.org/download.html",
    "mots": "https://motchallenge.net/data/MOTS/",
    "cub": "https://www.vision.caltech.edu/datasets/cub_200_2011/",
    "nyu": "https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html",
}


def labels(key):
    if key in DAWN:
        return sorted(ROAD.values())
    if key in ODINW:
        return sorted(ODINW[key][2].values())
    if key == "nyu":
        from indoor import categories

        return categories()
    if key == "cub":
        return [16]
    if key in ("crowd", "mots", "peopleart"):
        return [1]
    raise KeyError(key)


def voc_box(obj):
    return [
        float(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")
    ]


def xml(path, image):
    doc = ET.parse(path)
    if (image.width, image.height) != tuple(
        int(doc.findtext("size/" + k)) for k in ("width", "height")
    ):
        raise ValueError("Image and XML disagree: " + str(path))
    return doc.findall("object")


def people_art():
    from extras import photo

    root = DATA / f"PeopleArt-{PEOPLE}"
    annotations = root / "Annotations"
    lines = (annotations / "person_test.txt").read_text().splitlines()
    photos = []
    for line in lines:
        name, sign = line.rsplit(maxsplit=1)
        # These 49 photos come from VOC 2012, a training source. Preserve
        # every positive and negative in the remaining 42 artistic styles.
        if name.startswith("photo/"):
            continue
        assert sign in ("1", "-1")
        im = photo(len(photos) + 1, root / "JPEGImages" / name)
        gt = []
        if sign == "1":
            for obj in xml(annotations / (name + ".xml"), im):
                assert obj.findtext("name") == "person"
                x, y, X, Y = voc_box(obj)
                gt.append([x - 1, y - 1, X, Y, 0, int(obj.findtext("difficult"))])
        im.gt = np.array(gt, dtype="f").reshape(-1, 6)
        photos.append(im)
    assert len(lines) == 1616 and sum(len(p.gt) for p in photos) == 1094
    return photos


@lru_cache(None)
def odinw(key):
    root, n, mapping = ODINW[key]
    path = DATA / "odinw" / root / "test"
    raw = json.loads((path / "annotations_without_background.json").read_bytes())
    names = {c["id"]: c["name"] for c in raw["categories"]}
    files = {v["id"]: v for v in raw["images"]}
    assert len(files) == n and set(mapping).issubset(names.values())
    labels = defaultdict(list)
    for ann in raw["annotations"]:
        name = names[ann["category_id"]]
        item = files[ann["image_id"]]
        if name in mapping:
            labels[item["file_name"]].append(
                (mapping[name], ann["bbox"], ann["iscrowd"], None)
            )
    return path, files, labels


@lru_cache(None)
def crowd():
    with (DATA / "crowd/annotation_val.odgt").open() as fp:
        rows = [json.loads(line) for line in fp]
    result = {entry["ID"]: entry["gtboxes"] for entry in rows}
    assert len(result) == len(rows) == SIZES["crowd"]
    return result


@lru_cache(None)
def tracks():
    root = DATA / "mots/MOTS/train"
    data = defaultdict(list)
    for path in sorted(root.glob("*/gt/gt.txt")):
        for line in path.read_bytes().splitlines():
            frame, _, label, h, w, counts = line.split(maxsplit=5)
            assert label in (b"2", b"10")
            enc = dict(size=[int(h), int(w)], counts=counts)
            data[(path.parents[1].name, int(frame))].append((int(label == b"10"), enc))
    assert len(data) == SIZES["mots"]
    return data


@lru_cache(None)
def birds():
    root = DATA / "birds/CUB_200_2011"
    split = dict(
        line.split()
        for line in (root / "train_test_split.txt").read_text().splitlines()
    )
    paths = dict(
        line.split(maxsplit=1)
        for line in (root / "images.txt").read_text().splitlines()
    )
    boxes = {
        k: tuple(map(float, v))
        for k, *v in (
            s.split() for s in (root / "bounding_boxes.txt").read_text().splitlines()
        )
    }
    assert paths.keys() == boxes.keys() == split.keys()
    return {k: (Path(paths[k]), boxes[k]) for k, v in split.items() if v == "0"}


def photos_for(key):
    from extras import photo

    if key == "peopleart":
        items = people_art()
    elif key in DAWN:
        files = sorted((DATA / "dawn" / key.title()).glob("*.jpg"))
        items = [photo(i, path) for i, path in enumerate(files, 1)]
    elif key in ODINW:
        root, images, _ = odinw(key)
        items = []
        for i, entry in enumerate(images.values(), 1):
            image = photo(i, root / entry["file_name"])
            assert (image.width, image.height) == (entry["width"], entry["height"])
            items.append(image)
    elif key == "crowd":
        folder = DATA / "crowd/Images"
        items = [
            photo(i, folder / (name + ".jpg")) for i, name in enumerate(crowd(), 1)
        ]
    elif key == "mots":
        folder = DATA / "mots/MOTS/train"
        items = [
            photo(i, path)
            for i, path in enumerate(sorted(folder.glob("*/img1/*.jpg")), 1)
        ]
    elif key == "cub":
        folder = DATA / "birds/CUB_200_2011/images"
        items = [photo(i, folder / path) for i, (path, _) in birds().items()]
    elif key == "nyu":
        folder = DATA / "nyu/test"
        items = [photo(k.stem, k) for k in sorted(folder.glob("*.png"))]
    else:
        raise KeyError(key)
    assert len(items) == SIZES[key] and len({im.name for im in items}) == len(items)
    return items


def targets(key, image):
    path = Path(image.path)
    if key in DAWN:
        ann = path.parent / (key.title() + "_PASCAL_VOC") / (path.stem + ".xml")
        for obj in xml(ann, image):
            name = obj.findtext("name")
            # OpenLabeling also supplies matching zero-origin YOLO extents.
            # The one train in Snow lies outside DAWN's six target classes.
            if name == "train":
                continue
            x, y, X, Y = voc_box(obj)
            yield ROAD[name], [x, y, X - x, Y - y], int(obj.findtext("difficult")), None
    elif key in ODINW:
        yield from odinw(key)[2][path.name]
    elif key == "crowd":
        for gt in crowd()[path.stem]:
            ignore = gt["tag"] != "person" or gt.get("extra", {}).get("ignore", 0)
            yield 1, gt["fbox"], int(ignore), None
    elif key == "mots":
        for ignore, enc in tracks()[path.parents[1].name, int(path.stem)]:
            assert enc["size"] == [image.height, image.width]
            yield 1, rle.toBbox(enc).tolist(), ignore, enc
    elif key == "nyu":
        from indoor import instances

        yield from instances(path)
    else:
        raise KeyError(key)
