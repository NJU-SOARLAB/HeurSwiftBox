"""Read COCO's box annotations and images without expanding 118K JPEGs."""

import os
import struct
import zipfile
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

COCO_NAMES = (
    "person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign parking_meter bench "
    "bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee skis snowboard "
    "sports_ball kite baseball_bat baseball_glove skateboard surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl "
    "banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch potted_plant bed dining_table toilet tv "
    "laptop mouse remote keyboard cell_phone microwave oven toaster sink refrigerator book clock vase scissors teddy_bear hair_drier toothbrush"
).split()
COCO_IDS = [
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    27,
    28,
    31,
    32,
    33,
    34,
    35,
    36,
    37,
    38,
    39,
    40,
    41,
    42,
    43,
    44,
    46,
    47,
    48,
    49,
    50,
    51,
    52,
    53,
    54,
    55,
    56,
    57,
    58,
    59,
    60,
    61,
    62,
    63,
    64,
    65,
    67,
    70,
    72,
    73,
    74,
    75,
    76,
    77,
    78,
    79,
    80,
    81,
    82,
    84,
    85,
    86,
    87,
    88,
    89,
    90,
]
assert len(COCO_NAMES) == len(COCO_IDS) == 80
DATA = Path(os.getenv("SB_DATA", "data"))
WORK = Path(os.getenv("SB_WORK", "work"))
WORK.mkdir(exist_ok=True, parents=True)
_OPEN = {}


@dataclass
class Photo:
    name: str
    path: str
    width: int
    height: int
    gt: np.ndarray
    offset: int
    length: int
    crc: int
    method: int

    def pixels(self, flip=False):
        import cv2

        if self.path not in _OPEN:
            _OPEN[self.path] = os.open(self.path, os.O_RDONLY)
        raw = os.pread(_OPEN[self.path], self.length, self.offset)
        if self.method == 8:
            raw = zlib.decompress(raw, -15)
        if zlib.crc32(raw) != self.crc:
            raise ValueError("Image contents differ: " + self.name)
        im = cv2.imdecode(
            np.frombuffer(raw, np.uint8),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )
        if im is None or im.shape[:2] != (self.height, self.width):
            raise ValueError(self.name)
        return np.ascontiguousarray(im[:, ::-1]) if flip else im

    def boxes(self, flip=False):
        gt = self.gt.copy()
        if flip:
            gt[:, [0, 2]] = self.width - gt[:, [2, 0]]
        return gt


def metadata(split):
    target = WORK / (split + "-instances.npz")
    if not target.exists():
        import ijson

        path = DATA / "annotations" / ("instances_" + split + ".json")
        with path.open("rb") as h:
            cats = {
                c["id"]: c["name"].replace(" ", "_")
                for c in ijson.items(h, "categories.item", use_float=True)
            }
        assert [cats[i] for i in COCO_IDS] == COCO_NAMES
        with path.open("rb") as h:
            info = {
                im["id"]: (im["width"], im["height"])
                for im in ijson.items(h, "images.item", use_float=True)
            }
        ann = defaultdict(list)
        with path.open("rb") as h:
            for a in ijson.items(h, "annotations.item", use_float=True):
                x, y, w, h = a["bbox"]
                if w < 1 or h < 1:
                    continue
                ann[a["image_id"]].append(
                    [x, y, x + w, y + h, COCO_IDS.index(a["category_id"]), a["iscrowd"]]
                )
        ids = np.array(sorted(info))
        sizes = np.array([info[i] for i in ids], np.int32)
        lengths = np.cumsum([0] + [len(ann[i]) for i in ids])
        gt = np.array([v for i in ids for v in ann[i]], np.float32)
        np.savez(target, ids=ids, sizes=sizes, ind=lengths, gt=gt)
    meta = np.load(target)
    ids, sizes, ind, gt = (meta[k] for k in ["ids", "sizes", "ind", "gt"])
    return {
        int(i): (int(sizes[k, 0]), int(sizes[k, 1]), gt[ind[k] : ind[k + 1]])
        for k, i in enumerate(ids)
    }


def archive_index(path, limit=None):
    # Official archives carry standard local headers. Read only metadata and
    # seek past JPEG contents. Normal training also checks the central directory.
    with open(path, "rb") as f:
        end = path.stat().st_size
        entries = []
        while f.tell() + 30 <= end:
            sig, ver, flags, method, _, _, crc, compressed, size, ln, extra = (
                struct.unpack("<IHHHHHIIIHH", f.read(30))
            )
            if sig != 0x04034B50:
                break
            if flags & 9 or method not in [0, 8]:
                raise ValueError("Use the original COCO archives.")
            name = f.read(ln).decode("utf-8")
            f.seek(extra, 1)
            offset = f.tell()
            if offset + compressed > end:
                break
            if name.endswith(".jpg"):
                entries.append((int(Path(name).stem), offset, compressed, crc, method))
                if limit and len(entries) >= limit:
                    break
            f.seek(compressed, 1)
    if limit:
        if len(entries) != limit:
            raise ValueError("Archive prefix is missing")
    else:
        with zipfile.ZipFile(path) as f:
            assert len(entries) == sum(n.endswith(".jpg") for n in f.namelist())
    return entries


def read(key):
    # Distinct fixed groups for fitting, calibrating and model selection.
    # The official val2017 split is only for the frozen system.
    val = key == "coval"
    split = "val2017" if val else "train2017"
    path = DATA / (split + ".zip")
    info = metadata(split)
    part = int(os.getenv("SB_COCO_LIMIT", "0")) or None
    if val:
        part = None
    full_index = WORK / (split + "-offsets-" + str(path.stat().st_size) + ".npy")
    cache = WORK / (split + "-offsets-" + str(part) + ".npy") if part else full_index
    if part and full_index.is_file():
        index = np.load(full_index, mmap_mode="r")[:part].tolist()
        if len(index) != part:
            raise ValueError("Archive prefix is missing")
    elif not cache.exists():
        index = archive_index(path, part)
        np.save(cache, np.asarray(index, dtype=np.int64))
    else:
        index = np.load(cache).tolist()
    if not val:
        index = index[int(os.getenv("SB_COCO_FROM", "0")) :]
    out = []
    for i, offset, n, crc, method in index:
        if not val:
            rem = i % 20
            group = "cocal" if rem == 0 else "codev" if rem == 1 else "cofit"
            if group != key:
                continue
        w, h, gt = info[i]
        out.append(Photo(str(i), str(path), w, h, gt, offset, n, crc, method))
    return out


if __name__ == "__main__":
    import sys

    for split in sys.argv[1:] or ["cofit", "cocal", "codev"]:
        samples = read(split)
        gt = np.concatenate([s.gt for s in samples])
        print(split, len(samples), len(gt), samples[0].pixels().shape, flush=True)
