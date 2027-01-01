"""Use only RGB test frames and visible instances from NYU Depth V2."""

import json
from functools import lru_cache

import cv2
import numpy as np
from pycocotools import mask as rle

from suite import COCO_NAMES, COCO_IDS, DATA

# Exact category names (after spaces -> underscores) and five explicit
# equivalents. Generic tables, plants, bags and toys are deliberately unmapped.
ALIASES = {
    "sofa": "couch",
    "monitor": "tv",
    "television": "tv",
    "refridgerator": "refrigerator",  # original NYU spelling
    "remote control": "remote",
}


def label_map(names):
    result = {}
    for i, name in enumerate(names, 1):
        label = ALIASES.get(name, name.replace(" ", "_"))
        if label in COCO_NAMES:
            result[i] = COCO_IDS[COCO_NAMES.index(label)]
    return result


def visible(labels, ids, mapping):
    # Object IDs are local to an original NYU category. Merge classes after
    # separating instances so a monitor and a TV with ID 1 do not collapse.
    raw = labels.astype("i") * 256 + ids
    for code in np.unique(raw):
        source, index = divmod(int(code), 256)
        if source not in mapping:
            continue
        assert index > 0
        encoded = rle.encode(np.asfortranarray(raw == code, dtype="u1"))
        yield mapping[source], encoded["counts"].decode("ascii")


def extract(path):
    import h5py
    from scipy.io import loadmat

    split = loadmat(path.with_name("splits.mat"))
    test = split["testNdxs"].reshape(-1).tolist()
    train = split["trainNdxs"].reshape(-1).tolist()
    assert len(test) == 654 and sorted(test + train) == list(range(1, 1450))
    output = path.parent / "test"
    output.mkdir(exist_ok=True)
    with h5py.File(path, "r") as f:
        names = [
            "".join(map(chr, f[ref][:].flatten())) for ref in f["names"][:].flatten()
        ]
        mapping = label_map(names)
        assert len(mapping) == 41 and len(set(mapping.values())) == 40
        objects = {}
        for i in sorted(test):
            # Reverse MATLAB's stored axes and convert RGB to BGR for OpenCV.
            frame = f["images"][i - 1].transpose(2, 1, 0)[:, :, ::-1]
            key = str(i)
            filename = str(output / (key + ".png"))
            assert frame.shape == (480, 640, 3)
            if not cv2.imwrite(filename, frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(filename)
            assert np.array_equal(cv2.imread(filename), frame)
            objects[key] = list(
                visible(f["labels"][i - 1].T, f["instances"][i - 1].T, mapping)
            )
    (output / "instances.json").write_text(
        json.dumps(dict(mapping=mapping, objects=objects))
    )


@lru_cache(None)
def annotations():
    return json.loads((DATA / "nyu/test/instances.json").read_bytes())


def categories():
    return sorted(set(annotations()["mapping"].values()))


def instances(path):
    for category, counts in annotations()["objects"][path.stem]:
        mask = dict(size=[480, 640], counts=counts.encode("ascii"))
        yield category, rle.toBbox(mask).tolist(), 0, mask
