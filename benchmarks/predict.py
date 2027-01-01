"""Cache scored boxes from each frozen CPU detector, with no test-time fitting."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import threading
import time

import numpy as np
from suite import (
    INTERNAL,
    SETS,
    detector_files,
    digest,
    directory,
    factory,
    images,
    read_image,
    write_json,
)


# Reruns use input identities, the compiled program and the evaluation code.
def generate(name, key, jobs, chunk=128):
    if key in SETS or key == "dev":
        photos = images(key)
    else:
        from extras import photos_for

        photos = photos_for(key)
    out = directory(name, key)
    out.mkdir(exist_ok=True, parents=True)
    sources = detector_files(name)
    checksum = digest(*sources)
    codes = ["suite.py", "predict.py"] + (
        [] if name in INTERNAL else ["reference.py", "inputs.py"]
    )
    if key not in SETS:
        codes.append("extras.py")
        from transfer import SIZES

        if key in SIZES:
            codes.append("transfer.py")
            if key == "nyu":
                codes.append("indoor.py")
    from pathlib import Path

    code = digest(*(Path(__file__).with_name(filename) for filename in codes))
    unique = hashlib.sha256((checksum + code).encode()).hexdigest()[:16]
    record = dict(
        name=name,
        split=key,
        images=len(photos),
        digest=checksum,
        code=code,
        files={p.name: p.stat().st_size for p in sources},
        parts={},
    )
    make = factory(name)
    local = threading.local()

    def one(photo):
        if not hasattr(local, "predict"):
            local.predict = make()
        arr = read_image(photo)
        h, w = arr.shape[:2]
        boxes, _, side = local.predict(arr)
        if side < 320 or not np.isfinite(boxes).all() or boxes.shape[1] != 6:
            raise ValueError((photo.name, side, boxes.shape))
        if len(boxes):
            assert np.all(boxes[:, 2:4] > boxes[:, :2]) and boxes[:, :4].min() >= -1e-3
            assert np.all(boxes[:, 2:4] <= [w + 1e-3, h + 1e-3])
            assert np.all((0 <= boxes[:, 4]) & (boxes[:, 4] < 80)) and np.all(
                (boxes[:, 5] >= 0) & (boxes[:, 5] <= 1.0001)
            )
        if (w, h) != (photo.width, photo.height):
            boxes[:, :4] *= [photo.width / w, photo.height / h] * 2
        return boxes.astype("f", copy=False), side

    t = time.monotonic()
    totals = 0
    min_side = 99999
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for i in range(0, len(photos), chunk):
            part = photos[i : i + chunk]
            ids = [p.name for p in part]
            path = out / f"{unique}-{i:05d}-{len(part)}.npz"
            if not path.exists():
                boxes, sides = zip(*pool.map(one, part))
                tmp = path.with_suffix(".part.npz")
                np.savez_compressed(
                    tmp,
                    ids=ids,
                    counts=[len(x) for x in boxes],
                    boxes=np.concatenate(boxes),
                    short=sides,
                )
                tmp.replace(path)
            with np.load(path, allow_pickle=False) as stored:
                assert stored["ids"].tolist() == ids
                totals += len(stored["boxes"])
                min_side = min(min_side, int(stored["short"].min()))
            record["parts"][path.name] = digest(path)
            if i % (4 * chunk) == 0 or i + len(part) == len(photos):
                print(
                    name,
                    key,
                    i + len(part),
                    "/",
                    len(photos),
                    round(time.monotonic() - t, 1),
                    flush=True,
                )
    record.update(total_rows=totals, min_processed_side=min_side)
    write_json(out / "manifest.json", record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--splits", nargs="+", default=SETS)
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    for model in args.models:
        for key in args.splits:
            generate(model, key, args.jobs)
