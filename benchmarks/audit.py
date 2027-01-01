"""Count exact decoded image duplicates across the evaluated archives.

Does not publish source pictures or per-image identifiers. Excludes
COCO-ReM by construction, since it reuses all COCO val2017 photographs.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from itertools import combinations
import struct

from suite import SETS, WORK, images, write_json
from extras import photos_for
from publish_results import N


def photo_hash(im):
    pixels = im.pixels()
    assert pixels.shape == (im.height, im.width, 3)
    sha = hashlib.sha256(struct.pack("<II", im.width, im.height))
    sha.update(pixels)
    return sha.hexdigest()


def audit(keys, jobs):
    members = defaultdict(list)
    splits = {}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for key in keys:
            cache = WORK / "pixel-hashes" / f"{key}.json"
            if not cache.exists():
                records = images(key) if key in SETS else photos_for(key)
                hashes = list(pool.map(photo_hash, records))
                assert len(hashes) == N[key]
                write_json(cache, hashes)
            hashes = json.loads(cache.read_bytes())
            assert len(hashes) == N[key]
            for sha in hashes:
                members[sha].append(key)
            full = hashlib.sha256("".join(sorted(hashes)).encode()).hexdigest()
            splits[key] = dict(
                images=len(hashes), distinct=len(set(hashes)), digest=full
            )
            print(key, splits[key], flush=True)
    if set(keys) != set(N) - {"rem"}:
        return
    cross = Counter()
    for group in members.values():
        for a, b in combinations(sorted(set(group)), 2):
            cross[a + "/" + b] += 1
    data = dict(
        method="SHA-256 of little endian uint32 width and height and decoded uint8 BGR pixels, before any resize. Count each archive split once. No near-duplicate or training-overlap guarantee.",
        splits=splits,
        pairs=dict(cross),
        distinct=len(members),
        entries=sum(v["images"] for v in splits.values()),
    )
    print(data["entries"], "image entries", data["distinct"], "distinct", data["pairs"])
    write_json(WORK / "audit.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--splits", nargs="+", default=[k for k in N if k != "rem"])
    args = p.parse_args()
    if "rem" in args.splits:
        raise ValueError("COCO-ReM reuses val2017")
    audit(args.splits, args.jobs)
