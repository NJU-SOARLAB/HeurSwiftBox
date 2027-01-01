"""Reproduce selected rows of the detector and automatic mask comparison."""

import argparse

from suite import INTERNAL, WORK
from masks import cache_masks
from predict import generate
from publish_results import BOX, MASKS, TITLES
from reference import SEG_NETS
from score import score


def run(models, splits, tasks, jobs, resume):
    for name in models:
        masks = "mask" in tasks and (name in INTERNAL or name in SEG_NETS)
        work = [
            k for k in splits if ("box" in tasks and k in BOX) or (masks and k in MASKS)
        ]
        ready = set()
        cached = set()
        for key in work:
            source = "coco" if key == "rem" else key
            if source not in ready:
                generate(name, source, jobs)
                ready.add(source)
            if key in BOX and "box" in tasks:
                path = WORK / "scores" / name / (key + "-box.json")
                if not resume or not path.exists():
                    score(name, key, "box")
            if key in MASKS and masks:
                path = WORK / "scores" / name / (key + "-mask.json")
                if resume and path.exists():
                    continue
                if source in ("coco", "penn") and source not in cached:
                    cache_masks(name, source, jobs)
                    cached.add(source)
                score(name, key, "mask")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=list(TITLES), default=list(TITLES))
    splits = list(dict.fromkeys((*BOX, *MASKS)))
    p.add_argument("--splits", nargs="+", choices=splits, default=splits)
    p.add_argument(
        "--tasks", nargs="+", choices=["box", "mask"], default=["box", "mask"]
    )
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument(
        "--resume",
        action="store_true",
        help="keep previous scores in an unchanged work directory",
    )
    args = p.parse_args()
    if args.jobs < 1:
        p.error("expected --jobs >= 1")
    run(args.models, args.splits, args.tasks, args.jobs, args.resume)
