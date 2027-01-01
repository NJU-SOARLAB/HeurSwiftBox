"""Run a complete tiny detector on a local image."""

from pathlib import Path
import argparse, json
import sys
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from detect import annotation, frame_record
from swiftbox_mini import MiniDetector, VARIANTS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--model", choices=VARIANTS, default="s10")
    p.add_argument("--threshold", type=float)
    p.add_argument("--assembly", action="store_true", help="Pin or Seed, Linux x86-64")
    p.add_argument("--out", type=Path, help="New image file for the annotated result")
    cfg = p.parse_args()
    if cfg.out and (cfg.out.exists() or cfg.out.resolve() == cfg.input.resolve()):
        p.error("Please select a new output file")
    img = cv2.imread(str(cfg.input))
    if img is None:
        p.error("Could not decode input image")
    try:
        det = MiniDetector(cfg.model, cfg.threshold, assembly=cfg.assembly)
        boxes = det.detect(img)
        data = frame_record(img, boxes, det.names, 0, det.rasters)
        data.update(
            model=cfg.model,
            backend="x86-64" if cfg.assembly else "c",
            threshold=det.threshold,
        )
        if cfg.out and not cv2.imwrite(str(cfg.out), annotation(img, boxes, det.names)):
            p.error("Cannot write image")
        print(json.dumps(data, separators=(",", ":")))
    except (ValueError, OSError, cv2.error) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
