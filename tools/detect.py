#!/usr/bin/env python3
"""Detect objects in pictures, video, or a local camera with SwiftBox."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from swiftbox import Detector

COLORS = [
    (198, 246, 123),
    (103, 206, 255),
    (253, 207, 150),
    (206, 166, 247),
    (255, 181, 210),
    (255, 240, 141),
]
DARK = (49, 36, 12)


def annotation(im, boxes, names):
    out = im.copy()
    h, w = im.shape[:2]
    scale = max(0.42, min(2.0, max(w, h) / 1450))
    thickness = max(1, round(scale * 2.6))
    for i in reversed(range(len(boxes))):
        b = boxes[i]
        x, y, X, Y = (int(v) for v in b[:4])
        p0 = (min(w - 1, x), min(h - 1, y))
        p1 = (min(w - 1, X), min(h - 1, Y))
        hue = COLORS[i % len(COLORS)]
        cv2.rectangle(out, p0, p1, DARK, thickness + 2, cv2.LINE_AA)
        cv2.rectangle(out, p0, p1, hue, thickness, cv2.LINE_AA)
        title = f"{names[b.label]} {b.score:.2f}"
        font = cv2.FONT_HERSHEY_DUPLEX
        weight = max(1, round(scale * 1.65))
        (tw, th), bottom = cv2.getTextSize(title, font, scale, weight)
        x = max(0, min(x, w - tw - 10))
        top = y - th - bottom - 6 if y > th + bottom + 6 else y
        cv2.rectangle(out, (x, top), (x + tw + 10, top + th + bottom + 6), hue, -1)
        cv2.putText(
            out, title, (x + 5, top + th + 3), font, scale, DARK, weight, cv2.LINE_AA
        )
    return out


def frame_record(frame, boxes, names, index, rasters):
    return {
        "frame": index,
        "rasters": rasters,
        "width": frame.shape[1],
        "height": frame.shape[0],
        "boxes": [
            {
                "id": b.label,
                "label": names[b.label],
                "score": round(b.score, 6),
                "xyxy": [round(v, 2) for v in b[:4]],
            }
            for b in boxes
        ],
    }


def run(cfg):
    cv2.setNumThreads(1)
    if cfg.input is None and cfg.camera is None:
        raise ValueError("Supply an image or video path, or --camera INDEX")
    if cfg.input and cfg.camera is not None:
        raise ValueError("Choose either a file or a camera")
    if cfg.camera is not None and cfg.camera < 0:
        raise ValueError("Camera index must be nonnegative")
    if cfg.frames is not None and cfg.frames < 1:
        raise ValueError("--frames must be positive")
    if cfg.input and not cfg.input.is_file():
        raise ValueError("No input file: " + str(cfg.input))
    protected = {p.resolve() for p in (cfg.input, cfg.model) if p}
    if (
        cfg.json
        and cfg.json != "-"
        and cfg.out
        and Path(cfg.json).resolve() == cfg.out.resolve()
    ):
        raise ValueError("Video/image and JSON require separate paths")
    for target in (cfg.out, Path(cfg.json) if cfg.json and cfg.json != "-" else None):
        if target and (
            target.resolve() in protected or (target.exists() and not cfg.force)
        ):
            raise ValueError("Choose a different output path: " + str(target))
    cap = writer = fd = None
    start = time.monotonic()
    count = 0
    try:
        still = None
        if cfg.input and cfg.input.suffix.lower() in {
            ".png",
            ".jpg",
            ".jpeg",
            ".webp",
            ".bmp",
            ".tif",
            ".tiff",
            ".ppm",
            ".pgm",
            ".avif",
        }:
            still = cv2.imread(str(cfg.input), cv2.IMREAD_COLOR)
            if still is None:
                raise ValueError("Failed to read image")
        else:
            cap = cv2.VideoCapture(
                cfg.camera if cfg.camera is not None else str(cfg.input)
            )
            if not cap.isOpened():
                raise ValueError("Cannot open the video or camera")
            if cfg.out and cfg.out.suffix.lower() not in (".mp4", ".avi"):
                raise ValueError("Video output must be .mp4 or .avi")
        fd = (
            sys.stdout
            if cfg.json in (None, "-")
            else open(cfg.json, "w" if cfg.force else "x", encoding="utf-8")
        )
        with Detector(
            cfg.model, cfg.mode, cfg.threshold, library=cfg.library
        ) as detector:
            while cfg.frames is None or count < cfg.frames:
                if cap is not None:
                    ok, frame = cap.read()
                    if not ok:
                        break
                else:
                    frame = still
                hits = detector.detect(frame)
                print(
                    json.dumps(
                        frame_record(
                            frame, hits, detector.names, count, detector.rasters
                        ),
                        separators=(",", ":"),
                    ),
                    file=fd,
                    flush=cfg.camera is not None,
                )
                count += 1
                if cfg.out or cfg.show:
                    rendered = annotation(frame, hits, detector.names)
                    if cfg.out:
                        if cap is None:
                            if not cv2.imwrite(str(cfg.out), rendered):
                                raise OSError("Cannot save image")
                        else:
                            if writer is None:
                                fps = cap.get(cv2.CAP_PROP_FPS)
                                if not math.isfinite(fps) or not 0 < fps <= 500:
                                    fps = 30.0
                                codec = (
                                    "mp4v"
                                    if cfg.out.suffix.lower() == ".mp4"
                                    else "MJPG"
                                )
                                h, w = frame.shape[:2]
                                if w % 2 or h % 2:
                                    raise ValueError(
                                        "Video output requires even width and height"
                                    )
                                writer = cv2.VideoWriter(
                                    str(cfg.out),
                                    cv2.VideoWriter_fourcc(*codec),
                                    fps,
                                    (w, h),
                                )
                                if not writer.isOpened():
                                    raise OSError("Cannot create output video")
                            writer.write(rendered)
                    if cfg.show:
                        cv2.imshow("SwiftBox", rendered)
                        if (cv2.waitKey(1 if cap else 0) & 255) in (27, ord("q")):
                            break
                if cap is None:
                    break
        if count == 0:
            raise ValueError("No frames decoded")
    finally:
        if fd is not None and fd is not sys.stdout:
            fd.close()
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if cfg.show:
            cv2.destroyAllWindows()
    print(
        f"{count} frame(s), {time.monotonic() - start:.3f} s including I/O",
        file=sys.stderr,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, nargs="?")
    p.add_argument(
        "--camera", type=int, help="Use a local camera index instead of a file"
    )
    p.add_argument(
        "--out", "-o", type=Path, help="Annotated image, or silent MP4/AVI for a video"
    )
    p.add_argument("--json", help="JSON Lines path (default: stdout)")
    p.add_argument("--threshold", "-t", type=float)
    p.add_argument(
        "--mode", choices=["fast", "balanced", "detail", "quality"], default="balanced"
    )
    p.add_argument("--model", type=Path, default=ROOT / "models/swiftbox.sbx")
    p.add_argument("--library", type=Path, help="Shared library file")
    p.add_argument("--frames", type=int, help="Stop after a number of frames")
    p.add_argument(
        "--show", action="store_true", help="Preview with GUI OpenCV. Q or Esc to stop"
    )
    p.add_argument(
        "--force", action="store_true", help="Allow replacing separate output files"
    )
    try:
        run(p.parse_args())
    except KeyboardInterrupt:
        pass
    except (ValueError, OSError, RuntimeError, cv2.error) as exc:
        p.error(str(exc))
