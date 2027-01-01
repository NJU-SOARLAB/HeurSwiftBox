"""Integration tests use only the supplied, freely reusable example photos."""

import argparse
import json
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from swiftbox import Detector

cv2.setNumThreads(1)
PHOTO = ROOT / "examples/cyclist.jpg"
CAT = ROOT / "examples/cat.png"


class Checks(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.dir.name)
        self.lib = BIN / "libswiftbox.so"

    def tearDown(self):
        self.dir.cleanup()

    def command(self, *args, exe="swiftbox", fail=False):
        result = subprocess.run(
            [str(BIN / exe), *map(str, args)], capture_output=True, text=True
        )
        if fail:
            self.assertNotEqual(result.returncode, 0)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def test_api_and_cli(self):
        im = cv2.imread(str(PHOTO))
        with Detector(library=self.lib) as net:
            boxes = net.detect(im)
            self.assertEqual(len(net.names), 20)
            self.assertIn(net.backend, {"portable", "avx2-fma", "avx512-vnni"})
            self.assertIn(net.backend, self.command("--bench", 2, PHOTO).stderr)
            self.assertTrue(
                set(net.names[b.label] for b in boxes) >= {"person", "bicycle"}
            )
            self.assertEqual(boxes, net.detect(im[:, :, ::-1], rgb=True))
            self.assertEqual(boxes, net.detect(cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)))
            with ThreadPoolExecutor(4) as pool:
                for v in pool.map(net.detect, [im] * 8):
                    self.assertEqual(boxes, v)
            with self.assertRaises(ValueError):
                net.detect(im[:, :, 0])
            with self.assertRaises(ValueError):
                net.detect(im.astype(np.float32))
            with self.assertRaises(ValueError):
                net.detect(im[:0])
            net.options.threshold = 1.0
            self.assertFalse(net.detect(im))
        with self.assertRaises(RuntimeError):
            net.detect(im)
        records = [
            json.loads(line) for line in self.command(PHOTO, CAT).stdout.splitlines()
        ]
        self.assertEqual(len(records), 2)
        self.assertEqual(
            [b.label for b in boxes], [q["id"] for q in records[0]["boxes"]]
        )
        self.assertIn("cat", [q["label"] for q in records[1]["boxes"]])

    def test_models(self):
        for filename, exe in [
            ("nano", "swiftbox-nano"),
            ("pocket", "swiftbox-mini"),
            ("swiftbox", "swiftbox"),
        ]:
            path = ROOT / "models" / (filename + ".sbx")
            own = self.command(PHOTO, exe=exe).stdout
            self.assertEqual(own, self.command("--model", path, PHOTO).stdout)
            raw = path.read_bytes()
            bad = self.tmp / "bad.sbx"
            bad.write_bytes(raw[:-3] + b"bad")
            self.command("--model", bad, CAT, fail=True)
            with self.assertRaises(ValueError):
                Detector(bad, library=self.lib)

    def test_coco(self):
        if not (BIN / "swiftbox-80").exists():
            self.skipTest("build with -DSB_EXTRA=ON to include COCO")
        model = ROOT / "models/coco80.sbx"
        lib = BIN / "libswiftbox80.so"
        photo = cv2.imread(str(PHOTO))
        with Detector(model, library=lib) as detector:
            self.assertEqual(len(detector.names), 80)
            self.assertEqual(detector.names[67], "cell_phone")
            self.assertEqual(detector.names[-1], "toothbrush")
            record = json.loads(self.command(PHOTO, exe="swiftbox-80").stdout)
            self.assertEqual(
                [b["id"] for b in record["boxes"]],
                [b.label for b in detector.detect(photo)],
            )
            detector.options.threshold = 0
            hits = detector.detect(photo)
            self.assertGreater(len(hits), 0)
            self.assertTrue(all(0 <= b.label < 80 for b in hits))
        for wrong, handle in [(model, self.lib), (ROOT / "models/nano.sbx", lib)]:
            with self.assertRaises(ValueError):
                Detector(wrong, library=handle)
        self.command("--model", model, PHOTO, fail=True)
        self.command(
            "--model", ROOT / "models/nano.sbx", PHOTO, exe="swiftbox-80", fail=True
        )

    def test_invalid(self):
        for option, value in [
            ("--size", "0"),
            ("--threshold", "nan"),
            ("--regions", "-1"),
            ("--nms", "inf"),
            ("--threshold", "2"),
            ("--mode", "unknown"),
        ]:
            self.command(option, value, CAT, fail=True)
        for ext in ("jpg", "webp", "png"):
            path = self.tmp / ("broken." + ext)
            path.write_bytes(b"invalid image contents")
            self.command(path, fail=True)
        self.command("--out", CAT, "--force", CAT, fail=True)
        self.command("--out", self.tmp / "test.png", CAT, PHOTO, fail=True)
        self.command("--out", self.tmp / "file.gif", CAT, fail=True)

    def test_output_formats_and_orientation(self):
        for src in (PHOTO, CAT):
            out = self.tmp / "overlay.png"
            self.command("--out", out, "--force", src)
            self.command("--out", out, src, fail=True)
            a = cv2.imread(str(src))
            b = cv2.imread(str(out))
            self.assertEqual(a.shape, b.shape)
            self.assertTrue(np.any(a != b))
        for tag in (1, 3, 6, 8):
            exif = Image.Exif()
            exif[274] = tag
            with Image.open(CAT) as im:
                name = self.tmp / f'photo "{tag}".jpg'
                im.save(name, exif=exif)
                expected = im.size[::-1] if tag in (6, 8) else im.size
            info = json.loads(self.command(name).stdout)
            self.assertEqual((info["width"], info["height"]), expected)
            self.assertEqual(info["image"], str(name))

    def test_video(self):
        path = self.tmp / "clip.avi"
        w, h = 480, 302
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (w, h)
        )
        self.assertTrue(writer.isOpened())
        for f in (PHOTO, CAT):
            frame = cv2.resize(cv2.imread(str(f)), (w, h))
            for _ in range(6):
                writer.write(frame)
        writer.release()
        video = self.tmp / "result.avi"
        log = self.tmp / "frames.jsonl"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/detect.py"),
                str(path),
                "--library",
                str(self.lib),
                "--out",
                str(video),
                "--json",
                str(log),
            ],
            check=True,
        )
        hits = [json.loads(s) for s in log.read_text().splitlines()]
        self.assertEqual([r["frame"] for r in hits], list(range(12)))
        reader = cv2.VideoCapture(str(video))
        try:
            self.assertAlmostEqual(reader.get(cv2.CAP_PROP_FPS), 12.0, places=2)
            self.assertEqual(reader.get(cv2.CAP_PROP_FRAME_COUNT), 12)
            for r in hits:
                ok, frame = reader.read()
                self.assertTrue(ok)
                self.assertEqual(frame.shape[:2], (h, w))
                for box in r["boxes"]:
                    x, y, X, Y = box["xyxy"]
                    self.assertTrue(0 <= x < X <= w and 0 <= y < Y <= h)
        finally:
            reader.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", type=Path, default=ROOT / "build")
    BIN = parser.parse_args().bin.resolve()
    unittest.main(argv=[sys.argv[0]], verbosity=2)
