"""Cross-check readable C, the byte-counted submission and actual WebAssembly."""

from pathlib import Path
import os, sys, subprocess, tempfile, unittest
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from swiftmask import Segmenter, GENERIC, WASM, raster


class Masks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory()
        cls.engines = []
        for source in ("kernel.c", "release/swiftmask.c", "release/duomask.c"):
            path = Path(cls.work.name) / (Path(source).stem + ".so")
            subprocess.run(
                [
                    os.getenv("CC", "cc"),
                    "-std=c11",
                    "-O3",
                    "-fPIC",
                    "-shared",
                    "-ffp-contract=off",
                    "-fno-math-errno",
                    str(ROOT / "mask" / source),
                    "-lm",
                    "-o",
                    str(path),
                ],
                check=True,
            )
            cls.engines.append(Segmenter(path))
        cls.engines.append(Segmenter(wasm=True))
        for f in ("duomask.wasm", "duomask-scalar.wasm"):
            cls.engines.append(Segmenter(ROOT / "mask/release" / f, wasm=True))

    @classmethod
    def tearDownClass(cls):
        cls.engines.clear()
        cls.work.cleanup()

    def compare(self, image, box, label=GENERIC, seeds=None, rgb=False):
        expected = None
        for engine in self.engines:
            mask = engine.prepare(image, rgb=rgb).segment(box, label, seeds=seeds)
            self.assertGreaterEqual(min(engine.raster), 320)
            self.assertEqual(image.shape[:2], mask.full().shape)
            self.assertEqual(mask.bits.dtype, np.uint8)
            self.assertTrue((mask.bits <= 1).all())
            if expected is None:
                expected = mask
            else:
                np.testing.assert_array_equal(mask.bits, expected.bits)
        return expected

    def test_synthetic(self):
        im = np.zeros((320, 437, 3), np.uint8)
        im[80:240, 109:328] = 255
        for box in [(0, 0, 437, 320), (17, 42, 412, 295), (80, 50, 362, 280)]:
            mask = self.compare(im, box)
            inside = mask.full()
            gt = im[:, :, 0] > 0
            self.assertGreater((gt & inside).sum() / (gt | inside).sum(), 0.91)

    def test_varied_crops_and_seeds(self):
        rng = np.random.default_rng(483)
        for shape in ((35, 71, 3), (770, 1639, 3), (513, 380, 4), (320, 320, 4)):
            frame = rng.integers(256, size=shape, dtype="B")
            h, w = shape[:2]
            source = frame.copy()
            for xyxy in [
                (0, 0, w, 1),
                (w - 1, h - 1, w, h),
                (1, 1, 2, h),
                (0, h // 3, w // 2, h),
            ]:
                x, y, X, Y = xyxy
                s = np.zeros((Y - y, X - x), dtype="b")
                s[0, 0] = -1
                s[-1, -1] = 1
                initial = s.copy()
                z = self.compare(frame, xyxy, int(rng.integers(21)), s, rgb=True)
                np.testing.assert_array_equal(s, initial)
                self.assertTrue((z.bits[s == 1] == 1).all())
                self.assertTrue((z.bits[s == -1] == 0).all())
            np.testing.assert_array_equal(frame, source)

    def test_photos(self):
        for name, box, label in [
            ("cat.png", (12.5, 17, 368, 280), 7),
            ("cyclist.jpg", (327, 324, 584, 506), 1),
        ]:
            im = cv2.imread(str(ROOT / "examples" / name))
            bits = self.compare(im, box, label)
            self.assertEqual(bits.cutout(im).shape[:2], bits.bits.shape)
            self.assertGreater(bits.bits.sum(), 1000)
            self.assertFalse(bits.bits.all())

    def test_bad_inputs(self):
        engine = self.engines[0]
        engine.prepare(np.zeros((80, 80, 3), np.uint8))
        for box in (
            (-1, 0, 32, 50),
            (1, 2, 50, 81),
            (1, 1, float("nan"), 31),
            (8, 0, 8, 1),
        ):
            with self.assertRaises(ValueError):
                engine.segment(box)
        with self.assertRaises(ValueError):
            engine.segment((0, 0, 60, 60), 21)
        with self.assertRaises(ValueError):
            engine.segment((0, 0, 60, 60), seeds=np.zeros((60, 60), "B"))
        with self.assertRaises(ValueError):
            raster(65536, 1)
        with self.assertRaises(ValueError):
            engine.segment((0, 0, 60, 60), seeds=np.full((60, 60), 2, "b"))

    def test_budget(self):
        self.assertLessEqual(WASM.with_suffix(".c").stat().st_size, 1000)
        self.assertLess(WASM.stat().st_size, 2000)


if __name__ == "__main__":
    unittest.main()
