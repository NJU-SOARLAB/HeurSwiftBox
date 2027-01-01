"""Small checks for the non-neural training code. No downloads or GPU required."""

import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "build"), str(ROOT / "training")]
_tmp = tempfile.TemporaryDirectory()
os.environ.update(SB_WORK=_tmp.name, SB_CPU="1", SB_COCO="0")
import algebra
import margin
from data import Image, evaluate
from samples import Shards


class TrainingChecks(unittest.TestCase):
    def test_multiplication(self):
        rng = np.random.default_rng(31)
        x = rng.normal(size=(9302, 67)).astype(np.float16)
        y = rng.normal(size=(9302, 9)).astype(np.float16)
        weights = rng.normal(size=(67, 8)).astype(np.float16)
        for a, b, transpose in [(x, x, True), (x, y, True), (x, weights, False)]:
            ref = (a.T if transpose else a).astype("f") @ b.astype("f")
            np.testing.assert_allclose(
                algebra.dot(a, b, transpose), ref, rtol=2e-4, atol=3e-4
            )

    def test_cache_boundaries(self):
        x = np.arange(202 * 7).reshape(202, 7)
        z = Shards([x[:30], x[30:59], x[59:130], x[130:]])
        for step in (1, 2, 5, 10, 47):
            for first in [0, 1, 28, 29, 30, 31, 32, 39, 132, 200, 201, 205]:
                np.testing.assert_array_equal(x[first::step], z[first::step])

    def test_margin(self):
        cfg = margin.options().parse_args(["--rounds", "1", "6", "--lam", ".03"])
        x = np.random.default_rng(5).normal(size=(400, 12)).astype(np.float16)
        y = (x[:, 0] > 0).astype(np.float32)[:, None]
        outcomes = list(margin.fit(x, y, np.ones(len(x), np.float32), cfg))
        self.assertEqual([step for step, _ in outcomes], [1, 6])
        coef, intercept = outcomes[-1][1]
        self.assertGreater(np.mean((x.astype("f") @ coef + intercept > 0.5) == y), 0.95)

    def test_duplicate_and_difficult(self):
        # Ignore one high-scoring difficult hit. Of two detections of the
        # ordinary object only the higher-ranked one is a true positive.
        gt = np.array([[0, 0, 30, 40, 0, 0], [50, 60, 70, 90, 0, 1]], np.float32)
        im = Image("fixture", "", 100, 100, gt)
        d = np.array(
            [[50, 60, 70, 90, 0, 0.95], [1, 1, 30, 40, 0, 0.8], [0, 0, 30, 40, 0, 0.6]],
            np.float32,
        )
        result = evaluate([im], [d], names=["first"], verbose=False)
        self.assertEqual((result["tp"], result["fp"]), ([1], [1]))
        self.assertAlmostEqual(result["map07"], 1.0)
        self.assertAlmostEqual(result["precision"], 0.5)
        self.assertAlmostEqual(result["recall"], 1.0)
        empty = evaluate([im], [d[:0]], names=["first"], verbose=False)
        self.assertEqual(empty["map07"], 0)


if __name__ == "__main__":
    unittest.main()
