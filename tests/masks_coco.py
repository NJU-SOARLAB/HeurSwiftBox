"""Check COCO mask encoding, crop alignment, empty predictions and negative images."""

import contextlib
import io
from pathlib import Path
import sys
import unittest

import numpy as np
from pycocotools.coco import COCO
from pycocotools import mask as rle

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / s) for s in ("tools", "python")]
from coco_masks import masks, evaluate
from swiftmask import Segmenter


class Frame:
    name = "21"
    width = 435
    height = 327

    @classmethod
    def pixels(cls):
        frame = np.zeros((cls.height, cls.width, 3), "B")
        frame[82:241, 109:328] = 235
        return frame


class Score(unittest.TestCase):
    def test_rle(self):
        proposals = [
            dict(image_id=21, category_id=5, xyxy=rect, score=score)
            for rect, score in (
                ((73.2, 49.7, 363.5, 274.1), 0.88),
                ((9, 0, 17, 11), 0.21),
            )
        ]
        pairs = list(masks(Frame, proposals, {}, Segmenter(wasm=True)))
        full = Frame.pixels()[:, :, 0] > 0
        first, fill = pairs[0]
        self.assertGreater(
            rle.iou(
                [first["segmentation"]], [rle.encode(np.asfortranarray(full, "B"))], [0]
            )[0, 0],
            0.94,
        )
        expected = np.zeros_like(full)
        expected[49:275, 73:364] = True
        np.testing.assert_array_equal(expected, rle.decode(fill["segmentation"]))
        self.assertEqual(int(rle.area(pairs[1][1]["segmentation"])), 88)
        self.assertEqual([a["score"] for a, b in pairs], [0.88, 0.21])

    def test_protocol(self):
        true = np.zeros((37, 51), dtype="B", order="F")
        true[2:10, 4:15] = 1
        gt = COCO()
        gt.dataset = dict(
            images=[dict(id=i, height=37, width=51) for i in (1, 2)],
            categories=[dict(id=7, name="example")],
            annotations=[
                dict(
                    id=1,
                    image_id=1,
                    category_id=7,
                    iscrowd=0,
                    area=88,
                    segmentation=rle.encode(true),
                    bbox=[4, 2, 11, 8],
                )
            ],
        )

        def item(i, s, mask):
            return dict(
                image_id=i, score=s, category_id=7, segmentation=rle.encode(mask)
            )

        rows = [
            item(1, 0.99, true * 0),
            item(2, 0.9, true),
            item(1, 0.8, true),
            item(1, 0.5, true),
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            gt.createIndex()
            out = evaluate(gt, rows, [7], [1, 2], 0.4)
        self.assertEqual(out["empty_masks"], 1)
        self.assertEqual(out["operating_point"]["tp"], 1)
        self.assertEqual(out["operating_point"]["fp"], 3)
        self.assertAlmostEqual(out["metrics"]["AP50"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
