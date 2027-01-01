"""Small non-network checks on the evaluation rules and rank handling."""

from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

import numpy as np

from suite import COCO_NAMES, COCO_TO_VOC, VOC_TO_COCO, Image
from swiftmask import Mask
from pycocotools import mask as rle
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from score import V_IDS, catalog, coco_eval, curve, measure, voc_metrics
from open_images import box_overlaps, match, recover
from paired_coco import cat_ap, image_weights
from indoor import label_map, visible
from transfer_masks import box_overlap
from reference import masks, select, v1
from q4 import nibble


class Rules(unittest.TestCase):
    def test_labels(self):
        np.testing.assert_array_equal(COCO_TO_VOC[VOC_TO_COCO], np.arange(20))
        self.assertEqual(len(set(V_IDS)), 20)
        self.assertEqual(COCO_NAMES[VOC_TO_COCO[14]], "person")
        self.assertEqual(COCO_TO_VOC[7], -1)

    def test_threshold(self):
        data = curve(
            (np.array([0.0, 0.25, 0.24999, 1.0]), np.array([True, True, False, False]))
        )
        self.assertEqual(data[:, 0].tolist(), [2, 2])
        self.assertEqual(data[:, 25].tolist(), [1, 1])
        self.assertEqual(data[:, 100].tolist(), [0, 1])

    def test_voc_difficult_and_strict(self):
        gt = np.array([[0, 0, 20, 20, 0, 0], [30, 0, 50, 20, 0, 1]], "f")
        pred = np.array(
            [
                [30, 0, 50, 20, 0, 0.99],
                [0, 0, 10, 20, 0, 0.91],
                [0, 0, 20, 20, 0, 0.8],
                [0, 0, 20, 20, 0, 0.7],
            ],
            "f",
        )
        res = voc_metrics([Image("test", "", 50, 30, gt)], [pred], [1])
        self.assertEqual(res[1]["gt"], 1)
        self.assertAlmostEqual(res[1]["metrics"]["AP50"], 0.5)
        self.assertEqual(res[1]["curve"][:, 25].tolist(), [1, 2])

    def test_official_coco_slices(self):
        # Ten categories make two batches. The toy split includes crowds,
        # duplicates, a verified negative image, ties and an absent category.
        cats = list(range(1, 11))

        def row(i, cat, crowd=0):
            return dict(
                image_id=i,
                category_id=cat,
                area=1600,
                bbox=[4, 4, 40, 40],
                iscrowd=crowd,
            )

        a = [row(1, c) for c in cats[:-1]] + [row(2, 1, 1)]
        for index, r in enumerate(a, 1):
            r["id"] = index
        det = [
            dict(image_id=i, category_id=c, bbox=[x, 4, 40, 40], score=s)
            for c in cats
            for i, x, s in [(2, 4, 0.95), (1, 4, 0.8), (1, 5, 0.8), (3, 18, 0.3)]
        ]
        by_cat = defaultdict(list)
        for item in det:
            by_cat[item["category_id"]].append(item.copy())
        with redirect_stdout(StringIO()):
            gt = COCO()
            gt.dataset = {
                "images": [dict(id=i, width=80, height=80) for i in (1, 2, 3)],
                "categories": [dict(id=c) for c in cats],
                "annotations": a,
            }
            gt.createIndex()
            ref = COCOeval(gt, gt.loadRes(det), "bbox")
            ref.evaluate()
            ref.accumulate()
            ref.summarize()
        trace = {}
        data = coco_eval(gt, by_cat, cats, "bbox", trace)
        report = catalog(data, {"full": cats}, "sample", "demo", "box", 3, "coco")[0]
        self.assertEqual(report["classes"], 9)
        self.assertEqual(report["gt"], 9)
        self.assertEqual(report["at25"]["tp"], 9)
        self.assertEqual(report["at25"]["fp"], 30)
        for i, cat in enumerate(cats):
            self.assertEqual(data[cat]["metrics"], measure(ref, i))
            score = cat_ap(trace[cat], image_weights(3, 4))[0]
            if cat == 10:
                self.assertTrue(np.isnan(score))
            else:
                self.assertAlmostEqual(score, data[cat]["metrics"]["AP50"])
        self.assertIsNone(data[10]["metrics"]["AP50"])
        np.testing.assert_allclose(
            [x if x is not None else -1 for x in report["metrics"].values()],
            ref.stats,
            rtol=0,
            atol=1e-12,
        )

    def test_paired_resampling(self):
        # Copying a photograph repeats its TP, FP and truth together. All
        # draws, including draws without this category, use the same ordering.
        trace = (
            np.array([0, 1, 2]),
            np.array([False, True, True]),
            np.array([0, 1, 1]),
        )
        w = np.array([[2, 0, 1], [0, 1, 2], [1, 2, 0], [3, 0, 0]])
        np.testing.assert_allclose(cat_ap(trace, w), [1 / 3, 1, 2 / 3, np.nan])

    def test_indoor_visible_instances(self):
        m = label_map(["monitor", "television", "table", "plant", "chair", "toy dog"])
        self.assertEqual(m, {1: 72, 2: 72, 5: 62})
        cats = np.array([[1, 2, 0], [1, 2, 5]])
        objects = list(visible(cats, np.ones_like(cats), m))
        self.assertEqual([label for label, _ in objects], [72, 72, 62])
        regions = [
            int(rle.area(dict(size=[2, 3], counts=c.encode("ascii"))))
            for _, c in objects
        ]
        self.assertEqual(regions, [2, 2, 1])

    def test_target_clipping(self):
        self.assertEqual(box_overlap((3, 2, 11, 15), (3, 2, 10, 8), 10, 8), 1)
        self.assertEqual(box_overlap((3, 2, 11, 15), (0, 0, 3, 8), 10, 8), 0)

    def test_group_and_missing_masks(self):
        boxes = np.array(
            [[0, 0, 10, 10], [4, 4, 10, 10], [30, 0, 35, 5], [40, 40, 50, 50]]
        )
        group = box_overlaps(boxes, [[0, 0, 20, 20]], True)
        missing = box_overlaps(boxes, [[30, 0, 35, 5]])
        none = np.empty((len(boxes), 0))
        self.assertEqual(match(none, none, group, 0.5, False).tolist(), [1, -1, 0, 0])
        self.assertEqual(
            match(none, missing, group, 0.5, True).tolist(), [-1, -1, -1, 0]
        )
        self.assertEqual(match(group, none, none, 0.5, False).tolist(), [1, 0, 0, 0])

    def test_nms_is_class_aware(self):
        raw = (
            np.array([[50.0, 50.0]] * 3),
            np.array([[15.0, 15.0]] * 3),
            np.array([1, 1, 0]),
            np.array([0.6, 0.9, 0.7]),
        )
        boxes, indices = select(raw, (1, 1, 0, 0), (100, 100, 3), 0.45)
        self.assertEqual(indices.tolist(), [1, 2])
        self.assertEqual(boxes[:, 4].tolist(), [1, 0])

    def test_large_mask_recovery(self):
        # Match the detector's capped raster and project the result back to
        # the annotation grid. Test both an integrated mask head and SwiftMask.
        photo = Image("large", "", 3200, 800, None)
        src = np.zeros((800, 3200, 3), dtype="u1")
        boxes = np.array([[10, 20, 40, 60, 14, 0.9]], dtype="f")
        stored = boxes.copy()
        stored[:, :4] *= 2

        def prepare(pixels, det):
            self.assertEqual(pixels.shape, (400, 1600, 3))
            np.testing.assert_array_equal(det, boxes)
            return lambda i: Mask(10, 20, np.ones((40, 30), "u1"), 1600, 400)

        def detect(pixels):
            return boxes, prepare(pixels, boxes) if integrated else None, 320

        with patch.object(Image, "pixels", return_value=src):
            for integrated in (False, True):
                get = recover(photo, stored, prepare, lambda: detect)
                projected = get(0)
                self.assertEqual(projected["size"], [800, 3200])
                self.assertEqual(rle.toBbox(projected).tolist(), [20, 40, 60, 80])
                self.assertEqual(rle.area(projected), 60 * 80)
            stored[0, 5] -= 0.01
            with self.assertRaisesRegex(ValueError, "reproduction failed"):
                recover(photo, stored, prepare, lambda: detect)

    def test_anchor_stride_and_crop(self):
        for edge, expected in [(10, [115, 73]), (20, [12, 18])]:
            _, shape, _, _ = v1(np.zeros((1, 255, edge, edge), dtype="f"))
            np.testing.assert_allclose(shape[0], expected)
        box = np.array([[1.2, 3.4, 6.5, 9, 0, 0.7]], dtype="f")
        proto = np.ones((32, 80, 80), dtype="f")
        get = masks(
            np.ones((1, 32), dtype="f"), proto, box, (0.5, 0.5, 0, 3), 320, (10, 8, 3)
        )
        self.assertEqual(get(0).xyxy, (1, 3, 7, 9))
        self.assertEqual(get(0).full().sum(), 36)
        self.assertEqual(
            len(nibble("weights", np.array([-8, 0, 3, 7, -1])).raw_data), 3
        )


if __name__ == "__main__":
    unittest.main()
