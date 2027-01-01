"""Measure how much C100 gains from the actual pixels over permuted inputs."""

import argparse, ctypes, hashlib, json, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "mini")]
from test_c import c100_rows, detector
from data import dataset, ap_curve, iou

cv2.setNumThreads(1)


def predictions(ims, workers):
    source = (ROOT / "mini/release/c100.c").read_bytes()
    assert len(source) == 100
    code, mult = re.search(rb'"(.{20})"\[j>>13\]\*(\d+)u', source).groups()
    start = np.frombuffer(code, "u1").astype("i8") * int(mult)
    sign = np.where(start & 128, -1, 1)
    f = detector("c100")

    def read(im):
        pix = cv2.resize(
            cv2.cvtColor(im.pixels(), cv2.COLOR_BGR2RGBA),
            (512, 320),
            interpolation=cv2.INTER_AREA,
        )
        raw = np.zeros(20, "u4")
        f(raw.ctypes.data, pix.ctypes.data)
        # Independent expression for the complete, word-for-word response.
        lights = np.sum(pix[:, :, 0].reshape(20, -1) >= 128, axis=1)
        assert np.array_equal(raw, (start * 8192 + sign * lights * 128).astype("u4"))
        return raw

    with ThreadPoolExecutor(workers) as pool:
        raw = np.stack(list(pool.map(read, ims)))
    return raw, hashlib.sha256(source).hexdigest()


def matches(images, raw):
    by_label = []
    for c, col in enumerate(raw.T):
        geom, idx = np.unique(col >> 20, return_inverse=True)
        assert len(geom) == 2
        corners = c100_rows(geom << 20)[:, :4]
        status = np.zeros((len(images), len(geom)), np.int8)
        total = 0
        for i, im in enumerate(images):
            gt = im.gt[im.gt[:, 4] == c]
            if not len(gt):
                continue
            total += np.sum(gt[:, 5] == 0)
            boxes = corners * np.array([im.width / 512, im.height / 320] * 2, "f")
            v = iou(boxes, gt)
            hit = v.max(axis=1) > 0.50
            status[i, hit] = np.where(gt[v.argmax(axis=1)[hit], 5] == 0, 1, -1)
        score = (col & 1048575).astype("f") / np.float32(1048575)
        by_label.append((status, score, idx, total))
    return by_label


def score_photo_order(by_label, perm):
    results = []
    for status, scores, idx, total in by_label:
        raw = scores[perm]
        order = np.argsort(-raw, kind="stable")
        order = order[raw[order] > 0]
        m = status[order, idx[perm[order]]]
        keep = m[m >= 0]
        results.append(ap_curve(keep == 1, keep == 0, total))
    return np.mean(results, axis=0)


def run(cfg):
    ims = dataset("test")
    raw, source = predictions(ims, cfg.jobs)
    table = matches(ims, raw)
    ref = score_photo_order(table, np.arange(len(ims)))
    report = json.loads((ROOT / "reports/mini/eval.json").read_text())["models"][
        "c100"
    ]["ranking"]
    np.testing.assert_allclose(ref, [report["map07"], report["map"]], rtol=1e-10)
    rng = np.random.default_rng(13579)
    flipped = np.array(
        [score_photo_order(table, rng.permutation(len(ims))) for _ in range(cfg.draws)]
    )
    out = dict(
        source_sha256=source,
        images=len(ims),
        draws=cfg.draws,
        seed=13579,
        method="Permute the complete outputs among test photographs. Remap normalized margins to the new frame, then score the same 20 classes. All classes share one permutation. Percentiles describe this null distribution only.",
        records_per_image=20,
        observed_distinct_boxes_per_class=2,
    )
    for idx, key in enumerate(("map07", "integral_ap")):
        a = flipped[:, idx]
        out[key] = dict(
            actual=ref[idx],
            shuffled_mean=a.mean(),
            shuffled_p025=np.quantile(a, 0.025),
            shuffled_p975=np.quantile(a, 0.975),
            shuffles_at_least_actual=int((a >= ref[idx]).sum()),
        )
    cfg.save.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--save", type=Path, required=True)
    run(p.parse_args())
