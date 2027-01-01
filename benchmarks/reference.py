"""Offline comparison only. No neural network or runtime ships with the web demo."""

from functools import lru_cache
import cv2
import numpy as np
from inputs import tensor
from suite import detector_files
from swiftmask import Mask, bounds

FILES = {
    "fast4": ("FastestDet-w4.onnx",),
    "fast8": ("FastestDet-int8.onnx",),
    "fast": ("FastestDet.onnx",),
    "v1": ("v1int8.onnx",),
    "v2": ("yolo-fastestv2-opt.param", "yolo-fastestv2-opt.bin"),
    "v5w": ("yolov5n-seg-w4.onnx",),
    "v5q": ("yolov5n-seg-int8.onnx",),
    "v5": ("yolov5n-seg.onnx",),
    "v11q": ("yolo11n-seg-int8.onnx",),
    "v11": ("yolo11n-seg.onnx",),
}
SEG_NETS = ("v5w", "v5q", "v5", "v11q", "v11")
ANCHOR1 = np.array(
    [(12, 18), (37, 49), (52, 132), (115, 73), (119, 199), (242, 238)], dtype="f"
).reshape(2, 3, 2)
ANCHOR2 = np.array(
    [
        (12.64, 19.39),
        (37.88, 51.48),
        (55.71, 138.31),
        (126.91, 78.23),
        (131.57, 214.55),
        (279.92, 258.87),
    ],
    dtype="f",
).reshape(2, 3, 2)


def sigmoid(t):
    return 1 / (1 + np.exp(-np.clip(t, -50, 50)))


@lru_cache(None)
def grid(n):
    return np.indices((n, n), dtype="f")[::-1].transpose(1, 2, 0).reshape(n * n, 2)


def fastest(a):
    p = a[0].transpose(1, 2, 0).reshape(-1, 85)
    prob = p[:, 5:]
    score = p[:, 0] ** 0.6 * prob.max(1) ** 0.4
    return (
        (grid(22) + np.tanh(p[:, 1:3])) * 16,
        sigmoid(p[:, 3:5]) * 352,
        prob.argmax(1),
        score,
    )


def v1(a):
    # Pick the anchors by spatial stride, independently of the exported tensor names.
    n = a.shape[-1]
    p = a.reshape(3, 85, n * n).transpose(2, 0, 1)
    probs = p[:, :, 5:]
    label = probs.argmax(-1)
    score = sigmoid(p[:, :, 4]) * sigmoid(probs.max(-1))
    xy = (grid(n)[:, None] + sigmoid(p[:, :, :2])) * (320 / n)
    wh = np.exp(np.clip(p[:, :, 2:4], -10, 10)) * ANCHOR1[int(n == 10)]
    return xy.reshape(-1, 2), wh.reshape(-1, 2), label.ravel(), score.ravel()


def v2(a):
    n = a.shape[0]
    p = a.reshape(-1, 95)
    pos = p[:, :12].reshape(-1, 3, 4)
    xy = (grid(n)[:, None] + pos[:, :, :2] * 2 - 0.5) * (352 / n)
    wh = (pos[:, :, 2:] * 2) ** 2 * ANCHOR2[int(n == 11)]
    prob = p[:, 15:]
    score = p[:, 12:15] * prob.max(1)[:, None]
    return (
        xy.reshape(-1, 2),
        wh.reshape(-1, 2),
        np.repeat(prob.argmax(1), 3),
        score.ravel(),
    )


def segmentation(a, recipe):
    # Raw coefficients are signed logit multipliers. Only the v5 class scores
    # are multiplied by objectness.
    p = a[0] if recipe == "v5" else a[0].T
    probs = p[:, 5:85] if recipe == "v5" else p[:, 4:84]
    score = probs.max(1)
    if recipe == "v5":
        score *= p[:, 4]
    return (p[:, :2], p[:, 2:4], probs.argmax(1), score), p[:, -32:]


def decoder(out, recipe):
    if recipe == "fastest":
        return fastest(out[0]), None
    if recipe in ("v5", "v11"):
        return segmentation(out[0], recipe)
    fn = {"v1": v1, "v2": v2}[recipe]
    return tuple(np.concatenate(values) for values in zip(*map(fn, out))), None


def select(candidates, transform, shape, overlap):
    xy, wh, labels, scores = candidates
    sx, sy, dx, dy = transform
    threshold = 0.001
    ix = np.flatnonzero(scores > threshold)
    if not len(ix):
        return np.empty((0, 6), np.float32), ix
    top_left = xy[ix] - wh[ix] * 0.5
    xywh = np.column_stack((top_left, wh[ix]))
    # Offsetting to nonnegative coordinates prevents class overlap in batched NMS.
    xywh[:, :2] -= min(0, top_left.min())
    keep = cv2.dnn.NMSBoxesBatched(
        xywh, scores[ix], labels[ix].astype("i"), threshold, overlap
    )
    ix = ix[np.asarray(keep, dtype=int).ravel()]
    tl = (xy[ix] - wh[ix] * 0.5 - (dx, dy)) / (sx, sy)
    br = (xy[ix] + wh[ix] * 0.5 - (dx, dy)) / (sx, sy)
    limit = shape[1], shape[0]
    boxes = np.column_stack(
        (np.clip(tl, 0, limit), np.clip(br, 0, limit), labels[ix], scores[ix])
    ).astype("f")
    valid = np.flatnonzero((boxes[:, 2:4] > boxes[:, :2]).all(1))[:100]
    return boxes[valid], ix[valid]


def masks(coeff, proto, boxes, transform, size, shape):
    """Bilinear restore in original image coordinates, crop to the detection, logits > 0."""
    sx, sy, dx, dy = transform
    h, w = shape[:2]
    _, ph, pw = proto.shape
    flat = proto.reshape(32, -1)

    def one(i):
        x, y, X, Y = bounds(boxes[i, :4], w, h)
        logits = (coeff[i] @ flat).reshape(ph, pw)
        mx = ((np.arange(x, X, dtype="f") + 0.5) * sx + dx) * (pw / size) - 0.5
        my = ((np.arange(y, Y, dtype="f") + 0.5) * sy + dy) * (ph / size) - 0.5
        # Maps of pixel centres are separable, including asymmetrically padded inputs.
        affine = np.array(
            [[sx * pw / size, 0, mx[0]], [0, sy * ph / size, my[0]]], dtype="f"
        )
        crop = cv2.warpAffine(
            logits,
            affine,
            (X - x, Y - y),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return Mask(x, y, (crop > 0).astype("u1"), w, h)

    return one


def ncnn_source(param, weights):
    import ncnn

    net = ncnn.Net()
    net.opt.num_threads = 1
    net.opt.use_vulkan_compute = False
    if net.load_param(str(param)) or net.load_model(str(weights)):
        raise ValueError(param)

    def run(bgr):
        h, w = bgr.shape[:2]
        data = ncnn.Mat.from_pixels_resize(
            bgr, ncnn.Mat.PixelType.PIXEL_BGR, w, h, 352, 352
        )
        data.substract_mean_normalize([], [1 / 255] * 3)
        extractor = net.create_extractor()
        if extractor.input("input.1", data):
            raise ValueError("input")
        result = []
        for name in ("794", "796"):
            err, out = extractor.extract(name)
            if err:
                raise ValueError(name)
            result.append(out.numpy().copy())
        return result, (352 / w, 352 / h, 0, 0), 352

    return run


def onnx_source(path, recipe):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(
        str(path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    name = session.get_inputs()[0].name

    def run(bgr):
        data, params = tensor(bgr, recipe)
        return session.run(None, {name: data}), params, data.shape[2]

    return run


def neural_factory(name):
    recipe = (
        "fastest"
        if name.startswith("fast")
        else name.removesuffix("q").removesuffix("w")
    )
    files = detector_files(name)

    def create():
        source = ncnn_source(*files) if name == "v2" else onnx_source(files[0], recipe)

        def predict(bgr):
            out, params, size = source(bgr)
            raw, coeff = decoder(out, recipe)
            boxes, ix = select(
                raw, params, bgr.shape, {"v5": 0.60, "v11": 0.70}.get(recipe, 0.45)
            )
            fn = (
                None
                if coeff is None
                else masks(coeff[ix], out[1][0], boxes, params, size, bgr.shape)
            )
            return boxes, fn, size

        return predict

    return create
