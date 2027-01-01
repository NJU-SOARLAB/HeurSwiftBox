"""Per-output error minimization for the optional packed W4 reference.

Approximate the squared change in convolution output on sampled VOC train
activations. Quantize all convolution kernels and correct the FP32 bias
for the mean change. The calibration reader never opens test photos.
"""

import copy
import numpy as np
from onnx import helper
import onnxruntime as ort
from quantize import Samples


def extract_patches(x, node, rng):
    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    h, w = attrs["kernel_shape"]
    v, u = attrs.get("strides", (1, 1))
    top, left, bottom, right = attrs.get("pads", (0, 0, 0, 0))
    assert attrs.get("dilations", [1, 1]) == [1, 1]
    _, _, H, W = x.shape
    groups = attrs.get("group", 1)
    n = 48
    i = rng.integers((H + top + bottom - h) // v + 1, size=n) * v - top
    j = rng.integers((W + left + right - w) // u + 1, size=n) * u - left
    if (w, h) == (1, 1):
        out = x[0, :, i, j]
    else:
        rows = i[:, None, None] + np.arange(h)[:, None]
        cols = j[:, None, None] + np.arange(w)
        take = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
        out = x[0, :, rows.clip(0, H - 1), cols.clip(0, W - 1)] * take[:, :, :, None]
        out = out.transpose(0, 3, 1, 2)
    return np.ascontiguousarray(out.reshape(n, groups, -1))


def features(model, key):
    copy_model = copy.deepcopy(model)
    nodes = [node for node in copy_model.graph.node if node.op_type == "Conv"]
    inputs = {
        v.name: v for v in [*copy_model.graph.input, *copy_model.graph.value_info]
    }
    fetch = list(dict.fromkeys(node.input[0] for node in nodes))
    del copy_model.graph.output[:]
    copy_model.graph.output.extend([inputs[f] for f in fetch])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(
        copy_model.SerializeToString(), opts, providers=["CPUExecutionProvider"]
    )
    rng = np.random.default_rng(491)
    reader = Samples(key, model.graph.input[0].name)
    patches = {node.input[1]: [] for node in nodes}
    for _ in range(128):
        batch = reader.get_next()
        maps = dict(zip(fetch, session.run(fetch, batch)))
        for node in nodes:
            patches[node.input[1]].append(
                extract_patches(maps[node.input[0]], node, rng)
            )
    return patches


def correct(kernel, scale, samples):
    w = kernel.reshape(len(kernel), -1)
    activations = np.concatenate(samples, axis=0).transpose(1, 0, 2)
    mu = activations.mean(1)
    activations -= mu[:, None]
    cov = activations.transpose(0, 2, 1) @ activations / activations.shape[1]
    d = np.arange(w.shape[1])
    cov[:, d, d] += np.maximum(1e-7, 0.02 * cov[:, d, d].mean(1, keepdims=True))
    assert len(cov) in (1, len(kernel))

    def multiply(a):
        if len(cov) == 1:
            return a @ cov[0]
        return (a[:, None, :] @ cov)[:, 0]

    scale = scale[:, None].copy()
    q = np.clip(np.rint(w / scale), -8, 7)
    # Minimize the expected squared output change by updating one coordinate
    # at a time, then refit one scale for each output channel.
    for step in range(3):
        residual = multiply(q * scale - w)
        for i in d if step % 2 == 0 else d[::-1]:
            delta = np.rint(-residual[:, i] / (scale[:, 0] * cov[:, i, i]))
            change = np.clip(q[:, i] + delta, -8, 7) - q[:, i]
            q[:, i] += change
            hit = np.where(change != 0)[0]
            if not len(hit):
                continue
            row = cov[:, i] if len(cov) == 1 else cov[hit, i]
            residual[hit] += row * (scale[hit] * change[hit, None])
        cq = multiply(q)
        denom = (q * cq).sum(1)
        update = (w * cq).sum(1) / np.maximum(denom, 1e-16)
        good = (denom > 0) & (update > 0)
        scale[good, 0] = update[good]
    shift = ((w - q * scale) * mu).sum(1)
    return q.reshape(kernel.shape).astype("i1"), scale[:, 0], shift
