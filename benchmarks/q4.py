"""Local W4A32 comparison. Pack convolution weights as ONNX int4, with float execution."""

import argparse

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, version_converter
from suite import MODELS, digest
from quantize import SOURCES, Samples
from calibration import correct, features
import onnxruntime as ort


def channel_scale(weights):
    # Minimize squared quantization error per output. No validation or test images.
    flat = weights.reshape(len(weights), -1)
    peak = np.maximum(flat.max(1) / 7, -flat.min(1) / 8)
    best = np.full(len(weights), np.inf)
    scales = np.full(len(weights), 1.0, dtype="f")
    for clip in np.linspace(0.65, 1, 36, dtype="f"):
        scale = np.maximum(peak * clip, 1.0e-12)
        recon = np.clip(np.rint(flat / scale[:, None]), -8, 7) * scale[:, None]
        err = np.square(recon - flat).sum(1)
        take = err < best
        best[take] = err[take]
        scales[take] = scale[take]
    return scales


def nibble(name, arr):
    a = np.asarray(arr, dtype="i1")
    flat = a.flatten().astype("u1") & 15
    packed = flat[::2].copy()
    packed[: len(flat) // 2] |= flat[1::2] << 4
    tensor = helper.make_tensor(
        name, TensorProto.INT4, a.shape, packed.tobytes(), raw=True
    )
    assert np.array_equal(numpy_helper.to_array(tensor).astype("i1"), a)
    return tensor


def short_names(graph):
    rename = {v.name: v.name for v in [*graph.input, *graph.output]}
    rename[""] = ""

    def short(old):
        if old not in rename:
            rename[old] = f"_{len(rename):x}"
        return rename[old]

    del graph.value_info[:]
    graph.name = "w4"
    graph.doc_string = ""
    for t in graph.initializer:
        t.name = short(t.name)
    for n in graph.node:
        n.name = ""
        n.doc_string = ""
        for k in (n.input, n.output):
            for i, name in enumerate(k):
                k[i] = short(name)


def pack(model, key):
    graph = model.graph
    samples = features(model, key)
    bias = {
        node.input[1]: node.input[2] for node in graph.node if node.op_type == "Conv"
    }
    offsets = {}
    conv = {node.input[1] for node in graph.node if node.op_type == "Conv"}
    init = []
    dequant = []
    for t in graph.initializer:
        if t.name not in conv:
            init.append(t)
            continue
        w = numpy_helper.to_array(t)
        if w.ndim != 4 or w.dtype != np.float32:
            raise ValueError(t.name)
        scale = channel_scale(w)
        values, scale, delta = correct(w, scale, samples.pop(t.name))
        offsets[bias[t.name]] = delta
        data, step, zero = t.name + "#q", t.name + "#s", t.name + "#z"
        init.extend(
            [
                nibble(data, values),
                numpy_helper.from_array(scale, step),
                nibble(zero, np.zeros(len(w), dtype="i1")),
            ]
        )
        dequant.append(
            helper.make_node("DequantizeLinear", [data, step, zero], [t.name], axis=0)
        )
    assert len(dequant) == len(conv)
    for i, t in enumerate(init):
        if t.name in offsets:
            init[i] = numpy_helper.from_array(
                numpy_helper.to_array(t) + offsets.pop(t.name), t.name
            )
    assert not offsets
    existing = list(graph.node)
    del graph.node[:]
    graph.node.extend(dequant + existing)
    del graph.initializer[:]
    graph.initializer.extend(init)
    short_names(graph)
    model.ir_version = 10
    del model.metadata_props[:]
    model.producer_name = "HeurSwiftBox benchmark"
    onnx.checker.check_model(model, full_check=True)
    return model


def run(key):
    source = MODELS / SOURCES[key]
    path = MODELS / (source.stem + "-w4.onnx")
    model = version_converter.convert_version(onnx.load(source), 21)
    model.ir_version = 10
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1

    def cpu(m):
        return ort.InferenceSession(m, opts, providers=["CPUExecutionProvider"])

    inputs = Samples(key, model.graph.input[0].name).get_next()
    ref = cpu(str(source)).run(None, inputs)
    converted = cpu(model.SerializeToString()).run(None, inputs)
    for a, b in zip(ref, converted, strict=True):
        if not np.allclose(a, b, rtol=1e-4, atol=1e-4):
            raise ValueError("opset conversion changed outputs")
    onnx.save(pack(model, key), path)
    assert all(np.isfinite(t).all() for t in cpu(str(path)).run(None, inputs))
    print(path.name, path.stat().st_size, digest(path), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=["fastest", "v5"])
    for key in p.parse_args().models:
        run(key)
