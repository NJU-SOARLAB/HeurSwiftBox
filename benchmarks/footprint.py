"""Derive neural convolution counts for one input, independent of quantization.

Use the original graph's actual tensor extents. An ordinary convolution reuses
each stored weight at each output position. A transposed convolution reuses it
at input positions. This counts dense operations including padded locations.
"""

from functools import lru_cache
from math import prod
import numpy as np

from suite import detector_files


def onnx_layers(path, size):
    import onnx
    import onnxruntime as ort

    model = onnx.load(path)
    graph = model.graph
    initializers = {i.name: i for i in graph.initializer}
    nodes = [
        x for x in graph.node if x.op_type in ("Conv", "QLinearConv", "ConvTranspose")
    ]
    axes = [x.input[0] if x.op_type == "ConvTranspose" else x.output[0] for x in nodes]
    requested = list(dict.fromkeys(axes))
    # Expose just the spatial dimensions. The adapter and the model on disk
    # are untouched. This pass is separate from all accuracy and timing runs.
    del graph.output[:]
    for i, name in enumerate(requested):
        out = f"sb_shape_{i}"
        graph.node.append(onnx.helper.make_node("Shape", [name], [out]))
        graph.output.append(
            onnx.helper.make_tensor_value_info(out, onnx.TensorProto.INT64, [4])
        )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    sess = ort.InferenceSession(
        model.SerializeToString(), opts, providers=["CPUExecutionProvider"]
    )
    tensors = sess.run(
        None, {graph.input[0].name: np.zeros((1, 3, size, size), dtype="f")}
    )
    shapes = dict(zip(requested, tensors, strict=True))
    for node, name in zip(nodes, axes, strict=True):
        quantized = node.op_type == "QLinearConv"
        inputs = node.input
        kernel = initializers[inputs[3 if quantized else 1]]
        bias = 8 if quantized else 2
        n, _, h, w = map(int, shapes[name])
        assert n == 1 and min(h, w) > 0 and len(kernel.dims) == 4
        yield (
            kernel.name,
            prod(kernel.dims),
            inputs[bias] if len(inputs) > bias else "",
            prod(initializers[inputs[bias]].dims) if len(inputs) > bias else 0,
            h * w,
        )


def ncnn_layers(param, weights, size):
    import ncnn

    net = ncnn.Net()
    net.opt.use_vulkan_compute = False
    net.opt.num_threads = 1
    if net.load_param(str(param)) or net.load_model(str(weights)):
        raise ValueError(param)
    ex = net.create_extractor()
    ex.set_light_mode(False)
    image = np.zeros((size, size, 3), dtype="u1")
    assert (
        ex.input(
            "input.1",
            ncnn.Mat.from_pixels(image, ncnn.Mat.PixelType.PIXEL_BGR, size, size),
        )
        == 0
    )
    for line in param.read_text().splitlines()[2:]:
        parts = line.split()
        if parts[0] not in ("Convolution", "ConvolutionDepthWise"):
            continue
        assert parts[2:4] == ["1", "1"]
        config = dict(s.split("=", 1) for s in parts[6:])
        status, output = ex.extract(parts[5])
        assert status == 0 and output.w > 0 and output.h > 0
        assert int(config["0"]) == output.c * output.elempack
        yield (
            parts[1],
            int(config["6"]),
            parts[1] + ".bias",
            int(config["0"]) if int(config.get("5", 0)) else 0,
            output.w * output.h,
        )


@lru_cache(None)
def convolution_stats(preset, size):
    files = detector_files(preset)
    layers = (
        ncnn_layers(*files, size) if preset == "v2" else onnx_layers(files[0], size)
    )
    params = {}
    macs = count = 0
    for key, kernel, bias, extra, pixels in layers:
        count += 1
        macs += kernel * pixels
        params[key] = kernel
        if extra:
            params[bias] = extra
    assert count and macs and params
    return dict(
        convolutions=count, conv_parameters=sum(params.values()), conv_macs=macs
    )
