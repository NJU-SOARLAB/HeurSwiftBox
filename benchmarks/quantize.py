"""Reproduce local INT8 variants. The only calibration images are from VOC 2007 train."""

import argparse
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantType,
    QuantFormat,
    quantize_static,
)
import numpy as np
from suite import MODELS, dataset, digest
from inputs import tensor

SOURCES = {
    "fastest": "FastestDet.onnx",
    "v5": "yolov5n-seg.onnx",
    "v11": "yolo11n-seg.onnx",
}


class Samples(CalibrationDataReader):
    def __init__(self, key, inp):
        self.key = key
        self.inp = inp
        photos = dataset("07train")
        indices = np.random.default_rng(7301).choice(len(photos), 128, replace=False)
        self.photos = iter(photos[i] for i in indices)

    def get_next(self):
        im = next(self.photos, None)
        if im is None:
            return None
        return {self.inp: tensor(im.pixels(), self.key)[0]}


def convert(key):
    src = MODELS / SOURCES[key]
    dest = MODELS / (src.stem + "-int8.onnx")
    model = onnx.load(src)
    quantize_static(
        model,
        dest,
        Samples(key, model.graph.input[0].name),
        quant_format=QuantFormat.QOperator,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["Conv"],
        calibration_providers=["CPUExecutionProvider"],
    )
    onnx.checker.check_model(str(dest))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(dest), sess_options=so, providers=["CPUExecutionProvider"]
    )
    sample = Samples(key, session.get_inputs()[0].name).get_next()
    assert all(np.isfinite(a).all() for a in session.run(None, sample))
    print(key, dest.name, dest.stat().st_size, digest(dest), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=list(SOURCES))
    for key in p.parse_args().models:
        convert(key)
