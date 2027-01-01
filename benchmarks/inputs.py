"""Fixed, model-specific pixel transforms used by inference and calibration."""

import cv2
import numpy as np


def tensor(bgr, recipe):
    h, w = bgr.shape[:2]
    size = {"fastest": 352, "v1": 320, "v5": 640, "v11": 320, "v11large": 640}[recipe]
    if recipe == "fastest":
        image = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype="f") / 255, (
            size / w,
            size / h,
            0,
            0,
        )
    gain = size / max(w, h)
    nw, nh = round(w * gain), round(h * gain)
    left, top = (0, 0) if recipe == "v1" else ((size - nw) // 2, (size - nh) // 2)
    image = np.full((size, size, 3), 114, dtype=np.uint8)
    image[top : top + nh, left : left + nw] = cv2.resize(
        bgr, (nw, nh), interpolation=cv2.INTER_LINEAR
    )[:, :, ::-1]
    return np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype="f") / 255, (
        gain,
        gain,
        left,
        top,
    )
