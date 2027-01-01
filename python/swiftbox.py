"""CPU detector. Coordinates are half-open in the original input image."""

import ctypes as C
import sys
import threading
from pathlib import Path
from typing import NamedTuple


class Box(NamedTuple):
    x0: float
    y0: float
    x1: float
    y1: float
    score: float
    label: int


class Options(C.Structure):
    _fields_ = [
        ("size", C.c_int),
        ("candidates", C.c_int),
        ("density", C.c_int),
        ("threshold", C.c_float),
        ("nms", C.c_float),
        ("passes", C.c_int),
    ]


class _Box(C.Structure):
    _fields_ = [(k, C.c_float) for k in ("x0", "y0", "x1", "y1", "score")] + [
        ("label", C.c_int)
    ]


_ROOT = Path(__file__).resolve().parent.parent
_PRESETS = {"fast": 0, "balanced": 1, "detail": 2, "quality": 3}


def _library(path, coco=False):
    if path is None:
        name = {"darwin": "libswiftbox.dylib", "win32": "swiftbox.dll"}.get(
            sys.platform, "libswiftbox.so"
        )
        if coco:
            name = name.replace("swiftbox", "swiftbox80")
        path = _ROOT / "build" / name
    lib = C.CDLL(str(Path(path).resolve()))
    lib.sb_create.argtypes = [C.c_void_p, C.c_size_t]
    lib.sb_create.restype = C.c_void_p
    lib.sb_destroy.argtypes = [C.c_void_p]
    lib.sb_destroy.restype = None
    lib.sb_last_resolution.argtypes = [
        C.c_void_p,
        C.c_int,
        C.POINTER(C.c_int),
        C.POINTER(C.c_int),
    ]
    lib.sb_last_resolution.restype = C.c_int
    lib.sb_defaults.argtypes = [C.c_int]
    lib.sb_defaults.restype = Options
    lib.sb_settings.argtypes = [C.c_void_p, C.c_int]
    lib.sb_settings.restype = Options
    lib.sb_backend.argtypes = [C.c_void_p]
    lib.sb_backend.restype = C.c_char_p
    lib.sb_label.argtypes = [C.c_int]
    lib.sb_label.restype = C.c_char_p
    lib.sb_detect.argtypes = [
        C.c_void_p,
        C.c_void_p,
        C.c_int,
        C.c_int,
        C.c_int,
        C.c_int,
        C.POINTER(Options),
        C.POINTER(_Box),
        C.c_int,
    ]
    lib.sb_detect.restype = C.c_int
    return lib


class Detector:
    """Open once per stream. detect accepts a uint8 HxWx3 or HxWx4 NumPy array."""

    _handle = None

    def __init__(self, model=None, preset="balanced", threshold=None, *, library=None):
        self._lock = threading.Lock()
        p = Path(model) if model else _ROOT / "models" / "swiftbox.sbx"
        if p.stat().st_size > 32 * 1024 * 1024:
            raise ValueError("model exceeds file size limit")
        blob = p.read_bytes()
        self._lib = _library(library, coco=int.from_bytes(blob[12:16], "little") == 80)
        self.names = tuple(
            name.decode("ascii") for i in range(80) if (name := self._lib.sb_label(i))
        )
        if preset not in _PRESETS:
            raise ValueError("unknown preset: " + str(preset))
        if threshold is not None and not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0,1]")
        self._handle = self._lib.sb_create(blob, len(blob))
        if not self._handle:
            raise ValueError("invalid or unsupported model: " + str(p))
        self.backend = self._lib.sb_backend(self._handle).decode("ascii")
        self.options = self._lib.sb_settings(self._handle, _PRESETS[preset])
        if threshold is not None:
            self.options.threshold = threshold
        self._buf = (_Box * 256)()

    def close(self):
        with self._lock:
            if self._handle:
                self._lib.sb_destroy(self._handle)
                self._handle = None

    def __del__(self):
        if self._handle:
            self.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @property
    def rasters(self):
        """Actual (width, height) pairs used to measure gradients in the last call."""
        with self._lock:
            if not self._handle:
                raise RuntimeError("detector is closed")
            res = []
            width, height = C.c_int(), C.c_int()
            for i in range(self.options.passes):
                if (
                    self._lib.sb_last_resolution(
                        self._handle, i, C.byref(width), C.byref(height)
                    )
                    < 0
                ):
                    break
                res.append((width.value, height.value))
            return res

    def detect(self, image, *, rgb=False):
        import numpy as np

        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.dtype != np.uint8
            or image.shape[-1] not in (3, 4)
        ):
            raise ValueError("expected HxWx3 or HxWx4 uint8 array")
        h, w, c = image.shape
        if not (1 <= w <= 65536 and 1 <= h <= 65536):
            raise ValueError("invalid image dimensions")
        if image.strides[1:] != (c, 1) or not w * c <= image.strides[0] < 2**31:
            image = np.ascontiguousarray(image)
        fmt = int(bool(rgb)) + 2 * (c - 3)
        with self._lock:
            if not self._handle:
                raise RuntimeError("detector is closed")
            if not 0 <= self.options.threshold <= 1 or not 0 < self.options.nms <= 1:
                raise ValueError("invalid threshold or nms")
            n = self._lib.sb_detect(
                self._handle,
                image.ctypes.data,
                w,
                h,
                image.strides[0],
                fmt,
                C.byref(self.options),
                self._buf,
                len(self._buf),
            )
            if n < 0:
                raise RuntimeError("sb_detect failed with status " + str(n))
            return [
                Box(b.x0, b.y0, b.x1, b.y1, b.score, b.label) for b in self._buf[:n]
            ]
