"""Prompt an instance mask with a rectangle and optional signed seed pixels."""

from dataclasses import dataclass
from pathlib import Path
import ctypes as C
import math
import operator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WASM = ROOT / "mask" / "release" / "swiftmask.wasm"
GENERIC = 20
BIN_FLOATS = 2 * 33**3
MAX_PIXELS = 4096 * 4096


@dataclass
class Mask:
    """One hard, cropped, uint8 mask. The half-open bounds are in the original image."""

    x: int
    y: int
    bits: np.ndarray
    width: int
    height: int

    @property
    def xyxy(self):
        return self.x, self.y, self.x + self.bits.shape[1], self.y + self.bits.shape[0]

    def full(self):
        out = np.zeros((self.height, self.width), np.uint8)
        x, y, X, Y = self.xyxy
        out[y:Y, x:X] = self.bits
        return out

    def cutout(self, bgr):
        if bgr.shape != (self.height, self.width, 3) or bgr.dtype != np.uint8:
            raise ValueError("expected the corresponding BGR image")
        x, y, X, Y = self.xyxy
        return np.dstack((bgr[y:Y, x:X], self.bits * 255))


def raster(w, h):
    """Limit the long edge on large frames. Small images are enlarged to a 320 px short edge."""
    if not (0 < w <= 65536 and 0 < h <= 65536):
        raise ValueError("invalid image dimensions")
    scale = max(320 / min(w, h), min(1.0, 1280 / max(w, h)))
    dims = tuple(int(v * scale + 0.5) for v in (w, h))
    if dims[0] * dims[1] > MAX_PIXELS:
        raise ValueError("image aspect ratio exceeds the mask workspace limit")
    return dims


def bounds(box, w, h):
    x, y, X, Y = map(float, box)
    if not all(map(math.isfinite, (x, y, X, Y))) or not (
        0 <= x < X <= w + 1.0e-3 and 0 <= y < Y <= h + 1.0e-3
    ):
        raise ValueError("expected a positive, in-bounds half-open box")
    return int(x), int(y), min(w, math.ceil(X)), min(h, math.ceil(Y))


class Segmenter:
    """Reuse one instance per stream. Call prepare once for all objects in a frame."""

    def __init__(self, library=None, *, wasm=False):
        self.wasm = wasm
        self.image = None
        if wasm:
            import wasmtime as wm

            engine = wm.Engine()
            module = wm.Module.from_file(engine, str(library or WASM))
            if module.imports:
                raise ValueError("the mask program must be freestanding")
            self.store = wm.Store(engine)
            api = wm.Instance(self.store, module, []).exports(self.store)
            self.mem = api["memory"]
            self.kernel = api["m"]
            self.base = self.mem.data_len(self.store)
        else:
            self.library = C.CDLL(
                str(Path(library or ROOT / "build/libswiftmask.so").resolve())
            )
            self.kernel = self.library.m
            self.kernel.argtypes = (
                [C.c_void_p] + [C.c_int] * 6 + [C.c_ubyte] + [C.c_void_p] * 2
            )
            self.kernel.restype = None
            self.scratch = np.empty(0, np.float32)

    def _ptr(self, end):
        extra = end - self.mem.data_len(self.store)
        if extra > 0:
            self.mem.grow(self.store, (extra + 65535) // 65536)
        return C.cast(self.mem.data_ptr(self.store), C.c_void_p).value

    def prepare(self, pixels, *, rgb=False):
        import cv2

        if (
            not isinstance(pixels, np.ndarray)
            or pixels.dtype != np.uint8
            or pixels.ndim != 3
            or pixels.shape[2] not in (3, 4)
        ):
            raise ValueError("expected a uint8 color image")
        h, w, c = pixels.shape
        W, H = raster(w, h)
        if (W, H) != (w, h):
            pixels = cv2.resize(pixels, (W, H), interpolation=cv2.INTER_LINEAR)
        if c == 4 and rgb:
            rgba = pixels.copy(order="C")
        else:
            color = (
                cv2.COLOR_BGRA2RGBA
                if c == 4
                else (cv2.COLOR_RGB2RGBA if rgb else cv2.COLOR_BGR2RGBA)
            )
            rgba = cv2.cvtColor(pixels, color)
        if self.wasm:
            address = self._ptr(self.base + rgba.nbytes)
            C.memmove(address + self.base, rgba.ctypes.data, rgba.nbytes)
        self.image = rgba
        self.width, self.height = w, h
        self.raster = (W, H)
        return self

    def _call(self, rect, label, seed):
        w, h = self.raster
        x, y, X, Y = rect
        size = seed.size
        need = 2 * size + BIN_FLOATS
        args = (w, h, x, y, X - x, Y - y, label)
        if self.wasm:
            offset = self.base + self.image.nbytes
            scratch = (offset + size + 3) & ~3
            base = self._ptr(scratch + need * 4)
            C.memmove(base + offset, seed.ctypes.data, size)
            self.kernel(self.store, self.base, *args, offset, scratch)
            C.memmove(seed.ctypes.data, base + offset, size)
        else:
            if self.scratch.size < need:
                self.scratch = np.empty(need, np.float32)
            self.kernel(
                self.image.ctypes.data,
                *args,
                seed.ctypes.data,
                self.scratch.ctypes.data,
            )
        return seed.view(np.uint8)

    def segment(self, box, label=GENERIC, *, seeds=None):
        """Supply an optional int8 seed map in the original cropped box. +1 includes, -1 excludes."""
        import cv2

        if self.image is None:
            raise RuntimeError("call prepare before segment")
        label = operator.index(label)
        if not 0 <= label <= GENERIC:
            raise ValueError("use a VOC class index or 20 for generic prompts")
        w, h = self.width, self.height
        W, H = self.raster
        x, y, X, Y = bounds(box, w, h)
        left, top = math.floor(x * W / w), math.floor(y * H / h)
        right, bottom = math.ceil(X * W / w), math.ceil(Y * H / h)
        shape = (bottom - top, right - left)
        original = (Y - y, X - x)
        if seeds is not None:
            if (
                not isinstance(seeds, np.ndarray)
                or seeds.shape != original
                or seeds.dtype != np.int8
                or seeds.min() < -1
                or seeds.max() > 1
            ):
                raise ValueError("expected an int8 crop of -1, 0, +1")
        if seeds is None:
            data = np.zeros(shape, np.int8)
        elif shape != original:
            data = cv2.resize(
                seeds.view("B"), shape[::-1], interpolation=cv2.INTER_NEAREST_EXACT
            ).view("b")
        else:
            data = seeds.copy(order="C")
        mask = self._call((left, top, right, bottom), label, data)
        if shape != original:
            mask = cv2.resize(
                mask, original[::-1], interpolation=cv2.INTER_NEAREST_EXACT
            )
        if seeds is not None:
            mask[seeds > 0] = 1
            mask[seeds < 0] = 0
        return Mask(x, y, mask, w, h)
