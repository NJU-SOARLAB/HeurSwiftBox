"""Convenience wrapper for the self-contained C detector family.

All feature extraction, classification, ranking and box decoding live in the
selected C or assembly file. This adapter prepares RGBA input and converts
the coordinates of the selected ABI back to input pixels.
"""

from pathlib import Path
import ctypes as C
import platform
from swiftbox import Box

ROOT = Path(__file__).resolve().parents[1]
NAMES = tuple(
    "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
)
RASTERS = {name: (576, 320) for name in ("seed", "grain", "fold", "sweep", "weave")}
RASTERS.update(
    c100=(512, 320), pin=(512, 512), c320=(568, 320), duo=(512, 384), s10=(512, 384)
)
WORKSPACE = {name: 4 * 1024 * 1024 for name in ("duo", "s10")}
MULTIPLE = ("sweep", "weave", "duo", "s10")
VARIANTS = (
    "c100",
    "pin",
    "seed",
    "c320",
    "byte",
    "grain",
    "fold",
    "trit",
    "lite",
    "sweep",
    "weave",
    "duo",
    "s10",
)


def default_threshold(name):
    """Display defaults. S10 and Duo maximize micro F0.8 on the validation split."""
    if name in ("pin", "seed", "c320", "byte"):
        return 0.60
    return {"c100": 0.90, "s10": 0.20, "duo": 0.21}.get(name, 0.28)


class MiniDetector:
    names = NAMES

    def __init__(self, name="weave", threshold=None, *, assembly=False, library=None):
        if name not in VARIANTS:
            raise ValueError(f"Unsupported C detector {name}")
        if assembly:
            if name not in ("pin", "seed"):
                raise ValueError("Native assembly is available for Pin and Seed")
            if platform.system() != "Linux" or platform.machine() != "x86_64":
                raise ValueError("The bundled assembly uses the Linux x86-64 ABI")
            if (
                name == "pin"
                and "bmi2" not in Path("/proc/cpuinfo").read_text().split()
            ):
                raise ValueError(
                    "Pin assembly needs BMI2. Omit --assembly for the C version."
                )
        self.name = name
        self.packed = name == "pin"
        self.fixed = RASTERS.get(name)
        self.slots = 60 if name in MULTIPLE else 20
        self.threshold = default_threshold(name) if threshold is None else threshold
        if not 0 <= self.threshold <= 1:
            raise ValueError("Threshold must be in [0,1]")
        stem = name + ("-x64" if assembly else "")
        path = Path(library) if library else ROOT / "build" / "mini" / (stem + ".so")
        self._lib = C.CDLL(str(path.resolve()))
        self._d = self._lib.d
        self._d.argtypes = (
            [C.c_void_p]
            + ([] if self.fixed else [C.c_int, C.c_int])
            + [C.c_void_p]
            + ([C.c_void_p] if name in WORKSPACE else [])
        )
        self._scratch = (
            C.create_string_buffer(WORKSPACE[name]) if name in WORKSPACE else None
        )
        self._d.restype = None
        self.rasters = []

    def raw(self, rgba):
        """Run the compiled function and return one row of five float32s per slot."""
        import numpy as np

        if (
            not isinstance(rgba, np.ndarray)
            or rgba.ndim != 3
            or rgba.shape[2] != 4
            or rgba.dtype != np.uint8
        ):
            raise ValueError("Expected H×W×4 RGBA uint8 pixels")
        h, w = rgba.shape[:2]
        if w < 1 or h < 1 or max(w, h) > 4096 or (self.fixed and (w, h) != self.fixed):
            raise ValueError("Invalid input raster for the selected C function")
        rgba = np.ascontiguousarray(rgba)
        if self.name == "c100":
            data = np.require(rgba.view("<u4"), dtype="=u4", requirements=["C", "A"])
            u = np.zeros(20, dtype=np.uint32)
            self._d(u.ctypes.data, data.ctypes.data)
            return np.column_stack(
                (
                    (u >> 20 & 7) * 32,
                    (u >> 23 & 7) * 20,
                    512 - (u >> 26 & 7) * 32,
                    320 - (u >> 29) * 20,
                    (u & 1048575) / 1048575,
                )
            ).astype(np.float32)
        if self.packed:
            raw = np.empty((20, 2), "u4")
            self._d(raw.ctypes.data, rgba.ctypes.data)
            return np.column_stack(
                (
                    raw.astype("<u4", copy=False).view("u1")[:, :4].astype("f") * 2,
                    raw[:, 1].astype("f") / 1044480,
                )
            )
        values = np.empty((self.slots, 5), np.float32)
        if self._scratch is not None:
            self._d(rgba.ctypes.data, values.ctypes.data, self._scratch)
        else:
            self._d(
                rgba.ctypes.data, *(() if self.fixed else (w, h)), values.ctypes.data
            )
        return values

    def detect(self, image, *, rgb=False):
        """Accept an H×W×3/4 BGR(A) or RGB(A) image and return sorted original-pixel boxes."""
        import numpy as np, cv2

        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] not in (3, 4)
            or image.dtype != np.uint8
        ):
            raise ValueError("Expected H×W×3 or H×W×4 uint8 input")
        H, W = image.shape[:2]
        if min(H, W) == 0:
            raise ValueError("Empty image")
        if not 0 <= self.threshold <= 1:
            raise ValueError("Threshold must be in [0,1]")
        pixels = cv2.cvtColor(image, cv2.COLOR_RGB2RGBA if rgb else cv2.COLOR_BGR2RGBA)
        if self.fixed:
            pixels = cv2.resize(pixels, self.fixed, interpolation=cv2.INTER_AREA)
        elif max(H, W) > 4096:
            f = 4096 / max(H, W)
            pixels = cv2.resize(
                pixels,
                (max(1, round(W * f)), max(1, round(H * f))),
                interpolation=cv2.INTER_AREA,
            )
        h, w = pixels.shape[:2]
        self.rasters = [(max(320, w), max(320, h))]
        rows = self.raw(pixels)
        rows[:, :4] *= np.array([W / w, H / h] * 2, dtype="f")
        out = [
            Box(*(float(t) for t in row), i % 20)
            for i, row in enumerate(rows)
            if row[4] >= self.threshold and row[4] > 0
        ]
        return sorted(out, key=lambda b: -b.score)
