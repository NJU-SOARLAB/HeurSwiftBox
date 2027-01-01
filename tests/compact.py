"""Check all of the public C interfaces, including input and coordinate conventions."""

import sys, platform
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from swiftbox_mini import MiniDetector, VARIANTS

cv2.setNumThreads(1)


def main():
    rng = np.random.default_rng(382)
    photos = [
        cv2.imread(str(ROOT / "examples/cyclist.webp")),
        cv2.imread(str(ROOT / "examples/cat.png")),
    ]
    photos.extend(
        rng.integers(0, 256, (h, w, 3), dtype="u1")
        for w, h in [
            (1, 1),
            (121, 190),
            (763, 327),
            (327, 830),
            (4097, 380),
            (89, 4621),
        ]
    )
    linux = platform.system() == "Linux" and platform.machine() == "x86_64"
    for key in VARIANTS:
        det = MiniDetector(key, 0)
        asm = None
        if (
            linux
            and (
                key == "seed"
                or key == "pin"
                and "bmi2" in Path("/proc/cpuinfo").read_text().split()
            )
            and (ROOT / "build/mini" / f"{key}-x64.so").exists()
        ):
            asm = MiniDetector(key, 0, assembly=True)
        for p in photos:
            h, w = p.shape[:2]
            b = det.detect(p)
            assert min(det.rasters[0]) >= 320
            assert len(b) <= det.slots and all(
                0 <= z.label < 20
                and 0 <= z.x0 < z.x1 <= w + 0.001
                and 0 <= z.y0 < z.y1 <= h + 0.001
                and 0 < z.score <= 1
                for z in b
            )
            assert all(u.score >= v.score for u, v in zip(b, b[1:]))
            assert b == det.detect(p[:, :, ::-1], rgb=True)
            assert b == det.detect(cv2.cvtColor(p, cv2.COLOR_BGR2BGRA))
            if asm:
                assert b == asm.detect(p)
        if key == "weave":
            assert any(r.label == 1 and r.score > 0.4 for r in det.detect(photos[0]))
        try:
            det.raw(np.zeros((2, 3, 3), "u1"))
        except ValueError:
            pass
        else:
            raise AssertionError("Incorrect raster accepted")
        print("PASS", key, "x64 parity" if asm else "C ABI")


if __name__ == "__main__":
    main()
