# S10 · 20 classes in one C file

[Try S10](https://www.soar-lab.org/swiftbox/?model=s10) · [Try masks](https://www.soar-lab.org/swiftbox/?model=s10&task=segment) · [One-file camera](../../tiny/s10.html) · [C](../release/s10.c) · [Wasm](../release/s10.wasm)

S10 scans a packed 512×384 RGBA image and returns three candidate boxes per PASCAL VOC class. It uses no neural network, external parameter file or online service. The **9,828-byte C file** includes all constants, feature extraction, proposal selection, scoring, box voting and score calibration. The **9,993-byte Wasm** is an alternative executable representation. Sizes are uncompressed file lengths. Image decoding, resizing, display and scratch memory are separate.

| Measurement | What it includes | Bytes |
| --- | --- | ---: |
| C data table | Decoded string length, already in the C file | 4,402 |
| Wasm data table | Repacked binary, already in the Wasm file | 3,693 |
| S10 and SwiftMask | Two standalone C files, all parameters | 10,827 |
| S10 and SwiftMask | Two executable Wasm modules | 11,505 |
| S10 camera | Single HTML file with UI, detector and camera support | 16,686 |

## Run on a photo

From the repository root on Linux, with NumPy and OpenCV installed, compile only the compact model or use `sh tools/build_native.sh` to build everything.

```sh
mkdir -p build/mini
cc -std=c11 -O3 -ffp-contract=off -fno-math-errno -fPIC -shared \
    mini/release/s10.c -lm -o build/mini/s10.so
python tools/compact_detect.py --model s10 examples/cyclist.webp
```

For [instance segmentation](../../mask/README.md), build the mask library too or use the Wasm mask with the Python package `wasmtime`.

```sh
python tools/segment.py --s10 --wasm-mask examples/cyclist.webp --out work/s10-masks
```

## C interface

Compile [s10.c](../release/s10.c) as C11 with GCC or Clang. The optional [header](s10.h) documents the ABI for callers. Supply an unpadded RGBA frame and separate, writable buffers. The C entry point does no bounds checking. Allocate the scratch buffer once per stream and reuse it between frames.

```c
#include "s10.h"
#include <stdlib.h>
#include <stdio.h>

int detect_frame(unsigned char *rgba) {
    float rows[S10_BOXES * 5];
    void *scratch = malloc(S10_WORKSPACE);
    if (!scratch) return -1;
    d(rgba, rows, scratch);
    free(scratch);
    for (int i = 0; i < S10_BOXES; ++i) {
        const float *box = rows + 5 * i;
        if (box[4] >= .28f)
            printf("%d %.3f %.2f %.2f %.2f %.2f\n",
                   i % 20, box[4], box[0], box[1], box[2], box[3]);
    }
    return 0;
}
```

Rows contain left, top, right, bottom and a ranking score. Coordinates are in the 512×384 raster. Multiply x by original width / 512 and y by original height / 384. The right and bottom endpoints are exclusive. Filter by score, then sort if needed. Each class gets three slots, in VOC order, with index `row % 20`. Labels are listed in [the evaluation report](../../reports/mini/eval.json).

The separate scratch allocation is 4 MiB. The input uses 786,432 bytes and output uses 1,200 bytes. The program also needs stack space. The Wasm exports memory and `d(input, output, scratch)` with no imports. Place buffers after its initial memory and grow the memory by enough 64 KiB pages before making any views. See [the browser adapter](../../web/runtime.js) for exact allocation and offsets. Wasm linear memory in the [COCO run](../../reports/coco/web-shared-s10.json) was 5,505,024 bytes.

## How S10 works

1. [features.h](features.h) constructs four integral grids with widths 48, 64, 80 and 96. Gradient directions, texture and color feed a window filter. Each grid keeps 352 candidates across positions and aspect ratios.
2. A window uses an 8×8 mirror-pooled gradient descriptor, 16 shape and position features, and two moments from ten local words with 32 channels each. The resulting 1,168 features score all 20 classes.
3. [quantize.py](quantize.py) uses training-window covariances to round 23,360 coefficients to −1, 0 or +1. Channel gains share 96 stored values. The table starts with a 560-byte header. The rest holds range asymmetric numeral system (rANS) digits with symbol frequencies 1, 1 and 6 for the two signs and zero.
4. [detector.c.in](detector.c.in) picks three peaks per category. Windows above 0.38 IoU vote for the coordinates. The vote falls with the fourth power of the score gap plus a constant. Candidates above 0.28 IoU are suppressed before the next peak. A separate score function uses class evidence, geometry and support from nearby windows.

## Rebuild and evaluate

For the [reference toolchain and datasets](../../docs/training.md), set `SB_WORK`, `SB_DATA` and `WASM_OPT`. The first command needs a C compiler but no data. The second also rebuilds Wasm and emits readable C. The packaged C string is decoded and the same sequence of trits is re-encoded from radix 92 to radix 256 for Wasm.

```sh
mkdir -p work
python mini/s10/package.py --check --source-only
python mini/s10/package.py --check --readable work/s10-readable.c
bash mini/reproduce.sh s10
python mini/test_c.py --models s10 --split test --save work/s10.json --predictions work/s10.npz
python tools/eval_masks.py --predictions work/s10.npz --save work/masks.json
python tools/bench_wasm.py --s10 --photos 128 --warmup 32 --loops 512
```

The refit starts from VOC 2012 trainval and 46,000 screened COCO training images. It solves a linear margin problem on 1,548,375 windows including mined confusions. VOC 2007 train supplies the score calibration set. Shared slopes are rounded into the C formula and the generated table stores the class intercepts. The solver can use CuPy for offline linear algebra. Inference runs on the CPU.

VOC 2007 validation mAP@50 was [24.29%](../../reports/development/s10-dev.json). On all 4,952 test images, [11-point mAP@50](../../reports/mini/eval.json) was 25.04%, integral AP was 22.02% and 11-point mAP@75 was 8.49%. With the same decoded RGBA arrays the observed maximum difference between C and Wasm outputs was zero. Browser resampling can change scores. COCO AP50 was 8.98% for the 20 shared categories. Small objects, occlusion and crowded scenes are difficult.

## 中文

S10 的 9,828 B C 源码已包含参数。浏览器运行 9,993 B 的独立 Wasm。两种文件任选其一即可检测。输入是 512×384 的连续 RGBA 像素，输出是 60 组坐标和分数，每组 5 个浮点数。另需 4 MiB 可复用工作区。默认阈值 0.28 下，VOC 2007 测试集精确率为 50.91%，召回率为 18.33%。需要更高召回率时可切回[标准版 Max](https://www.soar-lab.org/swiftbox/)。
