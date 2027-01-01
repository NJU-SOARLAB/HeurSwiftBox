# S10 and Duo · 20 classes on a CPU

[Try S10](https://www.soar-lab.org/swiftbox/?model=s10) · [Try Duo with segmentation](https://www.soar-lab.org/swiftbox/?model=duo&task=segment) · [S10 camera](../../tiny/s10.html) · [Duo camera](../../tiny/duo.html)

Each detector reads a 512×384 RGBA image and exports three box candidates for each PASCAL VOC class. All constants, region selection, features, scoring and box decoding fit in a single C file. Duo uses fewer nonzero coefficients so that the same file can contain an instance mask function. Neither detector uses a neural network or an online service.

| Program | Standalone C | Wasm with SIMD | Scalar Wasm | Offline camera |
| --- | ---: | ---: | ---: | ---: |
| S10 detector | [9,782 B](../release/s10.c) | [9,789 B](../release/s10.wasm) | [9,743 B](../release/s10-scalar.wasm) | [16,548 B](../../tiny/s10.html) |
| Duo detector + masks | [8,913 B](../../mask/release/duomask.c) | [9,730 B](../../mask/release/duomask.wasm) | [9,684 B](../../mask/release/duomask-scalar.wasm) | [17,125 B](../../tiny/duo.html) |
| Duo detector alone | [7,953 B](../release/duo.c) | [8,306 B](../release/duo.wasm) | [8,260 B](../release/duo-scalar.wasm) | — |

These are uncompressed file lengths for alternative representations of each program. Each includes all parameters. The main site selects one Wasm binary for the browser. The smaller offline HTML files contain one scalar module and the UI. Image codecs, working memory and the host are separate. S10 can also use [SwiftMask](../../mask/README.md) as a second program for 10,781 B of C or 11,301 B of SIMD-capable Wasm in total.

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

To run both functions from one C file, compile the [raw-frame example](../../examples/duo.c). It selects the highest-scoring candidate without thresholding and writes a full-frame binary PGM mask. The example reuses the 4 MiB detection workspace after the boxes have been written.

```sh
cc -std=c11 -O3 -ffp-contract=off -fno-math-errno examples/duo.c \
    mask/release/duomask.c -lm -o build/duo
./build/duo < frame.rgba > mask.pgm
```

After `sh tools/build_native.sh`, run `python tools/segment.py --duo examples/cyclist.webp --out work/duo` for ordinary image files.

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
        if (box[4] >= .20f)
            printf("%d %.3f %.2f %.2f %.2f %.2f\n",
                   i % 20, box[4], box[0], box[1], box[2], box[3]);
    }
    return 0;
}
```

Rows contain left, top, right, bottom and a ranking score. Coordinates are in the 512×384 raster. Multiply x by original width / 512 and y by original height / 384. The right and bottom endpoints are exclusive. Filter by score, then sort if needed. Each class gets three slots, in VOC order, with index `row % 20`. Labels are listed in [the evaluation report](../../reports/mini/eval.json).

The separate scratch allocation is 4 MiB. The input uses 786,432 bytes and output uses 1,200 bytes. The program also needs stack space. The Wasm exports memory and `d(input, output, scratch)` with no imports. Place buffers after its initial memory and grow the memory by enough 64 KiB pages before making any views. See [the browser adapter](../../web/runtime.js) for exact allocation and offsets. Wasm linear memory in the [COCO run](../../reports/coco/web-shared-s10.json) was 5,636,096 bytes. The combined Duo module also exports `m` as documented in [swiftmask.h](../../mask/swiftmask.h).

## How S10 and Duo work

1. [features.h](features.h) pools edge directions, texture and color into five integral grids of widths 36, 52, 68, 84 and 100. A small filter compares a region to two surrounding rectangles. Each scale keeps 352 windows for 1,760 candidates per image.
2. An 8×8 mirror-pooled gradient descriptor contributes 512 features. Geometry adds 16. Two residual moments for ten local words add 640. The same 1,168 numbers score all 20 classes.
3. [quantize.py](quantize.py) uses training-window covariances to round the 23,360 coefficients to −1, 0 or +1. The two versions share the fitted continuous templates. A larger penalty in Duo lowers the proportion of nonzero coefficients from 25.42% to 9.74%. A set of 96 channel gains and 20 class gains restores scale.
4. [package.py](package.py) stores the data as 620 printable header bytes followed by a range asymmetric numeral system (rANS) stream. The sign counts are one each. The zero count is six in S10 and fourteen in Duo. Wasm uses a bitmap for the 320 center coordinates and signed binary fields. The S10 table occupies 4,462 bytes inside the C literal and 3,653 bytes inside Wasm. The corresponding Duo detector tables occupy 2,641 and 2,168 bytes.
5. [detector.c.in](detector.c.in) picks three peaks per category. Windows above 0.38 IoU vote for the coordinates with weight `1 / (1 + 5 × score gap)^4`. Windows above 0.28 IoU are then suppressed. A top, bottom and shared horizontal offset per class refine the edges. [Calibration](calibration.py) fits these 60 bytes and a shared score function with ten slopes and 20 class intercepts on VOC 2007 train.
6. [combine.py](../../mask/combine.py) expands both source dictionaries, merges common definitions, compresses repeated C tokens and checks the preprocessor output. A single Wasm memory supports both entry points. The small camera page passes the same frame to both functions. The main demo keeps a larger mask raster for editing.

## Rebuild and evaluate

For the [reference toolchain and datasets](../../docs/training.md), set `SB_WORK`, `SB_DATA` and `WASM_OPT`. The first command needs a C compiler but no data. The second also rebuilds Wasm and emits readable C. The packaged C string is decoded and the same sequence of trits is re-encoded from radix 92 to radix 256 for Wasm.

```sh
mkdir -p work
python mini/s10/package.py --check --source-only
python mini/s10/package.py --check --readable work/s10-readable.c
python mask/combine.py --check
bash mini/reproduce.sh s10
python mini/test_c.py --models s10 duo --split test --save work/detection.json --prediction-dir work
python tools/eval_masks.py --predictions work/s10-test.npz --save work/masks.json
python tools/eval_masks.py --predictions work/duo-test.npz --library mask/release/duomask.wasm --save work/duo-masks.json
python tools/bench_wasm.py --s10 --photos 128 --warmup 32 --loops 512
python tools/bench_wasm.py --duo --photos 128 --warmup 32 --loops 512
```

The refit uses VOC 2012 trainval and 46,000 screened COCO training images. It solves a linear margin problem on 1,548,375 windows, including hard negatives. Four training grids of widths 48, 64, 80 and 96 keep this fitting stage fixed. Inference uses the five grids described above. The training sampler preserves its reduction order because the offline compiler uses fast floating-point arithmetic. The solver can use CuPy for offline linear algebra. Inference runs on the CPU.

The validation split selects the display cutoff with the highest micro F0.8 over 0.05 through 0.90 at 0.01 increments. It gives precision slightly more weight than recall. Full ranking AP includes all scored detections. On 4,952 test images, coordinates and scores matched exactly between native C and both Wasm builds on identical RGBA input. Different browser resampling can affect the result.

| Detector | VOC 2007 val mAP@50 | [Test mAP@50, 11 pt](../../reports/mini/eval.json) | Integral AP@50 | 11 pt mAP@75 | COCO shared AP50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S10 | [25.96%](../../reports/development/s10-dev.json) | 26.25% | 23.20% | 9.59% | [9.75%](../../reports/coco/web-shared-s10.json) |
| Duo | [23.33%](../../reports/development/duo-dev.json) | 24.22% | 20.75% | 9.19% | [8.46%](../../reports/coco/web-shared-duo.json) |

## 中文

S10 与 Duo 都处理连续排列的 512×384 RGBA 图像，输出 60 组坐标和分数，按行号对 20 取余得到类别。S10 的 9,782 B 源码包含检测算法和参数，Duo 用更稀疏的三值模板，在 8,913 B 的 C 文件里同时放入检测和分割。Duo 一体版的 Wasm 为 9,730 B。两者都需要独立的 4 MiB 检测工作区。网页默认分数阈值分别为 0.20 和 0.21。小目标和遮挡仍容易造成漏检，完整结果见[评测报告](../../docs/report.md)。
