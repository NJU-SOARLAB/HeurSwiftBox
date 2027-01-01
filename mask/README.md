# SwiftMask · 999 B of C

SwiftMask extracts an instance mask from a rectangle in an RGBA image. Run it once per detection or draw a rectangle yourself. Each object has its own binary mask. Positive and negative strokes let you correct ambiguous regions.

- [Readable C](kernel.c) · [Standalone C including parameters](release/swiftmask.c) · [Wasm](release/swiftmask.wasm) · [Header](swiftmask.h)
- The 999 bytes include the algorithm and a 21-byte lookup table. The 1,512-byte Wasm has no imports. Both sizes exclude the detector, image codec, UI and working memory.
- The table holds one spatial prior per VOC class and a fallback for arbitrary objects. The program updates color histograms from the image and surrounding background five times, with a different bin offset at each pass. Each pass smooths the response left, right, up and down. There is no neural network, external model or recognition service.

[Duo](https://www.soar-lab.org/swiftbox/?model=duo&task=segment) combines a 20-class detector with this mask function in [8,913 bytes of C](release/duomask.c), [9,730 bytes of SIMD Wasm](release/duomask.wasm) or [9,684 bytes of scalar Wasm](release/duomask-scalar.wasm). Each file contains all parameters. The [single-file camera](../tiny/duo.html) embeds the scalar module, shares a 512×384 frame and reuses the detector workspace for masks. The main demo keeps a separate, higher-resolution raster for editing.

## Try it

[Open the phone demo](https://www.soar-lab.org/swiftbox/?task=segment), select a detected object or draw a rectangle and export the PNG with transparency. The page can also save each mask as a binary PNG or a row-major run-length array in JSON.

From the repository root on Linux, install NumPy and OpenCV, then build the native libraries. Each example writes an overlay, a full-resolution binary PNG, a cropped transparent PNG per instance and an index in JSON. Use a different empty output directory on each run.

```sh
sh tools/build_native.sh
python tools/segment.py examples/cyclist.jpg --out work/street
python tools/segment.py examples/cat.png --box 10 5 390 292 --out work/cat
python tools/segment.py --duo examples/cyclist.webp --out work/duo
python tools/segment.py --s10 examples/cyclist.webp --out work/s10
```

The `--box` command skips detection. With the optional Python package `wasmtime`, add `--wasm-mask` to run the exact browser mask kernel. From Python, pass a crop-sized signed seed array to refine a manual prompt.

```python
import sys
sys.path.insert(0, "python")
import cv2
import numpy as np
from swiftmask import Segmenter

image = cv2.imread("examples/cyclist.jpg")
engine = Segmenter().prepare(image)
box = (350, 205, 525, 473)
seeds = np.zeros((268, 175), np.int8)
seeds[60:69, 70:77] = 1
seeds[:4, :4] = -1
result = engine.segment(box, label=14, seeds=seeds)
cv2.imwrite("rider.png", result.cutout(image))
```

## Measurements

### Automatic instance masks

These runs use each detector's own boxes and labels, without manual corrections. A control fills the same rectangles in the same score order. The VOC test has 210 images and 607 annotated instances. COCO uses all 5,000 val2017 images and the 20 categories shared with VOC.

| Detector | VOC filled mAP@50 | VOC mask mAP@50 | COCO filled AP50 | COCO mask AP50 | COCO mask AP50:95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weave | 8.45% | [13.98%](../reports/masks/voc07-test-weave.json) | 2.42% | [4.14%](../reports/masks/coco-val-weave.json) | 1.61% |
| [Duo](release/duomask.c) | 11.59% | [18.06%](../reports/masks/voc07-test-duo.json) | 3.59% | [6.21%](../reports/masks/coco-val-duo.json) | 2.57% |
| [S10](../mini/s10/README.md) | 14.38% | [20.60%](../reports/masks/voc07-test-s10.json) | 4.19% | [7.43%](../reports/masks/coco-val-s10.json) | 3.05% |
| Standard Max | 23.97% | [35.78%](../reports/masks/voc07-test-auto.json) | 7.40% | [13.01%](../reports/masks/coco-val-auto.json) | 5.16% |

Including detection, S10 uses 10,781 B of C or 11,301 B of Wasm. Standard Max uses 60,916 B of C/C++ and parameters, or 74,336 B of Wasm and parameters. The COCO runs retain all scores, including 407 empty masks for Duo and 427 for S10 out of 300,000 predictions each. On the cyclist example, part of the rider's leg and the road shadow can end up in the bicycle mask.

### Supplied rectangles

The following measurements use the shipped Wasm. Each prompt is the tight box around the visible instance. Pixels marked 255 are ignored. The score is the arithmetic mean of instance IoUs including empty results, with one vote per annotated instance. Automatic mask AP includes detection errors and uses a separate evaluation.

| Dataset | Photos | Objects | Filled rectangle | Rectangle only | Rectangle and true class |
| --- | ---: | ---: | ---: | ---: | ---: |
| VOC 2007 segmentation test | 210 | 607 | 66.01% | [73.79%](../reports/masks/voc07-test-generic.json) | [75.27%](../reports/masks/voc07-test-prompt.json) |
| VOC 2012 segmentation val excluding 2007 photos | 1,128 | 2,504 | 62.31% | [73.82%](../reports/masks/voc12-val-generic.json) | [74.63%](../reports/masks/voc12-val-prompt.json) |

In the 607-object test, 1 mask with a class hint and 3 without a hint were empty. Small holes, bicycle spokes, thin limbs, clutter and similar foreground/background colors remain difficult. Segmentation cannot recover the part of an object beyond the input rectangle.

## Integration and verification

Use the `m` function in [swiftmask.h](swiftmask.h). Coordinates are half-open. The caller supplies the packed full image, a bounded rectangle, one signed byte per crop pixel and a scratch buffer of `(2 × crop area + 71,874) × 4` bytes. Inputs use +1 for foreground strokes, −1 for background strokes and zero elsewhere. The same array receives zeros and ones. The C kernel accepts raw, valid buffers without allocation or bounds checks. The Python and web adapters validate inputs and keep the short edge of the working image at least 320 px. Upsampling cannot create lost detail.

Rebuild the C submission with `python mask/build.py --check --source-only`. Rebuild both programs with `python mask/build.py --check` using the [Wasm toolchain](../docs/training.md). Use `python mask/combine.py --check` to rebuild the combined C and both Wasm variants of Duo. The compactor verifies the expanded C token stream. `python tests/masks.py` compares readable C, compact C and Wasm on synthetic and real images, including edge crops and seed constraints.

For the following commands set `SB_DATA` to the directory containing the original `VOCdevkit` tree. Only the calibration check requires the training images. Its search tests 21 discrete sizes at 1/64 increments, combining a tight box and a deterministically jittered box. The fit excludes all 2007 photos because the 2012 segmentation lists also contain the 2007 test images.

```sh
python mask/fit.py --check
python tools/eval_masks.py --year 2012 --split val
python tools/eval_masks.py --year 2012 --split val --generic
python tools/eval_masks.py
python tools/eval_masks.py --generic
```

To include false detections and missed objects, feed frozen detector outputs to the two automatic benchmarks. The COCO run uses the 20 shared classes and all 5,000 images. It compares each mask with a filled rectangle at the identical detection rank and uses the official `segm` metric with COCO's column-major RLE. Empty masks retain their scores. This benchmark requires the COCO validation images, annotations, Wasmtime and pycocotools.

```sh
mkdir -p work
python tools/eval_wasm.py --split test --preset quality --save work/max
python tools/eval_masks.py --predictions work/max.npz --save work/voc-masks.json
python tools/eval_coco.py --shared --wasm build/swiftbox.wasm --model models/swiftbox.sbx \
    --preset quality --threshold .40 --cache work/cache --mask-report work/coco-masks.json
python tools/eval_coco.py --s10 --threshold .28 --cache work/cache --mask-report work/coco-s10-masks.json
python tools/eval_coco.py --compact duo --threshold .28 --cache work/cache --mask-report work/coco-duo-masks.json
python tests/masks_coco.py
```

## 中文

SwiftMask 用一个矩形框提示程序抠出物体，也可逐个处理检测器输出的框。完整 C 源码为 999 B，含 21 个先验值。Wasm 为 1,512 B，无导入函数。两个数字都单独计算分割程序，目标检测、编解码、网页和工作内存另计。

[Duo](release/duomask.c) 在 8,913 B 源码或 9,730 B Wasm 里同时提供物体检测与掩码生成。直接运行 [C 示例](../examples/duo.c) 可让两个函数共用工作区。

先运行 `sh tools/build_native.sh`，然后用上面的 `tools/segment.py` 示例。省略 `--box` 会自动检测，指定框则直接分割。需要修正时传入与框等大的有符号字节数组，前景填 1，背景填 −1，其他位置填 0。第一张表用于评估从检测到分割的整体效果，漏检和误检都计入。第二张表给定真实框，最后一列还提供真实类别。头发、车轮辐条、近似背景色和框外部分容易丢失。
