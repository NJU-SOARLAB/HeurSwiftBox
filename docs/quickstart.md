# Run HeurSwiftBox

SwiftBox finds everyday objects in photos or video on the CPU. The browser downloads its detector once and processes pixels locally. The default model covers 20 PASCAL VOC labels. The 80-class COCO model is experimental.

| Try a model | Source with parameters | Browser engine with parameters | VOC 2007 test mAP@50 | COCO shared AP50 |
| --- | ---: | ---: | ---: | ---: |
| [S10](https://www.soar-lab.org/swiftbox/?model=s10) | 9,828 B C | 9,993 B | 25.04% | 8.98% |
| [Standard Max](https://www.soar-lab.org/swiftbox/) | 59,917 B C++ | 72,824 B | 44.74% | 17.56% |

These figures use the shipping Wasm on all 4,952 VOC 2007 test images (11-point AP) and the 20 shared categories across all 5,000 COCO val2017 images (COCOeval). Standard uses 33,033 bytes of external parameters, counted in both totals. The website defaults to Max. At its 0.40 display threshold it finds 32.16% of VOC objects with 70.33% precision. [S10](../mini/s10/README.md) embeds all data and uses a 512×384 raster. At 0.28 its recall is 18.33% and precision is 50.91%. The [S10 camera page](https://www.soar-lab.org/swiftbox/s10.html) includes the UI and Wasm in 16,686 bytes.

- [Try the live demo](https://www.soar-lab.org/swiftbox/) on a phone or desktop. The interface follows your browser language. Use the language button to switch between Chinese and English.
- For offline use, download [SwiftBox.html](https://github.com/NJU-SOARLAB/HeurSwiftBox/raw/main/SwiftBox.html) and open the file in a modern browser. Use the HTTPS demo for camera access if the browser limits local files.
- For C or C++ applications, see [the public API](../include/swiftbox.h) and [the implementation](../src). [Single-file C programs](../mini/release) include their fitted tables.

## Build on Linux

Use CMake, a C++17 compiler and the JPEG, PNG and WebP development libraries. On Debian or Ubuntu the packages are `build-essential`, `cmake`, `pkg-config`, `libjpeg-dev`, `libpng-dev` and `libwebp-dev`.

```sh
git clone https://github.com/NJU-SOARLAB/HeurSwiftBox.git
cd HeurSwiftBox
sh tools/build_native.sh
./build/swiftbox --mode quality --threshold .40 --out result.png examples/cyclist.jpg
./build/swiftbox --classes
```

The build runs native tests and prepares the libraries used by Python. With NumPy and OpenCV installed, run `python tools/detect.py --mode quality examples/cyclist.jpg`. Each result includes a category, a ranking score and a box in the oriented original image. Box endpoints are half-open. Scores are useful for filtering results within one model.

Try the compact version with `python tools/compact_detect.py --model s10 examples/cyclist.webp`. The [standalone C function](../mini/release/s10.c) also works on raw RGBA input without Python or external weights.

## Instance masks

[Try instance segmentation](https://www.soar-lab.org/swiftbox/?task=segment). Select a detection or draw a rectangle, mark foreground and background with the brushes, then save a transparent cutout, a mask PNG or JSON. All processing stays on the device.

Run `python tools/segment.py examples/cyclist.jpg --out work/demo` after the native build. The [SwiftMask guide](../mask/README.md) covers manual rectangles, foreground and background corrections, and mask evaluation.

[S10 plus SwiftMask](https://www.soar-lab.org/swiftbox/?model=s10&task=segment) takes 10,827 bytes of C or 11,505 bytes of Wasm. The mask program alone takes 999 bytes of C or 1,512 bytes of Wasm. On 210 VOC segmentation test images, automatic mask mAP@50 was 18.98% for S10 and 35.78% for Standard Max. These include missed detections. Supplying a correct box instead gives 73.79% mean IoU on 607 objects.

## Verify and compare

Run `node tests/wasm.cjs` to check the WebAssembly runtimes without a server. The [size report](../reports/sizes.json) separates inference source including all fitted data, external parameter files, and actual Wasm payloads. It excludes codecs and the interface unless it explicitly counts the entire page. The [method](method.md), [evaluation report](report.md) and [training guide](training.md) include the datasets and evaluation protocol.

For the Linux release build use `SB_STRIP=1 sh tools/build_native.sh` and then `python tests/release.py`. The release check also compares exact native binary sizes, which may vary with the toolchain. It is independent of the CMake tests.

Performance varies across domains. Small objects, occlusion and crowded scenes are common sources of misses. PASCAL VOC 2007 11-point AP at a single overlap threshold and COCO AP averaged over multiple thresholds measure different properties.
