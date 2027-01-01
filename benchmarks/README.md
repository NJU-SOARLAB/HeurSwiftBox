# Reproduce the HeurSwiftBox benchmarks

[中英双语实测页](https://www.soar-lab.org/swiftbox/benchmarks/) · [Summary CSV](../reports/benchmarks/summary.csv) · [Per-class CSV](../reports/benchmarks/classes.csv) · [Full results](../reports/benchmarks/results.json)

识别页只运行 HeurSwiftBox 的 C / C++ 程序。这里的神经网络在测试机上单独运行，公开报告中不含任何第三方权重或原始测试图片。中文方法说明见[评测报告](../docs/report.md)。在同一行比较两个模型，跨行时注意类别范围、标注协议和训练来源的变化。

The camera app uses only the non-neural C/C++ programs. These Python and browser tools are optional offline evaluation code. They export measurements, not third-party model files, test images, or a neural inference service. Lower storage does not imply lower latency or higher accuracy.

## Rebuild

Use Python 3.12 on Linux x86-64. Start from the repository root. The frozen browser kernels and parameter files are in the checkout. [Rebuilding them from source](../docs/training.md) is a separate operation.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r benchmarks/requirements.txt
export SB_DATA="$PWD/data" SB_WORK="$PWD/work/benchmarks"
export SB_REFERENCES="$SB_DATA/references"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/test_protocol.py
python benchmarks/fetch.py all --list
```

Only obtain data you have permission to use. Review the original dataset and model terms. Some collections are for research and education. The scripts use cURL and gdown for the sources selected on the command line. Keep inputs out of Git. A full run needs tens of gigabytes of workspace and many CPU hours. A quick check on the 170 Penn-Fudan images is much smaller. It needs no training or calibration.

```bash
python benchmarks/fetch.py penn references
python benchmarks/run.py --models duo fast v5 --splits penn --jobs 4
```

To regenerate the entire comparison, use a clean work directory. The Open Images validation archive alone is about 12.8 GB. The training partition of VOC 2007 supplies the 128 PTQ calibration images. No split evaluated in the report is used for that step.

```bash
python benchmarks/fetch.py all
python benchmarks/fetch.py all --check-only
python benchmarks/quantize.py fastest v5 v11
python benchmarks/q4.py fastest v5
ROOT=$PWD
(cd "$SB_REFERENCES" && sha256sum -c "$ROOT/benchmarks/quantized.sha256")
python benchmarks/run.py --jobs 6
python benchmarks/uncertainty.py
python benchmarks/uncertainty.py --task mask
python benchmarks/paired_coco.py
python benchmarks/audit.py
```

For partial runs, combine `--models`, `--splits` and `--tasks box` or `--tasks mask`. `--resume` retains completed scores under `SB_WORK`. Never reuse that directory after changing inputs, evaluator semantics or model files. `predict.py` caches ranked detections in blocks, `masks.py` stores compressed instance masks, and `score.py` checks hashes before scoring. `run.py` coordinates these steps. COCO-ReM reads the same COCO prediction cache, including scores and masks. The website does not load any of those caches. `audit.py` hashes decoded original-resolution BGR pixels and dimensions. Its unique count omits the second annotation set and the VOC mask subset. Published scores retain the original split entries.

### Timing and export

Install Chrome or Chromium, Node.js and npm for the browser measurements. Pin the runs to an available logical CPU on an otherwise idle machine. The default uses the lowest CPU index allowed to the process. Set `--cpu N` on both timers to override it.

```bash
npm install --prefix "$SB_WORK/web-runtime" --ignore-scripts --save-exact onnxruntime-web@1.31.1
python benchmarks/latency.py
python benchmarks/browser.py --dist "$SB_WORK/web-runtime/node_modules/onnxruntime-web/dist"
python benchmarks/publish_results.py
python web/benchmarks.py
python tests/comparison.py
```

`publish_results.py` checks coverage, identities, per-class means, count curves, cross-model denominators and agreement with the prior frozen HeurSwiftBox records. It checks that the single-thread timing process obtained at least 90% CPU time during its timed loop. Rerun a noisy measurement on an idle core. Hardware, floating-point kernels and library versions can affect results or serialized hashes. `--draft` writes incomplete local results only to `$SB_WORK/draft`. The production page builder rejects drafts. Once complete, `python web/bundle.py --extra --site dist/site SwiftBox.html` also writes the separate report to `dist/site/benchmarks/`. The GitHub Pages site can copy those assets without including them in the initial camera transfer.

## Programs

The [interactive frontier](https://www.soar-lab.org/swiftbox/benchmarks/) uses only points with both measurements for the selected task, dataset and label scope. Higher scores are better. Lower file sizes, latency and resident memory are better, while higher throughput is better. A filled point has no alternative that improves either coordinate without worsening the other. Equal points share their frontier status. The displayed line shows the best measured score at each budget. It does not interpolate model performance.

Click a point to change the comparison. Tap repeatedly to browse overlapping points. The code buttons open the measured C/C++ files and the benchmark's own inference and conversion scripts. Neural weights remain external. The original FastestDet FP32 file and the local W4 conversion are separate entries.

Run `python tests/pareto_web.py` and `python tests/source_web.py` to check the offline pages. Pass `--origin http://127.0.0.1:8080/swiftbox/` for a local production build, or `--engine webkit` or `--engine firefox` for other browsers.

| IDs | Compared artifacts | Input |
| --- | --- | --- |
| `c100` | 100 B C experiment, up to one box per class | 512 × 320 |
| `pin` | Packed contrast and coordinates | 512 × 512 |
| `seed`, `grain`, `fold` | One candidate per class | 576 × 320 |
| `c320` | C 568 | 568 × 320 |
| `byte`, `trit`, `lite` | Source dimensions, each axis sampled at least 320 times | ≥ 320 × ≥ 320 |
| `sweep`, `weave` | 20 classes, up to three boxes per class | 576 × 320 |
| `s10`, `duo` | Compact 20-class detectors. Duo embeds the mask kernel | 512 × 384 |
| `nano`, `pocket`, `max`, `coco80` | Maximum accuracy preset | 18 views, each short side ≥ 320 px |
| `fast`, `fast8`, `fast4` | [FastestDet](https://github.com/dog-qiuqiu/FastestDet/tree/50473cd155cb088aa4a99e64ff6a4b3c24fa07e1/example/onnx-runtime) FP32, local INT8 and local W4 | 352 × 352 |
| `v1` | [YOLO-Fastest 1.1 third-party INT8](https://huggingface.co/Thefalley/yolo-fastest-1.1-320-int8-qop) | 320 × 320 |
| `v2` | [YOLO-FastestV2 ncnn model and parameters](https://github.com/dog-qiuqiu/Yolo-FastestV2/tree/ac2a5e3060bff76dd1e45f9b921dd77bfbeb194d/sample/ncnn) | 352 × 352 |
| `v5`, `v5q`, `v5w` | [YOLOv5n-seg ONNX](https://huggingface.co/mobilint/YOLOv5n-seg) FP32, local INT8 and local W4 | 640 × 640 |
| `v11`, `v11q` | [YOLO11n-seg ONNX](https://huggingface.co/unileon-robotics/YOLO11-ONNX) FP32 and local INT8 | 320 × 320 |

The smallest labels compare raw standalone model files among these measured candidates. A general-purpose reference must predict object classes, full boxes and scores at a network input of at least 320 pixels per axis. A mask reference must also produce its own per-instance masks. Single-category face or person detectors, center-only models and unverifiable paper claims are outside this comparison. No claim of a global minimum is intended. Use the second shortcut for the smallest available file without our conversion.

File counts separate source including coefficients, executable Wasm plus any external parameters, and neural graph plus weights. For Duo the combined binary is charged once for either task. Other HeurSwiftBox mask measurements add SwiftMask. The model-data field shows the C detector's literal table, SBX file, ONNX initializer data or ncnn binary, a subset of the stored representation. Gzip is a per-file level-9 storage comparison. UI, image codecs, adapters, runtime libraries and operating-system code are excluded from the model-size comparison. The raw browser benchmark separately records the three shared ONNX Runtime Web files it actually requested. A different runtime build can have very different overhead.

### Calibration and decoding

[footprint.py](footprint.py) derives convolution statistics by reading the source weights and probing spatial extents at the measured input size. Kernel coefficients and biases are counted once per unique tensor. Dense MAC estimates multiply kernel element counts by output positions for ordinary convolution, or input positions for transposed convolution. They include padded positions and omit attention, elementwise operators, postprocessing and quantizer overhead. The same logical counts apply to local quantized variants. For the non-neural family these fields are blank. Separate x86-64 text sizes on Pin and Seed include only the detector code and its constants, outside the primary Wasm comparison.

- Baselines use their original input transformations. FastestDet and YOLO-FastestV2 use BGR square resize. YOLO-Fastest 1.1 uses a top-left RGB letterbox. The segmenters use a centered RGB letterbox. Padding reduces the active raster extent. See [inputs.py](inputs.py) and [reference.py](reference.py).
- The INT8 conversions use ONNX Runtime static per-channel signed convolution weights, unsigned activations and min/max calibration. Other operators may remain floating-point. The W4 files use signed 4-bit convolution kernels with per-output scales and FP32 bias. [calibration.py](calibration.py) estimates input means and covariance from 48 positions per layer and calibration image. Three rounds of coordinate updates reduce output error and the bias absorbs the mean shift. The graph unpacks weights for floating-point execution. W4 is a storage measurement, not a claim of 4-bit CPU arithmetic. No validation or test results enter the quantizer.
- The neural comparison keeps the top class per candidate with score above 0.001, applies class-aware NMS at 0.45 for the Fastest models, 0.60 for v5 and 0.70 for v11, clips to the input and returns up to 100 detections. FastestDet combines objectness and class score with exponents 0.6 and 0.4. v1, v2 and v5 use a product. v11 uses the highest class score. Segmentation projects signed coefficients onto the mask prototypes, restores logits by bilinear interpolation and crops to the prediction. The threshold is zero logits.
- The non-neural comparison runs the shipped Wasm with Wasmtime. The 13 compact C programs keep positive-response slots, using the same zero-response convention as the original C benchmark. Nano, Pocket, Max and COCO 80 use the shipping 18-view policy with NMS 0.45 and return at most 160 boxes. The COCO evaluator applies a global top 100 before category filtering. VOC-style evaluations use the full returned sequence. All models read the same decoded input. Large images use [the common cap](suite.py) before inference and map predictions back to original coordinates.
- Training data and label scopes differ. The VOC programs use VOC training partitions. Max, S10 and Duo also used 46,000 COCO training images. The 80-class version used the COCO training archive. See [the split description](../docs/training.md) for fitting and model selection. Public neural files have their own training histories. Results measure these particular programs in transfer and familiar settings. Repeated reporting on public splits cannot establish blind performance.

## Dataset and metric definitions

One row compares the same photographs, annotations, category selection and scorer. The primary numbers are fractions in the JSON/CSVs and percentages on the page. A dash indicates no eligible score. No aggregate mixes AP, semantic IoU or different category counts.

There are 32 evaluation groups with 29 box tasks and 11 mask tasks. Some sources have multiple splits or domains. The 1,253 rows include both shared and expanded label scopes. We count the 88,066 entries once per original partition. Pixel hashing finds 87,950 distinct decoded images or frames. Keep repeated entries when scoring a published split. The result file includes internal duplicate counts and cross-split matches. This check cannot rule out near duplicates, correlated frames or overlap with an external training set.

- [VOC 2007](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/) uses the 4,952-image detection test and its 210-image segmentation subset. Ignore difficult objects for detection and void pixels for masks. Match one prediction per instance with IoU strictly greater than the threshold. Report 11-point macro AP and integral AP. The paired 95% intervals resample entire photos with replacement 2,000 times with the same draws for each detector. Historical results from box-prompted SwiftMask are a separate reference. They include the subset of VOC 2012 validation that excludes the 2007 prefix.
- [COCO val2017](https://cocodataset.org/#detection-eval) and [COCO-ReM](https://github.com/kdexd/coco-rem) use the same 5,000 images with different labels. [COCO-O](https://github.com/alibaba/easyrobust/tree/main/benchmarks/coco_o) adds six domain slices. Use pycocotools for AP50, AP75, AP50–95, AP by area and six recall metrics. Category batching bounds RAM. The common view maps 20 VOC classes. The full view covers up to 80. Only categories with eligible ground truth enter the mean. Images without mapped objects still count toward false alarms.
- [ExDark](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset) uses the 2,563-image test list. Match ten common categories, plus cup in the wider view. Generic tables are excluded. [Clipart1k, Watercolor2k and Comic2k](https://github.com/naoto0804/cross-domain-detection/tree/master/datasets) use their 500, 1,000 and 1,000 test images respectively. Score the VOC-style XML with 11-point and integral AP. Never use the extra image-label-only partitions.
- [Penn-Fudan](https://www.cis.upenn.edu/~jshi/ped_html/) uses all 170 public images. The current masks contain 423 pedestrians after 78 additional annotations. [KITTI](https://www.cvlibs.net/datasets/kitti/eval_semseg.php) uses the public 200 labeled training images solely as an external evaluation. Merge riders with people and treat instance ID zero as crowd. Derive half-open boxes from instance masks. [VisDrone 2019](https://github.com/VisDrone/VisDrone-Dataset) uses the 548 validation and 1,610 test-dev images. Merge person labels, ignore marked regions using COCO crowd overlap, and ignore vans for car/truck predictions. The wider mappings add truck on KITTI and VisDrone. These and ExDark are COCO-style transfer measurements, separate from the original leaderboards.
- [Open Images](https://storage.googleapis.com/openimages/web/evaluation.html) uses all 41,620 validation images with V5 annotations. Match 19 shared labels for boxes and 14 with masks. Aircraft is broader than airplane and excluded. Map cattle, houseplant, kitchen and dining room table, and television explicitly. Propagate positive labels and boxes to ancestors and negatives to descendants. Ignore unverified categories. Each matched detection group counts at most once. When scoring masks, ignore groups and predictions matching boxes without masks. Resize ground-truth masks to the decoded CVDF raster with nearest-neighbor sampling. Report integral AP50 plus a stricter AP75 diagnostic. As a mapped subset this is not an official Open Images challenge score.
- [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) uses all 3,669 test trimaps. Select the top-scoring cat or dog before looking at the label. Errors in species and missing predictions count as zero in mean IoU and Dice. Ignore unknown boundaries. Foreground-only IoU drops the species condition.
- [ADE20K](https://sceneparsing.csail.mit.edu/) uses 2,000 validation images. Convert instance masks to semantic predictions with a 0.25 score threshold and higher-score overlap priority. Compute mean per-class IoU, Dice, precision and recall over 11 or 23 mapped classes. Ignore void labels. Other labeled pixels are valid negatives. The [label map](scenes.py) merges chair types and TV/monitor, and excludes ambiguous table and plant labels.

- [People-Art](https://github.com/BathVisArtData/PeopleArt) uses the test file. Exclude the 49 photos from VOC 2012, a HeurSwiftBox training source. Retain the other 1,567 pictures including 1,059 negatives. Ignore difficult boxes in VOC scoring.
- [CrowdHuman](https://www.crowdhuman.org/download.html) uses all 4,370 validation images and 99,481 eligible full-body boxes. Clip boxes to the image and use COCO crowd overlap for ignored people and mask regions. Keep the 100-output cap even in dense crowds. This is a COCO-style transfer score.
- [DAWN v3](https://data.mendeley.com/datasets/766ygrbt8y/3) uses all image/XML pairs in the archived fog, rain, sand and snow directories (300, 200, 323 and 204 entries). Use the zero-origin extents that match the supplied YOLO labels. Score five shared traffic classes, adding truck in the full view. Exclude one train annotation outside that six-class task.
- [ODinW](https://huggingface.co/GLIPModel/GLIP/tree/66ee3ae9a3b8cee0cf78f10ef5fc9a3725db02a1/odinw_35) uses three test partitions. Keep only dog and person for thermal (27 targets), car and boat for Aerial Maritime Drone tiled (eight targets), and car, motorcycle and bus plus truck in the wider view for Vehicles Open Images at 416 × 416. Exclude ambulances. The 126 vehicle test entries consist of 63 pairs of identical images with matching labels. Treat these small tests as diagnostics.
- [MOTS20](https://motchallenge.net/data/MOTS/) uses 2,862 frames of four public training sequences solely as an external test. Evaluate the 26,894 pedestrian masks frame by frame. Class 10 becomes an ignored COCO crowd mask. No tracking, temporal input or resampling of correlated frames.
- [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) uses the 654 test RGB frames, without depth. Keep exact category names plus the five [aliases](indoor.py). Split instance IDs within each source category before merging classes. Score tight boxes and visible masks over nine common labels or the 38 represented labels among the 40 mapped to COCO.
- [CUB-200-2011](https://data.caltech.edu/records/65de6-vp158) supplies one target bird per image and a [consensus mask](https://data.caltech.edu/records/w9d68-gec53). Use all 5,794 test images. Choose the highest-scoring bird without consulting the annotation. Clip ground-truth extents to the image. Use mask luminance ≥ 128 for majority foreground. Report mean IoU, Dice, IoU success rates and prediction coverage, counting a miss as zero. This does not estimate general detection AP.

For threshold diagnostics, row `curve[0]` contains TP and `curve[1]` contains FP at thresholds 0.00, 0.01, …, 1.00. These use the IoU 0.50 matching trace and ignore rules. FN is the number of eligible ground-truth instances minus TP. Precision, recall and F1 pool counts over classes. Zero predictions return zero precision. Recall and AP have different denominators and aggregation rules. A shared score threshold does not calibrate dissimilar detectors.

### Paired uncertainty

The AP50 intervals on VOC 2007, COCO 2017 and COCO-ReM use 2,000 draws with replacement at the image level. For each split and task all methods receive the same draw. A draw weights the eligible targets and ranked detections of each image together, retaining the original order of score ties and omitting categories without sampled ground truth. [VOC](uncertainty.py) uses 11 recall points and checks the masks independently with RLE overlap. [COCO](paired_coco.py) reuses COCOeval matches at 101 recall points. Both verify every unweighted result against the published point estimate. In `bootstrap.groups` each triple gives the observed estimate and the 2.5th and 97.5th percentiles. Differences use paired subtraction per draw. Intervals describe variability within the evaluated split. They cannot account for model selection, label noise or a different image distribution.

### CPU and WebAssembly measurements

[latency.py](latency.py) starts a new process per program and task. It preloads the same 128 VOC images, warms up on eight other images and times two passes. Initialization includes loading the executable and its runtime. RSS is the whole process high-water mark. The increase subtracts RSS with images resident before loading the detector. It includes runtime, allocator and wrapper overhead. [browser.py](browser.py) tests the first 64 images of the same sequence on one CPU with GPU disabled. It intercepts all URLs locally, reuses the shipped HeurSwiftBox runner, and loads the Wasm-only ONNX Runtime Web distribution for neural baselines. The ncnn file has no browser measurement. Separately, the two highest-ranked browser boxes on the demo photo must match distinct same-class CPU outputs at IoU ≥ 0.50. Each segmenter must produce foreground. This smoke test allows for different image resampling and cannot establish accuracy on the full dataset. A page-local hook records imported and exported WebAssembly memories at instantiation. The reported addressable bytes are the sum of distinct linear buffers after each workload. This does not measure resident physical RAM or JS memory. The mask workload creates a second instance for SwiftMask, including for the shared Duo file. Browser and native CPU results use different backends and resize implementations. Both timers start from decoded images, include resizing, inference, decoding and suppression, and exclude rendering, camera and network time. Mask timing includes detection and one mask for the top-scoring output when available. Accuracy evaluation uses the full ranked output, including false positives. FPS is the reciprocal of mean latency, not the reciprocal of the median. Measurements on this desktop CPU do not predict every phone’s frame rate.
