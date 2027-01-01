# HeurSwiftBox

**Heuristic Learning for compact object detection and instance segmentation on CPUs.** [Live demo](https://www.soar-lab.org/swiftbox/) · [Benchmarks](https://www.soar-lab.org/swiftbox/benchmarks/) · [Duo in under 10 kB](https://www.soar-lab.org/swiftbox/?model=duo&task=segment) · [English quick start](docs/quickstart.md)

SwiftBox 系列采用 Heuristic Learning 思路，用很小的非神经网络程序，给日常照片和视频中的物体画框。输出包含类别、原图坐标和排序分数，识别全程在本机 CPU 完成。

[打开手机演示](https://www.soar-lab.org/swiftbox/) · **[多数据集与神经网络对比](https://www.soar-lab.org/swiftbox/benchmarks/)** · [含参 C++ 源码包](https://www.soar-lab.org/swiftbox/SwiftBox-Core.zip) · [精度与体积交互图](reports/tradeoff.html) · [实测与限制](docs/report.md) · [算法原理](docs/method.md) · [复现实验](docs/training.md)

[下载 Duo](https://github.com/NJU-SOARLAB/HeurSwiftBox/releases/download/v13.0.0/HeurSwiftBox-Duo.zip) · [下载 S10](https://github.com/NJU-SOARLAB/HeurSwiftBox/releases/download/v13.0.0/HeurSwiftBox-S10.zip) · [完整发行包与校验值](https://github.com/NJU-SOARLAB/HeurSwiftBox/releases/tag/v13.0.0)

**[Duo](https://www.soar-lab.org/swiftbox/?model=duo&task=segment) 把 20 类目标检测和实例分割放进同一个程序。** [完整 C 源码](mask/release/duomask.c)只有 **8,913 字节**，浏览器运行的 [Wasm](mask/release/duomask.wasm) 为 **9,730 字节**。两种形式任选一种，都包含全部参数，不需要外部模型。连同界面和相机的[单文件网页](https://www.soar-lab.org/swiftbox/duo.html)共 17,125 字节。

只做检测时，[S10](mini/s10/README.md) 的 9,782 字节 C 程序在相同预算内更准。两款都处理 512×384 RGBA 图像，每类最多输出三个框。手机主页面默认打开精度更高的标准版 Max。

| 在线试用 | 含参数源码 | 含参数 Wasm | VOC 框 mAP@50 | COCO 框 AP50 |
| --- | ---: | ---: | ---: | ---: |
| [Duo 检测和分割](https://www.soar-lab.org/swiftbox/?model=duo&task=segment) | C · 8,913 B | 9,730 B | [24.22%](reports/mini/eval.json) | [8.46%](reports/coco/web-shared-duo.json) |
| [S10 检测](https://www.soar-lab.org/swiftbox/?model=s10) | C · 9,782 B | 9,789 B | [26.25%](reports/mini/eval.json) | [9.75%](reports/coco/web-shared-s10.json) |
| [标准版 Max](https://www.soar-lab.org/swiftbox/) | C++ · 59,917 B | 72,824 B | [44.74%](reports/web/swiftbox-quality.json) | [17.56%](reports/coco/web-shared-swiftbox.json) |

表中体积为未压缩的文件字节数。只有 Duo 行计入分割，标准版的 33,033 B 外部参数计入两列。网页、图片解码和工作内存另计。精度使用发布的 Wasm，分别在 VOC 2007 测试集全部 4,952 张图上按 11 点法计算，在 COCO val2017 全部 5,000 张图上对 20 个共有类别使用 COCOeval。见[体积清单](reports/sizes.json)和[评测报告](docs/report.md)。

S10 的 VOC 框 mAP@50 从 V11 的 25.04% 提高到 26.25%。在相同的 0.28 阈值下，精确率从 50.91% 提高到 51.37%，召回率从 18.33% 提高到 18.85%。网页和 Python 默认使用在开发集上选择的阈值。S10 在 0.20 时精确率 41.36%、召回率 23.62%，Duo 在 0.21 时分别为 41.21%、20.89%。默认 Max 在 0.40 时分别为 70.33%、32.16%。小物体、遮挡和密集场景仍容易漏检。

![演示照片上的人和自行车](reports/cyclist.jpg)

线上演示内置 [16 张可切换的样例照片](examples/CREDITS.md)。点缩略图即可对[街头摩托车](https://www.soar-lab.org/swiftbox/?sample=motorbike)、[牧场羊群](https://www.soar-lab.org/swiftbox/?sample=sheep)等场景运行本机检测，也可以直接尝试[虎斑猫分割](https://www.soar-lab.org/swiftbox/?sample=tabby&task=segment)。单文件离线版只内嵌骑行者照片。

## 在不同场景中比较

首页的散点图可以切换文件大小、CPU 或浏览器延迟。点选自研模型和神经网络，再选「查看详情」，即可在评测页继续对比。实心点位于当前两个指标的帕累托前沿。点「查看源码」可直接读、复制或下载对应文件，例如 [S10 的 C 源码](https://www.soar-lab.org/swiftbox/?model=s10#code-s10) 和 [SwiftMask 的分割实现](https://www.soar-lab.org/swiftbox/?task=segment#code-swiftmask)。

[中英双语评测页](https://www.soar-lab.org/swiftbox/benchmarks/)可比较相机页全部 17 款 HeurSwiftBox 程序和 10 款微型神经网络配置。32 个评测分组包含 29 组框评测和 11 组分割评测，部分组别同时测两项。按解码像素去重后共有 87,950 张图片或视频帧。可以按场景筛选、查看逐类 AP、调节分数阈值，或比较单线程 CPU 和浏览器延迟。

- **[Max 与 FastestDet W4](https://www.soar-lab.org/swiftbox/benchmarks/?a=max&b=fast4)** 在 VOC 2007 测试集上的框 mAP@50 为 44.74% 和 45.78%，在 COCO 2017 共同 20 类上的框 AP50 为 17.56% 和 27.81%。
- **[Max 与官方 FastestDet FP32](https://www.soar-lab.org/swiftbox/benchmarks/?a=max&b=fast)** 对比时，Max 的 Wasm 加参数和 FastestDet 的 ONNX 文件分别为 72,824 B 和 998,169 B。Max 小 92.7%，VOC 2007 共同类别的框 mAP@50 低 8.21 个百分点。两项分数均由本项目使用同一评测器测得。
- **[Duo 与 YOLOv5n-seg W4](https://www.soar-lab.org/swiftbox/benchmarks/?task=mask&a=duo&b=v5w&set=coco)** 的自动掩码程序分别为 9,730 B 和 1,076,473 B，COCO 共同 20 类掩码 AP50 为 6.21% 和 40.21%。Duo 体积含检测与分割程序，神经网络文件只含图和权重，另需运行库和后处理。
- 这两个 W4 文件是本地量化版本，分别是本次实测的最小神经网络检测和分割方案。手机演示仍只运行非神经网络程序。另有下载后直接实测的公开文件和 INT8 版本，可在同一页面切换。

[下载离线评测包](https://www.soar-lab.org/swiftbox/benchmarks/HeurSwiftBox-Benchmarks.zip) · [离线评测页](reports/benchmarks/index.html) · [汇总 CSV](reports/benchmarks/summary.csv) · [逐类 CSV](reports/benchmarks/classes.csv) · [完整结果](reports/benchmarks/results.json) · [复现脚本和来源](benchmarks/README.md)

## 实例分割

[手机上试用分割](https://www.soar-lab.org/swiftbox/?task=segment)　选中检测结果或自行框选，用前景和背景画笔修正边沿，下载透明抠图、黑白蒙版或 JSON。Duo 内嵌分割函数，其他检测器可按需加载 [SwiftMask](mask/README.md)，另加 999 B 的 C 文件或 1,512 B Wasm。

[ADE20K 语义分割评测](https://www.soar-lab.org/swiftbox/benchmarks/?task=mask&set=ade&a=max&b=v5)先将实例掩码[按类别合成语义图](https://www.soar-lab.org/swiftbox/benchmarks/?task=mask&set=ade&a=max&b=v5#code-semantic)，在 2,000 张验证图上按类别计算 IoU。Max 配合 SwiftMask 在 11 个共同类别上的 mIoU 为 13.42%。

VOC 2007 分割测试集有 210 张图片、607 个实例。全自动掩码 mAP@50 包含误检和漏检，Duo 为 [18.06%](reports/masks/voc07-test-duo.json)，S10 加 SwiftMask 为 [20.60%](reports/masks/voc07-test-s10.json)，标准版 Max 加 SwiftMask 为 [35.78%](reports/masks/voc07-test-auto.json)。单独测试分割器时，提供真实框可得到 73.79% 的平均 IoU，再提供真实类别为 75.27%。

## 怎么选

- **看识别效果**　打开网页就是标准版高精度档，18 个视图共用同一份参数。试试上传街景、宠物或车辆照片。点击检测列表可对应查看标注。阈值越低，显示的候选框越多。
- **看体积**　页首单列模型大小、推理源码加参数、Wasm 加参数。展开对照表，点任意一行就能在同一张照片上切换。20 类版本都用同一套 VOC 标签。扩展实验版覆盖 COCO 80 类，单独评价。
- **看小程序**　[Weave](https://www.soar-lab.org/swiftbox/?model=weave) 用 4,585 B 的独立 C 文件完成 20 类多目标检测，每类最多三个框，VOC mAP@50 为 21.40%。[Pin](https://www.soar-lab.org/swiftbox/?model=pin) 的 C 文件为 196 B，含参数的 x86-64 机器码段为 100 B。
- **看 100 字节能做什么**　[C100](https://www.soar-lab.org/swiftbox/?model=c100) 的[完整 C 函数](mini/release/c100.c)连同所有常量正好 100 B。编译出的 Wasm 是 167 B，[整页相机](tiny/c100.html)为 3,998 B。它只读每个像素的一个颜色位，定位极弱。VOC mAP@50 仅 1.27%，随机打乱图片和输出的配对后平均仍有 1.37%。只建议用它研究压缩边界。
- **离线运行**　用支持 WebAssembly SIMD 的现代浏览器打开 [SwiftBox.html](SwiftBox.html)，其中已嵌入全部检测器、示例照片和界面。极简版 [Duo](tiny/duo.html)、[S10](tiny/s10.html)、[Pin](tiny/pin.html)、[Seed](tiny/seed.html)、[Weave](tiny/weave.html) 各自包含相机、照片和一个 Wasm。浏览器可能限制本地文件调用相机，手机相机优先使用上面的 HTTPS 链接。

网页根据浏览器的首选语言显示中文或英文，主页面可手动切换。网站按需下载程序和参数，图像留在设备上。主页面支持导出带框的 PNG 和原图坐标的 JSON，视频导出当前帧。各模型分别保留你在本次打开页面时调整的阈值。每个检测视图的处理短边至少 320 像素，原片不足时会放大并在主页面标明。放大无法补回拍摄时缺失的细节。

## 本机命令行

Git 版已包含模型、Wasm 和可直接打开的离线网页。若要使用命令行，在 Linux 上先安装 CMake、C++17 编译器、JPEG、PNG 和 WebP 的开发库，然后从仓库根目录运行 `sh tools/build_native.sh`。附带 Linux x86-64 程序的发行压缩包可跳过构建。命令行程序已嵌入各自的参数，动态依赖系统图像解码库。

```sh
./build/swiftbox --mode quality --threshold .40 --out result.png examples/cyclist.webp
./build/swiftbox --classes
./build/swiftbox-mini --mode detail examples/cat.png
./build/swiftbox-nano --mode balanced examples/cyclist.jpg
./build/swiftbox-80 --mode quality examples/cyclist.jpg
```

主系列命令行和 Python 的默认档位为 `balanced`，阈值为 0.28。第一条命令使用网页默认的高精度档和阈值。每张图的 JSON 占一行，`rasters` 是每个视图实际使用的宽和高，`xyxy` 是旋正后原图的左、上、右、下边界，采用左闭右开区间。分数可用于排序。不同模型间的分数不能直接视为相同的正确概率。

### 从源码构建

使用 C++17、CMake 3.16 或更新版本。CLI 需要 JPEG 和 PNG 开发库，安装 pkg-config 和 libwebp 开发库可启用 WebP。只需要内存图像接口时，配置时加 `-DSB_CLI=OFF`。

```sh
cmake -S . -B out -DCMAKE_BUILD_TYPE=Release -DSB_EXTRA=ON
cmake --build out --parallel 4
ctest --test-dir out --output-on-failure
./out/swiftbox --mode quality examples/cyclist.jpg
```

C 接口见 [include/swiftbox.h](include/swiftbox.h)。用 `sb_create` 载入参数，`sb_settings` 取档位配置，`sb_detect` 传入 BGR、RGB、BGRA 或 RGBA 像素及字节步幅，最后用 `sb_destroy` 释放句柄。同一视频流复用一个句柄，并行流各自使用一个。20 类和 80 类各有一个同名 API 的动态库，请匹配相应的模型与库。

如需核对压缩源码，下面的单个 C++ 文件即可构建便携推理库。它与单独的 `.sbx` 文件合计为含参数源码大小。使用本包的 SBX8 参数与配套程序，旧格式参数需要对应版本的程序。

```sh
c++ -std=c++17 -O3 -ffast-math -fPIC -shared portable/swiftbox.cpp -o libportable.so
python tools/detect.py --library ./libportable.so --mode quality --threshold .40 examples/cyclist.jpg
```

### Python 和视频

需要 NumPy 和 OpenCV。图像与视频文件可使用 opencv-python-headless，桌面实时预览需要带图形界面的 OpenCV。以下命令默认加载 `build/` 中的库。若使用自行编译的版本，用 `--library` 指向对应动态库。

```sh
python tools/detect.py --mode detail --out boxes.png examples/cat.png
python tools/detect.py --mode quality --threshold .40 --out annotated.mp4 --json boxes.jsonl clip.mp4
python tools/detect.py --camera 0 --mode fast --show
python tools/compact_detect.py --model s10 examples/cyclist.webp
python tools/segment.py --duo examples/cyclist.webp --out work/duo-masks
python tools/segment.py --s10 examples/cyclist.webp --out work/s10-masks
python tools/segment.py examples/cyclist.webp --threshold .40 --out work/standard-masks
python tools/compact_detect.py --model weave examples/cyclist.jpg
python tools/compact_detect.py --model c100 examples/cyclist.jpg
python tools/compact_detect.py --model pin --assembly examples/cyclist.jpg
```

视频文件输出不含音轨。最后一条使用 Linux x86-64 的 BMI2 指令。省略 `--assembly` 即使用 C 实现。

```python
import sys
sys.path.insert(0, "python")
import cv2
from swiftbox import Detector

frame = cv2.imread("examples/cyclist.jpg")
with Detector(preset="quality", threshold=0.40) as detector:
    for b in detector.detect(frame):
        print(detector.names[b.label], b.score, (b.x0, b.y0, b.x1, b.y1))
    print(detector.rasters)
```

## 项目导航

| 路径 | 内容 |
| --- | --- |
| [src](src) · [include](include) | 可读的 C++ 实现、C 接口和命令行程序 |
| [models](models) · [portable](portable) | 完整二进制参数与压缩后的便携推理源码 |
| [mini](mini) · [mini/release](mini/release) | C 模板与拟合程序、含参数的独立 C 文件及对应的 Wasm |
| [S10](mini/s10) · [Duo](examples/duo.c) · [SwiftMask](mask) | 紧凑检测器、按框分割器、C 接口与拟合说明 |
| [web](web) · [tiny](tiny) | 手机页面、Wasm 入口、单文件生成器与极简成品 |
| [training](training) · [tools](tools) | 训练、量化、评估、字节统计及推理示例 |
| [benchmarks](benchmarks) | 跨数据集评测、神经网络对照、体积与时延复测 |
| [tests](tests) · [reports](reports) | 自动化测试、真实数据评测、内存与延时记录 |
| [examples/CREDITS.md](examples/CREDITS.md) | 示例图片来源 |

发行压缩包可用 `sha256sum --quiet -c SHA256SUMS` 校验。包内的 `python tests/release.py` 和 `python tools/sizes.py --check` 会核对模型、网页、源码与实测文件的指纹以及 Linux 二进制体积。自行构建的原生二进制大小受编译器和链接器版本影响。训练集、测试集和中间特征缓存均不随包分发。

在干净的 Git 检出目录中，执行 `python tools/distribute.py --out dist` 可从当前提交重建跨平台包。使用与发行版相同的工具链执行 `SB_STRIP=1 sh tools/build_native.sh` 后，打包命令加上 `--native` 即可带上 Linux x86-64 程序。
