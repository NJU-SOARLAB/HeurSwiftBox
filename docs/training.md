# 从公开照片到交付文件

以下命令都从 SwiftBox 项目根目录运行。仅试用网页或命令行时不需要数据集、训练库或 CUDA。

检测与分割程序的训练见下文。[跨数据集评测说明](../benchmarks/README.md)另列 27 款程序的下载校验、量化、逐类评测和计时命令。对照神经网络由独立的评测脚本运行，不参与 HeurSwiftBox 的拟合或网页推理。

## 实验环境

参考构建使用 Linux x86-64、GCC 13.3、CMake 3.28、Python 3.12、NumPy 2.2.6、SciPy 1.18.1、OpenCV 5.1.0、pybind11 3.1、pycocotools 2.0.11、Wasmtime 51.0、Node.js 24.22 和 Playwright 1.66。使用 CuPy 13.6 加速离线矩阵运算，推理只用 CPU。训练代码依赖 Linux 的编译工具、OpenMP 与多进程 fork。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r training/requirements.txt
python -m pip install ziglang==0.14.1 playwright==1.66.1
export SB_DATA="$PWD/data" SB_WORK="$PWD/work"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 SB_JOBS=8
mkdir -p "$SB_WORK"
```

在配有合适 CUDA 环境的机器上可以安装匹配的 CuPy 包。参考机器使用 24 GiB 显存。也可以设置 `export SB_CPU=1` 在 CPU 上拟合，耗时更长。不同硬件、BLAS、编译器优化和浮点舍入可能改变边界样本、离散码或树的分裂位置。如需重现交付文件的评测，先直接使用随包的程序和参数，并核对 SHA-256。

## 数据

使用 [PASCAL VOC](https://host.robots.ox.ac.uk/pascal/VOC/) 和 [COCO 2017](https://cocodataset.org/#download) 的官方划分。数据使用遵循各数据源的许可。原始包摘要在 [datasets.sha256](datasets.sha256)。推荐将 VOC 两个年份解压到同一个 VOCdevkit 目录，保留 COCO 的图像 ZIP，只解压标注。请保留原始 JPEG 及 ZIP 条目顺序。

```text
data/
  VOCdevkit/
    VOC2007/{Annotations,JPEGImages,ImageSets/Main}/
    VOC2012/{Annotations,JPEGImages,ImageSets/Main}/
  train2017.zip
  val2017.zip
  annotations/instances_train2017.json
  annotations/instances_val2017.json
```

- 20 类训练使用 VOC 2012 trainval 的 11,540 张照片及其翻转视图。VOC 2007 train 的 2,501 张图用于候选框与分数校准。VOC 2007 val 的 2,510 张图用于比较候选程序。VOC 2007 test 的 4,952 张图只用于冻结版本的报告和去重检查。
- 20 类主系列还使用 COCO train2017 中类别重叠的 46,000 张图。先保留至少有一个非 crowd 目标、其面积平方根占照片面积平方根至少 0.135 的照片。再从 77,015 张合格照片中剔除 18 张疑似近重复。去重时将图像缩到 32×32 灰度，取 DCT 左上角 8×8 系数的中位数二值指纹，对 VOC 2007 val、test 的原图与左右翻转图排除位差小于等于 7 的照片。这里只用像素和图片清单，不读保留集的类别或框。这个筛查无法保证排除所有近重复。
- COCO 80 类版按 train2017 图像 ID 对 20 取余。0 用于校准，1 用于选择超参数，其余用于拟合。内部校准和开发分别使用原 ZIP 前 60,000 个 JPEG 中的 2,998 张和 3,066 张。拟合划分覆盖整个训练归档。按前 60,000 张、接下来 24,000 张和剩余部分取出 53,936、21,542、30,927 张，合计 106,405 张。最后一组用五种较大的网格，中间一组另采困难样本。三值压缩使用 `--zero-limit .60`。最终用全部 5,000 张 val2017 图片和官方 pycocotools 计算边界框指标。
- 13 款独立 C 检测器使用 VOC 的训练图片，验证集选规则。S10 和 Duo 也使用上面筛选的 46,000 张 COCO 训练图。各自的搜索和拟合代码均在 `mini/`。骑行照片和猫照片用于功能检查。掩码实验还需解压 VOC 的 `ImageSets/Segmentation`、`SegmentationClass` 和 `SegmentationObject`。SwiftMask 拟合时排除文件名以 `2007_` 开头的 2012 分割照片。

标准版另从 COCO train2017 的完整归档中使用 ID 对 20 取余为 0 的 5,917 张照片做跨场景校准。它们全部通过了同样的像素去重筛查。即使图片里没有重合类别也保留，用于估计误报。另一组余数为 1 的照片用于开发。V11 的选择过程抽取了其中 1,750 张，范围与归档第 60,001 张 JPEG 起的 2,899 张复核图有交集。这一组结果只作内部诊断，采用 VOC 式匹配。正式跨数据集评测另用 COCO val2017 的全部 5,000 张图和 COCOeval。

训练时要额外保存局部特征。一次拟合标准版的临时文件约 32 GiB，多个模型的缓存会累积。磁盘有限时，逐项运行并将 `SB_WORK` 设到有足够空间的独立目录。

## 重建原生库与独立程序

```sh
cmake -S . -B out -DSB_EXTRA=ON -DSB_FOOTPRINT=ON -DCMAKE_BUILD_TYPE=Release
cmake --build out --parallel 4
ctest --test-dir out --output-on-failure
mkdir -p build
cp out/libswiftbox.so out/libswiftbox80.so out/libswiftmask.so build/
cp out/swiftbox out/swiftbox-mini out/swiftbox-nano out/swiftbox-80 build/
python tools/amalgamate.py
./out/footprint models/nano.sbx models/pocket.sbx models/swiftbox.sbx
./out/footprint80 models/coco80.sbx
```

`-DSB_PORTABLE=ON` 关闭 x86 专用优化，适合与压缩版 C++ 源码逐项比较。用 `-DSB_NO_AVX512=ON` 可单独检查 AVX2 路径。调试时可配置 `-DSB_ASAN=ON` 同时检查越界和未定义行为。发布版 Linux 可执行文件已用 `strip --strip-unneeded` 去掉调试符号。ARM 等其他架构需从源码构建。

## 重建网页

使用 ziglang 0.14.1 中的 C/C++ 编译器生成无系统依赖的 Wasm。发布版经 Binaryen 134 二次缩小，极简页面用 Terser 5.51.4。下面的命令会重建项目中的压缩程序与页面。训练缓存、工具链、原始照片和测试脚本都不进入线上页面。

```sh
npm install --prefix "$SB_WORK/web-tools" binaryen@134 terser@5.51.4
export WASM_OPT="$SB_WORK/web-tools/node_modules/.bin/wasm-opt"
export TERSER="$SB_WORK/web-tools/node_modules/.bin/terser"
bash web/build.sh --extra
sh mini/build.sh
python mask/build.py --check
python mask/combine.py --check
python mini/s10/package.py --check --readable "$SB_WORK/s10-readable.c"
sh mini/pin/build.sh
sh mini/seed/build.sh
python web/tiny.py
python web/bundle.py --extra --site "$SB_WORK/site/swiftbox" SwiftBox.html
```

最后两条汇编构建命令需要 Linux x86-64、GNU assembler、readelf 和 objcopy。其他系统重建网页时可沿用包内的两个 `.bin`。构建脚本检查 `.text` 无外部重定位。执行 Pin 汇编需要 BMI2，操作系统实际加载的是链接后的共享库。浏览器只执行 Wasm。

`web/bundle.py --only swiftbox standard.html` 可单独封装标准版。网站按需加载所选程序，主系列、S10 和 Duo 在 WebAssembly SIMD 不可用时改用标量内核，先探测支持情况再下载。Duo 直接加载包含检测和分割的同一个文件，独立相机页始终内嵌标量版本。网站资源带有内容摘要后缀。离线完整版内含各检测器、参数和源码，Duo 以带分割的一体版提供。更换文件后应重新评测再更新网页展示数据，标准版 Wasm 专项结果由参数与 Wasm 的联合 SHA-256 检查。

## 重新拟合

```sh
bash training/reproduce.sh swiftbox
bash training/reproduce.sh pocket
bash training/reproduce.sh nano
bash training/reproduce80.sh
bash mini/reproduce.sh all
```

三个 20 类主模型也可用 `bash training/reproduce.sh all` 顺序拟合。生成文件写在 `$SB_WORK` 中，不覆盖 `models/`。20 类或 80 类流程中断后，在代码、工具链和数据都相同的情况下，设置 `SB_RESUME=1` 并执行原命令可跳过已完整结束的步骤。改变任何配置时使用新的目录。用 `cmp models/swiftbox.sbx "$SB_WORK/swiftbox.sbx"` 直接比较二进制。独立 C 拟合器按源文件逐字节比对，也可单独传入 `c100`、`pin`、`seed`、`fold`、`byte`、`lite` 或 `sweep`。

20 类主系列的训练顺序如下。

1. 在训练照片上拟合粗筛规则与候选框树。用一组 4×4 局部块构造偶、奇对称的 PCA 投影和成对聚类中心。
2. 缓存不同尺寸、反射方向的候选框、标注扰动和背景样本。解带正则项的线性方程组，交替更新满足分类间隔的目标值。
3. 用第一版模型采集高分背景和得分偏低的正例。加入 COCO 重合类别的训练样本，再在较大尺度上进行第二轮挖掘。用五种额外尺度生成训练窗口，七种额外尺度采集困难窗口。
4. 按 64 个系数分组，从训练样本估计特征协方差，迭代选择三值系数和缩放值，减小量化前后的打分差。控制最终分类精度的是还原后的离散模板。
5. 用两个尺度分布的独立训练窗口拟合共享决策树。在拟合时第二组窗口权重为 0.72。对每张校准图运行 18 个视图，用几何、同类和异类得分修正最终排序。导出文件含全部常量表、投影、模板和校准参数。
6. V11 标准版的第 4 步使用 [paired_fit.py](../training/paired_fit.py) 生成的模板。在 1,471,579 个窗口上分别执行 130 轮和 167 轮间隔拟合。分两次启动进程以释放中间矩阵。按每类残差系数的标准差缩放第二组解，混入 72%。三值量化参数为 `--loops 10 --reg .17 --zero-limit .61`。第 5 步的重排树为 150 棵，学习率为 0.205。
7. 标准版在 VOC 2007 train 和 COCO 校准图片上都使用按分辨率加权的候选框。正则系数分别为 90 和 260。共享项、类别偏置和其他项分别混入第二组的 7.5%、25%、17.5%，再量化一次。`SB_CALIBRATION_VIEWS` 只在训练时导出校正前的加权候选，发布版保持完整的分数修正。
8. [localize.py](../training/localize.py) 在 VOC 2007 train 的输出框上学习两轮边界修正。每轮按当前框重新计算与标注的重合度，训练下限分别为 0.50 和 0.59，保留 4,743 和 3,656 个匹配框。每轮 202 个有符号单字节参数嵌入 SBX8。V11 加载器兼容不带这段数据的配套小模型。

### 独立 C 程序的拟合

运行 `bash mini/reproduce.sh s10` 或 `bash mini/reproduce.sh duo` 会在 `$SB_WORK/compact-fit` 同时重建两款紧凑检测器。也可以直接运行 `SB_WORK="$SB_WORK/s10-run" bash mini/s10/reproduce.sh`。为便于查错，脚本会对比两份完整的 C 文件及 [scores.json](../mini/s10/scores.json) 中的共享斜率。重建一体版另运行 `python mask/combine.py --check`。同机重跑的文件指纹见 [rebuild.json](../reports/development/rebuild.json)。

1. [拟合程序](../mini/s10/fit.py)先估计 10 个局部词和窗口筛选系数。在宽度 48、64、80、96 的四层网格上从训练图、困难负例和额外图像中采样，合计 1,548,375 个窗口。训练构建使用 `S10_TRAIN` 保留拟合时的循环与浮点归约顺序。启用快速浮点运算后，调整求和顺序也可能改变被选中的困难负例。
2. 两款模型共用连续线性模板。用窗口协方差交替求解三值系数、20 个类别增益和 96 个通道缩放量。[非零代价](../mini/s10/quantize.py)取 0.108 和 0.219，迭代七轮。Duo 偏向零系数，压缩后给分割器留出空间。
3. 在 VOC 2007 train 的 2,501 张图上使用正式的五层推理网格。按同类候选与标注框的 IoU 拟合 10 个分数斜率和 20 个截距。与普通标注的 IoU 大于 0.55 时，记录归一化边界误差，按类别求平均，合并水平两侧并分别保留上下两侧。最终存储 60 个单字节的校正量。
4. 在 VOC 2007 val 的 2,510 张图上比较网格、峰值排序、边界修正和稀疏程度。显示阈值在 0.05 至 0.90 间按 0.01 逐档比较，取汇总 F0.8 最高的一档，S10 取 0.20，Duo 取 0.21。见 [S10](../reports/development/s10-dev.json) 和 [Duo](../reports/development/duo-dev.json) 的 `threshold_counts` 与 `best_f08_threshold`。测试集的 mAP 按完整返回序列计算。
5. [打包器](../mini/s10/package.py)从 C 中解出三值符号，按二进制重新编码。Wasm 用 ThinLTO 和显式 SIMD，标量版本由同一套源码生成。[一体版](../mask/combine.py)合并两个入口并在预处理后核对词法序列。两种形式都计入所有参数。

[C100 的拟合脚本](../mini/c100/fit.py) 在 VOC 训练划分搜索每类的一个可打印字符。统计对应条带上红色通道最高位为 1 的像素数，在所有候选边距上计算软 IoU 得分，再对排序较靠前的响应增加权重。位掩码、异或形式和乘数通过验证集比较确定。运行 `bash mini/reproduce.sh c100` 可从图像重新选出 20 个字符并逐字节核对完整源文件。运行 `python tools/check_c100.py --save "$SB_WORK/shuffle.json"` 可独立核对位运算，并在 4,952 张测试照片间整体打乱分数和边距 1,000 次。

Sweep 与 Weave 使用 VOC 2007 train 和 VOC 2012 trainval 共 14,041 张照片。每张图先在 900 个候选窗口中抽取训练样本，合计 880,432 个。Weave 还会用首轮的三值模板遍历全部候选窗口。对与标注重叠较低的背景，采集各类最强误报和总体得分最高的 16 个候选。对与标注充分重合的前景，同时取难例和容易的样本。去除同图内重复窗口后得到 545,092 个追加样本，第二轮拟合把它们的权重乘以 0.8。最后重新量化，从训练图片估计各类的得分偏置。

训练和推理使用不同密度的窗口。发布时只有一个线性模板和一套推理程序。旧模板、追加窗口和原图不会写入 C 字符串。用 `SB_WORK=/path/to/empty-dir bash mini/reproduce.sh sweep` 可以同时重建这两个独立 C 文件并核对字节。

## 评测与交叉检查

刚克隆 Git 仓库时可以先用 `python tests/release.py --portable` 和 `python tools/sizes.py --check --portable`。它们只需 Python 标准库，跳过 Git 中没有的 Linux 可执行文件与共享库大小。以下两条无选项的校验命令针对附带预编译文件的发行包。

```sh
python tools/sizes.py --check
python tests/release.py
bash tools/evaluate.sh voc
bash tools/evaluate.sh web
bash tools/evaluate.sh coco
bash tools/evaluate.sh web-coco
bash tools/evaluate.sh mini
python tools/paired.py --save "$SB_WORK/paired.json"
python tools/check_domain.py --cache "$SB_WORK/transfer-blocks" --save "$SB_WORK/transfer.json"
python tools/bench.py --model models/swiftbox.sbx models/pocket.sbx models/nano.sbx models/coco80.sbx --resolution 640x480 1280x720 --photos 128 --loops 256 --warmup 32 --save "$SB_WORK/latency.json"
python mini/bench.py --assembly --save "$SB_WORK/mini-latency.json"
python tools/bench_wasm.py --compare build/swiftbox-scalar.wasm --save "$SB_WORK/wasm-latency.json"
python tools/bench_wasm.py --s10 --photos 128 --warmup 32 --loops 512 --save "$SB_WORK/s10-latency.json"
python tools/bench_wasm.py --duo --photos 128 --warmup 32 --loops 512 --save "$SB_WORK/duo-latency.json"
python mini/s10/ablation.py --jobs 8 --save "$SB_WORK/s10-ablation.json"
```

若本地有 V11 标签，可在同一个 V8 进程中交替测量两个版本和 Duo。每帧把完全相同的像素交给三个程序，轮换先后顺序。每个检测器都在自己的最高分框上计时一次掩码。发布记录来自固定逻辑核心，其他设备按本机条件选择核心编号。省略 `--compare` 可只测当前的两个模型。

```sh
git show v11.0.0:mini/release/s10.wasm > "$SB_WORK/previous-s10.wasm"
taskset --cpu-list 20 python tools/bench_wasm.py --compact-pair --photos 128 --warmup 32 --loops 512 \
  --compare "$SB_WORK/previous-s10.wasm" --save "$SB_WORK/compact-interleaved.json"
```

`tools/evaluate.sh` 输出到 `$SB_WORK/evaluation`，也可指定 `SB_OUTPUT`。VOC、COCO 和 Wasm 的分块缓存放在各自的 `blocks` 子目录。保持环境和数据不变即可从中断处继续。升级工具链、重写解码逻辑或更换数据集时请指定新的输出目录。

`web` 和 `mini` 还会在 VOC 2007 分割测试集上用冻结的预测框测掩码 AP。`web-coco` 对标准版、S10、Duo 和 Weave 各自的冻结检测列表分别计算 COCO 边界框、自动掩码和填满框的掩码指标。手工提示的 mIoU 另见 [SwiftMask 指南](../mask/README.md)。若只需要边界框，直接运行对应的 `tools/eval_wasm.py`、`mini/test_c.py` 或 `tools/eval_coco.py` 即可。

下列命令从完整的预测重算三款紧凑版。S10 和 Duo 校验 C、SIMD Wasm 和标量 Wasm，Duo 还会逐图核对检测专版与一体版。成对重采样统一使用 0.28 的阈值比较召回率和精确率，网页默认阈值另行报告。归档里还保留了 V11 的 S10 排名记录。直接运行 `python tools/paired.py --archive reports/mini/paired.npz --all-pairs` 可复核包含上一版的完整区间，无需下载数据集。

```sh
d="$SB_WORK/evaluation/compact"
python mini/test_c.py --models s10 duo --split dev --save "$SB_WORK/validation.json"
python mini/test_c.py --models weave duo s10 --split test --prediction-dir "$d"
python tools/audit_voc.py "$d/s10-test.npz" --save "$d/audit-s10.json"
python tools/audit_voc.py "$d/duo-test.npz" --web-threshold --save "$d/audit-web-duo.json"
python tools/paired.py --build "weave=$d/weave-test.npz" "duo=$d/duo-test.npz" "s10=$d/s10-test.npz" \
  --cut 28 --all-pairs --archive "$d/paired.npz" --save "$d/paired.json"
```

需要和旧版逐图比较时，在上面的 `--build` 参数中，紧跟 Weave 加入 `"v11=/path/to/v11/s10-test.npz"`。原始 V11 的预测可以在该标签的独立目录用 `python mini/test_c.py --models s10 --split test --prediction-dir /path/to/v11` 重建。主系列的 0.40 阈值归档可用 `--base 旧归档.npz --build v11=预测.npz --archive 新归档.npz` 追加，程序会核对逐图标注数量与阈值。

完成 20 类主模型的拟合后，`$SB_WORK/extra-ids.npy` 会保留所用的 46,000 个 COCO 图片 ID。用以下命令筛查近重复对结果的影响。它不会修改主评测的样本或分数。

```sh
SB_COCO=0 SB_COCO_FROM=0 SB_COCO_LIMIT=0 python tools/audit_overlap.py \
  "$SB_WORK/evaluation/web/swiftbox-quality.npz" --calibration --save "$SB_WORK/overlap.json"
```

`bash tools/evaluate.sh coco` 先评测全部 80 类，再用 `tools/eval_coco.py --shared` 比较标准版和扩展版都支持的 20 类。`web-coco` 运行相同的高精度档评测，直接实例化网页的 Wasm。两者都保留全部 5,000 张图，每图先截取分数最高的 100 个检测结果，再按类别筛选。类别别名沿用 [extra.py](../training/extra.py) 中的映射。另在 COCO 训练归档保留的 3,066 张开发图上检查过视图合并的方向，这组照片不属于 val2017。

独立汇编比对会检测主机能力。主模型评测复用 C 接口，逐次检查实际视图尺寸。网页专项使用 Wasmtime 直接实例化网站交付的 Wasm，输入为 OpenCV 解码后转换的 RGBA。图像解码、画布重采样和浏览器实现差异会使具体分数略有变化。网页的阈值曲线由同一轮测试的排序和匹配结果生成，随包的 `threshold_counts` 依次记录阈值乘 100、命中框数和误检框数。

[tools/paired.py](../tools/paired.py) 只需 NumPy 和随包的排名档案就能重新计算配对区间。将每类的命中记为正图号、误检记为负图号，按分数降序保存。每次有放回抽取整张图，所有版本复用同一组重复次数。归档不含照片。若已用多个版本的 `eval_wasm.py` 生成相同评测集的预测文件，可通过 `--build old=old.npz new=new.npz --archive comparisons.npz` 重新做匹配。

```sh
python tests/smoke.py --bin out
python tests/compact.py
bash tests/tiny_bounds.sh
node tests/wasm.cjs
node tests/wasm.cjs --stress --save "$SB_WORK/memory.json"
python tests/web_smoke.py SwiftBox.html
python tests/masks.py
python tests/masks_coco.py
python tests/masks_web.py SwiftBox.html
python tests/tiny_web.py
python tests/source_web.py
python tests/pareto_web.py
sh training/build.sh
PYTHONPATH=build:training:tools:python python tests/training_checks.py
cmake -S . -B reference -DSB_EXTRA=ON -DSB_PORTABLE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build reference --parallel 4
python tests/packing.py --lib-dir reference --voc 3
```

运行本地 Jekyll 站点后，可用 `python tests/gallery_web.py --origin http://127.0.0.1:8080/swiftbox/` 检查样例切换、语言、参数保留、文件上传、缩略图与按需加载。

网页测试会启动独立的本机 Chromium 或 Chrome，使用模拟相机和合成短视频。视频测试需要 FFmpeg。它们检查组件交互、语言、输出坐标、文件体积和相机资源回收。真机温度、功耗、摄像头权限、Safari 的行为和手机帧率仍需在具体设备上测试。
