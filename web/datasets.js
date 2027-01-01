'use strict';
const $ = (id) => document.getElementById(id);
const D = JSON.parse($('data').textContent),
  models = D.models;
const names = Object.keys(D.zh),
  modelIds = Object.keys(models);
// Mirror web/benchmarks.py. Keep all ten decimals of the downloads. Use
// arithmetic rather than shifts, which truncate JavaScript numbers to 32 bits.
function unpack(row) {
  const data = atob(row.series);
  let offset = 0;
  const get = () => {
    let n = 0;
    for (let base = 1; offset < data.length; base *= 128) {
      const byte = data.charCodeAt(offset++);
      n += base * (byte & 127);
      if (byte < 128) return n;
    }
    throw new Error('Truncated result');
  };
  const columns = Object.keys(row.metrics).map((key) => D.metrics.indexOf(key) + 2);
  row.per = Array.from({ length: row.scope }, () => {
    const item = [get(), get()];
    for (const column of columns) {
      const n = get();
      item[column] = n === 0 ? null : (n - 1) / D.scale;
    }
    return item;
  });
  if (offset < data.length) {
    row.curve = [0, 1].map(() => {
      const counts = [get()];
      for (let i = 1; i <= 100; i++) counts.push(counts[i - 1] - get());
      return counts;
    });
    row.at25 = row.per.map(() => [get(), get()]);
  }
  if (offset !== data.length) throw new Error('Invalid result length');
  delete row.series;
}
D.rows.forEach(unpack);
function systemEnglish() {
  for (const lang of navigator.languages?.length ? navigator.languages : [navigator.language]) {
    const part = String(lang).toLowerCase().split(/[-_]/)[0];
    if (['zh', 'cmn', 'yue'].includes(part)) return false;
    if (part === 'en') return true;
  }
  return true;
}
let en = systemEnglish(),
  manual = false;
const t = (zh, english) => (en ? english : zh);
const dictionary = {
  frontier: ['帕累托前沿', 'Pareto frontier'],
  basis: ['计量方式', 'Size basis'],
  limit: ['体积上限', 'File budget'],
  try: ['试用识别器', 'Try demo'],
  title: ['检测与分割实测', 'Detection & segmentation benchmarks'],
  download: ['下载数据', 'Download'],
  dataset: ['数据集', 'Dataset'],
  scope: ['评测范围', 'Class scope'],
  boxes: ['目标检测', 'Detection'],
  masks: ['分割', 'Segmentation'],
  change: ['切换模型 ↑', 'Change models ↑'],
  allSets: ['全部测试', 'All tests'],
  allModels: ['全部模型', 'Models'],
  details: ['评测指标', 'Metrics'],
  byClass: ['逐类表现', 'Classes'],
  speed: ['速度与内存', 'Speed'],
  method: ['测法', 'Methods'],
  cut: ['显示阈值', 'Score threshold'],
  reset: ['重置', 'Reset'],
  sizeSpeed: ['体积、速度与内存', 'Storage, speed & memory'],
  files: ['数据与复现', 'Results & reproducibility'],
  notes: ['评测方法与限制', 'Protocol & limitations'],
  csv: ['汇总 CSV ↓', 'Summary CSV ↓'],
  classCsv: ['逐类 CSV ↓', 'Per-class CSV ↓'],
  bundle: ['离线评测包 ↓', 'Offline ZIP ↓'],
  json: ['完整 JSON ↓', 'Full JSON ↓'],
  source: ['复现代码 ↗', 'Run the suite ↗'],
  top: ['回到顶部 ↑', 'Back to top ↑'],
  share: ['分享当前对比', 'Share this comparison'],
};
const groups = {
  natural: ['通用摄影', 'Everyday scenes'],
  shift: ['COCO-O 跨场景', 'COCO-O domains'],
  art: ['绘画与漫画', 'Art & comics'],
  street: ['行人与交通', 'Pedestrians & traffic'],
  dawn: ['DAWN 道路天气', 'DAWN road conditions'],
  odinw: ['ODinW 小样本', 'Small ODinW tests'],
  target: ['主目标定位', 'Target localization'],
  pixels: ['像素级分割', 'Pixel-level masks'],
};
const sets = {
  voc07: ['natural', 'VOC 2007 · 测试', 'VOC 2007 · test', 'VOC 2007'],
  coco: ['natural', 'COCO 2017 · 验证', 'COCO 2017 · val', 'COCO 2017'],
  rem: ['natural', 'COCO-ReM · 重标注', 'COCO-ReM · relabeled', 'COCO-ReM'],
  oid: ['natural', 'Open Images · 验证', 'Open Images · val', 'Open Images'],
  night: ['natural', 'ExDark · 夜景', 'ExDark · low light', 'ExDark'],
  nyu: ['natural', 'NYU Depth V2 · 室内', 'NYU Depth V2 · indoor', 'NYU Depth V2'],
  sketch: ['shift', 'COCO-O · 素描', 'COCO-O · sketch'],
  weather: ['shift', 'COCO-O · 恶劣天气', 'COCO-O · weather'],
  cartoon: ['shift', 'COCO-O · 卡通', 'COCO-O · cartoon'],
  painting: ['shift', 'COCO-O · 绘画', 'COCO-O · painting'],
  tattoo: ['shift', 'COCO-O · 纹身', 'COCO-O · tattoo'],
  handmake: ['shift', 'COCO-O · 手工制品', 'COCO-O · handmade'],
  clipart: ['art', 'Clipart1k · 剪贴画', 'Clipart1k · test', 'Clipart1k'],
  watercolor: ['art', 'Watercolor2k · 水彩', 'Watercolor2k · test', 'Watercolor2k'],
  comic: ['art', 'Comic2k · 漫画', 'Comic2k · test', 'Comic2k'],
  peopleart: ['art', 'People-Art · 艺术作品', 'People-Art · artwork', 'People-Art'],
  penn: ['street', 'Penn-Fudan · 行人', 'Penn-Fudan · pedestrians', 'Penn-Fudan'],
  crowd: ['street', 'CrowdHuman · 拥挤人群', 'CrowdHuman · val', 'CrowdHuman'],
  mots: ['street', 'MOTS20 · 行人视频帧', 'MOTS20 · pedestrians', 'MOTS20'],
  kitti: ['street', 'KITTI · 街景', 'KITTI · street scenes', 'KITTI'],
  drone: ['street', 'VisDrone · 验证', 'VisDrone · val'],
  dronetest: ['street', 'VisDrone · 开发测试', 'VisDrone · test-dev'],
  fog: ['dawn', 'DAWN · 雾天', 'DAWN · fog'],
  rain: ['dawn', 'DAWN · 雨天', 'DAWN · rain'],
  sand: ['dawn', 'DAWN · 沙尘', 'DAWN · sand'],
  snow: ['dawn', 'DAWN · 雪天', 'DAWN · snow'],
  thermal: ['odinw', 'ODinW · 热成像', 'ODinW · thermal'],
  vehicles: ['odinw', 'ODinW · 车辆', 'ODinW · vehicles'],
  aerial: ['odinw', 'ODinW · 港口航拍', 'ODinW · maritime'],
  cub: ['target', 'CUB-200-2011 · 鸟类', 'CUB-200-2011 · birds', 'CUB-200-2011'],
  pets: ['pixels', 'Oxford-IIIT Pet · 猫狗', 'Oxford-IIIT Pet · test', 'Oxford-IIIT Pet'],
  ade: ['pixels', 'ADE20K · 语义分割', 'ADE20K · semantic', 'ADE20K'],
};
function datasetLabel(key, short = false) {
  return (short && sets[key][3]) || sets[key][en ? 2 : 1];
}
function method(r) {
  const masks = r.task === 'mask';
  const name = r.split;
  if (name === 'voc07')
    return masks
      ? t(
          '在 VOC 2007 分割测试子集上自动出框、分类并生成掩码。忽略边界上的未标注像素，每个实例至多命中一次。',
          'Automatic boxes, classes and masks on the VOC 2007 segmentation test subset. Void boundary pixels are ignored and each instance can be matched once.',
        )
      : t(
          'VOC 2007 官方测试划分。按类别匹配框，忽略困难目标。使用 11 点插值，和 COCO 的 101 点算法不同。',
          'The official VOC 2007 test split. Match boxes by class, ignore difficult objects and use 11 recall points. COCO uses 101 points.',
        );
  if (name === 'coco')
    return t(
      '完整 val2017，包括没有所选类别的照片。先保留每图分数最高的 100 个预测，再筛选评测类别。',
      'All of val2017, including photos with no objects of the selected classes. Keep the top 100 predictions per image before class filtering.',
    );
  if (name === 'rem')
    return t(
      '沿用 COCO val2017 的同一批照片和预测，仅替换为 COCO-ReM 修订标注。用于比较标注差异，不计为新照片。',
      'Same COCO val2017 photos and predictions, rescored against COCO-ReM annotations. This measures annotation sensitivity and adds no new photos.',
    );
  if (name === 'oid')
    return (
      t(
        'V5 验证标注。按类别层级扩展标注，跳过未经核验的类别，保留已确认的负例。',
        'V5 validation annotations. Expand the class hierarchy, ignore unverified classes and keep verified negatives. ',
      ) +
      (masks
        ? t(
            '没有实例掩码的框和群体框按忽略规则处理。',
            'Unmasked objects and group boxes follow ignore rules.',
          )
        : t('一个群体框最多算一次命中。', 'A group box can yield at most one match.')) +
      t(
        ' 这是映射类别的复测，不是挑战赛官方成绩。',
        ' This is a mapped subset evaluation, separate from the challenge leaderboard.',
      )
    );
  if (name === 'night')
    return t(
      'ExDark 官方低照度测试划分。通用桌子与餐桌含义不同，排除桌子类别。全部可比类别比共同类别多出杯子。',
      'The official ExDark low-light test split. Generic tables are excluded because they differ from dining tables. The broader class set adds cup.',
    );
  if (sets[name][0] === 'shift')
    return t(
      'COCO-O 的一个独立场景。未出现的类别不参与平均，分母是该场景实际有标注的类别数。',
      'One domain of COCO-O. Only classes with eligible ground truth in this domain enter the mean.',
    );
  if (name === 'peopleart')
    return t(
      '只评测 People-Art 测试划分中的艺术作品和漫画，保留无人的负样本。排除来自 VOC 2012 的 49 张照片，避免和训练来源重叠。困难标注不计分。',
      'Artwork and cartoons in the People-Art test split, including negative images. We exclude 49 VOC 2012 photos to avoid a training source. Difficult instances are ignored.',
    );
  if (name === 'crowd')
    return t(
      'CrowdHuman 验证集的人体全身框，裁到画面内。按 COCO 方式处理忽略区域，每图最多评 100 个候选。密集场景可能触及候选上限。此处不评头框、可见框或跟踪。',
      'CrowdHuman validation, full-body boxes clipped to the frame. Use COCO crowd handling and up to 100 predictions per image. This cap can limit recall in dense crowds. No head, visible-body or tracking score.',
    );
  if (name === 'mots')
    return t(
      'MOTS20 的四段公开训练视频仅用于外部测试。逐帧独立分割行人，忽略区域按 COCO 群体掩码处理。相邻帧高度相关，成绩不衡量跨帧跟踪。',
      'Four labeled MOTS20 training videos used for external evaluation only. Segment pedestrians independently per frame, using COCO crowd masks for ignored regions. Neighboring frames are correlated. This measures no tracking.',
    );
  if (name === 'nyu')
    return t(
      'NYU Depth V2 官方测试划分。仅用室内 RGB 照片，不给深度。由可见实例掩码导出紧框，只保留类别含义明确的映射。',
      'The NYU Depth V2 test split, using only indoor RGB images. No depth input. We derive tight boxes from visible instance masks and keep unambiguous label mappings.',
    );
  if (sets[name][0] === 'dawn')
    return t(
      'DAWN 第三版的完整天气分组，用作外部测试。共同类别为人、自行车、汽车、摩托车、公交车，扩展范围加卡车。缺少标注的类不计入 AP 均值。雪天额外的一处火车标注未纳入六类。',
      'An entire weather group from DAWN v3, used only for evaluation. Shared labels are person, bicycle, car, motorcycle and bus. All mapped labels add truck. Classes without examples do not contribute to AP. The single train annotation in snow is outside the six classes.',
    );
  if (name === 'thermal')
    return t(
      'ODinW Thermal Dogs and People 测试集。热成像中的狗和人合计 27 个标注，仅 20 张图。少数预测就能明显改变成绩。',
      'ODinW Thermal Dogs and People test split. Just 27 dog and person labels across 20 thermal images. A few predictions can change the score considerably.',
    );
  if (name === 'aerial')
    return t(
      'ODinW Aerial Maritime Drone 只用分块测试集。汽车 5 个、船 3 个，排除码头等类别。样本极少，保留所有无目标图块。结果只适合检查失败案例。',
      'ODinW Aerial Maritime Drone, tiled test split only. Five cars and three boats, excluding docks and other classes. Negative tiles are retained. This tiny sample is only a diagnostic.',
    );
  if (name === 'vehicles')
    return t(
      'ODinW Vehicles Open Images 的 416×416 测试照片。评公交车、汽车与摩托车，扩展范围加卡车。救护车单独标注，不并入汽车。',
      'The 416×416 ODinW Vehicles Open Images test split. Evaluate buses, cars and motorcycles, with trucks in the wider scope. Ambulances have a separate label and are excluded.',
    );
  if (name === 'cub')
    return t(
      'CUB-200-2011 的每张测试图标注一只主鸟。只评价模型分数最高的鸟，漏检记零。它衡量已知存在鸟时的定位质量，无法反映其他类别的误报。居中构图会有利于固定框策略。',
      'CUB-200-2011 has one annotated target bird per test image. We score the highest-ranked bird and count a miss as zero. This measures localization given that a bird is present. It ignores false alarms of other classes, and centered framing can favor fixed boxes.',
    );
  if (sets[name][0] === 'art')
    return t(
      '仅使用作者的 test 划分。用 VOC 框格式和 11 点法统一复测，另列连续积分 AP，不使用只有图片标签的 extra 数据。',
      'Author-defined test split only. We use VOC boxes and report both 11-point and integral AP. The extra split with image-level tags is excluded.',
    );
  if (name === 'penn')
    return t(
      '使用公开集全部 170 张图。当前版本补标 78 名行人，共 423 个实例。由实例掩码导出紧框，按 COCO 规则评测单类。',
      'All 170 public images. The current release adds 78 pedestrians for 423 instances. We derive tight boxes from masks and use single-class COCO evaluation.',
    );
  if (name === 'kitti')
    return t(
      'KITTI 公开标注的 200 张训练图只用于外部评测。合并行人和骑行者，按实例掩码导出紧框。采用 COCO 指标，与 KITTI 排行榜分开。',
      'The 200 labeled KITTI training images are used for external evaluation only. Merge person and rider, derive boxes from masks and apply COCO metrics separately from the KITTI leaderboard.',
    );
  if (name === 'drone' || name === 'dronetest')
    return t(
      'VisDrone 2019 航拍迁移测试。合并两种行人标注，忽略区域按人群处理。用 COCO 指标复测，不采用原榜单的十类协议。',
      'VisDrone 2019 aerial transfer. Both person categories are merged and ignored regions use crowd handling. These are COCO metrics on a subset of the ten official labels.',
    );
  if (name === 'pets')
    return t(
      '每图只选分数最高的猫或狗，不给提示框。忽略未知边界，漏检或物种错误记零，按图平均。',
      'Select only the highest-scoring cat or dog per image, with no box prompt. Ignore uncertain boundaries. Misses and species errors score zero. Average over images.',
    );
  return t(
    'ADE20K 验证集语义分割迁移。保留分数 ≥ 0.25 的实例，重叠处取高分者。逐类汇总所有照片的像素，忽略未标注像素。',
    'Semantic transfer to ADE20K validation. Keep instances scoring ≥ 0.25. The higher score wins at overlapping pixels. Pool pixels by class across images, excluding void.',
  );
}
function metricName(id, r) {
  const voc = r.protocol === 'voc11',
    oid = r.protocol === 'oid';
  const translations = {
    AP: 'AP50–95',
    AP50: voc ? 'mAP@50' : oid ? 'AP50' : 'AP50',
    AP75: voc ? 'mAP@75' : 'AP75',
    APs: t('AP · 小目标', 'AP · small'),
    APm: t('AP · 中目标', 'AP · medium'),
    APl: t('AP · 大目标', 'AP · large'),
    AR1: 'AR@1',
    AR10: 'AR@10',
    AR100: 'AR@100',
    ARs: t('AR · 小目标', 'AR · small'),
    ARm: t('AR · 中目标', 'AR · medium'),
    ARl: t('AR · 大目标', 'AR · large'),
    integral50: t('积分 AP50', 'Integral AP50'),
    integral75: t('积分 AP75', 'Integral AP75'),
    mIoU: 'mIoU',
    dice: 'Dice',
    IoU50: t('IoU ≥ 0.50 的比例', 'IoU ≥ 0.50 rate'),
    IoU75: t('IoU ≥ 0.75 的比例', 'IoU ≥ 0.75 rate'),
    fgIoU: t('忽略物种的前景 IoU', 'Species-agnostic IoU'),
    species: t('物种正确率', 'Species accuracy'),
    coverage:
      r.protocol === 'target'
        ? t('有鸟预测的比例', 'Bird predicted')
        : t('有猫狗预测的比例', 'Cat or dog predicted'),
    pxPrecision: t('像素精确率', 'Pixel precision'),
    pxRecall: t('像素召回率', 'Pixel recall'),
  };
  return translations[id] || id;
}
function protocol(r) {
  if (r.protocol === 'voc11') return t('VOC 11 点', 'VOC 11-pt');
  if (r.protocol === 'oid') return t('Open Images 积分', 'Open Images integral');
  if (r.protocol === 'target') return t('主目标定位', 'Localization');
  if (r.protocol === 'trimap') return t('按图平均', 'Per image');
  if (r.protocol === 'semantic') return t('语义分割', 'Semantic');
  return 'COCOeval';
}
function explanation(r) {
  if (r.protocol === 'target')
    return r.task === 'mask'
      ? t(
          '每张图与标注的多数票前景比较，灰度值 ≥ 128 为前景。按图片平均，漏检也计入分母。',
          'Compare with the majority foreground mask at luminance ≥ 128. Each image counts once, including misses.',
        )
      : t(
          '计算预测鸟框与图中主鸟框的 IoU 和 Dice，按图片取平均。达标比例包含所有漏检。',
          'Average box IoU and Dice against the primary bird over all images. Success rates include misses in the denominator.',
        );
  if (r.protocol === 'voc11')
    return t(
      'mAP 采用 VOC 2007 的 11 个召回点。积分 AP 用完整精确率–召回率曲线。IoU 必须严格大于标注阈值。',
      'mAP uses 11 recall points. Integral AP uses the full precision–recall curve. IoU must be strictly greater than the stated threshold.',
    );
  if (r.protocol === 'oid')
    return t(
      'AP50 按 VOC 2010 积分法计算。检测时群体框用交集占预测框的比例匹配。AP75 是更严格的补充测量。',
      'AP50 uses VOC 2010 integration. Detection groups are matched by intersection over the prediction area. AP75 is an extra, stricter measurement.',
    );
  if (r.protocol === 'trimap')
    return t(
      'Dice 和 mIoU 均考虑物种是否正确。前景 IoU 只看前景范围。物种正确率的分母是 3,669 张测试图。',
      'Dice and mIoU require the right species. Foreground IoU ignores species. Species accuracy includes all 3,669 images.',
    );
  if (r.protocol === 'semantic')
    return t(
      'mIoU 和 Dice 按类别等权平均。像素精确率与召回率也是逐类平均。只评测映射成功的类别，保留其余已标注像素作背景。',
      'IoU, Dice, pixel precision and recall are class means. Only mapped categories are scored. Other labeled pixels remain background.',
    );
  return t(
    'AP50–95 对 0.50 至 0.95 的十个 IoU 阈值取平均。AR 是每类每图保留至多 1、10 或 100 个预测时的平均召回。小、中、大目标按 32² 和 96² 像素面积分界。',
    'AP50–95 averages over ten IoU thresholds from 0.50 to 0.95. AR caps predictions per image and class at 1, 10 or 100. Object areas use the COCO boundaries of 32² and 96² pixels.',
  );
}
