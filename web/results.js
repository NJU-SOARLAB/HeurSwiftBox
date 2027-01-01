const params = new URLSearchParams(location.search);
const budgets = [100, 1000, 5000, 10000, 50000, 100000, 200000, 500000, 1000000, 2000000, 5000000, 15000000];
const state = {
  task: params.get('task') === 'mask' ? 'mask' : 'box',
  key: Object.hasOwn(sets, params.get('set')) ? params.get('set') : 'voc07',
  scope: params.get('scope') === 'full' ? 'full' : 'common',
  a: params.get('a') || 'max',
  b: params.get('b') || '',
  cut: /^\d{1,3}$/.test(params.get('cut')) ? Math.min(+params.get('cut'), 100) : 25,
  metric: params.get('byClass') || 'AP50',
  across: params.get('across') || 'main',
  filter: Object.hasOwn(groups, params.get('group')) ? params.get('group') : 'all',
  rankMetric: params.get('metric') || 'AP50',
  axis: ['cpu','web','p95','fps','rss'].includes(params.get('axis')) ? params.get('axis') : 'size',
  limit: budgets.includes(+params.get('budget')) ? +params.get('budget') : 10000,
  basis: ['source', 'gzip'].includes(params.get('basis')) ? params.get('basis') : 'bytes',
  order: ['size', 'time', 'browser'].includes(params.get('order')) ? params.get('order') : 'score',
  classOrder: 'gap',
  all: false,
};
const esc = (x) =>
  String(x).replace(
    /[&<>"']/g,
    (l) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[l],
  );
const fmt = (n) => Number(n).toLocaleString(en ? 'en-US' : 'zh-CN');
const fixed = (n, digits = 2) => Number(n).toFixed(digits);
const bytes = (n) => fmt(n) + ' B';
const pct = (n) => (n == null ? '—' : fixed(n * 100) + '%');
const delta = (n, d = 2) =>
  n == null ? '—' : (Math.abs(n) < 0.5 * 10 ** -d ? '' : n > 0 ? '+' : '−') + fixed(Math.abs(n), d);
const pp = (n) => delta(n * 100) + t(' 个百分点', ' pp');
const shade = (n) => (Math.abs(n) < 0.00005 ? '' : n > 0 ? 'pos' : 'neg');
const link = (url, title) =>
  `<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${esc(title)} ↗</a>`;
const getPrice = (key, task = state.task) => models[key][task === 'mask' ? 'mask_cost' : 'box'];
const select = (id, options, value) => {
  const s = $(id);
  s.replaceChildren();
  for (const [k, label] of options) s.add(new Option(label, k));
  s.value = value;
};
const primary = (r) => ('mIoU' in r.metrics ? 'mIoU' : 'AP50');
const intervals = (row) => {
  const group = D.bootstrap?.groups[[row.split, row.task, row.view].join('-')];
  return group?.differences[state.a]?.[state.b] ? group : null;
};
const nameOf = (k) => models[k].name;
function sourceLink(key, compact = false) {
  const name = key === 'swiftmask' ? 'SwiftMask' : nameOf(key);
  const caption = key === 'swiftmask' ? name : t('查看源码', 'View source');
  const label = esc(t('查看 ' + name + ' 源码', 'View ' + name + ' source'));
  return `<a class="open-code" href="#code-${key}" aria-haspopup="dialog" title="${label}" aria-label="${label}">${compact ? '' : caption}</a>`;
}
const stats = new Map();
for (const r of D.rows) {
  const id = r.task + ':' + r.split + ':' + r.view;
  if (!stats.has(id)) stats.set(id, new Map());
  stats.get(id).set(r.model, r);
}
const rowsFor = (key = state.key, scope = state.scope) => stats.get(state.task + ':' + key + ':' + scope);
const eligible = () => Object.keys(sets).filter((k) => rowsFor(k, 'common')?.size > 1);
function grouped(id, options, labels, current) {
  const el = $(id);
  el.replaceChildren();
  for (const [title, keys] of options) {
    if (!keys.length) continue;
    const section = document.createElement('optgroup');
    section.label = title;
    for (const key of keys) section.append(new Option(labels(key), key));
    el.append(section);
  }
  el.value = current;
}
function getPair() {
  const rows = rowsFor();
  return [rows.get(state.a), rows.get(state.b)];
}
function syncUrl() {
  const p = new URLSearchParams({
    task: state.task,
    set: state.key,
    scope: state.scope,
    a: state.a,
    b: state.b,
  });
  if (state.axis !== 'size') p.set('axis', state.axis);
  if (state.cut !== 25) p.set('cut', state.cut);
  if (state.across !== 'main') p.set('across', state.across);
  if (state.filter !== 'all') p.set('group', state.filter);
  if (state.limit !== 10000) p.set('budget', state.limit);
  if (state.basis !== 'bytes') p.set('basis', state.basis);
  if (state.order !== 'score') p.set('order', state.order);
  if (state.rankMetric !== primary(getPair()[0])) p.set('metric', state.rankMetric);
  if (state.metric !== primary(getPair()[0])) p.set('byClass', state.metric);
  const url = '?' + p;
  if (location.protocol === 'https:' || location.protocol === 'http:')
    history.replaceState(null, '', url + location.hash);
  return location.protocol === 'file:'
    ? 'https://www.soar-lab.org/swiftbox/benchmarks/' + url
    : location.origin + location.pathname + url;
}
function choose() {
  const keys = eligible();
  if (!keys.includes(state.key)) state.key = keys[0];
  if (!(rowsFor()?.size > 1)) state.scope = 'common';
  const rows = rowsFor(),
    available = [...rows.keys()];
  const swift = available.filter((k) => models[k].family === 'swift');
  const neural = available
    .filter((k) => models[k].family === 'nn')
    .sort((a, b) => getPrice(a).bytes - getPrice(b).bytes);
  if (!rows.has(state.a)) state.a = swift[0] || available[0];
  if (!rows.has(state.b) || state.b === state.a)
    state.b = neural.find((k) => k !== state.a) || available.find((k) => k !== state.a);
  grouped(
    'dataset',
    Object.entries(groups).map(([g, n]) => [t(...n), keys.filter((k) => sets[k][0] === g)]),
    (k) => datasetLabel(k),
    state.key,
  );
  const scopes = [['common', t('共同类别', 'Shared')]];
  if (rowsFor(state.key, 'full')?.size > 1) scopes.push(['full', t('全部可比类别', 'All mapped')]);
  select('scope', scopes, state.scope);
  $('scope').disabled = scopes.length < 2;
  const opts = [
    [t('HeurSwiftBox · 无神经网络', 'HeurSwiftBox · non-neural'), swift],
    [t('神经网络 · 按体积排序', 'Neural · by size'), neural],
  ];
  grouped('modelA', opts, nameOf, state.a);
  grouped('modelB', opts, nameOf, state.b);
  $('tasks')
    .querySelectorAll('button')
    .forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.task === state.task)));
  $('modelA').setAttribute('aria-label', t('模型 A', 'Model A'));
  $('modelB').setAttribute('aria-label', t('模型 B', 'Model B'));
  $('share').setAttribute('aria-label', t(...dictionary.share));
  $('share').title = t(...dictionary.share);
  $('tasks').setAttribute('aria-label', t('评测任务', 'Task'));
  $('dataset').title = datasetLabel(state.key);
  $('scope').title =
    state.scope === 'full'
      ? t('只显示能覆盖全部映射类别的模型', 'Only models covering all mapped classes')
      : t('只统计双方都能输出的类别', 'Only shared categories count');
  $('draft').hidden = !D.draft;
  const n = D.audit ? fmt(D.audit.distinct) : null;
  $('summary').textContent = [
    fmt(modelIds.length) + t(' 款程序', ' models'),
    fmt(Object.keys(D.splits).length) + t(' 个评测分组', ' evaluation groups'),
    n ? n + t(' 张不同图片', ' distinct images') : null,
    t('纯 CPU', 'CPU only'),
  ]
    .filter(Boolean)
    .join('  ·  ');
  const baseline = neural[0];
  const published = neural.find((key) => !models[key].local_ptq);
  const targets = [
    [baseline, t('实测最小', 'Smallest tested')],
    [published, t('公开文件最小', 'Smallest published file')],
    [neural.includes('fast') && 'fast',t('FastestDet 官方 FP32','FastestDet FP32 · original')],
  ];
  $('shortcuts').innerHTML = neural.length
    ? `<span>${t('B 快选', 'Set B')}</span>` +
      targets
        .filter(([key]) => key)
        .map(
          ([key, title]) =>
            `<button aria-pressed="${key === state.b}" title="${title} · ${nameOf(key)}" data-pick="${key}">${title}</button>`,
        )
        .join('')
    : '';
  for (const id of ['a', 'b']) {
    const key = state[id],
      base = models[key],
      row = rows.get(key);
    const price = getPrice(key).bytes,
      score = row.metrics[primary(row)];
    const meta =
      base.family === 'swift'
        ? t('Wasm 含参数', 'Wasm + data')
        : key === 'v2'
          ? t('ncnn 图和权重', 'ncnn model')
          : t('ONNX 图和权重', 'ONNX model');
    const home = key === 'max' ? 'swiftbox' : key;
    const target =
      base.family === 'swift'
        ? `https://www.soar-lab.org/swiftbox/?model=${home}${state.task === 'mask' ? '&task=segment' : ''}`
        : base.source;
    const action = base.family === 'swift' ? t('试用', 'Try') : t('权重来源', 'Weights');
    const maskLink = state.task === 'mask' && base.family === 'swift' && key !== 'duo'
      ? sourceLink('swiftmask') : '';
    const srcCost = state.task === 'mask' ? base.mask_source_bytes : base.source_bytes;
    const extra =
      base.family === 'swift'
        ? `${t('含参数源码', 'Source + data')} <b>${bytes(srcCost)}</b>`
        : base.local_ptq
          ? t('本地量化', 'Locally quantized')
          : t('公开权重', 'Published weights');
    const shape = base.shape === '18 × ≥320' ? t('18 视图 · 短边 ≥320', '18 views · ≥320 px') : base.shape;
    const addon =
      key === baseline
        ? t('实测最小神经网络', 'Smallest neural model tested')
        : key === published
          ? t('最小公开神经网络文件', 'Smallest published neural file')
          : key === 'c100'
            ? t('每类仅一个框', 'One box per class')
            : key === 'duo'
              ? t('已含分割', 'Masks included')
              : state.task === 'mask' && base.family === 'swift'
                ? t('含 SwiftMask', 'With SwiftMask')
                : '';
    $('model' + id.toUpperCase()).title = base.name;
    $(id).innerHTML =
      `<div class="caption"><span>${base.classes}${t(' 类', ' classes')} · ${shape}</span>${link(target, action)}</div>
      <div class="card-stats"><div><small>${meta}</small><strong class="${price > 999999 ? 'long' : ''}">${fmt(price)}<span class="unit"> B</span></strong></div>
      <div class="score"><small>${metricName(primary(row), row)}</small><strong>${pct(score)}</strong></div></div>
      <div class="meter" aria-hidden="true"><span style="width:${score * 100}%"></span></div>
      <p class="mini">${extra}${addon ? ' · <b>' + addon + '</b>' : ''}</p>
      <div class="read-links">${sourceLink(key)}${maskLink}</div>`;
  }
  const [a, b] = getPair(),
    main = primary(a),
    diff = a.metrics[main] - b.metrics[main];
  const p = getPrice(state.a).bytes,
    q = getPrice(state.b).bytes;
  const ratio = Math.max(p, q) / Math.min(p, q);
  const smaller =
    p === q
      ? t('两者大小相同', 'Same size')
      : `<b class="${p < q ? 'b' : 'a'}">${p < q ? 'B' : 'A'}</b> = ${fixed(ratio)} × ${p < q ? 'A' : 'B'} · ${t('相差 ', 'gap ')}${bytes(Math.abs(p - q))}`;
  const ci = intervals(a)?.differences[state.a]?.[state.b];
  const interval = ci
    ? `<p class="hint">${t('差值的 95% 配对区间', 'Paired 95% interval for the difference')} ${delta(ci[1] * 100)} ${t('至', 'to')} ${pp(ci[2])} · ${fmt(D.bootstrap.draws)} ${t('次按图重采样', 'image resamples')}${ci[1] <= 0 && ci[2] >= 0 ? t('，区间包含零。', ' · includes zero.') : ''}</p>`
    : '';
  $('gap').innerHTML =
    `<div class="gap-main"><span>${smaller}</span><span>${metricName(main, a)}&nbsp; A − B &nbsp;<strong class="diff ${shade(diff)}">${pp(diff)}</strong></span></div>${interval}`;
  const eligibleCount = a.verified_images
    ? fmt(a.verified_images) + ' / ' + fmt(a.photos) + t(' 张可评分', ' eligible images')
    : fmt(a.photos) + t(' 张图', ' images');
  const classText =
    a.classes + (a.classes === a.scope ? '' : ' / ' + a.scope) + t(' 类有标注', ' labeled classes');
  $('meta').innerHTML =
    `<strong>${eligibleCount}</strong><span>${classText}</span><span>${fmt(a.gt)} ${units(a)}</span><span>${protocol(a)}</span>${link(D.sources[state.key], t('数据来源', 'Dataset'))}`;
  const budget = t(
    '体积按原始文件计算。神经网络另需运行库和后处理。',
    'Raw file sizes. Neural models also require a runtime and postprocessing.',
  );
  const audit = D.audit?.splits[a.split];
  const repeated =
    audit && audit.distinct < a.photos
      ? t(
          `本划分按 ${fmt(a.photos)} 个原始条目计分，其中 ${fmt(audit.distinct)} 张图片的像素互不相同。`,
          `This split scores all ${fmt(a.photos)} entries, representing ${fmt(audit.distinct)} distinct decoded images.`,
        )
      : '';
  $('rule').innerHTML =
    `${method(a)} ${repeated} ${budget} <a href="#time">${t('查看分项', 'See breakdown')} ↓</a>`;
  if (a.protocol === 'semantic') {
    $('rule').innerHTML += ' <a href="#code-semantic" aria-haspopup="dialog">' + t('语义分割评测源码', 'Semantic evaluation code') + '</a>';
  }
  const caps = [
    state.task === 'box'
      ? t('检测框', 'Boxes')
      : a.protocol === 'trimap'
        ? t('宠物前景', 'Pet foreground')
        : a.protocol === 'target'
          ? t('主鸟前景', 'Target bird mask')
          : a.protocol === 'semantic'
            ? t('语义掩码', 'Semantic masks')
            : t('自动实例掩码', 'Automatic instance masks'),
    datasetLabel(a.split),
    classText,
  ];
  document.querySelectorAll('.sub').forEach((el) => (el.textContent = caps.join(' · ')));
  const keyHtml = `<span class="a"><i>A</i>${nameOf(state.a)}</span><span class="b"><i>B</i>${nameOf(state.b)}</span>`;
  document.querySelectorAll('.legend').forEach((el) => (el.innerHTML = keyHtml));
}
function units(r) {
  if (r.protocol === 'semantic') return t('标注像素', 'labeled pixels');
  if (r.protocol === 'trimap') return t('只宠物', 'pets');
  if (r.protocol === 'target') return t('只鸟', 'birds');
  if (r.task === 'box') return t('个有效框', 'eligible boxes');
  return t('个实例', 'instances');
}
function setTable() {
  const list = [];
  const keys = eligible();
  const filters = [['all', t('全部分组', 'All groups') + ' · ' + keys.length]];
  for (const [g, title] of Object.entries(groups)) {
    const count = keys.filter((key) => sets[key][0] === g).length;
    if (count) filters.push([g, t(...title) + ' · ' + count]);
  }
  if (!filters.some(([k]) => k === state.filter)) state.filter = 'all';
  select('setGroup', filters, state.filter);
  $('setGroup').setAttribute('aria-label', t('筛选场景', 'Filter by group'));
  const visible = keys.filter((k) => state.filter === 'all' || sets[k][0] === state.filter);
  const options = [
    ['main', t('各任务主指标', 'Primary metric')],
    ['AP50', 'AP50'],
    ['AP75', 'AP75'],
    ['AP', 'AP50–95'],
    ['APs', t('小目标 AP', 'Small AP')],
    ['APm', t('中目标 AP', 'Medium AP')],
    ['APl', t('大目标 AP', 'Large AP')],
    ['AR1', 'AR@1'],
    ['AR10', 'AR@10'],
    ['AR100', 'AR@100'],
    ['precision', t('精确率', 'Precision')],
    ['recall', t('召回率', 'Recall')],
    ['f1', 'F1'],
  ];
  options.push(['mIoU', 'mIoU'], ['dice', 'Dice']);
  const valid = options.filter(
    ([metric]) =>
      metric === 'main' ||
      visible.some((key) => {
        const a = (rowsFor(key) || rowsFor(key, 'common'))?.get(state.a);
        return ['precision', 'recall', 'f1'].includes(metric) ? a?.curve : a?.metrics[metric] != null;
      }),
  );
  if (!valid.some(([key]) => key === state.across)) state.across = 'main';
  select('setMetric', valid, state.across);
  $('setMetric').setAttribute('aria-label', t('跨数据集指标', 'Metric across datasets'));
  const diagnostic = ['precision', 'recall', 'f1'].includes(state.across);
  const cutoff = fixed(state.cut / 100);
  const label = options.find(([k]) => k === state.across)[1];
  for (const key of visible) {
    const rows = rowsFor(key) || rowsFor(key, 'common');
    const a = rows?.get(state.a),
      b = rows?.get(state.b);
    if (!a || !b) continue;
    const k = state.across === 'main' ? primary(a) : state.across;
    const value = (r) => {
      if (!diagnostic) return r.metrics[k];
      if (!r.curve) return null;
      const [precision, recall, f1] = operatingPoint(r);
      return { precision, recall, f1 }[k];
    };
    const m = value(a),
      n = value(b);
    list.push({ key, a, b, k, m, n, d: m == null || n == null ? null : m - n });
  }
  $('setHint').textContent =
    (diagnostic
      ? t(
          '当前阈值为 ' + cutoff + '，可在评测指标中调节。',
          'The score threshold is ' + cutoff + '. Adjust it under Metrics. ',
        )
      : '') +
    t(
      '点选任一行查看详情。只比较同一行的分数，差值单位是百分点。',
      'Choose a row for details. Compare scores within a row. Differences are in percentage points.',
    ) +
    (list.some(({ d }) => d == null)
      ? t(' 横线表示该指标不适用。', ' A dash means this metric does not apply.')
      : '');
  $('setTable').innerHTML =
    `<table><thead><tr><th>${t('数据集', 'Dataset')}</th><th class="desk">${t('图片', 'Images')}</th><th class="desk">${t('类别', 'Classes')}</th><th class="desk">${t('指标', 'Metric')}</th><th>A</th><th>B</th><th class="track-td">B ← &nbsp; → A</th><th>A − B</th></tr></thead><tbody>${list
      .map(({ key, a, k, m, n, d }) => {
        const selected = key === state.key;
        const metric = diagnostic ? label + ' · ' + cutoff : metricName(k, a);
        const ratio = d == null ? 0 : 50 * Math.abs(d);
        const total = fmt(a.verified_images || a.photos);
        const count = a.classes === a.scope ? a.classes : a.classes + '/' + a.scope;
        return `<tr data-set="${key}" class="${selected ? 'active' : ''}"><td><button class="visit" ${selected ? 'aria-current="true"' : ''}>${datasetLabel(key, true)}${selected ? '<span class="current"> ✓</span>' : ''}</button><small class="compact-meta">${total} · ${count}${t(' 类', ' cls')} · ${metric}</small></td>
        <td class="desk">${total}</td><td class="desk">${count}</td><td class="desk">${metric}<small class="secondary">${protocol(a)}</small></td><td class="a">${pct(m)}</td><td class="b">${pct(n)}</td>
        <td class="track-td"><div class="delta-track"><i class="${d > 0 ? 'a' : 'b'}" style="width:${ratio}%"></i></div></td><td class="diff ${shade(d)}">${d == null ? '—' : delta(d * 100)}</td></tr>`;
      })
      .join('')}</tbody></table>`;
}
function jump() {
  $('compare').scrollIntoView({ block: 'start' });
}
const drawFrontier = paretoChart($('chart'));
function plotModels(metric) {
  const axes = [
    ['size', t('文件大小', 'File size')],
    ['cpu', t('CPU 延迟 · P50', 'CPU · P50')],
    ['web', t('浏览器延迟 · P50', 'Web · P50')],
    ['p95', t('CPU 延迟 · P95', 'CPU · P95')],
    ['fps', t('CPU 吞吐量', 'CPU · FPS')],
    ['rss', t('峰值内存', 'Peak RSS')],
  ];
  const basis = $('basis').selectedOptions[0].text;
  if (state.basis !== 'bytes') axes[0][1] = basis;
  select('plotAxis', axes, state.axis);
  $('plotAxis').setAttribute('aria-label',t('横轴 · 计算成本','Horizontal axis · cost'));
  const rows = [];
  let excluded = 0;
  for (const [key,r] of rowsFor()) {
    const cpu = D.timing.cpu[key]?.[state.task];
    const x = {
      size: state.basis === 'source'
        ? models[key][state.task === 'box' ? 'source_bytes' : 'mask_source_bytes']
        : getPrice(key)[state.basis],
      cpu: cpu?.p50,
      p95: cpu?.p95,
      web: D.timing.browser[key]?.[state.task]?.p50,
      fps: cpu?.fps,
      rss: cpu?.peak_rss / 1048576,
    }[state.axis];
    const y = r.metrics[state.rankMetric];
    if(!Number.isFinite(x) || x<=0 || y==null) {excluded++;continue;}
    rows.push({key, x, y, family:models[key].family, name:nameOf(key)});
  }
  drawFrontier({
    rows, metric, axis:state.axis, limit:state.limit, a:state.a, b:state.b,
    title:datasetLabel(state.key) + ' · ' + $('plotAxis').selectedOptions[0].text,
    pick:key=>pickModel(key,false),
  });
  const axisNote = {
    size: $('chart').querySelector('.pc-limit')
      ? t('虚线标出 '+bytes(state.limit)+' 的体积预算。', 'The dashed line marks the '+bytes(state.limit)+' budget. ') : '',
    cpu: t('横轴为单线程 CPU 的中位延迟。', 'Median single-thread CPU latency. '),
    p95: t('横轴为单线程 CPU 的第 95 百分位延迟。', '95th percentile single-thread CPU latency. '),
    web: t('横轴为桌面 Chrome 的中位延迟。', 'Median latency in desktop Chrome. '),
    fps: t('横轴为单线程 CPU 每秒处理的图片数。', 'Images per second on one CPU thread. '),
    rss: t('横轴为进程峰值驻留内存，含运行时。', 'Peak process resident memory, including the runtime. '),
  }[state.axis];
  const missing = excluded ? t('缺少可比数据，略去 '+excluded+' 款。', excluded+' omitted for missing data. ') : '';
  const note = state.axis==='size' && state.basis==='source'
    ? t('仅含有 C/C++ 源码与参数计数的程序，得分使用对应 Wasm。','Measured C/C++ plus data only. Scores use the corresponding Wasm. ')
    : state.axis==='size' && state.basis==='gzip' ? t('各文件分别用 gzip 9 级压缩。','Each file uses gzip level 9. ') : '';
  $('plotNote').textContent = axisNote + note + missing + t(
    '实心点位于前沿，再改善一项就需要牺牲另一项。点按切换模型，重复点按可选重叠的点。',
    'Filled markers are on the frontier. Improving one metric costs you on the other. Tap again to cycle through nearby points.',
  );
}
function ranking() {
  const [a] = getPair();
  select(
    'basis',
    [
      ['bytes', t('原始文件', 'Raw files')],
      ['source', t('含参源码', 'Source + data')],
      ['gzip', t('gzip 压缩后', 'Gzip files')],
    ],
    state.basis,
  );
  const cost = (key) =>
    state.basis === 'source'
      ? models[key][state.task === 'box' ? 'source_bytes' : 'mask_source_bytes']
      : getPrice(key)[state.basis];
  const candidates = [...rowsFor()].filter(([key]) => cost(key) != null);
  const options = [...new Set([primary(a), ...Object.keys(a.metrics)])].filter((k) =>
    candidates.some(([, r]) => r.metrics[k] != null),
  );
  if (!options.includes(state.rankMetric)) state.rankMetric = primary(a);
  const k = state.rankMetric,
    m = metricName(k, a);
  select(
    'rankMetric',
    options.map((id) => [id, metricName(id, a)]),
    k,
  );
  $('rankMetric').setAttribute('aria-label', t('排行指标', 'Ranking metric'));
  const web = state.order === 'browser';
  const table = candidates.map(([key, r]) => ({
    key,
    value: r.metrics[k],
    cost: cost(key),
    latency: D.timing[web ? 'browser' : 'cpu'][key]?.[state.task]?.p50,
  }));
  select(
    'order',
    [
      ['score', t('精度优先', 'Accuracy first')],
      ['size', t('体积优先', 'Smallest first')],
      ['time', t('CPU 速度', 'CPU speed')],
      ['browser', t('浏览器速度', 'Web speed')],
    ],
    state.order,
  );
  $('order').setAttribute('aria-label', t('模型排序', 'Model order'));
  const order = {
    score: (a, b) => (b.value ?? -1) - (a.value ?? -1),
    size: (a, b) => a.cost - b.cost,
    time: (a, b) => (a.latency ?? Infinity) - (b.latency ?? Infinity),
  };
  table.sort(order[web ? 'time' : state.order]);
  select(
    'limit',
    budgets.map((n) => [String(n), bytes(n)]),
    String(state.limit),
  );
  const fitting = table
    .filter((r) => r.value != null && r.cost <= state.limit)
    .sort((a, b) => order.score(a, b) || order.size(a, b));
  const best = fitting[0],
    smallest = table.slice().sort(order.size)[0];
  if (best) {
    const label = t(
      '预算内 ' + fitting.length + ' 款里，' + m + ' 最高的是 ',
      'Best ' + m + ' among ' + fitting.length + ' within budget · ',
    );
    $('best').innerHTML =
      `${label}<button class="quiet" data-best="${best.key}">${nameOf(best.key)} ↗</button> <b>${pct(best.value)}</b> · ${bytes(best.cost)}`;
  } else {
    $('best').textContent =
      t('所选范围内没有文件符合预算。最小的 ', 'No file fits. The smallest, ') +
      nameOf(smallest.key) +
      t(' 需要 ', ', needs ') +
      bytes(smallest.cost) +
      t('。', '.');
  }
  plotModels(m);
  const body = table
    .map(({ key, value, cost, latency }) => {
      const side = key === state.a ? 'a' : key === state.b ? 'b' : '';
      const prefix = side ? side.toUpperCase() + ' · ' : '';
      return `<tr class="${side ? 'selected ' + side : ''}"><td><div class="rank-model"><button class="model-btn" data-key="${key}">${prefix}${nameOf(key)}</button>${sourceLink(key, true)}</div></td><td class="num">${fmt(cost)}</td><td><b>${pct(value)}</b></td><td>${latency ? fixed(latency, 1) : '—'}</td></tr>`;
    })
    .join('');
  $('rankTable').innerHTML =
    `<table><thead><tr><th>${t('模型', 'Model')}</th><th>${t('字节', 'Bytes')}</th><th>${m}</th><th>${web ? 'Web' : 'CPU'}<small class="secondary">P50 ms</small></th></tr></thead><tbody>${body}</tbody></table>`;
  if (web)
    $('plotNote').textContent += t(
      ' Web 列为桌面 Chrome 的单线程延迟。横线表示该模型没有浏览器实测。',
      ' Web lists single-thread latency in desktop Chrome. A dash marks an untested browser version.',
    );
}
function comparison(rows, classes = '') {
  const results = rows
    .map(([label, v, w, type, desc]) => {
      const present = v != null && w != null;
      const d = present ? v - w : null;
      const format = (value) => {
        if (value == null) return '—';
        switch (type) {
          case 'pct':
            return pct(value);
          case 'count':
            return fmt(value);
          case 'time':
            return fixed(value) + ' ms';
          case 'speed':
            return fixed(value, 1);
          case 'rate':
            return fixed(value, 3);
          case 'ram':
            return fixed(value / 1048576, 1);
          case 'bytes':
            return fmt(value);
          default:
            return esc(value);
        }
      };
      let diff = '—';
      if (present && type !== 'text') {
        if (type === 'pct') diff = delta(d * 100);
        else if (type === 'ram') diff = delta(d / 1048576, 1);
        else if (type === 'count' || type === 'bytes')
          diff = (d > 0 ? '+' : d < 0 ? '−' : '') + fmt(Math.abs(d));
        else diff = delta(d, type === 'time' ? 2 : type === 'rate' ? 3 : 1);
      }
      return `<tr><td>${esc(label)}${desc ? '<small class="secondary">' + esc(desc) + '</small>' : ''}</td><td class="a">${format(v)}</td><td class="b">${format(w)}</td><td class="diff">${diff}</td></tr>`;
    })
    .join('');
  return `<table class="numbers ${classes}"><thead><tr><th>${t('指标', 'Metric')}</th><th>A</th><th>B</th><th>A − B</th></tr></thead><tbody>${results}</tbody></table>`;
}
function operatingPoint(r) {
  const cut = state.cut;
  const tp = r.curve[0][cut],
    fp = r.curve[1][cut],
    fn = r.gt - tp;
  return [
    tp / Math.max(1, tp + fp),
    tp / Math.max(1, r.gt),
    (2 * tp) / (tp + fp + r.gt),
    tp,
    fp,
    fn,
    fp / (r.verified_images || r.photos),
  ];
}
function diagnostic() {
  const [a, b] = getPair();
  $('operating').hidden = !a.curve;
  if (!a.curve) return;
  const cut = state.cut;
  const u = operatingPoint(a),
    v = operatingPoint(b);
  const labels = [
    t('精确率', 'Precision'),
    t('召回率', 'Recall'),
    'F1',
    t('正确 TP', 'True positives'),
    t('误检 FP', 'False positives'),
    t('漏检 FN', 'Misses'),
  ];
  $('cutNum').textContent = fixed(cut / 100);
  $('cut').value = cut;
  $('cut').setAttribute('aria-valuetext', fixed(cut / 100));
  $('opHint').textContent = t(
    'IoU 0.50，跨类别汇总。模型分数未经统一校准。竖线标记当前阈值，移动阈值不改变 AP。',
    'Micro-averaged at IoU 0.50. Scores are not calibrated across models. The vertical line tracks the selected threshold. AP stays fixed.',
  );
  const info = labels.map((x, i) => [x, u[i], v[i], i < 3 ? 'pct' : 'count']);
  info.push([t('每图误检', 'FP / image'), u[6], v[6], 'rate']);
  $('diagnostic').innerHTML = comparison(info);
  const x = (i) => 42 + 3.53 * i,
    y = (v) => 195 - v * 163;
  let svg = `<svg viewBox="0 0 420 233" role="img" aria-label="${t('两模型 F1 随阈值变化', 'F1 versus score threshold for A and B')}"><text x="11" y="17">F1</text>`;
  for (const i of [0, 25, 50, 75, 100]) {
    svg += `<path d="M42 ${y(i / 100)} H395" stroke="var(--line)"/><text x="35" y="${y(i / 100) + 4}" text-anchor="end">${i}%</text><text x="${x(i)}" y="214" text-anchor="middle">${i / 100}</text>`;
  }
  svg += `<path d="M${x(cut)} 26 V195" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="3 3"/>`;
  for (const [r, color] of [
    [a, 'a'],
    [b, 'b'],
  ]) {
    const line = r.curve[0].map((tp, i) => (2 * tp) / (tp + r.curve[1][i] + r.gt));
    const points = line.map((v, i) => x(i).toFixed(2) + ',' + y(v).toFixed(2)).join(' ');
    svg += `<polyline points="${points}" fill="none" stroke="var(--${color})" stroke-width="2.6" stroke-linejoin="round"/>
      <circle cx="${x(cut)}" cy="${y(line[cut])}" r="5" fill="var(--${color})" stroke="var(--paper)" stroke-width="1.5"/>`;
  }
  $('profile').innerHTML = svg + '</svg>';
}
function metrics() {
  const [a, b] = getPair();
  const keys = [...new Set([primary(a), ...Object.keys(a.metrics)])];
  $('quality').innerHTML = comparison(keys.map((k) => [metricName(k, a), a.metrics[k], b.metrics[k], 'pct']));
  const ci = intervals(a);
  $('intervals').hidden = !ci;
  if (ci) {
    const header = metricName('AP50', a) + ' · 95%';
    const slices = [
      ['A', ci.scores[state.a], pct],
      ['B', ci.scores[state.b], pct],
      ['A − B', ci.differences[state.a][state.b], (x) => delta(x * 100)],
    ];
    $('intervals').innerHTML =
      `<table><thead><tr><th>${header}</th><th>${t('实测', 'Observed')}</th><th>${t('下限', 'Lower')}</th><th>${t('上限', 'Upper')}</th></tr></thead><tbody>` +
      slices
        .map(
          ([label, values, format]) =>
            `<tr><td>${label}</td>${values.map((v) => '<td>' + format(v) + '</td>').join('')}</tr>`,
        )
        .join('') +
      '</tbody></table><p class="note">' +
      t(
        '按图片配对重采样 2,000 次。A − B 的单位为百分点，每次重采样都用同一批图片计算两者之差。',
        '2,000 paired image resamples. A − B is measured in percentage points, using the same images for both methods in each draw.',
      ) +
      '</p>';
  } else $('intervals').replaceChildren();
  $('protocol').textContent =
    explanation(a) +
    t(
      ' 百分比指标作差时以百分点计。横线表示该项不适用或没有有效标注。',
      ' Percentage differences are in points. A dash means unavailable or no eligible ground truth.',
    );
  diagnostic();
}
function classes() {
  const [a, b] = getPair();
  const options = D.metrics.filter((id) => Object.hasOwn(a.metrics, id));
  const labels = {
    tp: t('命中 TP', 'Hits TP'),
    fp: t('误报 FP', 'False alarms'),
    fn: t('漏检 FN', 'Misses FN'),
    precision: t('精确率', 'Precision'),
    recall: t('召回率', 'Recall'),
    f1: 'F1',
  };
  if (a.at25) options.push(...Object.keys(labels));
  if (!options.includes(state.metric)) state.metric = primary(a);
  const count = ['tp', 'fp', 'fn'].includes(state.metric);
  const special = Object.hasOwn(labels, state.metric);
  $('classHint').hidden = !special;
  $('classHint').textContent = special
    ? t(
        '逐类统计固定使用分数 ≥ 0.25、IoU 0.50，与上方可调的整体阈值分开。未命中数等于有效标注数减去命中数。',
        'Per-class counts use score ≥ 0.25 at IoU 0.50, independent of the overall slider. Misses equal eligible targets minus hits.',
      )
    : '';
  select(
    'classMetric',
    options.map((id) => [id, labels[id] ? labels[id] + ' · 0.25' : metricName(id, a)]),
    state.metric,
  );
  $('classMetric').setAttribute('aria-label', t('逐类指标', 'Per-class metric'));
  select(
    'classOrder',
    [
      ['gap', t('差距最大', 'Largest gap')],
      ['a', t('A 从高到低', 'A descending')],
      ['b', t('B 从高到低', 'B descending')],
      ['gt', t('标注最多', 'Most labels')],
    ],
    state.classOrder,
  );
  $('classOrder').setAttribute('aria-label', t('类别排序', 'Class order'));
  const ix = D.metrics.indexOf(state.metric) + 2;
  const measure = (r, i) => {
    if (!special) return r.per[i][ix];
    const [tp, fp] = r.at25[i],
      n = r.per[i][1];
    return {
      tp,
      fp,
      fn: n - tp,
      precision: tp / Math.max(1, tp + fp),
      recall: n ? tp / n : null,
      f1: n ? (2 * tp) / (tp + fp + n) : null,
    }[state.metric];
  };
  const show = count ? fmt : pct;
  const group = a.per.map((x, i) => {
    const label = names[x[0]],
      y = measure(b, i),
      v = measure(a, i),
      d = y == null || v == null ? null : v - y;
    return { name: en ? label.replaceAll('_', ' ') : D.zh[label], n: x[1], v, y, d };
  });
  const order = {
    gap: (z) => (z.d == null ? -1 : Math.abs(z.d)),
    a: (z) => z.v ?? -1,
    b: (z) => z.y ?? -1,
    gt: (z) => z.n,
  }[state.classOrder];
  group.sort((x, y) => order(y) - order(x));
  const rows = (state.all ? group : group.slice(0, 12))
    .map(
      ({ name, n, v, y, d }) =>
        `<tr><td>${esc(name)}<span class="secondary compact-meta class-count">${fmt(n)}</span></td><td class="class-n">${fmt(n)}</td><td class="a">${show(v)}</td><td class="b">${show(y)}</td><td class="diff ${shade(d)}">${d === null ? '—' : count ? delta(d, 0) : delta(d * 100)}</td></tr>`,
    )
    .join('');
  $('classTable').innerHTML =
    `<table><thead><tr><th>${t('类别', 'Class')}</th><th class="class-n">${units(a)}</th><th>A</th><th>B</th><th>A − B</th></tr></thead><tbody>${rows}</tbody></table>`;
  $('moreClasses').hidden = group.length <= 12;
  $('moreClasses').textContent = state.all
    ? t('收起类别 ↑', 'Show fewer ↑')
    : t('显示全部 ' + group.length + ' 类 ↓', 'Show all ' + group.length + ' classes ↓');
}
function performanceTables() {
  const a = models[state.a],
    b = models[state.b],
    us = getPrice(state.a),
    them = getPrice(state.b);
  const mask = state.task === 'mask';
  const source = (m) => (mask ? m.mask_source_bytes : m.source_bytes);
  const engine = (m) => (m.family === 'swift' ? 'Wasm' : m.engine === 'ncnn' ? 'ncnn' : 'ONNX');
  const size = D.meta.ort ? Object.values(D.meta.ort).reduce((total, item) => total + item.bytes, 0) : null;
  const runtime = (m) => (m.family === 'swift' ? 0 : m.engine === 'ncnn' ? null : size);
  const modelRows = [
    [t('已计入的文件', 'Artifact'), engine(a), engine(b), 'text'],
    [t('文件大小 · B', 'Raw bytes'), us.bytes, them.bytes, 'bytes'],
    [t('检测数据 · B', 'Model data · B'), a.params, b.params, 'bytes'],
    [t('gzip · B', 'gzip bytes'), us.gzip, them.gzip, 'bytes'],
    [t('含参源码 · B', 'Source + data · B'), source(a), source(b), 'bytes'],
    [
      t('共享推理库 · MiB', 'Web runtime · MiB'),
      runtime(a),
      runtime(b),
      'ram',
      t('浏览器另计', 'Browser only'),
    ],
    [t('输出类别', 'Output classes'), a.classes, b.classes, 'count'],
    [t('输入像素', 'Input pixels'), a.shape, b.shape, 'text'],
  ];
  if (a.native_text || b.native_text) {
    modelRows.push([
      t('x86-64 代码 · B', 'x86-64 text · B'),
      a.native_text?.bytes,
      b.native_text?.bytes,
      'bytes',
      t('仅检测，含参数', 'Boxes only, with data'),
    ]);
  }
  if (a.convolutions || b.convolutions) {
    const mmacs = (m) => (m.conv_macs ? m.conv_macs / 1e6 : null);
    modelRows.push(
      [t('卷积层数', 'Convolutions'), a.convolutions, b.convolutions, 'count'],
      [t('卷积参数量', 'Conv. parameters'), a.conv_parameters, b.conv_parameters, 'count'],
      [t('卷积乘加 · 百万次', 'Conv. MMACs'), mmacs(a), mmacs(b), 'speed', t('单张输入', 'One image')],
    );
  }
  $('costs').innerHTML =
    comparison(modelRows, 'compact') +
    `<p class="note">${t(
      'HeurSwiftBox 计入 Wasm 和全部参数。分割加计 SwiftMask 的 1,512 B，Duo 已内嵌，不重复计算。神经网络只计图和权重，未加运行库、解码和后处理。gzip 按文件分别以 9 级压缩。Nano、Pocket、Max 和 COCO 80 使用 18 个视图，每个视图短边至少 320 像素。',
      'HeurSwiftBox includes Wasm and all parameters. Masks add 1,512 B for SwiftMask unless already bundled in Duo. Neural sizes cover graph and weights, excluding runtime, decoding and postprocessing. gzip level 9 is applied per file. Nano, Pocket, Max and COCO 80 run 18 views at a minimum of 320 px per short side.',
    )} ${t('检测数据一行单列 C 字符串表、SBX 参数文件、ONNX 初始化张量或 ncnn 权重，均为文件内已有的内容。', 'Model data lists the detector’s C literal, SBX parameter file, ONNX initializers or ncnn binary. These bytes are already included in the raw sizes.')}</p>` +
    (a.convolutions || b.convolutions
      ? `<p class="note">${t('卷积参数量包含核与偏置。乘加次数按原网络的实际张量形状估算，只计卷积和转置卷积，包含填边位置。其他算子、后处理和非神经网络程序不适用。', 'Convolution parameters include kernels and biases. MAC estimates use the source network’s tensor shapes and count dense convolution and transposed convolution including padding. Other operators, postprocessing and non-neural programs are outside this measure.')}</p>`
      : '');
  for (const target of ['cpu', 'browser']) {
    const cpu = target === 'cpu',
      m = D.timing[target][state.a]?.[state.task],
      n = D.timing[target][state.b]?.[state.task];
    const pairs = [
      ['P50', 'p50', 'time', t('中位延迟', 'Median latency')],
      ['P95', 'p95', 'time', t('第 95 百分位', '95th percentile')],
      [t('平均延迟', 'Mean latency'), 'mean', 'time'],
      [t('吞吐量 · FPS', 'Throughput · FPS'), 'fps', 'speed'],
    ];
    if (cpu)
      pairs.push(
        [t('初始化', 'Initialization'), 'init_ms', 'time'],
        [t('峰值增量 · MiB', 'Peak increase · MiB'), 'peak_increase', 'ram'],
        [t('进程峰值 · MiB', 'Peak RSS · MiB'), 'peak_rss', 'ram'],
      );
    else pairs.push([t('线性内存 · MiB', 'Wasm memory · MiB'), 'linear_bytes', 'ram']);
    if (mask)
      pairs.push([
        t('已生成掩码的帧数', 'Frames with masks'),
        'mask_frames',
        'count',
        t('共 ', 'Out of ') + (cpu ? 256 : 128) + t(' 帧', ' frames'),
      ]);
    const rows = pairs.map(([title, id, type, desc]) => [title, m?.[id], n?.[id], type, desc]);
    const intro = cpu
      ? t('单线程 CPU', 'Single-thread CPU')
      : t('桌面浏览器 · WebAssembly', 'Desktop browser · WebAssembly');
    const setup = cpu
      ? t(
          '每款程序单独启动进程。在 CPU 上运行 Wasmtime、ONNX Runtime 或 ncnn。峰值增量以已解码图片驻留、推理引擎未加载时的常驻内存为基准。包括运行库和分配器。',
          'Fresh processes for Wasmtime, ONNX Runtime or ncnn. Peak increase is relative to the process with decoded images already loaded, before loading the inference engine. It includes runtime and allocator costs.',
        )
      : t(
          '桌面 Chrome，单线程 Wasm，关闭 GPU。线性内存是这批图片处理完后各 Wasm 内存的可寻址字节数之和，不代表实际占用的物理内存，不含 JS、画布和浏览器本身。ncnn 版本只测原生 CPU。',
          'Desktop Chrome with one Wasm thread and GPU disabled. Wasm memory sums addressable linear buffers after this workload. Physical residency, JS, canvas and browser memory are separate. ncnn was timed on native CPU only.',
        );
    const count = cpu ? 128 : 64;
    const host = [D.env.cpu, cpu ? D.env.os : 'Chrome ' + (D.meta.browser || '')].join(' · ');
    const timingNote = cpu
      ? t(
          '帧率按平均延迟换算。检测与分割分别计时，微小差异可能来自运行波动。',
          'FPS is the reciprocal of mean frame time. Detection and segmentation run separately, so small differences may reflect timing noise.',
        )
      : t(
          '不计摄像头、绘图或下载。手机的实际帧率取决于设备和浏览器。',
          'Camera, rendering and network time are excluded. Phone performance depends on the device and browser.',
        );
    const method = mask
      ? t(
          '从解码后的图片到得分最高目标的一张掩码，含检测。没有框时只完成检测。',
          'From decoded image to the top-scoring mask, including detection. A frame with no box ends after detection.',
        )
      : t(
          '从解码后的图片到排序后的目标框，含缩放和模型所需后处理。',
          'From a decoded image to ranked boxes, with resize and model-specific postprocessing.',
        );
    const ort =
      cpu || !size
        ? ''
        : t(
            ' 本次 ONNX Runtime Web ' +
              D.env.ort_web +
              ' 实际加载三个运行库文件，共 ' +
              bytes(size) +
              '，多个模型可以共享。手机演示页不加载这些文件。',
            ' The measured ONNX Runtime Web ' +
              D.env.ort_web +
              ' setup loads three reusable runtime files totaling ' +
              bytes(size) +
              '. The camera demo loads none of them.',
          );
    $(cpu ? 'cpu' : 'chrome').innerHTML =
      `<h3>${intro}</h3><p class="note">${esc(host)} · ${count} ${t('张 VOC 测试图 × 2 轮，另预热 8 张', 'VOC test images × 2 rounds after 8 warm-ups')}</p>${comparison(rows)}
      <p class="note">${method} ${setup}${ort} ${timingNote}</p>`;
  }
}
function notes() {
  const open = [...$('notesText').querySelectorAll('details')].map((x) => x.open);
  const detail = (title, body, i) =>
    `<details ${(open[i] ?? i === 0) ? 'open' : ''}><summary>${title}</summary><div class="methods">${body}</div></details>`;
  const prompt = D.prompt
    .map(
      (x) =>
        `<tr><td>${x.name.startsWith('voc07') ? 'VOC 2007' : 'VOC 2012'}<small class="secondary">${fmt(x.images)} ${t('张', 'images')} · ${fmt(x.instances)} ${t('例', 'objects')}</small></td><td>${pct(x.box)}</td><td>${pct(x.generic)}</td><td>${pct(x.labeled)}</td></tr>`,
    )
    .join('');
  const table = `<table><thead><tr><th>mIoU</th><th>${t('填满框', 'Filled')}</th><th>${t('仅给框', 'Box')}</th><th>${t('框＋类别', '+ class')}</th></tr></thead><tbody>${prompt}</tbody></table>`;
  const sources = [
    ['VOC 2007', 'voc07'],
    ['COCO 2017', 'coco'],
    ['COCO-ReM', 'rem'],
    ['Open Images', 'oid'],
    ['COCO-O', 'sketch'],
    ['ExDark', 'night'],
    ['Clipart1k · Watercolor2k · Comic2k', 'clipart'],
    ['People-Art', 'peopleart'],
    ['Penn-Fudan', 'penn'],
    ['CrowdHuman', 'crowd'],
    ['MOTS20', 'mots'],
    ['DAWN v3', 'fog'],
    ['ODinW', 'thermal'],
    ['VisDrone 2019', 'drone'],
    ['KITTI', 'kitti'],
    ['Oxford-IIIT Pet', 'pets'],
    ['CUB-200-2011', 'cub'],
    ['NYU Depth V2', 'nyu'],
    ['ADE20K', 'ade'],
  ];
  const urls = sources.map(([title, key]) => link(D.sources[key], title));
  urls.push(...['fast', 'v1', 'v2', 'v5', 'v11'].map((k) => link(models[k].source, models[k].name)));
  const total = D.audit
    ? t(
        '合并后共有 ' +
          fmt(D.audit.entries) +
          ' 个图像条目，按解码后的像素去重后有 ' +
          fmt(D.audit.distinct) +
          ' 张。',
        'The source splits contain ' +
          fmt(D.audit.entries) +
          ' image entries and ' +
          fmt(D.audit.distinct) +
          ' distinct decoded rasters. ',
      )
    : '';
  const repeated = Object.entries(D.audit?.pairs || {}).map(([key, n]) => {
    const pair = key
      .split('/')
      .map((k) => datasetLabel(k, true))
      .join(' × ');
    return `<li>${pair} · ${fmt(n)} ${t('张相同图片', n === 1 ? 'shared image' : 'shared images')}</li>`;
  });
  const a = t('不同模型如何比较', 'What can be compared');
  const body1 = `<p>${t('同一行使用同一批图和同一评测器。共同类别只比较标签能对应的部分，全部可比类别会筛掉覆盖不足的模型。20 类和 80 类分数不可混排。表中没有对应结果的项目不参与平均。', 'Every row uses the same images and evaluator for both models. Shared classes compare the overlapping labels. All mapped classes removes models with insufficient coverage. We keep 20-class and 80-class results separate and omit missing metrics from means.')}</p>
  <p>${t('图像输入遵循各自的尺寸和缩放方式。神经网络多用 320、352 或 640 的方形画布，填边后有效内容可能较小。Nano、Pocket、Max 和 COCO 80 使用 18 视图，S10 和 Duo 使用 512 × 384。C100 是 100 字节源码实验，每类最多一个框。', 'Each method uses its own resize policy. Neural inputs are 320, 352 or 640 px squares. Padding can reduce the active image area. Nano, Pocket, Max and COCO 80 use 18 views. S10 and Duo use 512 × 384. C100 is a 100-byte source experiment with at most one box per class.')}</p>
  <p>${t('训练来源不同。20 类系列使用 VOC。Max、S10 和 Duo 还用过 46,000 张 COCO 训练图。80 类扩展和神经网络面向 COCO。VOC 和 COCO 已多次用于报告。目前的比较不是统一训练或全新盲测。', 'Training differs. The 20-class series uses VOC. Max, S10 and Duo also use 46,000 COCO training images. The 80-class extension and neural models target COCO. VOC and COCO have been reported on before. This is neither matched training nor a fresh blind test.')}</p>`;
  const body2 = `<p>${t('“最小”只在本页实际运行、能给出通用类别和完整框的候选中按原始文件字节数判定。实例分割的最小神经网络须能独立输出掩码。没有穷举全球所有实现。', 'Smallest refers to the fewest raw artifact bytes among the general-purpose, full-box candidates measured here. The neural mask comparison requires a network that can output instance masks by itself. This is a tested selection, not a worldwide minimum.')}</p>
  <p>${t('FastestDet W4、YOLOv5n-seg W4 是本地生成的 ONNX。卷积核用 4 位存储，浮点推理。FastestDet、YOLOv5n-seg 和 YOLO11n-seg 的 INT8 卷积版也在本地量化。仅使用 128 张 VOC 2007 训练图片做校准。YOLO-Fastest 1.1 INT8 使用公开的第三方量化文件。', 'FastestDet W4 and YOLOv5n-seg W4 are local ONNX conversions with 4-bit convolution weights and floating-point execution. We also quantized the convolutions of FastestDet, YOLOv5n-seg and YOLO11n-seg to INT8. Calibration used only 128 VOC 2007 train images. YOLO-Fastest 1.1 uses a published third-party INT8 file.')}</p>
  <p>${t('手机相机页仍只运行非神经网络程序。此页提供离线实测结果，不把照片发给服务器，也不会加载神经网络。', 'The live demo runs only the non-neural programs. This page reads offline measurements and loads no neural network or user photos.')}</p>`;
  const body3 = `<p>${total}${t('COCO-ReM 使用与 COCO 相同的照片，VOC 分割测试图是检测测试集的子集，不重复计数。各项成绩保持原始划分。去重检查不排除近似图片或第三方训练数据重叠。', 'COCO-ReM shares COCO photos, and the VOC segmentation test images belong to the detection test split. Both are counted once. Scores preserve the published splits. Pixel matching does not rule out near duplicates or overlap with third-party training data.')}</p>
  <p>${t('VOC、COCO、COCO-ReM 的 AP50 区间在各自测试图片上配对重采样 2,000 次，取第 2.5 和第 97.5 百分位。每次重采样只平均仍有有效标注的类。它反映图像抽样波动，无法推断新场景的差距。', 'AP50 intervals for VOC, COCO and COCO-ReM use 2,000 paired image resamples and the 2.5th and 97.5th percentiles. Each draw averages only classes with eligible targets. These intervals describe sampling variation within a split, not transfer to new settings.')}</p>`;
  const body4 = `<p>${t('单独给 SwiftMask 真实目标的紧框，比较整框填满、仅给框和额外给出类别三种条件。按实例平均 IoU，没有自动检测步骤，无法与上面的自动掩码 AP 直接比较。VOC 2012 验证集排除了文件名含 2007 前缀的样本。', 'SwiftMask receives a tight ground-truth box. Compare a filled rectangle, a box prompt and a box with the correct class. Mean instance IoU excludes the detection step and is separate from automatic mask AP. The VOC 2012 validation subset excludes images with a 2007 filename prefix.')}</p>${table}`;
  const cross = repeated.length
    ? `<p>${t('以下是不同划分之间完全相同的图片，另有少量划分内部重复。', 'Identical images across splits are listed below. Some splits also contain internal duplicates.')}</p><ul>${repeated.join('')}</ul>`
    : '';
  $('notesText').innerHTML =
    detail(a, body1, 0) +
    detail(t('怎样选择小型神经网络', 'Selecting small neural models'), body2, 1) +
    detail(t('图片去重与置信区间', 'Duplicates & intervals'), body3 + cross, 2) +
    detail(t('给定真实框的分割参考', 'Ground-truth box prompts'), body4, 3) +
    detail(
      t('数据集和公开权重来源', 'Dataset and model sources'),
      `<ul id="sources">${urls.map((url) => '<li>' + url + '</li>').join('')}</ul>`,
      4,
    );
  const per = D.rows.reduce((s, r) => s + r.per.length, 0);
  $('total').textContent = t(
    '共 ' +
      fmt(D.rows.length) +
      ' 组模型、划分、任务和类别范围组合，' +
      fmt(per) +
      ' 行逐类记录。JSON 还包含阈值曲线、计时样本、版本和文件校验值。所有比例在文件内以 0 到 1 表示。',
    fmt(D.rows.length) +
      ' model, split, task and scope combinations. ' +
      fmt(per) +
      ' class records. The JSON also includes threshold curves, timing samples, versions and checksums. Fractions are on a 0–1 scale.',
  );
}
function render() {
  document.documentElement.lang = en ? 'en' : 'zh-CN';
  document.title = 'HeurSwiftBox · ' + t(...dictionary.title) + ' | SOARLAB';
  document.querySelectorAll('[data-i]').forEach((el) => (el.textContent = t(...dictionary[el.dataset.i])));
  if (location.protocol === 'file:') {
    // The JSON is already on disk. Some file-scheme browsers ignore download
    // on data files they can display. Keep the report open in its original tab.
    const file = document.querySelector('#downloads [data-i=json]');
    file.removeAttribute('download');
    file.target = '_blank';
    file.rel = 'noopener';
    file.textContent = t('打开完整 JSON ↗', 'Open JSON ↗');
    document.querySelector('#downloads [data-i=bundle]').hidden = true;
  }
  $('lang').textContent = t('EN', '中文');
  $('lang').setAttribute('aria-label', t('EN · 切换到英文', '中文 · Switch to Chinese'));
  $('shareDialog').querySelector('button').setAttribute('aria-label', t('关闭', 'Close'));
  choose();
  setTable();
  ranking();
  metrics();
  classes();
  performanceTables();
  notes();
  syncUrl();
}
const memory = {};
function selectTask(value) {
  if (value === state.task) return;
  memory[state.task] = { key: state.key, a: state.a, b: state.b, scope: state.scope };
  state.task = value;
  state.filter = 'all';
  if (memory[value]) {
    const prevKey = state.key;
    Object.assign(state, memory[value]);
    if (rowsFor(prevKey, 'common')?.size > 1) state.key = prevKey;
  } else {
    if (value === 'mask' && !models[state.a].mask) state.a = 'duo';
    if (value === 'mask' && !models[state.b].mask) state.b = '';
  }
  state.all = false;
  render();
}
$('tasks')
  .querySelectorAll('button')
  .forEach((btn) => btn.addEventListener('click', () => selectTask(btn.dataset.task)));
$('shortcuts').addEventListener('click', (e) => {
  const key = e.target.closest('[data-pick]')?.dataset.pick;
  if (!key) return;
  if (key === state.a) state.a = state.b;
  state.b = key;
  render();
});
$('dataset').addEventListener('change', (e) => {
  state.filter = 'all';
  state.key = e.target.value;
  state.all = false;
  render();
});
$('scope').addEventListener('change', (e) => {
  state.scope = e.target.value;
  if (state.scope === 'full' && models[state.a].classes === 20) {
    state.lastA = state.a;
    state.a = 'coco80';
  } else if (state.scope === 'common' && state.lastA && state.a === 'coco80') state.a = state.lastA;
  state.all = false;
  render();
});
for (const side of ['a', 'b']) {
  $('model' + side.toUpperCase()).addEventListener('change', (e) => {
    const other = side === 'a' ? 'b' : 'a';
    if (e.target.value === state[other]) state[other] = state[side];
    state[side] = e.target.value;
    render();
  });
}
$('setTable').addEventListener('click', (e) => {
  const btn = e.target.closest('[data-set]');
  if (btn) {
    state.key = btn.dataset.set;
    state.all = false;
    render();
    jump();
  }
});
$('rankTable').addEventListener('click', (e) => {
  const key = e.target.closest('[data-key]')?.dataset.key;
  if (key) pickModel(key, true);
});
function pickModel(key,scroll) {
  if (![state.a, state.b].includes(key)) {
    const which =
      models[key].family === models[state.a].family && models[state.a].family !== models[state.b].family
        ? 'a'
        : 'b';
    state[which] = key;
  }
  render();
  if(scroll)jump();
}
$('lang').addEventListener('click', () => {
  en = !en;
  manual = true;
  render();
});
window.addEventListener('languagechange', () => {
  if (!manual) {
    en = systemEnglish();
    render();
  }
});
$('cut').addEventListener('input', (e) => {
  state.cut = +e.target.value;
  diagnostic();
});
$('setGroup').addEventListener('change', (e) => {
  state.filter = e.target.value;
  setTable();
  syncUrl();
});
$('setMetric').addEventListener('change', (e) => {
  state.across = e.target.value;
  setTable();
  syncUrl();
});
$('cut').addEventListener('change', () => {
  setTable();
  syncUrl();
});
$('reset').addEventListener('click', () => {
  state.cut = 25;
  diagnostic();
  setTable();
  syncUrl();
});
$('order').addEventListener('change', (e) => {
  state.order = e.target.value;
  ranking();
  syncUrl();
});
$('plotAxis').addEventListener('change', (e) => {
  state.axis = e.target.value;
  ranking();
  syncUrl();
});
$('rankMetric').addEventListener('change', (e) => {
  state.rankMetric = e.target.value;
  ranking();
  syncUrl();
});
$('basis').addEventListener('change', (e) => {
  state.basis = e.target.value;
  state.axis = 'size';
  ranking();
  syncUrl();
});
$('limit').addEventListener('change', (e) => {
  state.limit = +e.target.value;
  state.axis = 'size';
  ranking();
  syncUrl();
});
$('best').addEventListener('click', (e) => {
  const key = e.target.closest('[data-best]')?.dataset.best;
  if (!key) return;
  if (key !== state.a && key !== state.b) state[models[key].family === 'nn' ? 'b' : 'a'] = key;
  render();
  jump();
});
$('classOrder').addEventListener('change', (e) => {
  state.classOrder = e.target.value;
  classes();
});
$('classMetric').addEventListener('change', (e) => {
  state.metric = e.target.value;
  classes();
  syncUrl();
});
$('moreClasses').addEventListener('click', () => {
  state.all = !state.all;
  classes();
  if (!state.all) $('classes').scrollIntoView();
});
document.querySelectorAll('.change').forEach((btn) => btn.addEventListener('click', jump));
let hideToast;
$('share').addEventListener('click', async () => {
  const value = syncUrl();
  try {
    await navigator.clipboard.writeText(value);
    $('toast').textContent = t('已复制当前对比链接', 'Comparison link copied');
    $('toast').hidden = false;
    clearTimeout(hideToast);
    hideToast = setTimeout(() => ($('toast').hidden = true), 2300);
  } catch {
    $('url').value = value;
    $('shareDialog').showModal();
    $('url').select();
  }
});
$('shareDialog')
  .querySelector('button')
  .addEventListener('click', (e) => {
    e.preventDefault();
    $('shareDialog').close();
  });
if (window.ResizeObserver) {
  const nav = document.querySelector('.jump');
  new ResizeObserver(() =>
    document.documentElement.style.setProperty('--jump-height', nav.offsetHeight + 'px'),
  ).observe(nav);
}
render();
