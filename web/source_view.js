// Shared by the live demo and both standalone pages. The fragment can only
// select an entry in the published catalogue. It never becomes a fetch URL.
(() => {
  const { entries, content } = __SOURCE_FILES__;
  const repo = 'https://github.com/NJU-SOARLAB/HeurSwiftBox/blob/main/';
  const titles = {
    release: ['实测源码', 'Release'],
    kernel: ['核心实现', 'Core'],
    boxes: ['仅检测', 'Boxes only'],
    template: ['可读模板', 'Template'],
    features: ['特征', 'Features'],
    masks: ['分割', 'Masks'],
    asm: ['汇编', 'Assembly'],
    fit: ['生成脚本', 'Generator'],
    inference: ['推理与解码', 'Inference'],
    semantic: ['掩码合成与评分', 'Mask merging and scoring'],
    w4: ['4 位量化', 'W4 conversion'],
    int8: ['8 位量化', 'INT8 conversion'],
  };
  const dialog = document.createElement('dialog');
  dialog.id = 'sourceReader';
  dialog.setAttribute('aria-labelledby', 'readerTitle');
  dialog.innerHTML = `
    <div class="reader-title">
      <div><div id="readerCaption"></div><h2 id="readerTitle"></h2></div>
      <button id="readerClose" type="button" autofocus>×</button>
    </div>
    <div id="readerTabs" role="group"></div>
    <div id="readerInfo"><span></span> <a id="readerMore" target="_blank" rel="noopener noreferrer"></a></div>
    <div class="reader-file"><code id="readerPath"></code><span id="readerSize"></span></div>
    <pre id="readerPane" tabindex="0"><code id="readerText"></code></pre>
    <div class="reader-tools">
      <a id="readerGit" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
      <button id="readerWrap" type="button"></button>
      <a id="readerSave"></a>
      <button id="readerCopy" type="button"></button>
    </div>
    <div id="readerStatus" role="status" aria-live="polite"></div>`;
  const get = (id) => dialog.querySelector('#reader' + id);
  const code = get('Text'), pane = get('Pane'), copy = get('Copy'), save = get('Save');
  let revision = 0, raw = '', objectUrl, notice, styled = false, wrapped = true;
  let opener;
  // Text nodes keep operators, markup inside strings and snippets inert. The
  // original byte sequence is always used for copy and download.
  const lexer = /\/\/.*|\/\*.*?\*\/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b(?:auto|bool|break|case|char|class|const|constexpr|continue|default|double|else|enum|explicit|false|float|for|if|include|inline|int|long|namespace|new|nullptr|return|short|signed|sizeof|static|struct|switch|template|true|typedef|typename|unsigned|using|void|while|def|elif|from|import|in|lambda|not|None|as|and|or|True|False|with|yield|raise)\b|\b(?:0[xX][a-fA-F0-9]+|\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?[fFuU]?)\b/g;
  function showCode(text, path, focus) {
    const fragment = document.createDocumentFragment();
    let index = 0, target;
    for (const line of text.match(/[^\n]*\n|[^\n]+$/g) || []) {
      const row = document.createElement('span');
      row.dataset.line = ++index;
      if (focus && line.startsWith('def ' + focus + '(')) {
        target = row;
        row.className = 'reader-mark';
      }
      if ((path.endsWith('.py') || path.endsWith('.S')) && line.trimStart().startsWith('#')) {
        row.className = 'reader-comment';
        row.textContent = line;
      } else {
        let start = 0;
        for (const match of line.matchAll(lexer)) {
          row.append(line.slice(start, match.index));
          const token = document.createElement('span');
          const word = match[0];
          token.className = 'reader-' + (word[0] === '/' ? 'comment' :
            /["']/.test(word[0]) ? 'string' : /^\d/.test(word) ? 'number' : 'keyword');
          token.textContent = word;
          row.append(token);
          start = match.index + word.length;
        }
        row.append(line.slice(start));
      }
      fragment.append(row);
    }
    code.replaceChildren(fragment);
    pane.scrollLeft = 0;
    pane.scrollTop = target ? Math.max(0, target.offsetTop - 48) : 0;
  }
  function status(message) {
    clearTimeout(notice);
    get('Status').textContent = message;
    if (message) notice = setTimeout(() => status(''), 2500);
  }
  function reset() {
    revision++;
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
    save.removeAttribute('href');
    save.setAttribute('aria-disabled', 'true');
    copy.disabled = true;
    raw = '';
    status('');
  }
  async function selectFile(key, role) {
    reset();
    const entry = entries[key], path = entry.files[role], ticket = revision;
    for (const tab of get('Tabs').children) tab.setAttribute('aria-pressed', String(tab.dataset.file === role));
    get('Path').textContent = path;
    get('Size').textContent = '';
    get('Git').href = repo + path;
    code.textContent = t('正在读取源码…', 'Loading source…');
    try {
      let text = content[path];
      if (text === undefined) {
        const v = key === 'swiftmask' ? maskProgram : variants[key];
        const asset = role === 'asm' ? v.asm : v.code || kernels[v.count].code;
        text = new TextDecoder().decode(await bytes(asset));
      }
      if (ticket !== revision) return;
      raw = text;
      const blob = new Blob([raw], { type: 'text/plain;charset=utf-8' });
      get('Size').textContent = fmt(blob.size) + ' B';
      objectUrl = URL.createObjectURL(blob);
      save.href = objectUrl;
      save.download = path.split('/').pop();
      save.removeAttribute('aria-disabled');
      copy.disabled = false;
      showCode(raw, path, role === 'inference' || role === 'semantic' ? entry.focus : '');
    } catch {
      if (ticket !== revision) return;
      code.textContent = t('文件加载失败。点选上方标签重试，或在 GitHub 查看。', 'Could not load this file. Select the tab to retry or open GitHub.');
    }
  }
  function open(key) {
    const entry = entries[key];
    if (!styled) {
      const style = document.createElement('style');
      style.textContent = __READER_CSS__;
      document.head.append(style);
      document.body.append(dialog);
      styled = true;
    }
    const name = t(entry.zh || entry.name, entry.name);
    get('Title').textContent = name;
    get('Caption').textContent = t('HeurSwiftBox · 源码', 'HeurSwiftBox · Source');
    get('Close').setAttribute('aria-label', t('关闭源码', 'Close source'));
    get('Wrap').textContent = t('换行', 'Wrap');
    get('Wrap').setAttribute('aria-pressed', String(wrapped));
    get('Tabs').setAttribute('aria-label', t('选择文件', 'Choose file'));
    get('Tabs').replaceChildren();
    pane.setAttribute('aria-label', t(name + ' 的源码', name + ' source code'));
    copy.textContent = t('复制', 'Copy');
    save.textContent = t('下载', 'Save');
    for (const role of Object.keys(entry.files)) {
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.file = role;
      button.textContent = t(...titles[role]);
      button.title = entry.files[role];
      button.onclick = () => selectFile(key, role);
      get('Tabs').append(button);
    }
    const more = get('More'), info = get('Info').firstElementChild;
    more.hidden = !(entry.upstream || entry.weights);
    if (key === 'semantic') {
      info.textContent = t('评测时将分数不低于 0.25 的实例掩码按类别合并，重叠像素取高分实例的类别。', 'In this evaluation, masks scoring at least 0.25 are merged by class. The highest score wins at overlapping pixels.');
    } else if (entry.upstream) {
      info.textContent = t('这里展示本项目的评测实现，已定位到对应的解码函数。', 'Our benchmark code opens at the relevant decoder.');
      more.href = 'https://github.com/' + entry.upstream;
      more.textContent = t('上游模型定义 ↗', 'Upstream model ↗');
    } else if (entry.weights) {
      info.textContent = key === 'coco80'
        ? t('80 类版的参数与 C++ 源码分开存放。', 'The 80-class model stores its weights separately.')
        : t('标准版、Pocket 和 Nano 共用 C++，参数各自独立。', 'Standard, Pocket and Nano share C++ code and use separate weights.');
      more.href = repo + entry.weights;
      more.textContent = entry.weights.split('/').pop() + ' ↗';
    } else if (key === 'duo') {
      info.textContent = t('duomask.c 同时包含检测、分割及全部参数。', 'duomask.c contains both detection and segmentation with all fitted data.');
    } else {
      info.textContent = t('实测 C 文件包含全部参数，其他标签便于阅读或复现。', 'The measured C file includes all parameters. The other tabs show how it works.');
    }
    if (!dialog.open) {
      opener = document.activeElement;
      dialog.showModal();
    }
    selectFile(key, Object.keys(entry.files)[0]);
  }
  function sync() {
    const match = /^#code-([a-z0-9]+)$/.exec(location.hash);
    if (match && Object.hasOwn(entries, match[1])) open(match[1]);
    else if (dialog.open) dialog.close();
  }
  copy.onclick = async () => {
    const ticket = revision;
    try {
      await navigator.clipboard.writeText(raw);
      if (ticket === revision) status(t('已复制源码', 'Source copied'));
    } catch {
      if (ticket !== revision) return;
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      status(t('已选中代码，请使用系统复制', 'Code selected. Use Copy on your device.'));
    }
  };
  get('Wrap').onclick = () => {
    wrapped = !wrapped;
    pane.classList.toggle('reader-nowrap', !wrapped);
    get('Wrap').setAttribute('aria-pressed', String(wrapped));
  };
  get('Close').onclick = () => dialog.close();
  dialog.addEventListener('click', (event) => {
    if (event.target !== dialog) return;
    const r = dialog.getBoundingClientRect();
    if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom)
      dialog.close();
  });
  dialog.addEventListener('close', () => {
    reset();
    code.replaceChildren();
    if (location.hash.startsWith('#code-')) {
      try { history.replaceState(history.state, '', location.href.split('#')[0]); }
      catch { location.hash = ''; }
    }
    if (opener?.isConnected) opener.focus({ preventScroll: true });
  });
  window.addEventListener('hashchange', sync);
  sync();
})();
