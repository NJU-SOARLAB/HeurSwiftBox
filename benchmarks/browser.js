// Offline timing harness. It is never served by the camera app.
'use strict';
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const anchors = [
  [12, 18],
  [37, 49],
  [52, 132],
  [115, 73],
  [119, 199],
  [242, 238],
];

function decode(recipe, results, w, h, size, sx, sy, left, top) {
  const candidates = [];
  const offer = (x, y, a, b, label, score, index) => {
    if (score > 0.001)
      candidates.push({
        x0: x - a / 2,
        y0: y - b / 2,
        x1: x + a / 2,
        y1: y + b / 2,
        label,
        score,
        index,
        area: a * b,
      });
  };
  const [d] = results;
  if (recipe === 'fastest') {
    const raw = d.data,
      cells = 22 * 22;
    for (let i = 0; i < cells; i++) {
      let label = 0;
      for (let j = 1; j < 80; j++) if (raw[i + (5 + j) * cells] > raw[i + (5 + label) * cells]) label = j;
      const score = Math.pow(raw[i], 0.6) * Math.pow(raw[i + (5 + label) * cells], 0.4);
      offer(
        ((i % 22) + Math.tanh(raw[i + cells])) * 16,
        (((i / 22) | 0) + Math.tanh(raw[i + cells * 2])) * 16,
        sigmoid(raw[i + cells * 3]) * size,
        sigmoid(raw[i + cells * 4]) * size,
        label,
        score,
        i,
      );
    }
  } else if (recipe === 'v1') {
    for (const head of results) {
      const n = head.dims[2],
        cells = n * n,
        stride = size / n,
        raw = head.data;
      for (let i = 0; i < cells; i++)
        for (let k = 0; k < 3; k++) {
          const off = i + k * 85 * cells,
            obj = sigmoid(raw[off + 4 * cells]);
          if (obj <= 0.001) continue;
          let label = 0;
          for (let j = 1; j < 80; j++)
            if (raw[off + (j + 5) * cells] > raw[off + (label + 5) * cells]) label = j;
          const anchor = anchors[k + (n === 10 ? 3 : 0)];
          offer(
            ((i % n) + sigmoid(raw[off])) * stride,
            (((i / n) | 0) + sigmoid(raw[off + cells])) * stride,
            Math.exp(Math.max(-10, Math.min(10, raw[off + 2 * cells]))) * anchor[0],
            Math.exp(Math.max(-10, Math.min(10, raw[off + 3 * cells]))) * anchor[1],
            label,
            obj * sigmoid(raw[off + (label + 5) * cells]),
            i,
          );
        }
    }
  } else {
    const v5 = recipe === 'v5',
      raw = d.data,
      count = d.dims[v5 ? 1 : 2];
    const inc = v5 ? 1 : count;
    for (let i = 0; i < count; i++) {
      const j = v5 ? 117 * i : i,
        object = v5 ? raw[j + 4] : 1;
      if (object <= 0.001) continue;
      const first = j + (v5 ? 5 : 4) * inc;
      let label = 0;
      for (let t = 1; t < 80; t++) if (raw[first + t * inc] > raw[first + label * inc]) label = t;
      const score = object * raw[first + label * inc];
      offer(raw[j], raw[j + inc], raw[j + 2 * inc], raw[j + 3 * inc], label, score, i);
    }
  }
  candidates.sort((a, b) => b.score - a.score);
  const kept = [],
    boxes = [],
    limit = recipe === 'v5' ? 0.6 : recipe === 'v11' ? 0.7 : 0.45;
  outer: for (const b of candidates) {
    for (const o of kept) {
      if (b.label !== o.label) continue;
      const common =
        Math.max(0, Math.min(b.x1, o.x1) - Math.max(b.x0, o.x0)) *
        Math.max(0, Math.min(b.y1, o.y1) - Math.max(b.y0, o.y0));
      if (common > limit * (b.area + o.area - common)) continue outer;
    }
    kept.push(b);
    const x0 = Math.max(0, (b.x0 - left) / sx),
      y0 = Math.max(0, (b.y0 - top) / sy);
    const x1 = Math.min(w, (b.x1 - left) / sx),
      y1 = Math.min(h, (b.y1 - top) / sy);
    if (x1 > x0 && y1 > y0) boxes.push({ x0, y0, x1, y1, label: b.label, score: b.score, index: b.index });
    if (boxes.length === 100) break;
  }
  return boxes;
}

function topMask(results, box, size, recipe, scale, dx, dy) {
  const [d, proto] = results,
    edge = proto.dims[2],
    length = edge * edge;
  const weights = d.data,
    bases = proto.data;
  const grid = new Float32Array(length);
  for (let i = 0; i < 32; i++) {
    const coeff =
      recipe === 'v5' ? weights[box.index * 117 + 85 + i] : weights[box.index + (84 + i) * d.dims[2]];
    for (let j = 0; j < length; j++) grid[j] += coeff * bases[i * length + j];
  }
  const x = Math.floor(box.x0),
    y = Math.floor(box.y0),
    a = Math.ceil(box.x1) - x,
    b = Math.ceil(box.y1) - y;
  const bits = new Uint8Array(a * b);
  for (let v = 0; v < b; v++) {
    const r = Math.max(0, Math.min(edge - 1, (((y + v + 0.5) * scale + dy) * edge) / size - 0.5));
    const row = r | 0,
      next = Math.min(row + 1, edge - 1) * edge,
      fy = r - row;
    for (let u = 0; u < a; u++) {
      const q = Math.max(0, Math.min(edge - 1, (((x + u + 0.5) * scale + dx) * edge) / size - 0.5));
      const i = q | 0,
        j = Math.min(i + 1, edge - 1),
        fx = q - i;
      bits[v * a + u] =
        (1 - fy) * (grid[row * edge + i] * (1 - fx) + grid[row * edge + j] * fx) +
          fy * (grid[next + i] * (1 - fx) + grid[next + j] * fx) >
        0;
    }
  }
  return bits;
}

function sampler() {
  const surface = document.createElement('canvas');
  const ctx = surface.getContext('2d', { willReadFrequently: true });
  return (src, w, h, x = 0, y = 0, a = w, b = h) => {
    if (surface.width !== w) surface.width = w;
    if (surface.height !== h) surface.height = h;
    if (a !== w || b !== h) {
      ctx.fillStyle = '#727272';
      ctx.fillRect(0, 0, w, h);
    }
    ctx.drawImage(src, x, y, a, b);
    return ctx.getImageData(0, 0, w, h).data;
  };
}

async function setupNN(info) {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = location.origin + '/';
  ort.env.wasm.proxy = false;
  const session = await ort.InferenceSession.create(await bytes(info.files[0]), {
    executionProviders: ['wasm'],
  });
  const { recipe, size } = info,
    direct = recipe === 'fastest',
    pixels = sampler(),
    length = size * size;
  return async (src, mask) => {
    const w = src.width,
      h = src.height;
    const ratio = size / Math.max(w, h),
      sx = direct ? size / w : ratio,
      sy = direct ? size / h : ratio;
    const a = Math.round(w * sx),
      b = Math.round(h * sy);
    const x = recipe === 'v1' ? 0 : (size - a) >> 1,
      y = recipe === 'v1' ? 0 : (size - b) >> 1;
    const rgba = pixels(src, size, size, x, y, a, b);
    const input = new Float32Array(3 * length);
    for (let i = 0; i < length; i++) {
      input[i] = rgba[4 * i + (direct ? 2 : 0)] / 255;
      input[i + length] = rgba[4 * i + 1] / 255;
      input[i + 2 * length] = rgba[4 * i + (direct ? 0 : 2)] / 255;
    }
    const t = new ort.Tensor('float32', input, [1, 3, size, size]);
    const out = await session.run({ [session.inputNames[0]]: t });
    const list = session.outputNames.map((key) => out[key]);
    const boxes = decode(recipe, list, w, h, size, sx, sy, x, y);
    const bits = mask && boxes.length ? topMask(list, boxes[0], size, recipe, sx, x, y) : null;
    t.dispose();
    list.forEach((v) => v.dispose());
    return { boxes, bits };
  };
}

async function setupSwift(info) {
  const program = await bytes(info.files.at(-1));
  const m = info.compact || (await bytes(info.files[0]));
  const fn = await startEngine(program, m);
  let cut = null;
  const pixels = sampler(),
    region = sampler();
  let frame = 0;
  return async (src, mask) => {
    const w = m.fixed || src.width,
      h = m.height || src.height;
    const { boxes } = fn(pixels(src, w, h), w, h, 3, undefined, info.compact ? Number.MIN_VALUE : 0);
    for (const box of boxes) {
      box.x0 *= src.width / w;
      box.x1 *= src.width / w;
      box.y0 *= src.height / h;
      box.y1 *= src.height / h;
      if (info.voc) box.label = info.voc[box.label];
    }
    let bits = null;
    if (mask && boxes.length) {
      if (!cut) cut = await openMasks(info.mask === info.files.at(-1) ? program : await bytes(info.mask));
      const b = boxes[0],
        ratio = Math.max(
          320 / Math.min(src.width, src.height),
          Math.min(1, 1280 / Math.max(src.width, src.height)),
        );
      const width = Math.round(src.width * ratio),
        height = Math.round(src.height * ratio);
      const x = Math.min(width - 1, Math.max(0, Math.floor((b.x0 * width) / src.width)));
      const y = Math.min(height - 1, Math.max(0, Math.floor((b.y0 * height) / src.height)));
      const a = Math.max(1, Math.min(width, Math.ceil((b.x1 * width) / src.width)) - x);
      const z = Math.max(1, Math.min(height, Math.ceil((b.y1 * height) / src.height)) - y);
      const cls = info.mapping[b.label];
      bits = cut({
        rgba: region(src, width, height),
        frame: ++frame,
        width,
        height,
        regions: [{ x, y, a, b: z, prior: cls < 0 ? 20 : cls, strokes: [] }],
      }).masks[0];
    }
    return { boxes, bits };
  };
}

async function bytes(file) {
  return new Uint8Array(await (await fetch('/' + file)).arrayBuffer());
}
async function read(file) {
  return createImageBitmap(await (await fetch('/' + file)).blob());
}
// This instrumentation is confined to a fresh, local benchmark page. Collect
// imported and exported memories only at instantiation, not in the timed loop.
function linearMemory() {
  const memories = new Set();
  const inspect = (object) => {
    for (const value of Object.values(object || {})) {
      if (value instanceof WebAssembly.Memory) memories.add(value);
    }
  };
  for (const method of ['instantiate', 'instantiateStreaming']) {
    const create = WebAssembly[method];
    if (!create) continue;
    WebAssembly[method] = async (...args) => {
      for (const group of Object.values(args[1] || {})) inspect(group);
      const result = await create(...args);
      inspect((result.instance || result).exports);
      return result;
    };
  }
  return () => [...memories].map((m) => m.buffer.byteLength);
}

async function test(info) {
  const readHeaps = linearMemory();
  const input = [];
  for (const f of info.photos) input.push(await read(f));
  const sample = await read('sample.webp');
  const run = await (info.recipe ? setupNN(info) : setupSwift(info));
  const data = {};
  for (const task of info.mask ? ['box', 'mask'] : ['box']) {
    const mask = task === 'mask',
      ms = [];
    let nm = 0,
      nb = 0;
    for (let i = 0; i < info.warmup; i++) await run(input[i], mask);
    for (let j = 0; j < info.rounds; j++) {
      for (let i = info.warmup; i < input.length; i++) {
        const start = performance.now();
        const { boxes, bits } = await run(input[i], mask);
        const elapsed = performance.now() - start;
        if (
          !Number.isFinite(elapsed) ||
          elapsed <= 0 ||
          boxes.some((b) => !(b.x1 > b.x0 && b.y1 > b.y0 && b.score >= 0 && b.score <= 1.0001))
        )
          throw new Error('Invalid timing output');
        ms.push(elapsed);
        nb += boxes.length;
        if (bits) nm++;
      }
    }
    data[task] = { ms, nm, nb, heaps: readHeaps() };
  }
  const check = await run(sample, !!info.mask);
  return {
    data,
    check: {
      boxes: check.boxes.slice(0, 3),
      foreground: check.bits ? check.bits.reduce((x, y) => x + y, 0) : 0,
    },
  };
}
