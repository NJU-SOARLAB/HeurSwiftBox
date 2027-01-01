// Run the exact browser adapters on a rotating set of decoded frames.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const vm = require('node:vm');
const { createHash } = require('node:crypto');
const read = file => fs.readFileSync(path.join(__dirname, '..', file));
const { frames, width, height, photos, loops, warmup } = JSON.parse(fs.readFileSync(0, 'utf8'));
const input = fs.readFileSync(frames);
const size = width * height * 4;
assert.equal(input.length, size * photos);
assert.equal(width, 512);
assert.equal(height, 384);

function moduleInfo(key, file) {
    const binary = read(file);
    const module = new WebAssembly.Module(binary);
    assert.equal(WebAssembly.Module.imports(module).length, 0);
    return { key, binary, bytes: binary.length, sha256: createHash('sha256').update(binary).digest('hex') };
}
function stats(module, mode, times) {
    times.sort((a, b) => a - b);
    const q = p => {
        const x = (times.length - 1) * p, i = Math.floor(x);
        return times[i] + (times[Math.ceil(x)] - times[i]) * (x - i);
    };
    return {
        kernel: module.key, wasm_bytes: module.bytes, wasm_sha256: module.sha256, mode,
        calls: times.length, mean_ms: times.reduce((a, b) => a + b, 0) / times.length,
        p50_ms: q(.50), p95_ms: q(.95), p99_ms: q(.99)
    };
}
async function main() {
    const detector = moduleInfo('s10', 'mini/release/s10.wasm');
    const mask = moduleInfo('swiftmask', 'mask/release/swiftmask.wasm');
    // Use only the two local functions. No DOM, worker or image decoder.
    const startEngine = vm.runInThisContext(read('web/runtime.js') + '\nstartEngine');
    const openMasks = vm.runInThisContext(read('web/segment.js') + '\nopenMasks');
    const detect = await startEngine(detector.binary, {
        compact: true, fixed: width, height, work: 4 * 1024 ** 2, slots: 3
    });
    const segment = await openMasks(mask.binary);
    const boxes = [], masks = [], areas = [];
    for (let t = -warmup; t < loops; ++t) {
        const off = ((t + warmup) % photos) * size;
        const rgba = input.subarray(off, off + size);
        const out = detect(rgba, width, height, 0, 0, 0);
        assert.equal(out.boxes.length, 60);
        const best = out.boxes[0];
        const x = Math.max(0, Math.floor(best.x0)), y = Math.max(0, Math.floor(best.y0));
        const a = Math.min(width, Math.ceil(best.x1)) - x;
        const b = Math.min(height, Math.ceil(best.y1)) - y;
        const result = segment({ rgba, width, height, frame: t, regions: [{ x, y, a, b, prior: best.label, strokes: [] }] });
        assert.equal(result.masks[0].length, a * b);
        if (t >= 0) {
            boxes.push(out.ms);
            masks.push(result.ms);
            areas.push(a * b);
        }
    }
    console.log(JSON.stringify({
        cpu: os.cpus()[0].model, platform: process.platform, arch: process.arch,
        threads: 1, node: process.version, v8: process.versions.v8,
        method: 'Warm V8 CPU time inside the browser adapters. One S10 call per decoded frame and one SwiftMask call on its highest-scoring box, even below the display threshold. Excludes resize, JS copies, decoding, rendering, worker messaging and startup. Desktop measurement.',
        collection: 'VOC 2007 val', width, height, photos, warmup, loops,
        mean_crop_pixels: areas.reduce((a,b) => a+b, 0) / loops,
        rows: [stats(detector, 'fixed', boxes), stats(mask, 'top-1 crop', masks)]
    }));
}
main().catch(e => { console.error(e); process.exitCode = 1; });
