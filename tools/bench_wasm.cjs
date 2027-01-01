// Input preparation is separate from timing. Each engine gets identical frames
// and its own memory. Rotate their order on each frame to reduce ordering bias.
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {createHash} = require('node:crypto');
const assert = require('node:assert/strict');
const cfg = JSON.parse(fs.readFileSync(0, 'utf8'));
const {width: w,height: h,photos,loops,warmup}=cfg;
const frames=fs.readFileSync(cfg.frames), size=w*h*4, model=fs.readFileSync(cfg.model);
assert.equal(frames.length,size*photos);
const sha=b=>createHash('sha256').update(b).digest('hex');
const runs=cfg.kernels.map((file,index)=>{
    const binary=fs.readFileSync(file), mod=new WebAssembly.Module(binary);
    assert.equal(WebAssembly.Module.imports(mod).length,0);
    const m=new WebAssembly.Instance(mod,{}).exports;
    const addr=m.sb_buffer(model.length);
    assert(addr>0);
    new Uint8Array(m.memory.buffer,addr,model.length).set(model);
    assert.equal(m.sb_open(model.length),1);
    const input=m.sb_buffer(size);
    assert(input>0);
    return {m,input,engine:{kernel:index===0?'current':'reference-'+index,wasm_bytes:binary.length,wasm_sha256:sha(binary)}};
});
const report={cpu:os.cpus()[0].model,platform:process.platform,arch:process.arch,threads:1,node:process.version,v8:process.versions.v8,
    method:"Warm V8 WebAssembly sb_run only. Decoded RGBA frames, no upload, resize, JS pixel copy, worker communication, rendering or model startup. Not a phone measurement.",
    model:path.basename(cfg.model),model_bytes:model.length,model_sha256:sha(model),collection:"VOC 2007 val",width:w,height:h,photos,warmup,loops,rows:[]};
function quantile(arr,f) {
    const a=arr.slice().sort((a,b)=>a-b);
    const pos=(a.length-1)*f,l=Math.floor(pos),r=Math.ceil(pos);
    return a[l]+(a[r]-a[l])*(pos-l);
}
for(const mode of cfg.modes) {
    const ix=['fast','balanced','detail','quality'].indexOf(mode);
    const recorded=runs.map(()=>[]),boxes=runs.map(()=>0);
    const threshold=.049;
    for(let t=-warmup;t<loops;t++){
        const off=((t+warmup)%photos)*size;
        for(let j=0;j<runs.length;j++){
            const id=(j+t+warmup)%runs.length;
            const {m,input}=runs[id];
            new Uint8Array(m.memory.buffer,input,size).set(frames.subarray(off,off+size));
            const start=performance.now();
            const n=m.sb_run(w,h,ix,threshold,[.37,.37,.38,.45][ix]);
            const elapsed=performance.now()-start;
            assert(n>=0&&n<=160);
            if(t>=0){recorded[id].push(elapsed);boxes[id]+=n;}
            for(let k=0;k<[1,1,3,18][ix];k++){
                const dims=m.sb_dimensions(k);
                assert((dims>>>16)>=320&&(dims&65535)>=320);
            }
        }
    }
    for(let id=0;id<runs.length;id++){
        const a=recorded[id];
        report.rows.push({...runs[id].engine,mode,threshold,boxes:boxes[id],mean_ms:a.reduce((x,y)=>x+y,0)/a.length,
        p50_ms:quantile(a,.5),p95_ms:quantile(a,.95),p99_ms:quantile(a,.99),
        paired_ratio_to_current:quantile(a.map((x,i)=>x/recorded[0][i]),.5)});
    }
}
console.log(JSON.stringify(report));
