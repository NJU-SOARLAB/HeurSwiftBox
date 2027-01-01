// Run real Wasm kernels under Node, including non-SIMD variants. No DOM or network.
'use strict';
const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict');
const root=path.resolve(__dirname,'..');
const stress=process.argv.includes('--stress');
const summaries=[];
function read(file){return fs.readFileSync(path.join(root,file))}
for (const coco of [false,true]) for (const scalar of [false,true]) {
  const file='swiftbox'+(coco?'80':'')+(scalar?'-scalar':'')+'.wasm';
  const module=new WebAssembly.Module(read('build/'+file));
  assert.equal(WebAssembly.Module.imports(module).length,0);
  const m=new WebAssembly.Instance(module,{}).exports;
  const names=coco?['coco80']:['nano','pocket','swiftbox'];
  function insert(bytes,target=m) {
    const p=target.sb_buffer(bytes.length);
    assert(p>0);
    new Uint8Array(target.memory.buffer,p,bytes.length).set(bytes);
  }
  assert(!m.sb_buffer(0));assert(!m.sb_buffer(268435457));
  assert(m.sb_run(1,1,1,.2,.3)<0);
  let high=0,frames=0;
  const answers=new Map();
  const rounds=stress&&!scalar?(coco?15:24):4;
  const memory=[];
  for(let cycle=0;cycle<rounds;cycle++){
    for (const name of names){
      const bytes=read('models/'+name+'.sbx');
      // A freshly loaded, isolated reference has no scratch left by another
      // model. Compare with the repeatedly reloaded instance after a failed
      // load to check both buffer reuse and transactional replacement.
      const fresh=cycle===0?new WebAssembly.Instance(module,{}).exports:null;
      if(fresh){
        insert(bytes,fresh);
        assert.equal(fresh.sb_open(bytes.length),1);
      }
      insert(bytes);
      assert.equal(m.sb_open(bytes.length),1);
      assert.equal(m.sb_dimensions(0),0,'clear old view metadata on each model change');
      bytes[22]^=2;insert(bytes);
      assert.equal(m.sb_open(bytes.length),0);
      assert(m.sb_label(coco?79:19)>0);assert.equal(m.sb_label(coco?80:20),0);
      for (const [w,h,mode] of [[576,320,0],[480,640,1],[1291,456,0],[311,170,2],[421,681,3],[1280,720,0]]){
        const im=new Uint8Array(4*w*h);
        for(let i=0;i<im.length;i+=4){
          const x=i/4%w, y=i/4/w|0;
          im[i]=x^y;im[i+1]=x/3+y/7;im[i+2]=20*x+y;im[i+3]=255;
        }
        insert(im);
        const n=m.sb_run(w,h,mode,.001,[.37,.37,.38,.45][mode]);
        assert(n>=0 && n<=160);
        const b=new DataView(m.memory.buffer,m.sb_results(),n*24);
        let last=1;
        for(let i=0;i<n;i++){
          const r=j=>b.getFloat32(24*i+j*4,true);
          const cls=b.getInt32(24*i+20,true);
          assert(cls>=0&&cls<(coco?80:20));
          assert(r(0)>=-.001&&r(1)>=-.001&&r(2)>r(0)&&r(3)>r(1)&&r(2)<w+.001&&r(3)<h+.001);
          assert(r(4)<=last&&r(4)>=.001);
          last=r(4);
        }
        const key=[name,w,h,mode].join('/');
        const data=Buffer.from(new Uint8Array(b.buffer,b.byteOffset,b.byteLength));
        if(fresh){
          insert(im,fresh);
          assert.equal(fresh.sb_run(w,h,mode,.001,[.37,.37,.38,.45][mode]),n);
          const pristine=new Uint8Array(fresh.memory.buffer,fresh.sb_results(),n*24);
          assert(data.equals(pristine),key+' differs after reload');
        }
        if(cycle===0)answers.set(key,data);else assert(data.equals(answers.get(key)));
        const count=[1,1,3,18][mode];
        for(let i=0;i<count;i++){
          const size=m.sb_dimensions(i);
          assert(Math.min(size>>>16, size&65535)>=320);
        }
        assert.equal(m.sb_dimensions(count),0);frames++;
      }
    }
    const used=m.memory.buffer.byteLength;
    memory.push(used);
    if(cycle===0)high=used;
    if(stress)assert.equal(used,high,'additional pages after an identical full round');
  }
  assert(m.memory.buffer.byteLength<=high+2*65536,'heap did not stabilize');
  console.log(file,frames,'frames',m.memory.buffer.byteLength,'linear memory bytes');
  summaries.push({file,rounds,frames,linear_memory_by_round:memory});
}
if(process.argv.includes('--save')){
  const dest=process.argv[process.argv.indexOf('--save')+1];
  fs.writeFileSync(dest,JSON.stringify({node:process.version,stress,results:summaries},null,2)+'\n');
}
