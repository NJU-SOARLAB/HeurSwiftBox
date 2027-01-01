async function startEngine(bytes,model) {
  let wasm;
  if(model.compact){
    // The C detector chooses scores and boxes. The host supplies RGBA,
    // initializes output buffers and converts the packed output units.
    wasm=(await WebAssembly.instantiate(bytes,{})).instance.exports;
    const base=wasm.memory.buffer.byteLength;
    const call=(rgba,w,h,mode,overlap,threshold)=>{
      if(w<1||h<1||w>4096||h>4096||rgba.length!==4*w*h||
         (model.fixed&&(w!==model.fixed||h!==model.height)))throw new Error("Unsupported image dimensions");
      const output=base+rgba.length;
      const slots=20*model.slots;
      const scratch=output+slots*(model.packed?8:20);
      const diff=scratch+(model.work||0)-wasm.memory.buffer.byteLength;
      if(diff>0)wasm.memory.grow(Math.ceil(diff/65536));
      new Uint8Array(wasm.memory.buffer,base,rgba.length).set(rgba);
      const t0=performance.now();
      if(model.margins){
        new Uint32Array(wasm.memory.buffer,output,slots).fill(0);
        wasm.d(output,base);
      }else if(model.packed)wasm.d(output,base);
      else if(model.work)wasm.d(base,output,scratch);
      else if(model.fixed)wasm.d(base,output);
      else wasm.d(base,w,h,output);
      const ms=performance.now()-t0;
      const boxes=[];
      if(model.margins){
        const raw=new DataView(wasm.memory.buffer,output,slots*4);
        for(let label=0;label<slots;label++){
          const v=raw.getUint32(label*4,true),score=Math.fround((v&1048575)/1048575);
          if(score>=threshold)boxes.push({x0:(v>>>20&7)*32,y0:(v>>>23&7)*20,
            x1:512-(v>>>26&7)*32,y1:320-(v>>>29)*20,score,label});
        }
      }else if(model.packed){
        // Pin and its x86-64 implementation use the same 8-byte records.
        // Coordinates are in 1/256 image units and the contrast in 1/(64² × 255).
        const raw=new DataView(wasm.memory.buffer,output,slots*8);
        for(let label=0;label<slots;label++){
          const j=label*8,score=Math.fround(raw.getUint32(j+4,true)/1044480);
          if(score>=threshold)boxes.push({x0:raw.getUint8(j)*2,y0:raw.getUint8(j+1)*2,
            x1:raw.getUint8(j+2)*2,y1:raw.getUint8(j+3)*2,score,label});
        }
      }else{
        const raw=new Float32Array(wasm.memory.buffer,output,slots*5);
        for(let i=0;i<slots;i++){
          const j=i*5,label=i%20;
          if(raw[j+4]>=threshold)boxes.push({x0:raw[j],y0:raw[j+1],x1:raw[j+2],y1:raw[j+3],score:raw[j+4],label});
        }
      }
      boxes.sort((a,b)=>b.score-a.score);
      return {boxes,ms,rasters:[[Math.max(320,w),Math.max(320,h)]]};
    };
    call.labels=model.names;
    return call;
  }
  // The module owns its allocator. No host functions are imported.
  wasm=(await WebAssembly.instantiate(bytes,{})).instance.exports;
  const ptr=wasm.sb_buffer(model.length);
  if(!ptr)throw new Error('参数内存不足');
  new Uint8Array(wasm.memory.buffer,ptr,model.length).set(model);
  if(!wasm.sb_open(model.length))throw new Error('无法载入模型');
  // Resolve the label order from the compiled engine itself.
  const labels=[];
  const memory=new Uint8Array(wasm.memory.buffer);
  for(let i=0;i<80;i++){
    const at=wasm.sb_label(i);
    if(!at)break;
    labels.push(new TextDecoder().decode(memory.subarray(at,memory.indexOf(0,at))));
  }
  function detect(rgba,w,h,mode=3,iou=[.37,.37,.38,.45][mode],threshold=0.01){
    if(rgba.length!==w*h*4)throw new Error('图像大小不匹配');
    const p=wasm.sb_buffer(rgba.length);
    if(!p)throw new Error('输入太大');
    new Uint8Array(wasm.memory.buffer,p,rgba.length).set(rgba);
    const t0=performance.now();
    const n=wasm.sb_run(w,h,mode,threshold,iou);
    const ms=performance.now()-t0;
    if(n<0)throw new Error('无效输入');
    const view=new DataView(wasm.memory.buffer,wasm.sb_results(),n*24);
    const boxes=[];
    for(let i=0;i<n;i++){
      const f=j=>view.getFloat32(i*24+4*j,true);
      boxes.push({x0:f(0),y0:f(1),x1:f(2),y1:f(3),score:f(4),label:view.getInt32(i*24+20,true)});
    }
    const rasters=[];
    for(let v=0;v<24;v++){
      const packed=wasm.sb_dimensions(v);
      if(!packed)break;
      const w=packed>>>16,h=packed&65535;
      if(Math.min(w,h)<320)throw new Error('Invalid detection raster');
      rasters.push([w,h]);
    }
    return {boxes,ms,rasters};
  };
  detect.labels=labels;
  return detect;
}
