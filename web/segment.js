// The browser supplies RGBA and crop rectangles. The entire pixel classifier,
// including all class priors and seed handling, lives in the standalone Wasm.
async function openMasks(binary) {
  const {memory,m}=(await WebAssembly.instantiate(binary,{})).instance.exports;
  const base=memory.buffer.byteLength;
  let frame=-1,w=0,h=0;
  const reserve=end=>{
    const missing=end-memory.buffer.byteLength;
    if(missing>0)memory.grow(Math.ceil(missing/65536));
  };
  return request=>{
    if(request.rgba){
      w=request.width;h=request.height;
      if(!Number.isInteger(w)||!Number.isInteger(h)||w<320||h<320||
         w*h>16777216||request.rgba.byteLength!==4*w*h)throw new Error('Mask raster');
      reserve(base+4*w*h);
      new Uint8Array(memory.buffer,base,4*w*h).set(request.rgba);
      frame=request.frame;
    }
    if(frame!==request.frame)throw new Error('Mask frame');
    const dest=base+w*h*4;
    let ms=0;
    const masks=request.regions.map(({x,y,a,b,prior,strokes})=>{
      if(![x,y,a,b,prior].every(Number.isInteger)||x<0||y<0||a<1||b<1||x+a>w||y+b>h||
         prior<0||prior>20)throw new Error('Mask rectangle');
      const n=a*b;
      const work=4*Math.ceil((dest+n)/4);
      reserve(work+(2*n+71874)*4);
      const labels=new Int8Array(memory.buffer,dest,n);
      labels.fill(0);
      for(const {value,r,points} of strokes){
        const stamp=(cx,cy)=>{
          for(let j=Math.max(0,Math.ceil(cy-r));j<=Math.min(b-1,cy+r);j++){
            const dx=Math.sqrt(Math.max(0,r*r-(j-cy)*(j-cy)));
            const lo=Math.max(0,Math.ceil(cx-dx)),hi=Math.min(a-1,Math.floor(cx+dx));
            if(hi>=lo)labels.fill(value,j*a+lo,j*a+hi+1);
          }
        };
        let [px,py]=points[0];
        for(const [qx,qy] of points){
          const steps=Math.max(1,Math.ceil(Math.hypot(qx-px,qy-py)/Math.max(.5,r/2)));
          for(let k=1;k<=steps;k++)stamp(px+(qx-px)*k/steps,py+(qy-py)*k/steps);
          px=qx;py=qy;
        }
      }
      const start=performance.now();
      m(base,w,h,x,y,a,b,prior,dest,work);
      ms+=performance.now()-start;
      return new Uint8Array(memory.buffer,dest,n).slice();
    });
    return {masks,ms};
  };
}

async function maskWorker(event){
  try{
    if(event.data.init){
      self.runMask=await openMasks(event.data.init);
      self.postMessage({ready:true});
    }else{
      const result=self.runMask(event.data);
      self.postMessage(result,result.masks.map(a=>a.buffer));
    }
  }catch(e){self.postMessage({error:e.message})}
}

async function connectMasks(binary){
  let worker;
  try{
    const source='const openMasks='+openMasks.toString()+';onmessage='+maskWorker.toString();
    const address=URL.createObjectURL(new Blob([source],{type:'text/javascript'}));
    try{worker=new Worker(address)}finally{URL.revokeObjectURL(address)}
    const call=message=>new Promise((resolve,reject)=>{
      worker.onmessage=e=>e.data.error?reject(new Error(e.data.error)):resolve(e.data);
      worker.onerror=e=>{e.preventDefault();reject(new Error(e.message||'Worker'))};
      worker.postMessage(message,message.rgba?[message.rgba.buffer]:[]);
    });
    await call({init:binary});
    return {call,close:()=>worker.terminate()};
  }catch{
    worker?.terminate();
    return {call:await openMasks(binary),close(){}};
  }
}

function maskCounts(bits){
  // Row-major run lengths. A leading zero preserves a foreground first pixel.
  const counts=[];
  let value=0,n=0;
  for(const bit of bits){
    if(bit!==value){counts.push(n);value=bit;n=0}
    n++;
  }
  counts.push(n);
  return counts;
}

function createMaskEditor(){
  const $=byId, pick=$('maskPick'), masks=$('maskTask'), boxes=$('boxesTask');
  const input=document.createElement('canvas'),buffer=document.createElement('canvas');
  const inputCtx=input.getContext('2d',{willReadFrequently:true}),temp=buffer.getContext('2d');
  const aliases={airplane:'aeroplane',motorcycle:'motorbike',potted_plant:'pottedplant',
    couch:'sofa',dining_table:'diningtable',tv:'tvmonitor'};
  const tools=['addBox','keep','drop'];
  let enabled=options.get('task')==='segment',tool='',drag=null,chosen,manual=[],items=[];
  let frame=0,sent=-1,ms=0,runner,loaded,pending=null,revision=0;
  const isLive=()=>state.kind==='camera'||(state.kind==='video'&&!video.paused);
  const unit=n=>fmt(n)+' B';
  const title=b=>b.manual?t('手动框','Manual box'):names[b.label];
  const color=i=>palette[i%palette.length];
  function info(){
    const bundled=!!variants[modelName]?.bundled;
    $('maskBadge').textContent=bundled?t('内嵌','Built in'):'+'+unit(maskProgram.cbytes);
    for(const [id,file,url,n] of [['maskSource','swiftmask.c',maskProgram.code,maskProgram.cbytes],['maskWasm','swiftmask.wasm',maskProgram.wasm,maskProgram.wbytes]]){
      const a=$(id);a.href=remote?url:'data:application/octet-stream;base64,'+url;
      a.download=file;a.textContent=file+' · '+unit(n);
    }
    const [generic,labeled]=maskProgram.promptIoU;
    $('maskNote').textContent=t(
      '给定标注框时，SwiftMask 在 VOC 2007 分割测试集的 607 个实例上平均 IoU 为 '+generic+'。额外给定类别时为 '+labeled+'。',
      'On 607 VOC 2007 test instances, SwiftMask averaged '+generic+' IoU with ground-truth boxes and '+labeled+' with both boxes and labels.');
    if(modelName){
      const a=variants[modelName];
      const score=$('maskScore');
      score.hidden=!a.maskAP||(!a.compact&&(engine.scalar||state.mode!==3));
      if(!score.hidden)score.textContent=t(
        '全自动实例分割，包含漏检和误检。VOC 2007 分割测试集 210 张图，掩码 mAP@50 为 '+a.maskAP[0]+'。COCO val2017 的 20 个共有类别，掩码 AP50 为 '+a.maskAP[1]+'。',
        'Automatic instance masks include missed objects and false alarms. Mask mAP@50 was '+a.maskAP[0]+' on the 210 VOC 2007 segmentation test images. Mask AP50 was '+a.maskAP[1]+' on the 20 shared classes of COCO val2017.');
      $('maskCodeBytes').textContent='C '+unit(maskProgram.cbytes);
      $('maskEngineBytes').textContent='Wasm '+unit(maskProgram.wbytes);
      for(const id of ['maskPart','maskCodeBytes','maskEngineBytes'])$(id).hidden=bundled;
      $('totalCodeBytes').textContent=t('源码 ','Source ')+unit((a.cbytes||a.source)+(bundled?0:maskProgram.cbytes));
      $('totalEngineBytes').textContent='Wasm '+unit(engine.paramBytes+engine.codeBytes+(bundled?0:maskProgram.wbytes));
    }
    canvas.setAttribute('aria-label',enabled?t('逐实例分割图，可选择目标或画框','Instance masks. Select an object or draw a box.'):t('带目标框的检测画面','Image with detection boxes'));
    pick.setAttribute('aria-label',t('选中目标','Selected object'));
    renderControls();
  }
  function reset(){
    frame++;revision++;sent=-1;ms=0;
    items=[];manual=[];chosen=null;drag=null;tool='';
    renderControls();
  }
  function renderControls(){
    masks.setAttribute('aria-pressed',String(enabled));
    boxes.setAttribute('aria-pressed',String(!enabled));
    $('maskTools').hidden=!enabled;
    // The Duo header already reports the complete program, including masks.
    $('maskCost').hidden=!enabled||!!variants[modelName]?.bundled;
    const selected=modelName||initial;
    const comparison=selected==='swiftbox'?'max':selected;
    const report=(remote?'./benchmarks/':'https://www.soar-lab.org/swiftbox/benchmarks/')+
      '?task='+(enabled?'mask':'box')+'&a='+comparison+(comparison==='coco80'?'&set=coco&scope=full':'');
    if($('benchLink').getAttribute('href')!==report)$('benchLink').href=report;
    updateOverview(selected, enabled);
    const ready=state.ready&&!state.loading;
    const edit=enabled&&ready&&!isLive();
    const current=!!chosen?.mask;
    canvas.classList.toggle('draw',edit&&!!tool);
    canvas.classList.toggle('pick',edit&&!tool);
    if(!enabled){
      document.querySelectorAll('#items li.selected').forEach(node=>node.classList.remove('selected'));
      return;
    }
    const opts=items.map((b,i)=>(i+1)+' · '+title(b)+(b.manual?'':'  '+b.score.toFixed(2)));
    const text=JSON.stringify(opts);
    if(pick.dataset.key!==text){
      pick.dataset.key=text;
      pick.replaceChildren(...(opts.length?opts:[t('未选中物体','No object')]).map((s,i)=>new Option(s,String(i))));
    }
    pick.value=String(Math.max(0,items.indexOf(chosen)));
    pick.disabled=!edit||!items.length;
    for(const id of tools){
      $(id).disabled=!edit||(id!=='addBox'&&!current);
      $(id).setAttribute('aria-pressed',String(tool===id));
    }
    $('removeBox').hidden=!chosen?.manual;
    $('undoMask').disabled=!edit||!(chosen?.strokes?.length||chosen?.manual);
    $('cutoutPNG').disabled=$('maskPNG').disabled=!ready||!current||!!pending;
    const hint=isLive()?t('暂停或定格后可手动修正。','Pause or capture a frame to edit.'):
      tool==='addBox'?t('在图上拖出紧贴物体的框。','Drag a tight box around the object.'):
      tool==='keep'?t('在框内涂抹需要保留的区域。','Brush inside the box to keep pixels.'):
      tool==='drop'?t('在框内涂抹要去掉的背景。','Brush over unwanted background.'):
      !items.length?t('点「框选」手动分割物体。','Draw a box to segment an object.'):
      chosen?.mask?.empty?t('没有选出前景，可用前景画笔修正。','Empty mask. Mark the foreground.'):
      t('点选物体，可框选漏检目标或涂抹修正。','Select an object, draw a new box or correct a mask.');
    $('maskHint').textContent=hint;
    $('maskTime').textContent=pending?t('分割中…','Segmenting…'):sent===frame&&items.length?ms.toFixed(1)+' ms':'';
    document.querySelectorAll('#items li').forEach((node,i)=>node.classList.toggle('selected',items[i]===chosen));
    if(ready){
      $('json').disabled=$('save').disabled=!!pending||items.some(b=>!b.mask);
    }
  }
  function area(b){
    const width=input.width,height=input.height;
    const x=Math.max(0,Math.min(width-1,Math.floor(b.x0*width/canvas.width)));
    const y=Math.max(0,Math.min(height-1,Math.floor(b.y0*height/canvas.height)));
    const a=Math.max(1,Math.min(width,Math.ceil(b.x1*width/canvas.width))-x);
    const h=Math.max(1,Math.min(height,Math.ceil(b.y1*height/canvas.height))-y);
    const key=english[b.label];
    const label=maskProgram.voc.indexOf(aliases[key]||key);
    return {x,y,a,b:h,prior:label<0?20:label,strokes:b.strokes||[]};
  }
  function raster(){
    const scale=Math.max(320/Math.min(source.width,source.height),Math.min(1,1280/Math.max(source.width,source.height)));
    const width=Math.round(source.width*scale),height=Math.round(source.height*scale);
    if(width*height>16777216||Math.max(width,height)>16384)throw new Error('Mask raster too large');
    input.width=width;input.height=height;
    inputCtx.drawImage(source,0,0,width,height);
    return {width,height,rgba:inputCtx.getImageData(0,0,width,height).data};
  }
  async function process(){
    while(enabled&&state.ready){
      if(!runner||loaded!==engine.maskAsset){
        runner?.close();
        loaded=engine.maskAsset;
        runner=await connectMasks(await bytes(loaded));sent=-1;
        continue;
      }
      const active=items.filter(b=>!b.mask);
      if(!active.length)return;
      const generation=revision,current=frame;
      const data=sent===frame?{}:raster();
      const regions=active.map(area);
      const result=await runner.call({...data,frame:current,regions});
      if(current!==frame||!enabled)continue;
      sent=current;
      if(generation!==revision)continue;
      ms=result.ms;
      for(let i=0;i<active.length;i++){
        const bits=result.masks[i];
        active[i].mask={...regions[i],bits,empty:!bits.includes(1)};
      }
      paint();
    }
  }
  function update(){
    if(enabled){
      items=state.active.concat(manual);
      if(!items.includes(chosen))chosen=items[0];
      if(!chosen&&tool!=='addBox')tool='';
      if(state.ready&&!pending&&items.some(b=>!b.mask)){
        pending=process().catch(()=>{
          runner?.close();runner=null;sent=-1;
          toggle(false);
          error(t('无法运行分割器，已保留检测结果。','Could not segment this image. Detections are still available.'));
        }).finally(()=>{
          pending=null;renderControls();
          if(enabled&&state.ready&&items.some(b=>!b.mask))update();
        });
      }
    }
    renderControls();
    return pending;
  }
  function toggle(on){
    enabled=on;revision++;tool='';drag=null;state.hover=-1;
    if(on)$('overlay').checked=true;
    else if(state.ready)$('save').disabled=$('json').disabled=false;
    if(remote){
      const u=new URL(location.href);
      if(on)u.searchParams.set('task','segment');else u.searchParams.delete('task');
      try{history.replaceState(null,'',u)}catch{}
    }
    if(modelName)showBytes(variants[modelName]);
    info();update();
    if(state.width)paint();
  }
  function select(b){
    if(!enabled||!b)return;
    chosen=b;tool='';drag=null;state.hover=-1;
    renderControls();paint();
  }
  function drawMask(b,i,force){
    if(!b.mask)return;
    const {x,y,a,b:h,bits}=b.mask;
    const hi=!force&&(state.hover<0?chosen===b:state.hover===i);
    const low=!force&&state.hover>=0&&!hi;
    const shade=parseInt(color(i).slice(1),16);
    buffer.width=a;buffer.height=h;
    const pixels=temp.createImageData(a,h);
    const bytes=pixels.data;
    for(let k=0;k<bits.length;k++){
      if(!bits[k])continue;
      const edge=k<a||k>=bits.length-a||k%a===0||(k+1)%a===0||!bits[k-a]||!bits[k+a]||!bits[k-1]||!bits[k+1];
      bytes[4*k]=shade>>>16;
      bytes[4*k+1]=(shade>>>8)&255;
      bytes[4*k+2]=shade&255;
      bytes[4*k+3]=edge?255:hi?145:110;
    }
    temp.putImageData(pixels,0,0);
    ctx.globalAlpha=low ? .29 : 1;
    const sx=canvas.width/input.width,sy=canvas.height/input.height;
    ctx.drawImage(buffer,x*sx,y*sy,a*sx,h*sy);
    ctx.globalAlpha=1;
  }
  function paintMasks(force){
    if(!enabled)return false;
    for(let i=items.length-1;i>=0;i--){
      if(!force&&chosen===items[i])continue;
      drawMask(items[i],i,force);
    }
    if(!force&&chosen)drawMask(chosen,items.indexOf(chosen),false);
    if(!force&&chosen&&(tool==='keep'||tool==='drop'||chosen.mask?.empty||chosen.manual)){
      const b=chosen;
      ctx.save();ctx.strokeStyle=color(items.indexOf(b));ctx.lineWidth=Math.max(2,canvas.width/450);
      ctx.setLineDash([ctx.lineWidth*3,ctx.lineWidth*2]);
      ctx.strokeRect(b.x0,b.y0,b.x1-b.x0,b.y1-b.y0);ctx.restore();
    }
    if(!force&&drag){
      ctx.save();
      ctx.strokeStyle=drag.mode==='drop'?'#ff7868':'#61ffb6';
      ctx.lineCap=ctx.lineJoin='round';ctx.lineWidth=drag.mode==='addBox'?Math.max(2,canvas.width/360):drag.radius*2;
      const [x,y]=drag.points[0],[X,Y]=drag.points[drag.points.length-1];
      if(drag.mode==='addBox')ctx.strokeRect(x,y,X-x,Y-y);
      else{
        ctx.beginPath();ctx.moveTo(x,y);
        for(const [u,v] of drag.points)ctx.lineTo(u,v);
        ctx.lineTo(X+.01,Y);ctx.stroke();
      }
      ctx.restore();
    }
    return true;
  }
  // CSS object-fit can letterbox tall pictures. Map pointer positions through
  // the actual drawn image, including the offset of both letterbox margins.
  function point(e,clamp){
    const r=canvas.getBoundingClientRect(),w=canvas.width,h=canvas.height;
    const s=Math.min(r.width/w,r.height/h);
    const x=(e.clientX-r.left-r.width/2)/s+w/2,y=(e.clientY-r.top-r.height/2)/s+h/2;
    if(!clamp&&(x<0||y<0||x>w||y>h))return;
    return [Math.min(w,Math.max(0,x)),Math.min(h,Math.max(0,y)),s];
  }
  function hit(x,y){
    let first;
    for(const b of items){
      const a=b.mask;
      if(x<b.x0||y<b.y0||x>=b.x1||y>=b.y1)continue;
      if(!first)first=b;
      if(!a)continue;
      const col=Math.floor(x*input.width/canvas.width)-a.x,row=Math.floor(y*input.height/canvas.height)-a.y;
      if(a.bits[row*a.a+col])return b;
    }
    return first;
  }
  function finish(e,cancel=false){
    if(!drag||drag.id!==e.pointerId)return;
    const cur=drag;drag=null;
    if(canvas.hasPointerCapture(e.pointerId))canvas.releasePointerCapture(e.pointerId);
    if(cancel){paint();return}
    cur.points.push(point(e,true));
    if(cur.mode==='addBox'){
      const [x,y,s]=cur.points[0],[X,Y]=cur.points[cur.points.length-1];
      if(Math.min(Math.abs(X-x),Math.abs(Y-y))*s<4){paint();return}
      chosen={manual:true,label:-1,x0:Math.min(x,X),y0:Math.min(y,Y),x1:Math.max(x,X),y1:Math.max(y,Y),strokes:[]};
      manual.push(chosen);tool='';
    }else{
      if(!chosen?.mask)return;
      const {x,y}=chosen.mask;
      const points=cur.points.map(([a,b])=>[a*input.width/canvas.width-x,b*input.height/canvas.height-y]);
      (chosen.strokes||=[]).push({value:cur.mode==='keep'?1:-1,r:Math.max(1,cur.radius*input.width/canvas.width),points});
      chosen.mask=null;
    }
    revision++;update();paint();
  }
  canvas.addEventListener('pointerdown',e=>{
    if(!enabled||!state.ready||isLive()||!e.isPrimary||e.button!==0||drag)return;
    const pos=point(e,false);if(!pos)return;
    if(!tool){select(hit(pos[0],pos[1]));return}
    if(tool!=='addBox'&&!chosen?.mask)return;
    e.preventDefault();canvas.setPointerCapture(e.pointerId);
    drag={id:e.pointerId,mode:tool,points:[pos],radius:(e.pointerType==='touch'?8:5)/pos[2]};
    paint();
  });
  canvas.addEventListener('pointermove',e=>{
    if(!drag||drag.id!==e.pointerId)return;
    drag.points.push(point(e,true));
    if(!drag.painting){
      drag.painting=true;
      requestAnimationFrame(()=>{if(drag){drag.painting=false;paint()}});
    }
  });
  canvas.addEventListener('pointerup',e=>finish(e));
  canvas.addEventListener('pointercancel',e=>finish(e,true));
  canvas.addEventListener('lostpointercapture',e=>finish(e,true));
  pick.onchange=()=>select(items[Number(pick.value)]);
  for(const key of tools)$(key).onclick=()=>{
    tool=tool===key?'':key;drag=null;$('overlay').checked=true;
    if(tool)canvas.scrollIntoView({block:'nearest'});
    renderControls();paint();
  };
  $('removeBox').onclick=()=>{
    if(!chosen?.manual)return;
    manual=manual.filter(b=>b!==chosen);chosen=null;tool='';revision++;update();paint();
  };
  $('undoMask').onclick=()=>{
    if(chosen?.strokes?.length){chosen.strokes.pop();chosen.mask=null;revision++;update();paint()}
    else if(chosen?.manual)$('removeBox').click();
  };
  function save(cutout){
    if(!chosen?.mask)return;
    const {bits,x,y,a,b}=chosen.mask;
    const view=document.createElement('canvas');
    view.width=cutout?a:input.width;view.height=cutout?b:input.height;
    const c=view.getContext('2d');
    if(!cutout){c.fillStyle='black';c.fillRect(0,0,view.width,view.height)}
    const image=cutout?inputCtx.getImageData(x,y,a,b):c.createImageData(a,b);
    for(let j=0;j<bits.length;j++){
      const i=j*4;
      if(cutout)image.data[i+3]=bits[j]*255;
      else{image.data[i]=image.data[i+1]=image.data[i+2]=bits[j]*255;image.data[i+3]=255}
    }
    c.putImageData(image,cutout?0:x,cutout?0:y);
    view.toBlob(blob=>{if(blob)download(blob,cutout?'swiftbox-cutout.png':'swiftbox-mask.png')},'image/png');
  }
  function json(){
    if(!enabled||items.some(b=>!b.mask))return {};
    if(!items.length&&sent!==frame)raster();
    return {task:'segment',maskRaster:[input.width,input.height],maskEncoding:'row-major runs starting with zero, within crop',instances:items.map((b,i)=>{
      const {x,y,a,b:h,bits}=b.mask;
      return {detection:b.manual?null:i,label:b.manual?'region':english[b.label],manual:!!b.manual,
        xyxy:scaleBox(b),crop:[x,y,a,h],counts:maskCounts(bits)};
    })};
  }
  $('maskPNG').onclick=()=>save(false);
  $('cutoutPNG').onclick=()=>save(true);
  masks.onclick=()=>toggle(true);
  boxes.onclick=()=>toggle(false);
  return {info,reset,update,renderControls,paint:paintMasks,json,select,
    get enabled(){return enabled},get pending(){return pending}};
}
