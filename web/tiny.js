(async()=>{
  const zh=/^(zh|yue|cmn)/i.test(navigator.language);
  document.documentElement.lang=zh?'zh':'en';
  let media,img,pending=0;
  const names=(zh?"飞机 自行车 鸟 船 瓶子 公交车 汽车 猫 椅子 牛 餐桌 狗 马 摩托车 人 盆栽 羊 沙发 火车 显示器":"plane bike bird boat bottle bus car cat chair cow table dog horse motorcycle person plant sheep sofa train TV").split(' ');
  const t=(a,b)=>zh?a:b,ctx=C.getContext("2d");
  if(zh)G.textContent='查看源码 ↗';
  if(@MARGINS@)N.textContent=t('压缩实验，定位不可靠，误报很多。','Size experiment. Poor localization and frequent false alarms.');
  const work=C.cloneNode(),pixels=work.getContext("2d");
  const error=()=>Z.textContent=t('请选图片','Try a photo');

  L.textContent=t('选图片','Photo');
  T.textContent=t('最低得分','Score');
  Z.textContent=t('本机处理 · 实验版','On device · Experimental');
  function close(s){s?.getTracks().forEach(t=>t.stop())}
  function stop(){
    pending++;
    close(media);
    V.srcObject=media=null;
    K.textContent=t("打开相机","Camera");
  }
  stop();
  const e=(await WebAssembly.instantiate(Uint8Array.from(atob('@WASM@'),a=>a.charCodeAt(0)))).instance.exports;
  const base=e.memory.buffer.byteLength;
  e.memory.grow(@PAGES@);
  const buf=e.memory.buffer,raw=new Uint8Array(buf,base,@BYTES@);
  const boxes=@MARGINS@?new Uint32Array(buf,base+@BYTES@,20):@PACKED@?new Uint8Array(buf,base+@BYTES@,160):new Float32Array(buf,base+@BYTES@,@WORDS@);
  const scores=@PACKED@?new DataView(buf,base+@BYTES@):null;
  // Duo runs both functions from the same module. Reuse the bytes after
  // the last output row as the mask's seed and float workspace.
  const layer=@MASKS@?C.cloneNode():null;
  function shade(x,y,X,Y,label,h){
    x=Math.floor(x);y=Math.floor(y);
    const a=Math.min(@WIDTH@,Math.ceil(X))-x,b=Math.min(@HEIGHT@,Math.ceil(Y))-y;
    const start=base+@BYTES@+1200;
    const bits=new Uint8Array(buf,start,a*b).fill(0);
    e.m(base,@WIDTH@,@HEIGHT@,x,y,a,b,label,start,start+@WIDTH@*@HEIGHT@);
    const tint=ctx.createImageData(a,b),c=tint.data;
    for(let k=0;k<bits.length;k++)if(bits[k]){
      c[4*k]=(label*73+40)%256;c[4*k+1]=235;c[4*k+2]=255-label*11;c[4*k+3]=133;
    }
    layer.getContext('2d').putImageData(tint,0,0);
    ctx.drawImage(layer,0,0,a,b,x,y*h/@HEIGHT@,a,b*h/@HEIGHT@);
  }
  function draw(fresh=false){
    O.value=R.value/100;
    if(!img&&!media)return;
    if(media){
      if(V.readyState<2)return;
      pixels.drawImage(V,0,0,@WIDTH@,@HEIGHT@);
    }
    if(media||fresh){
      raw.set(pixels.getImageData(0,0,@WIDTH@,@HEIGHT@).data);
      if(@MARGINS@)boxes.fill(0);
      if(@PACKED@||@MARGINS@)e.d(base+@BYTES@,base);
      else e.d(base,base+@BYTES@);
    }
    const ratio=media?V.videoHeight/V.videoWidth:img.height/img.width;
    C.hidden=false;const h=C.height=Math.min(1536,Math.max(1,Math.round(@WIDTH@*ratio)));
    ctx.drawImage(media?V:img,0,0,@WIDTH@,h);
    ctx.fillStyle=ctx.strokeStyle='#74ffbf';ctx.lineWidth=4;ctx.font="bold 22px system-ui";
    let hits=[];
    for(let j=0;j<@WORDS@/5;j++){
      const b=@MARGINS@?boxes[j]:0;
      let [x,y,X,Y,score]=@MARGINS@?[(b>>>20&7)*32,(b>>>23&7)*20,512-(b>>>26&7)*32,320-(b>>>29)*20,(b&1048575)/1048575]:@PACKED@?[...Array.from(boxes.subarray(j*8,j*8+4),v=>v*2),scores.getUint32(j*8+4,true)/1044480]:boxes.subarray(j*5,j*5+5);
      if(score<O.value)continue;
      const label=names[j%20];
      hits.push(label+' '+score.toFixed(2));
      if(@MASKS@&&M.checked)shade(x,y,X,Y,j%20,h);
      y*=h/@HEIGHT@;
      ctx.strokeRect(x,y,X-x,Y*h/@HEIGHT@-y);
      ctx.fillText(label,x+4,y+24);
    }
    Z.textContent=hits.join(' · ')||t('未检出','No detections');
  }
  R.oninput=()=>draw();
  if(@MASKS@){
    D.textContent=t('显示分割','Show masks');
    M.onchange=R.oninput;
  }
  draw();
  P.onchange=async()=>{
    const file=P.files[0];if(!file)return;
    stop();img?.close();img=null;
    const id=pending;
    P.value='';
    try{
      const source=await createImageBitmap(file);
      if(id===pending){
        img=source;
        pixels.drawImage(img,0,0,@WIDTH@,@HEIGHT@);draw(true);
      }else source.close();
    }catch{error()}
  };
  K.disabled=false;
  K.onclick=async()=>{
    if(media){stop();return}
    const id=++pending;
    try{
      const stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:"environment",width:{min:320},height:{min:320}}});
      if(id!==pending){close(stream);return}
      img?.close();img=null;
      V.srcObject=media=stream;
      K.textContent=t('关闭相机','Stop');
      await V.play();
      (function loop(){
        if(id===pending){draw();requestAnimationFrame(loop)}
      })()
    }catch{if(id===pending){stop();error()}}
  };
  onpagehide=stop;
  document.onvisibilitychange=()=>{if(document.hidden)stop()};
})().catch(()=>Z.textContent="需要 Wasm · Wasm required")
