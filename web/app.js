const byId=id=>document.getElementById(id);
const fmt=b=>b.toLocaleString(en?'en-US':'zh-CN');
const canvas=byId('canvas'),ctx=canvas.getContext('2d'),video=byId('video');
const source=document.createElement('canvas'),sourceCtx=source.getContext('2d',{willReadFrequently:true});
const variant=byId('variant');
const fixedCanvas=document.createElement('canvas');
fixedCanvas.width=576;fixedCanvas.height=320;
const fixedCtx=fixedCanvas.getContext('2d',{willReadFrequently:true});
const base64=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
const palette=['#7bf6c6','#ffce67','#96cffd','#f7a6ce','#d2b5ff','#8df0ff'];
const options=new URLSearchParams(location.search);
// The device preference wins even when a visitor follows an old shared link.
function systemEnglish(){
  const locales=navigator.languages?.length?navigator.languages:[navigator.language];
  for(const locale of locales){
    const primary=String(locale).toLowerCase().split(/[-_]/)[0];
    if(primary==='zh'||primary==='yue'||primary==='cmn')return false;
    if(primary==='en')return true;
  }
  return true;
}
let en=systemEnglish();
const t=(zh,eng)=>en?eng:zh;
const state={mode:3,kind:'idle',cut:.40,token:0,url:null,stream:null,hover:-1,boxes:[],active:[],width:0,height:0,frame:0,clock:0,lastDraw:0,
             facing:'environment',example:false,rasters:[],loading:true,ready:false,busy:false,rerun:false,lastTime:-1};
let engine,names=[],english=[],modelName;
const choice=options.get('model');
const initial=Object.prototype.hasOwnProperty.call(variants,choice)?choice:Object.keys(variants)[0];
function error(msg='',canCapture=false){
  byId('message').textContent=msg;
  byId('error').hidden=!msg;
  byId('cameraFallback').hidden=!canCapture;
}
function title(){
  if(state.example)return gallery?gallery.title(state.example):t('骑行者 · 示例照片','Cyclist · Example');
  if(state.kind==='camera')return t('实时相机','Live camera');
  if(state.still)return t('相机快照','Camera still');
  return state.title||t('准备画面…','Preparing…');
}
function showComparisons(){
  const list=Object.entries(variants).filter(([,v])=>v.count===20);
  byId('compare').hidden=list.length<2;
  if(list.length<2)return;
  byId('compareTitle').textContent=t('对比 '+list.length+' 款检测器','Compare '+list.length+' detectors');
  const length=v=>v.cbytes||v.source;
  list.sort((a,b)=>length(a[1])-length(b[1]));
  byId('compareRows').replaceChildren(...list.map(([key,v])=>{
    const button=document.createElement('button');
    button.className='columns';
    button.type='button';
    button.setAttribute('aria-pressed',String(key===modelName));
    const wasm=v.wbytes||v.pbytes+kernels[v.count].wbytes;
    for(const field of [t(v.title,v.en),fmt(length(v)),fmt(wasm),v.ap.toFixed(2)+'%']){
      const cell=document.createElement('span');cell.textContent=field;
      button.appendChild(cell);
    }
    button.lastElementChild.style.setProperty('--ap',v.ap+'%');
    button.onclick=()=>{
      if(state.loading)return;
      byId('compare').open=false;
      byId('compareTitle').focus({preventScroll:true});
      if(key!==modelName){
        variant.value=key;
        variant.dispatchEvent(new Event('change'));
      }
      byId('footprint').scrollIntoView({block:'nearest'});
    };
    const row=document.createElement('div'),link=document.createElement('a');
    row.className='compare-item';
    link.href='#code-'+key;
    link.className='open-code';
    link.setAttribute('aria-haspopup','dialog');
    link.title=t('查看'+v.title+'源码','View '+v.en+' source');
    link.setAttribute('aria-label',link.title);
    row.append(button,link);
    return row;
  }));
}
function quickModel(){
  if(maskEditor.enabled&&variants.duo&&modelName!=='duo')return 'duo';
  return variants[modelName]?.compact?'swiftbox':'s10';
}
function showBytes(v){
  const compact=!!v.compact;
  const size=n=>n.toLocaleString(en?'en-US':'zh-CN')+' B';
  const exact=n=>size(n)+' · '+(n/1024).toFixed(3)+' KiB';
  const w=engine.codeBytes,p=engine.paramBytes;
  byId('footprint').hidden=false;
  showComparisons();
  byId('sizeLabel').textContent=v.x64?t('x86-64 含参数','x86-64 + data'):compact?t('内嵌参数表','Data table'):t('模型大小','Model size');
  byId('modelSize').textContent=size(v.x64||v.pbytes);
  byId('modelSize').title=exact(v.x64||v.pbytes);
  byId('sourceLabel').textContent=compact?t('C 源码含参数','C + data'):t('C++ 源码＋参数','C++ + model');
  byId('sourceSize').textContent=size(compact?v.cbytes:v.source);
  byId('sourceSize').title=exact(compact?v.cbytes:v.source);
  const primary=compact&&!v.x64?'sourceSize':'modelSize';
  for(const field of ['sourceSize','modelSize'])byId(field).parentElement.classList.toggle('major',field===primary);
  byId('sourceFiles').hidden=compact;
  if(!compact){
    const k=kernels[v.count],base=v.count===20?'swiftbox':'swiftbox80';
    const archive=byId('getArchive');
    archive.hidden=!v.archive;
    if(v.archive){
      archive.href=v.archive;
      archive.download='SwiftBox-Core.zip';
      archive.textContent=t('源码与参数 ZIP','Source and model ZIP')+' · '+size(v.archiveBytes);
    }
    for(const [id,file,url,caption] of [
       ['getSource',base+'.cpp',k.code,t('下载 C++ 源码','C++ source')+' · '+size(k.cppbytes)],
       ['getModel',modelName+'.sbx',v.params,t('模型参数','Model weights')+' · '+size(p)],
       ['getWasm',base+(engine.scalar?'-scalar':'')+'.wasm',engine.scalar?k.scalar:k.wasm,'Wasm · '+size(w)]
    ]){
      const a=byId(id);a.href=remote?url:'data:application/octet-stream;base64,'+url;
      a.download=file;a.textContent=caption;
    }
  }
  byId('engineLabel').textContent=compact?t('Wasm 含参数','Wasm + data'):t('Wasm 含参数','Wasm + model');
  byId('engineSize').textContent=size(w+p);byId('engineSize').title=exact(w+p);
  byId('byteDetails').textContent=v.x64?t('浏览器使用 Wasm · 内嵌表 ','Browser runs Wasm · Table ')+size(v.pbytes):compact?t('参数已内嵌 · 无外部导入','Embedded data · Zero imports'):
      size(w)+t(' 程序 + ',' code + ')+size(p)+t(' 参数',' data');
  byId('measure').textContent=(compact?
    t('C 文件和 Wasm 是同一算法的两种形式，大小分别计算。','C and Wasm are two representations of one detector, measured separately.'):
    t('本机使用的 Wasm 和模型参数共 ','This Wasm and its parameters total ')+size(p+w)+t('。C++ 推理源码连同参数共 ','. C++ inference source plus parameters totals ')+size(v.source)+t('。','.'))+
    t(' 均按文件实际字节计，不含网页、图片解码、界面和浏览器运行时。1 KiB 等于 1,024 B。',' Sizes are file bytes, excluding the page, image decoding, UI and browser runtime. 1 KiB equals 1,024 B.');
  const link=byId('quick');
  link.hidden=!variants.s10;
  link.disabled=state.loading&&!engine;
  if(variants.s10){
    const target=quickModel(),m=variants[target];
    link.textContent=target==='swiftbox'?t('返回标准版 →','Try Standard →'):m.en+' · C '+size(m.cbytes)+' →';
  }
  if(v.bundled)byId('byteDetails').textContent=t('Duo · 检测＋分割','Duo · Boxes + masks');
  else if(v.work)byId('byteDetails').textContent=t('S10 · 20 类检测','S10 · 20 classes');
  if(modelName==='c100')byId('byteDetails').textContent=t('压缩实验 · 误检率很高','Size experiment · Many false alarms');
  if(variants.c100?.tiny&&variants.pin?.tiny&&variants.seed?.tiny&&variants.weave?.tiny){
    byId('tinyPages').hidden=false;
    byId('tinyTitle').textContent=remote?t('极简相机 · 整页大小','Mini camera · Full page size'):t('下载极简相机 · 整页大小','Download mini camera · Full page size');
    for(const key of ['c100','pin','seed','weave','s10','duo']){
      const m=variants[key],a=byId(key+'Page');
      a.href=remote?m.tiny:'data:application/octet-stream;base64,'+m.tiny;
      if(!remote)a.download=key+'.html';
      a.textContent=m.en+' · '+size(m.pageSize)+(remote?' ↗':' ↓');
    }
  }
}
function labels(){
  gallery?.translate();
  document.documentElement.lang=en?'en':'zh-CN';
  document.title=t('HeurSwiftBox · 本地检测与分割','HeurSwiftBox · Detection and segmentation')+' | SOARLAB';
  byId('language').textContent=t('EN','中文');
  byId('language').setAttribute('aria-label',t('Switch to English','切换到中文'));
  byId('home').href='https://www.soar-lab.org/'+(en?'':'zh/')+'open-source/';
  document.querySelectorAll('[data-en]').forEach(el=>{
    if(!el.dataset.zh)el.dataset.zh=el.textContent;
    el.textContent=en?el.dataset.en:el.dataset.zh;
  });
  canvas.setAttribute('aria-label',t('带目标框的检测画面','Image with detection boxes'));
  byId('seek').setAttribute('aria-label',t('视频位置','Seek video'));
  byId('name').textContent=title();
  updateRaster();
  const current=variant.value||initial;
  variant.replaceChildren();
  const standard=document.createElement('optgroup'),small=document.createElement('optgroup');
  standard.label=t('多目标检测','Object detectors');
  small.label=t('极简 C 实验 · 含参数源码','Single-file C · Experimental');
  for(const [id,m] of Object.entries(variants)){
    const text=t(m.title,m.en)+' · '+(m.compact?m.cbytes+' B':m.count+t(' 类',' classes')+' · '+m.kib+' KiB');
    (m.compact&&!m.work?small:standard).appendChild(new Option(text,id));
  }
  variant.appendChild(standard);
  if(small.children.length)variant.appendChild(small);
  variant.value=current;
  const selected=modelName||initial;
  byId('viewSource').href=byId('modelCode').href='#code-'+selected;
  byId('sourceFile').textContent=variants[selected].filename;
  byId('maskPart').title=t('查看 SwiftMask 源码','View SwiftMask source');
  if(modelName){
    const v=variants[modelName], count=v.count;
    english=engine.labels;
    const spaced={pottedplant:'potted plant',tvmonitor:'TV monitor',diningtable:'dining table'};
    names=en?english.map(s=>spaced[s]||s.replace(/_/g,' ')):kernels[count].labels;
    byId('categoryCount').textContent=t('支持 '+count+' 类物体 · 原理与限制',count+' classes · How it works and limits');
    showBytes(v);
    byId('weight').textContent=v.compact?t('含参数源码','C + data'):v.kib+' KiB '+t('参数','weights');
    byId('compact').hidden=!v.compact;
    byId('presetControls').hidden=!!v.compact;
    if(v.compact){
      byId('asmLine').hidden=!v.asm;
      if(v.asm){
        const a=byId('downloadAsm');
        a.href=remote?v.asm:'data:application/octet-stream;base64,'+v.asm;
        a.download=modelName+'.S';
        a.textContent=t('汇编源码','Assembly')+' · '+v.abytes+' B';
        const raw=byId('nativeBytes');
        raw.textContent='.text · '+v.x64+' B';
        raw.title=t('下载 x86-64 机器码段，需由程序调用','Download the x86-64 code section for use with a host program');
        raw.href=remote?v.native:'data:application/octet-stream;base64,'+v.native;
        raw.download=modelName+'-x64.bin';
      }
      byId('compactNote').textContent=v.slots===3?t('多目标压缩实验，每类最多三个框。误检和漏检仍较多。','Compact multi-object experiment. Up to three boxes per class. Expect false alarms and misses.'):t('20 类极限压缩实验。每类最多一个框，误检和漏检都较多。','20 classes. One box per class at most. Expect false alarms and missed objects.');
      if(v.work)byId('compactNote').textContent=t(
        '20 类 · 512 × 384。每类最多三个框。照片中的小物体容易漏检，可切回标准版高精度档。',
        '20 classes at 512 × 384. Up to three boxes per class. Small objects are often missed. For higher accuracy, use Standard in Max mode.');
      const name=v.bundled?'duomask':modelName;
      for(const [id,key,ext,label,total] of [['downloadCode','code','c',t('下载 C','C source'),v.cbytes],['downloadWasm',engine.scalar?'scalar':'wasm','wasm','Wasm',engine.codeBytes]]){
        const link=byId(id);
        link.href=remote?v[key]:'data:application/octet-stream;base64,'+v[key];
        link.download=name+(key==='scalar'?'-scalar':'')+'.'+ext;
        link.textContent=label+' · '+total+' B';
      }
      if(modelName==='c100')byId('compactNote').textContent=t(
        '仅供压缩实验。每类只有两个覆盖中心的候选框。VOC 2007 测试集 mAP@50 为 '+v.measured+'，随机打乱图片与输出的配对 '+fmt(v.repeats)+' 次，平均为 '+v.shuffled+'。定位不可靠。',
        'Compression experiment only. Both boxes per class cover the center. VOC 2007 test mAP@50 is '+v.measured+'. Shuffling outputs across images '+fmt(v.repeats)+' times averages '+v.shuffled+'. Localization is unreliable.');
    }
    byId('classes').textContent=names.join(t('、',', '));
    byId('experimental').hidden=count!==80;
    byId('method').textContent=t('检测器使用方向梯度、颜色和局部纹理，通过线性模板和决策树打分，再用邻近框修正边界。分数表示排序，不代表正确概率。小目标和被遮挡物体容易漏检。','The detector measures edges, color and texture. Linear templates and decision trees rank regions. Nearby boxes vote on the final boundaries. Scores are for ranking. Small and occluded objects are often missed.');
    if(v.compact)byId('method').textContent=t('C 源文件包含特征提取、分类参数和框解码，编译出的 WebAssembly 没有外部函数导入。','Each C source includes feature extraction, classifier parameters and box decoding. The Wasm module has zero imports.')+(v.fixed?t(' 浏览器将画面缩放为 ',' The browser resizes each frame to ')+v.fixed+' × '+v.height+t(' RGBA。',' RGBA.'):'');
    if(v.work)byId('method').textContent=v.en+t(
      ' 在五种网格上测量梯度和局部纹理，用三值模板为候选框打分。邻近框投票后，按类别校正边界。参数全部内嵌，检测时另用 4 MiB 可复用工作区。',
      ' measures gradients and texture on five grids. Ternary templates score regions. Nearby boxes vote on coordinates, then class-specific offsets refine the edges. All parameters are embedded. Detection reuses a 4 MiB scratch buffer.')+
      (v.bundled?t(' Duo 用更稀疏的模板，给同一个程序里的分割器留出空间。',' Duo uses sparser templates to fit the mask function in the same program.'):'');
    if(v.x64){
      byId('measure').textContent+=t(' x86-64 大小只计算含全部参数的机器码段，不含 ELF 容器。手机浏览器实际运行 Wasm。',' x86-64 size counts the complete machine-code section and parameters, excluding the ELF container. Mobile browsers run the Wasm version.');
      if(modelName==='pin')byId('method').textContent+=t(' Pin 为每类比较两个区域的颜色，按明暗方向在两个框中选一个。C 和汇编都为每类输出 8 字节的整数坐标和对比度。仅适合研究压缩，容易误报和漏检。',' Pin compares two color regions per class. The sign of the difference selects one of two boxes. Both C and assembly return eight bytes of coordinates and contrast per class. Expect frequent misses and false alarms.');
    }
    if(modelName==='c100')byId('method').textContent=t('C100 只读红色通道最高位，每个类别对应一条水平带。每类只有两个预设的边距组合。100 字节含 C 函数与常量。调用方提供已清零的输出区，把打包的分数和四条边距换算到原图。','C100 reads one bit of red per pixel in 20 horizontal strips. Each class can select only two margin tuples. The 100 bytes include the C function and constants. The caller provides zeroed output and converts packed scores and margins to image units.');
    byId('scores').textContent=v.metric?(v.compact?t('C 和 Wasm 实测，','C and Wasm, '):t('原生 CPU 版实测，','Native CPU evaluation, '))+v.metric[state.mode]:t('实验版本','Experimental build');
    if(!v.compact&&v.web&&state.mode===3&&!engine.scalar)byId('scores').textContent=t('本页 Wasm 实测，','Wasm benchmark, ')+v.web;
    const shared=byId('sharedScore'),webScore=(!engine.scalar||v.compact)&&v.webShared;
    shared.hidden=(!v.compact&&state.mode!==3)||!(webScore||v.shared);
    if(!shared.hidden)shared.textContent=t('VOC 和 COCO 共有的 20 类','20 classes shared by VOC and COCO')+' · COCO val2017 · '+t('5,000 张','5,000 images')+' · '+(webScore?'Wasm · '+webScore:'C++ · '+v.shared);
    if(modelName==='swiftbox')byId('method').textContent+=t(' 标准版还沿物体四边测量颜色变化，再校正两次位置。',' Standard also measures color changes along each edge and refines the box twice.');
    if(!v.compact&&state.mode===3)byId('method').textContent+=t(' 合并视图时，小目标在粗网格中的权重较低。',' When combining views, the detector gives coarse grids less weight for small objects.');
    byId('modeNote').textContent=[t('一次扫描，适合实时预览。','One pass for live preview.'),t('一次扫描，保留更多候选框。','One pass with more candidate regions.'),t('综合三个视图，改善定位。','Three views refine box positions.'),t('综合 18 个视图，共用同一份参数。','18 views share one model.')][state.mode];
    byId('limits').textContent=t('单帧时间只统计浏览器内的 WebAssembly 检测。每次检测的短边至少 320 像素。预览会缩放大图和视频，低分辨率素材会标记放大。保存图使用画布尺寸，JSON 使用原图像素坐标。视频只导出当前帧。','Frame time measures WebAssembly inference only. Every pass analyzes a raster at least 320 pixels on its short edge. Large previews are scaled down. Smaller originals are marked as upscaled. Image exports use the canvas resolution. JSON uses the original pixel coordinates. Video exports save the current frame.');
  }
  maskEditor.info();
  updateMetrics();
  control();
}
function updateMetrics(){
  const point=byId('pr'),series=variants[modelName]?.curve;
  point.hidden=!series||(!variants[modelName].compact&&(state.mode!==3||!!engine?.scalar));
  if(point.hidden)return;
  const k=2*(Math.round(state.cut*100)-5);
  const val=j=>(series[j]/10).toFixed(1)+'%';
  point.textContent=t('VOC 2007 测试集 · 精确率 ','VOC 2007 test · Precision ')+val(k)+t(' · 召回率 ',' · Recall ')+val(k+1);
}
function updateRaster(){
  const mark=Math.min(state.width,state.height)<320?t(' · 放大',' · upscaled'):'';
  const sizes=state.rasters.map(pair=>pair.join('×'));
  byId('raster').textContent=sizes.length?(sizes.length<=3?sizes.join(' · '):
    t(sizes.length+' 轮 · 最短边 ',sizes.length+' passes · Min. side ')+Math.min(...state.rasters.flat())+' px')+mark:'—';
  byId('allRasters').textContent=sizes.length?t('实际检测尺寸为 ','Analysis dimensions are ')+sizes.join(' · ')+mark:'';
  byId('raster').title=sizes.join(' / ');
}
function control(){
  if(gallery)gallery.bar.disabled=!engine||state.loading;
  const cam=state.kind==='camera', clip=state.kind==='video';
  byId('media').hidden=!cam&&!clip;
  byId('seek').hidden=byId('time').hidden=!clip;
  byId('flip').hidden=byId('freeze').hidden=!cam;
  byId('play').hidden=!clip&&!(cam&&video.paused);
  byId('cam').classList.toggle('live',cam);
  byId('cam').querySelector('span').textContent=cam?t('关闭相机','Stop camera'):t('打开相机','Use camera');
  byId('play').textContent=video.paused?t('继续','Play'):t('暂停','Pause');
  byId('status').textContent=state.loading?t('载入中','Loading'):engine?t('本机就绪','On device'):t('载入失败','Unavailable');
  byId('file').disabled=byId('cam').disabled=!engine;
  variant.disabled=state.loading||Object.keys(variants).length===1;byId('quick').disabled=state.loading;
  byId('stage').classList.toggle('empty',!state.width);
  byId('busy').hidden=!state.loading&&!(state.busy&&!state.ready);
  byId('save').disabled=byId('json').disabled=!state.ready;
  maskEditor.renderControls();
}
const cached=new Map();
async function bytes(asset){
  if(!remote)return base64(asset);
  if(!cached.has(asset)){
    const u=new URL(asset,location.href);
    if(u.origin!==location.origin)throw new Error('Cross-origin asset');
    const get=async()=>{
      // A fresh deploy can momentarily mix a cached file with a new page.
      for(let i=0;;i++){
        try{
          const r=await fetch(u,{cache:i?'reload':'default',credentials:'omit',referrerPolicy:'no-referrer'});
          if(!r.ok)throw new Error('Missing '+asset);
          const data=new Uint8Array(await r.arrayBuffer());
          if(!data.length||data[0]===60)throw new Error('Invalid response');
          return data;
        }catch(e){
          if(i>=2)throw e;
          await new Promise(resolve=>setTimeout(resolve,240*(i+1)));
        }
      }
    };
    cached.set(asset,get().catch(e=>{cached.delete(asset);throw e}));
  }
  return cached.get(asset);
}
// Thresholds are specific to each detector, which may use a different score scale.
const cutByModel=new Map();
// Validate a module with i8x16.splat before choosing which binary to fetch.
// Older browsers only need the scalar file.
function supportsSIMD(){
  return WebAssembly.validate(Uint8Array.of(0,97,115,109,1,0,0,0,1,5,1,96,0,1,123,3,2,1,0,10,8,1,6,0,65,0,253,15,11));
}
async function switchModel(id){
  const m=variants[id],k=kernels[m.count];
  state.loading=true;control();
  try{
    const program=m.compact?m:k;
    const scalar=!!program.scalar&&!supportsSIMD();
    const asset=scalar?program.scalar:program.wasm;
    const [runtime,params]=await Promise.all([bytes(asset),m.compact?{compact:true,margins:id==='c100',packed:id==='pin',names:k.names,fixed:m.fixed,height:m.height,slots:m.slots,work:m.work}:bytes(m.params)]);
    const next=await connectEngine(runtime,params);
    if(next.labels.length!==m.count){next.close();throw new Error('Incompatible labels')}
    next.scalar=scalar;next.codeBytes=runtime.byteLength;
    next.maskAsset=m.bundled?asset:maskProgram.wasm;
    next.paramBytes=m.compact?0:params.byteLength;
    const prev=engine;
    engine=next;modelName=id;variant.value=id;
    const fallback=m.cut??(id==='swiftbox' ? .40 : .28);
    state.cut=cutByModel.get(id)??fallback;
    byId('cut').value=Math.round(state.cut*100);
    byId('val').textContent=state.cut.toFixed(2);
    if(prev)prev.close();
    clearResults();
    labels();error();
    if(state.width){paint();infer()}
  }finally{state.loading=false;control()}
}
byId('quick').onclick=()=>{
  if(state.loading)return;
  variant.value=quickModel();
  variant.dispatchEvent(new Event('change'));
};
variant.onchange=async()=>{
  try{await switchModel(variant.value)}
  catch(e){variant.value=modelName;error(t('该模型载入失败。请检查网络后重试。','Could not load this model. Check your connection and try again.'))}
  if(remote&&modelName){
    const u=new URL(location.href);
    if(modelName==='swiftbox')u.searchParams.delete('model');
    else u.searchParams.set('model',modelName);
    try{history.replaceState(null,'',u)}catch{}
  }
};
function changeLanguage(english){
  en=english;
  labels();
  if(state.ready)results(true);
}
// A manual switch is local to this visit. Do not save a sticky override.
byId('language').onclick=()=>changeLanguage(!en);
window.addEventListener('languagechange',()=>changeLanguage(systemEnglish()));
function stop(){
  gallery?.cancel();
  state.token++;state.rerun=false;state.hover=-1;
  cancelAnimationFrame(state.frame);
  video.onloadeddata=video.onseeked=video.onended=video.onerror=null;
  if(state.stream){state.stream.getTracks().forEach(track=>track.stop());state.stream=null}
  video.pause();video.srcObject=null;video.removeAttribute('src');video.load();
  if(state.url)URL.revokeObjectURL(state.url);
  state.url=null;state.kind=state.width?'image':'idle';control();
}
function clearResults(){
  state.ready=false;state.active=state.boxes=[];state.hover=-1;maskEditor.reset();
  state.rasters=[];updateRaster();
  byId('count').textContent=byId('ms').textContent='—';
  byId('items').replaceChildren();byId('blank').hidden=true;
  byId('save').disabled=byId('json').disabled=true;
}
function setSize(w,h,name){
  const maxSide=state.kind==='image'?1600:720;
  // If a long phone video needs more than the ordinary preview budget,
  // preserve its short edge. Only exceptionally long panoramas hit 4096.
  const f=Math.min(1,4096/Math.max(w,h),Math.max(320/Math.min(w,h),maxSide/Math.max(w,h)));
  state.width=w;state.height=h;clearResults();
  canvas.width=source.width=Math.max(1,Math.round(w*f));
  canvas.height=source.height=Math.max(1,Math.round(h*f));
  state.still=false;state.title=name;byId('name').textContent=title();byId('dims').textContent=w+' × '+h;
  control();
}
function scaleBox(b){
  const sx=state.width/canvas.width,sy=state.height/canvas.height;
  return [b.x0*sx,b.y0*sy,b.x1*sx,b.y1*sy].map(n=>Math.round(n*100)/100);
}
function paint(force=false){
  ctx.drawImage(source,0,0);
  if(!byId('overlay').checked&&!force)return;
  const segmenting=maskEditor.paint(force);
  const z=Math.max(.6,canvas.width/Math.max(220,canvas.clientWidth||730),
                   canvas.height/Math.max(160,canvas.clientHeight||640));
  const line=Math.max(2,Math.round(2.5*z)),size=Math.round(14*z),height=Math.round(25*z);
  const labels=[];
  ctx.font='600 '+size+'px system-ui,sans-serif';
  ctx.textBaseline='middle';
  ctx.lineJoin='round';
  for(let i=0;i<state.active.length;i++){
    const b=state.active[i],color=palette[i%palette.length];
    const alpha=state.hover<0||state.hover===i||force?1:.28;
    ctx.globalAlpha=alpha;
    const left=Math.max(line/2,b.x0),top=Math.max(line/2,b.y0),w=Math.min(canvas.width-line/2,b.x1)-left,h=Math.min(canvas.height-line/2,b.y1)-top;
    if(segmenting&&b.mask)continue;
    ctx.strokeStyle='rgba(13,31,43,.65)';ctx.lineWidth=line+1.8*z;ctx.strokeRect(left,top,w,h);
    ctx.strokeStyle=color;ctx.lineWidth=line;ctx.strokeRect(left,top,w,h);
    const text=names[b.label]+'  '+b.score.toFixed(2),ww=ctx.measureText(text).width+15*z;
    // Keep captions off faces and other detected regions where there is room.
    let x=0,y=0,cost=Infinity;
    const right=left+w,bottom=top+h;
    const ys=top+bottom>canvas.height?[bottom,top-height]:[top-height,bottom];
    const tag=[[left,ys[0]],[left,ys[1]],[right-ww,ys[0]],[right-ww,ys[1]],[right,top],[left-ww,top],[left,top]];
    for(const [px,py] of tag){
      const tx=Math.max(0,Math.min(canvas.width-ww,px)),ty=Math.max(0,Math.min(canvas.height-height,py));
      const area=(l,t,r,b)=>Math.max(0,Math.min(tx+ww,r)-Math.max(tx,l))*Math.max(0,Math.min(ty+height,b)-Math.max(ty,t));
      let loss=0;
      for(const l of labels)loss+=8*area(l.x,l.y,l.x+l.w,l.y+height);
      for(const obj of state.active)loss+=area(obj.x0,obj.y0,obj.x1,obj.y1);
      if(loss<cost){x=tx;y=ty;cost=loss}
      if(!cost)break;
    }
    labels.push({text,x,y,w:ww,color,alpha});
  }
  for(const l of labels){
    ctx.globalAlpha=l.alpha;ctx.fillStyle=l.color;
    ctx.fillRect(l.x,l.y,l.w,height);
    ctx.fillStyle='#0c2431';ctx.fillText(l.text,l.x+7*z,l.y+height/2);
  }
  ctx.globalAlpha=1;
}
function results(force){
  state.active=state.boxes.filter(b=>b.score>=state.cut);
  maskEditor.update();
  paint();byId('count').textContent=state.active.length;
  if(!force&&performance.now()-state.lastDraw<160)return;
  state.lastDraw=performance.now();
  byId('ms').textContent=state.clock>0?state.clock.toFixed(1):'—';
  byId('blank').hidden=!!state.active.length;
  byId('items').replaceChildren(...state.active.map((b,i)=>{
    const li=document.createElement('li');
    li.innerHTML='<span class="swatch" style="background:'+palette[i%palette.length]+';box-shadow:0 0 0 1px #182b3822"></span><strong>'+names[b.label]+'</strong><span class="score">'+b.score.toFixed(3)+'</span><span class="loc">'+scaleBox(b).map(Math.round).join(' · ')+'</span>';
    li.tabIndex=0;
    li.setAttribute('role','button');
    li.onclick=()=>{if(video.paused){
      if(maskEditor.enabled)maskEditor.select(b);
      else{state.hover=state.hover===i?-1:i;paint()}
    }};
    li.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();li.click()}};
    li.onmouseenter=()=>{if(video.paused){state.hover=i;li.classList.add('active');paint()}};
    li.onmouseleave=()=>{state.hover=-1;li.classList.remove('active');paint()};
    return li;
  }));
  byId('json').disabled=byId('save').disabled=false;
  maskEditor.renderControls();
}
// Preserve the exact frame being analysed. While a request is in flight only
// remember the latest user action. Never build up a queue of obsolete frames.
async function infer(force=true){
  if(!engine||!state.width)return;
  if(state.busy){state.rerun ||= force;return}
  const token=state.token,mode=state.mode,active=engine;
  const w=source.width,h=source.height;
  state.busy=true;
  if(!state.ready)control();
  try{
    const fixed=variants[modelName].fixed;
    const fw=fixed||w,fh=fixed?variants[modelName].height:h;
    if(fixed){
      if(fixedCanvas.width!==fw)fixedCanvas.width=fw;
      if(fixedCanvas.height!==fh)fixedCanvas.height=fh;
      fixedCtx.drawImage(source,0,0,fw,fh);
    }
    const data=(fixed?fixedCtx:sourceCtx).getImageData(0,0,fw,fh).data;
    const ans=await active.detect(data,fw,fh,mode);
    if(fixed)for(const b of ans.boxes){
      b.x0*=w/fw;b.x1*=w/fw;b.y0*=h/fh;b.y1*=h/fh;
    }
    if(token!==state.token||active!==engine||mode!==state.mode)return;
    state.clock=ans.ms;state.boxes=ans.boxes;state.rasters=ans.rasters;updateRaster();state.hover=-1;
    maskEditor.reset();state.ready=true;results(force);
    if(maskEditor.pending)await maskEditor.pending;
  }catch(e){
    if(token===state.token&&active===engine){
      stop();
      error(t('无法完成检测。请重试或选择另一张图片。','Detection failed. Please try another image.'));
    }
  }finally{
    state.busy=false;
    byId('busy').hidden=!state.loading;
    if(state.rerun){state.rerun=false;infer(true)}
  }
}
function imageSource(src,name,example=false){
  const token=state.token;
  const img=new Image();
  img.onload=()=>{
    if(token!==state.token)return;
    state.kind='image';state.example=example;
    gallery?.sync(example);
    byId('photoCredit').hidden=!example;
    setSize(img.naturalWidth,img.naturalHeight,name);
    sourceCtx.fillStyle='#ffffff';sourceCtx.fillRect(0,0,source.width,source.height);
    sourceCtx.drawImage(img,0,0,source.width,source.height);paint();infer();
  };
  img.onerror=()=>{
    if(token!==state.token)return;
    gallery?.cancel();
    error(example?t('示例加载失败，请重试或切换照片。','Could not load this example. Retry or pick another photo.'):
      t('无法读取图片，请尝试 JPG 或 PNG。','The browser could not read this image. Try JPEG or PNG.'));
  };
  img.src=src;
}
function videoFrame(force){
  if(video.readyState<2||!video.videoWidth)return;
  if(state.busy&&!force)return;
  if(state.width!==video.videoWidth||state.height!==video.videoHeight){
    setSize(video.videoWidth,video.videoHeight,state.title);
  }
  sourceCtx.drawImage(video,0,0,source.width,source.height);
  if(!state.ready)paint();
  infer(force);
  if(Number.isFinite(video.duration)&&video.duration>0){
    byId('seek').value=1000*video.currentTime/video.duration;
    byId('time').textContent=video.currentTime.toFixed(1)+' / '+video.duration.toFixed(1)+' s';
  }
}
function loop(){
  cancelAnimationFrame(state.frame);
  if(video.paused||video.ended){control();return}
  if(!state.busy&&video.currentTime!==state.lastTime&&!document.hidden){
    state.lastTime=video.currentTime;videoFrame(false);
  }
  state.frame=requestAnimationFrame(loop);
}
async function play(){
  const token=state.token;
  try{await video.play();if(token===state.token){control();loop()}}
  catch(e){if(token===state.token){control();error(t('请点继续，或尝试其他视频格式。','Press Play or try a different video format.'))}}
}
function videoSource(src,name,isCamera=false){
  const token=state.token;
  state.kind=isCamera?'camera':'video';state.lastTime=-1;state.example=false;state.title=name;
  gallery?.sync(false);
  byId('photoCredit').hidden=true;
  control();
  video.onloadeddata=()=>{
    if(state.token!==token)return;
    setSize(video.videoWidth,video.videoHeight,name);
    videoFrame(true);play();
  };
  video.onseeked=()=>{if(video.paused)videoFrame(true)};
  video.onended=()=>{videoFrame(true);control()};
  video.onerror=()=>{if(state.token===token){stop();error(t('视频无法播放，请更换本机支持的格式。','Video could not be played. Try another format.'),isCamera)}};
  if(isCamera)video.srcObject=src;
  else video.src=src;
}
function mode(n){
  state.mode=n;
  document.querySelectorAll('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.mode)===n)));
  if(modelName)labels();
  if(state.width){
    clearResults();paint();infer();
  }
}
function openFile(file){
  if(!file||!engine)return;
  error();stop();
  const clip=file.type.startsWith('video/')||/\.(mp4|mov|m4v|webm|ogv|mkv)$/i.test(file.name);
  state.url=URL.createObjectURL(file);
  if(clip)videoSource(state.url,file.name);
  else imageSource(state.url,file.name);
}
function chooseSample(photo=gallery?.first){
  error();stop();
  gallery?.loading(photo);
  imageSource(photo?.url||sample,photo?.en||'Cyclist',photo||true);
}
async function camera(facing){
  error();stop();const token=state.token;
  try{
    if(!navigator.mediaDevices?.getUserMedia||!window.isSecureContext)throw new Error();
    state.facing=facing;
    const feed=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:facing},width:{min:320,ideal:960},height:{min:320,ideal:540},frameRate:{ideal:24,max:30}}});
    if(token!==state.token||document.hidden){feed.getTracks().forEach(track=>track.stop());return}
    feed.getVideoTracks()[0].onended=()=>{if(token===state.token)stop()};
    state.stream=feed;
    videoSource(feed,t('实时相机','Live camera'),true);
  }catch(e){
    if(state.token===token)error(t('相机不可用。请在 Safari 或 Chrome 中允许相机权限，或选择本地文件。','Camera unavailable. Allow camera access in Safari or Chrome, or select a local file.'),true);
  }
}
function freeze(){
  const cam=state.kind==='camera';
  if(video.readyState>=2&&video.videoWidth&&state.width)sourceCtx.drawImage(video,0,0,source.width,source.height);
  stop();
  if(cam){state.title='';state.still=true;byId('name').textContent=title()}
  if(state.width){clearResults();paint();infer()}
}
byId('cam').onclick=()=>state.kind==='camera'?freeze():camera(state.facing);
byId('flip').onclick=()=>camera(state.facing==='environment'?'user':'environment');
byId('freeze').onclick=freeze;
for(const input of ['file','capture']){
  byId(input).onchange=e=>{openFile(e.target.files[0]);e.target.value=''};
}
byId('reset').onclick=()=>{if(engine)chooseSample();else if(!state.loading)start()};
byId('play').onclick=()=>{if(video.paused){if(video.ended)video.currentTime=0;play()}else{video.pause();control();videoFrame(true)}};
byId('stop').onclick=freeze;
byId('seek').oninput=e=>{if(Number.isFinite(video.duration))video.currentTime=video.duration*Number(e.target.value)/1000};
byId('overlay').onchange=()=>paint();
byId('cut').oninput=e=>{state.cut=Number(e.target.value)/100;cutByModel.set(modelName,state.cut);byId('val').textContent=state.cut.toFixed(2);updateMetrics();if(state.ready)results(true)};
document.querySelectorAll('[data-mode]').forEach(btn=>btn.onclick=()=>mode(Number(btn.dataset.mode)));
function download(blob,name){
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;
  document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),9000);
}
byId('save').onclick=()=>{paint(true);canvas.toBlob(blob=>{if(blob)download(blob,'swiftbox.png')},'image/png');paint()};
byId('json').onclick=()=>{
  const obj={...maskEditor.json(),model:modelName,width:state.width,height:state.height,rasters:state.rasters,mode:variants[modelName].compact?'single':['fast','balanced','detail','quality'][state.mode],threshold:state.cut,boxes:state.active.map(b=>({id:b.label,label:english[b.label],name:names[b.label],score:Number(b.score.toFixed(6)),xyxy:scaleBox(b)}))};
  download(new Blob([JSON.stringify(obj,null,2)],{type:'application/json'}),'swiftbox.json');
};
window.ondragover=e=>{e.preventDefault();byId('stage').classList.add('over')};
window.ondragleave=e=>{if(!e.relatedTarget)byId('stage').classList.remove('over')};
window.ondrop=e=>{e.preventDefault();byId('stage').classList.remove('over');openFile(e.dataTransfer.files[0])};
window.addEventListener('pagehide',stop);
document.addEventListener('visibilitychange',()=>{
  if(!document.hidden)return;
  if(state.kind==='camera')freeze();
  else if(state.kind==='video'){video.pause();control()}
});
async function start(){
  labels();
  try{
    await switchModel(initial);chooseSample(gallery?.initial);
  }catch(e){
    error(t('无法启动本机检测。请刷新页面，或换用支持 WebAssembly 的新版浏览器。','Could not start the detector. Refresh the page or try a current browser that supports WebAssembly.'));
    control();
  }
}
const gallery=remote?createGallery():null;
const maskEditor=createMaskEditor();
// Re-size captions when the phone rotates, without running inference again.
if('ResizeObserver' in window)new ResizeObserver(()=>{
  if(state.ready&&state.width&&video.paused)paint();
}).observe(canvas);
start();
