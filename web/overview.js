// Only the shared-category slices shown on the demo are embedded here.
// Changes to the chart do not switch the running detector.
const updateOverview = (() => {
  const el = id => document.getElementById(id);
  const panel = el('homePlot'), axis = el('homeAxis'), dataset = el('homeDataset');
  const draw = paretoChart(el('homeChart'));
  let last, task, activeTask, running, a, b, split = 'voc07', horizontal = 'size';
  function render() {
    const metric = split === 'ade' ? 'mIoU' : split === 'coco' ? 'AP' : 'AP50';
    const title = split === 'coco' ? 'AP50–95' : split === 'voc07' ? 'mAP@50' : 'mIoU';
    const rows = Object.entries(overview).filter(([,m])=>m[task]).map(([key,m])=>({
      key, name:m.name, family:m.family, x:m[task][horizontal], y:m[task][split],
    }));
    const url = new URL(remote?'./benchmarks/':'https://www.soar-lab.org/swiftbox/benchmarks/',location.href);
    url.search = new URLSearchParams({task,set:split,scope:'common',a,b,axis:horizontal,metric});
    el('plotDetails').href = url.href;
    draw({
      rows, axis:horizontal, a, b, title:dataset.selectedOptions[0].text, metric:title,
      scope:(split==='ade'?11:20)+t(' 个共同类别',' shared classes'),
      pick(key) {
        if(overview[key].family==='nn') b=key;
        else a=key;
        render();
      },
    });
    el('homeCompare').textContent = overview[a].name+'  /  '+overview[b].name;
  }
  axis.onchange=()=>{horizontal=axis.value;render()};
  dataset.onchange=()=>{
    [task,split]=dataset.value.split('/');
    if(!overview[b][task])b='v5w';
    render();
  };
  return (key,masks)=>{
    const stamp=key+'/'+masks+'/'+en;
    if(!overview||last===stamp)return;
    last=stamp;
    const mode=masks?'mask':'box';
    const selected=variants[key]?.comparison;
    if(!overview[selected]?.[mode]){
      panel.hidden=true;
      return;
    }
    if(running!==selected||activeTask!==mode) {
      running=a=selected;
      if (task!==mode) b=masks?'v5w':'fast4';
      activeTask=task=mode;
      if (!masks && split==='ade')split='voc07';
    }
    panel.hidden=false;
    const sets=[
      ['box/voc07','VOC 2007 · '+t('检测','boxes')],
      ['box/coco','COCO 2017 · '+t('检测','boxes')],
      ['mask/voc07','VOC 2007 · '+t('实例分割','masks')],
      ['mask/coco','COCO 2017 · '+t('实例分割','masks')],
      ['mask/ade','ADE20K · '+t('语义分割','semantic')],
    ];
    const axes=[['size',t('文件大小','File size')],['cpu','CPU · P50'],['web',t('浏览器 · P50','Web · P50')]];
    dataset.replaceChildren(...sets.map(([k,n])=>new Option(n,k)));
    dataset.setAttribute('aria-label',t('图表数据集','Chart dataset'));
    axis.setAttribute('aria-label',t('横轴','Horizontal axis'));
    axis.replaceChildren(...axes.map(([k,v])=>new Option(v,k)));
    axis.value=horizontal;
    dataset.value=task+'/'+split;
    render();
  };
})();
