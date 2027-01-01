// Keep coincident ties. A point is dominated only if another measurement
// improves one displayed coordinate without worsening the other one.
function paretoPoints(rows, maximizeX = false) {
  const points = rows.filter(d => Number.isFinite(d.x) && d.x > 0 && Number.isFinite(d.y));
  const cost = d => maximizeX ? -d.x : d.x;
  return points.map(d => ({
    ...d,
    front: !points.some(p => cost(p) <= cost(d) && p.y >= d.y && (cost(p) < cost(d) || p.y > d.y)),
  }));
}

function paretoChart(root) {
  const escape = s => String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"','&quot;');
  let config, width, focused, reveal, previousTap;
  const narrow = root.id === 'homeChart';
  const measurer = document.createElement('canvas').getContext('2d');
  function draw() {
    if (!config || root.clientWidth < 1) return;
    width = root.clientWidth;
    const {rows, axis, metric, a, b, pick, limit} = config;
    const high = axis === 'fps';
    const points = paretoPoints(rows, high);
    const edge = points.filter(p => p.front).sort((p,q) => p.x-q.x);
    root.dataset.count = points.length;
    root.dataset.frontier = edge.length;
    if (!points.length) {
      root.textContent = t('此范围内没有可比的实测值。','No comparable measurements for this selection.');
      return;
    }
    const mobile = width < 485;
    const height = narrow ? (mobile ? 211 : 236) : (mobile ? 250 : 313);
    const left = mobile ? 35 : 45, right = width - (mobile ? 24 : 34);
    const top = 35, bottom = height - 34;
    const low = Math.min(...points.map(p => p.x)), peak = Math.max(...points.map(p => p.x));
    const log = peak / low > 8;
    const scale = x => log ? Math.log10(x) : x;
    const range = scale(peak) - scale(low) || 1;
    const x0 = scale(low) - range * 0.044, x1 = scale(peak) + range * 0.044;
    const x = value => left + (right-left) * (scale(value) - x0)/(x1-x0);
    const best = Math.max(...points.map(p => p.y));
    const stepY = [0.01,0.02,0.05,0.1,0.2,0.25].find(n => best <= 5*n) || 0.25;
    const nTicks = Math.max(2,Math.ceil(best/stepY));
    const y = value => bottom - (bottom-top)*value/(stepY*nTicks);
    const short = v => +v.toPrecision(3);
    const unit = axis === 'size' ? 'B' : axis === 'rss' ? 'MiB' : high ? 'fps' : 'ms';
    const amount = v => axis === 'size' ? fmt(v)+' B' : v.toFixed(v < 10 ? 2 : 1)+' '+unit;
    const tick = v => axis === 'size'
      ? v >= 1e6 ? short(v/1e6)+' MB' : v >= 1e3 ? short(v/1e3)+' kB' : short(v)+' B'
      : String(short(v))+' '+unit;
    const pct = v => (100*v).toFixed(2)+'%';
    const hint = high ? t('越靠右上越好','Better ↗') : t('越靠左上越好','↖ Better');
    const label = escape(metric)+' ↑'+(config.scope?' · '+escape(config.scope):'');
    const name = d => d.name + ' · ' + amount(d.x) + ' · ' + metric + ' ' + pct(d.y) +
      (d.front ? t(' · 位于前沿',' · Pareto optimal') : '');
    for (const d of points) {
      d.px=x(d.x); d.py=y(d.y);
      d.active = d.key === a || d.key === b;
      d.neural = d.family === 'nn';
    }
    let svg = `<svg class="pc-svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="group" aria-label="${escape(config.title+' · '+metric)}">
      <text x="2" y="15" class="pc-axis">${label}</text>
      <text x="${width-2}" y="15" text-anchor="end">${hint}${log ? t(' · 对数轴',' · log x') : ''}</text>`;
    for (let i=0;i<=nTicks;i++) {
      const v=i*stepY, py=y(v);
      svg += `<path class="pc-grid" d="M${left} ${py} H${right}"/><text x="${left-6}" y="${py+4}" text-anchor="end">${Math.round(v*100)}%</text>`;
    }
    const ticks=[];
    if (log) {
      for (let n=Math.floor(x0);n<=x1;n++) {
        for (const f of range>2.5 ? [1] : [1,2,5]) {
          const v=f*10**n;
          if (x(v)>=left-2 && x(v)<=right+2) ticks.push(v);
        }
      }
    } else {
      const steps=mobile?4:7, raw=range/steps, base=10**Math.floor(Math.log10(raw));
      const step=base*[1,2,2.5,5,10].find(n=>n*base>=raw);
      for(let i=Math.ceil(x0/step);i*step<=x1;i++) ticks.push(i*step);
    }
    let last=-100;
    for (const value of ticks) {
      const px=x(value);
      if (px-last < (mobile ? 44 : 54)) continue;
      last=px;
      svg+=`<path class="pc-grid" d="M${px} ${top} V${bottom}"/><text x="${px}" y="${bottom+24}" text-anchor="middle">${tick(value)}</text>`;
    }
    const path=edge.map((p,i)=>i ? `H${high?edge[i-1].px:p.px} V${p.py} H${p.px}` : `M${p.px} ${p.py}`).join(' ');
    svg+=`<path class="pc-area" d="${path} V${bottom} H${edge[0].px} Z"/><path class="pc-front" d="${path}"/>`;
    if (axis==='size' && limit && x(limit)>left && x(limit)<right)
      svg+=`<path class="pc-limit" d="M${x(limit)} ${top-5} V${bottom}"><title>${amount(limit)}</title></path>`;
    const order = [a,b,'s10','duo','v11','max','fast4','c100','fast','v2','weave','v5w','nano'];
    const priority = p => order.includes(p.key) ? order.indexOf(p.key) : p.front ? 20 : 30;
    points.sort((p,q) => priority(p)-priority(q));
    // Place labels in unoccupied space, leaving both neighbouring markers
    // and the tick labels visible on small screens.
    const taken=points.map(p=>[p.px-6,p.py-6,p.px+6,p.py+6]);
    let labels='', shown=0;
    measurer.font='600 '+(mobile?11:12)+'px system-ui';
    for (const p of points) {
      if (shown >= (mobile ? 4 : narrow ? 6 : 10)) break;
      if (!p.front && !p.active) continue;
      const caption=p.name;
      const w=measurer.measureText(caption).width + 5;
      for (const [dx,dy] of [[9,-14],[-w-9,10],[9,10],[-w-9,-14],[9,0],[-w-9,0],[-w/2,-19],[-w/2,19]]) {
        const px=p.px+dx,py=p.py+dy;
        if(px<left||px+w>width-2||py<top-6||py>bottom-3)continue;
        if(taken.some(([l,u,r,d])=>l<px+w && r>px && u<py+8 && d>py-8))continue;
        taken.push([px,py-9,px+w,py+9]);shown++;
        labels+=`<text class="pc-name ${p.neural?'pc-nn':'pc-ours'}" x="${px+2}" y="${py+4}">${escape(caption)}</text>`;
        break;
      }
    }
    svg+=labels;
    for (const p of [...points].reverse()) {
      const r=p.active?6.5:p.front?5:4.5;
      svg+=`<g class="pc-mark ${p.neural?'pc-nn':'pc-ours'}${p.active?' pc-active':''}" transform="translate(${p.px} ${p.py})" data-point="${p.key}" data-front="${p.front}" role="button" aria-label="${escape(name(p))}" tabindex="${p===points[0]?0:-1}">
        <circle class="pc-hit" r="12"/>
        ${p.active?'<circle class="pc-halo" r="10"/>':''}
        ${p.neural?`<circle class="pc-shape" r="${r}"/>`:`<rect class="pc-shape" x="-${r}" y="-${r}" width="${2*r}" height="${2*r}" rx="1.6"/>`}
      </g>`;
    }
    root.innerHTML=svg+'</svg>'+
      `<div class="pc-key"><span><i></i>HeurSwiftBox</span>${points.some(d=>d.neural)?'<span><i class="pc-dot"></i>'+t('神经网络','Neural')+'</span>':''}
        <span><i class="pc-line"></i>${t('前沿','Frontier')} ${edge.length}/${points.length}</span></div>
        <div class="pc-tip" role="status" hidden></div>`;
    const panel=root.querySelector('svg'), tip=root.querySelector('.pc-tip');
    const marks=[...panel.querySelectorAll('[data-point]')];
    const lookup=key=>points.find(p=>p.key===key);
    const show = point => {
      focused = point?.key;
      tip.hidden=!point;
      for (const mark of marks) mark.classList.toggle('pc-focus', mark.dataset.point===focused);
      if (!point) return;
      tip.textContent=name(point);
      tip.style.top=(point.py>height/2 ? 4 : height - tip.offsetHeight - 2)+'px';
    };
    reveal=key=>show(lookup(key));
    const nearest = (event, cycle=false) => {
      const r=panel.getBoundingClientRect();
      const px=(event.clientX-r.left)*width/r.width,py=(event.clientY-r.top)*height/r.height;
      const dist=d=>(d.px-px)**2+(d.py-py)**2;
      const near=points.filter(p=>dist(p)<196).sort((p,q)=>dist(p)-dist(q)||p.key.localeCompare(q.key));
      if (!cycle || !near.length) return near[0];
      // Repeated taps step through tightly clustered or identical points.
      let index=0;
      if (previousTap && Math.hypot(previousTap.px-px,previousTap.py-py)<3) {
        index=(near.findIndex(p=>p.key===previousTap.key)+1)%near.length;
      }
      previousTap={px,py,key:near[index].key};
      return near[index];
    };
    panel.onpointermove=e=>{ if(e.pointerType!=='touch')show(nearest(e)); };
    panel.onpointerleave=e=>{ if(e.pointerType!=='touch')show(null); };
    panel.addEventListener('focusin',e=>reveal(e.target.dataset.point));
    panel.addEventListener('focusout',()=>show(null));
    function activate(p, keyboard) {
      if (!p) {previousTap=null;show(null);return;}
      pick(p.key);
      const mark=root.querySelector('[data-point="'+p.key+'"]');
      if (keyboard) mark?.focus({preventScroll:true});
      reveal(p.key);
    }
    panel.onclick=e=>activate(e.detail?nearest(e,true):lookup(e.target.closest('[data-point]')?.dataset.point),false);
    panel.onkeydown=e=>{
      const i=marks.indexOf(e.target);
      if(i<0)return;
      if (e.key==='Enter'||e.key===' ') {e.preventDefault();activate(lookup(e.target.dataset.point),true);}
      else if (e.key==='Escape')show(null);
      else if (e.key.startsWith('Arrow')) {
        e.preventDefault();
        const target=marks[(i+(['ArrowLeft','ArrowUp'].includes(e.key)?-1:1)+marks.length)%marks.length];
        marks[i].setAttribute('tabindex','-1');target.setAttribute('tabindex','0');target.focus();
      }
    };
    if (focused) show(lookup(focused));
  }
  const resize=()=>{if(root.clientWidth!==width)draw()};
  if (window.ResizeObserver) new ResizeObserver(()=>requestAnimationFrame(resize)).observe(root);
  else addEventListener('resize',resize);
  return next => {
    if(config?.axis!==next.axis || config?.title!==next.title || config?.metric!==next.metric) previousTap=null;
    focused=null;
    config=next;
    draw();
  };
}
