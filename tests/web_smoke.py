"""Exercise the self-contained offline file in an isolated headless Chrome profile."""

import base64
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
browser = next(
    (
        shutil.which(x)
        for x in ("google-chrome", "chromium", "chromium-browser")
        if shutil.which(x)
    ),
    None,
)
if browser is None:
    raise SystemExit("Install a Chromium-based browser to run this optional test")
html = (Path(sys.argv[1]) if len(sys.argv) > 1 else root / "SwiftBox.html").read_text(
    encoding="utf-8"
)
cat = base64.b64encode((root / "examples/cat.png").read_bytes()).decode()
js = """
<script>
const testElement=document.createElement('pre');
testElement.id='web-test';document.body.appendChild(testElement);
const assert=(ok,why)=>{if(!ok)throw new Error(why)};
const waitFor=(ready)=>new Promise((resolve,reject)=>{
 let count=0;const timer=setInterval(()=>{
   if(ready()){clearInterval(timer);resolve()}
   if(count++>2000){clearInterval(timer);reject(new Error('timed out'))}
 },20);
});
(async()=>{
 try{
  await waitFor(()=>state.kind==='image'&&state.boxes.length>0);
  assert(state.mode===3&&state.rasters.length===18&&state.rasters.flat().every(x=>x>=320),'quality by default');
  assert(document.querySelector('[data-mode="3"]').getAttribute('aria-pressed')==='true','quality highlighted');
  assert(state.cut===.40,'standard threshold');
  assert(byId('benchLink').href.endsWith('/swiftbox/benchmarks/?task=box&a=max'),'default benchmark');
  const shared=variants.swiftbox.webShared||variants.swiftbox.shared;
  if(shared)assert(!byId('sharedScore').hidden&&byId('sharedScore').textContent.includes(shared),'shared COCO categories');
  if(variants.swiftbox.curve){
    const pr=byId('pr'),old=pr.textContent;
    assert(!pr.hidden&&old.includes('VOC 2007'),'test set operating point');
    const slider=byId('cut');
    slider.value=70;slider.dispatchEvent(new Event('input'));
    assert(pr.textContent!==old,'threshold updates precision and recall');
    slider.value=40;slider.dispatchEvent(new Event('input'));
    assert(pr.textContent===old,'restore operating point');
  }
  assert(parseInt(byId('engineSize').textContent.replace(/,/g,''))===engine.codeBytes+engine.paramBytes,'program size');
  assert(parseInt(byId('modelSize').textContent.replace(/,/g,''))===engine.paramBytes,'raw parameter byte count');
  assert(byId('modelSize').parentElement.classList.contains('major'),'model size highlighted');
  const capturedLabels=state.active.map(b=>english[b.label]);
  assert(capturedLabels.slice().sort().join(',')==='bicycle,person','sample detections and duplicates');
  document.querySelector('[data-mode="0"]').click();
  assert(state.mode===0,'fast mode');
  assert(byId('pr').hidden,'per-mode measurement visibility');
  assert(byId('sharedScore').hidden,'shared results only apply to Max mode');
  await waitFor(()=>state.ready&&!state.busy);
  assert(state.rasters.length===1&&Math.min(...state.rasters[0])>=320,'fast raster');
  document.querySelector('[data-mode="2"]').click();
  assert(state.mode===2,'detail mode');
  await waitFor(()=>state.ready&&!state.busy);
  assert(state.rasters.length===3&&state.rasters.flat().every(x=>x>=320),'detail rasters');
  const cut=byId('cut');cut.value=90;cut.dispatchEvent(new Event('input'));const high=state.active.length;
  cut.value=5;cut.dispatchEvent(new Event('input'));
  assert(high<state.active.length,'score threshold');
  byId('overlay').click();assert(!byId('overlay').checked,'hide overlay');
  byId('overlay').click();assert(byId('overlay').checked,'show overlay');
  cut.value=28;cut.dispatchEvent(new Event('input'));document.querySelector('[data-mode="1"]').click();
  openFile(new File([base64('CAT_CONTENT')],'Cat.png',{type:'image/png'}));
  await waitFor(()=>state.width===451&&state.ready&&!state.busy);
  assert(state.mode===1,'preserve user mode');
  assert(state.active.some(b=>b.label===7),'local cat photo');
  assert(canvas.width===451&&canvas.height===300,'canvas dimensions');
  let saved=null;
  download=(blob,name)=>{saved={blob,name}};
  byId('json').click();
  const metadata=JSON.parse(await saved.blob.text());
  assert(saved.name==='swiftbox.json'&&metadata.boxes.some(b=>b.label==='cat'),'JSON export');
  assert(metadata.boxes.every(b=>b.xyxy[0]>=0&&b.xyxy[2]<=451),'coordinates');
  byId('save').click();await waitFor(()=>saved.name==='swiftbox.png');
  assert(saved.blob.size>5000,'PNG export');
  byId('reset').click();await waitFor(()=>state.width===960&&state.ready&&!state.busy);
  for(const [id,m] of Object.entries(variants)) {
    variant.value=id;variant.dispatchEvent(new Event('change'));
    await waitFor(()=>modelName===id && !variant.disabled &&state.ready&&!state.busy);
    const link=new URL(byId('benchLink').href);
    assert(link.searchParams.get('a')===(id==='swiftbox'?'max':id),'benchmark model '+id);
    assert(link.searchParams.get('task')==='box','benchmark task '+id);
    const emphasized=document.querySelectorAll('#footprint .major strong');
    assert(emphasized.length===1&&emphasized[0].id===(m.compact&&!m.x64?'sourceSize':'modelSize'),'primary size for '+id);
    assert(parseFloat(getComputedStyle(emphasized[0]).fontSize)>parseFloat(getComputedStyle(byId('engineSize')).fontSize),'size hierarchy');
    assert(state.rasters.flat().every(x=>x>=320),'raster');
    assert(names.length===m.count && english.length===m.count,'labels');
    assert(state.boxes.every(b=>b.label>=0&&b.label<m.count&&b.x0<b.x1),'valid boxes');
    assert(state.boxes.length>0,'no detections at low cut');
    if(m.compact){
      if(m.x64){
        assert(atob(byId('nativeBytes').href.split(',')[1]).length===m.x64,'x86-64 section length');
        assert(byId('nativeBytes').download===id+'-x64.bin','x86-64 filename');
      }
      assert(byId('downloadCode').textContent.includes(m.cbytes),'source size');
      if(m.work){
        assert(state.cut===m.cut&&!byId('pr').hidden,'compact display threshold');
        assert(state.active.some(b=>english[b.label]==='bicycle'),'default compact ranking');
        const pt=byId('pr').textContent;
        byId('cut').value=35;
        byId('cut').dispatchEvent(new Event('input'));
        assert(pt!==byId('pr').textContent,'compact slider precision and recall');
        byId('cut').value=Math.round(100*m.cut);
        byId('cut').dispatchEvent(new Event('input'));
      }
      assert(byId('presetControls').hidden,'single pass');
      assert(parseInt(byId('sourceSize').textContent.replace(/,/g,''))===m.cbytes&&parseInt(byId('modelSize').textContent.replace(/,/g,''))===(m.x64||m.pbytes),'size in header');
      if(m.fixed)assert(String(state.rasters[0])===m.fixed+','+m.height,'fixed frame');
      const totals=Array(20).fill(0);for(const b of state.boxes)totals[b.label]++;
      assert(Math.max(...totals)<=m.slots,'maximum boxes per class');
      if(m.slots>1)assert(Math.max(...totals)>1,'multiple objects same class');
    }else{
      assert(byId('weight').textContent.includes(m.kib),'size');
      assert(parseInt(byId('sourceSize').title.replace(/,/g,''))===m.source,'C++ source with data');
      assert(byId('getSource').href.startsWith('data:'),'source download');
      assert(atob(byId('getWasm').href.split(',')[1]).length===engine.codeBytes,'Wasm download');
      assert(atob(byId('getModel').href.split(',')[1]).length===engine.paramBytes,'model download');
      assert(byId('getModel').href.startsWith('data:'),'weight download');
    }
    if(id==='c100'){
      assert(state.cut===.9&&byId('compactNote').textContent.includes(m.shuffled),'quantified C100 caveat');
      assert(m.cbytes===100,'100 bytes of C including fitted constants');
      const repeat=await startEngine(base64(m.wasm),{compact:true,margins:true,fixed:512,height:320,slots:1,names:english});
      const black=new Uint8Array(512*320*4),white=black.map(()=>255);
      const run=im=>JSON.stringify(repeat(im,512,320,3,0,0).boxes);
      const first=run(black);
      assert(first!==run(white)&&first===run(black),'zeroed per frame');
    }
    if(id==='coco80'){
      assert(english[67]==='cell_phone'&&names[67]==='手机','COCO mapping');
      assert(!byId('experimental').hidden,'COCO caveat');
    }
    byId('json').click();const info=JSON.parse(await saved.blob.text());
    assert(info.model===id,'variant metadata');
  }
  await switchModel('swiftbox');await waitFor(()=>state.ready&&!state.busy);
  assert(state.active.some(b=>english[b.label]==='bicycle'),'return to original');
  assert(state.cut===.28,'restore the manual threshold for this detector only');
  assert(!state.stream,'camera is inactive');
  for(const id of ['c100','pin','seed','weave','s10','duo']){
    const a=byId(id+'Page'),v=variants[id];
    assert(a.download===id+'.html'&&a.href.endsWith(v.tiny),'single-file download');
    assert(base64(v.tiny).length===v.pageSize,'whole page byte count');
  }
  testElement.textContent='PASS '+capturedLabels.join(',')+' worker='+engine.threaded;
 }catch(e){testElement.textContent='FAIL '+e.message}
})();
</script>
""".replace("CAT_CONTENT", cat)
with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "index.html"
    path.write_text(html.replace("</body>", js + "</body>"))
    with sync_playwright() as api:
        chrome = api.chromium.launch(
            executable_path=browser,
            headless=True,
            args=[
                "--disable-background-networking",
                "--disable-sync",
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
            ],
        )
        page = chrome.new_page(
            locale="zh-CN",
            viewport={"width": 390, "height": 844},
            is_mobile=True,
            has_touch=True,
        )
        page.on("pageerror", lambda e: print("PAGE ERROR", e))
        page.on(
            "console",
            lambda m: print("CONSOLE", m.text[:350]) if m.type == "error" else None,
        )

        def wait_for(expression, timeout=12000):
            until = time.monotonic() + timeout * 0.001
            while time.monotonic() < until:
                if page.evaluate(expression):
                    return
                page.wait_for_timeout(35)
            raise RuntimeError("Timed out: " + expression)

        page.goto(path.as_uri())
        try:
            wait_for(
                "document.querySelector('#web-test')?.textContent.length>0",
                timeout=44000,
            )
        except Exception:
            print(page.locator("body").inner_text()[:450])
            print(
                page.evaluate(
                    "()=>[state.ready,state.busy,state.width,modelName,engine?.threaded]"
                )
            )
            raise
        msg = page.locator("#web-test").inner_text()
        if not msg.startswith("PASS"):
            raise ValueError(msg)
        print(msg)
        page.locator("#web-test").evaluate("el=>el.remove()")
        benchmark = page.get_by_role("link", name="Benchmark")
        assert "评测" in benchmark.inner_text()
        for width in [
            320,
            360,
            375,
            380,
            390,
            430,
            600,
            601,
            720,
            721,
            768,
            980,
            1080,
            1081,
            1350,
        ]:
            page.set_viewport_size({"width": width, "height": 860})
            assert page.evaluate(
                "document.documentElement.scrollWidth<=innerWidth+1"
            ), width
            assert benchmark.evaluate("""el => {
                const link = el.getBoundingClientRect();
                const header = el.closest('header').getBoundingClientRect();
                const card = document.getElementById('footprint').getBoundingClientRect();
                return link.height>=44 && link.top>=0 && link.bottom<=card.top
                    && el.scrollWidth<=el.clientWidth+1
                    && (innerWidth>600 || link.width>=header.width-1);
            }"""), width
            assert page.evaluate("""() => {
                const top = Array.from(document.querySelectorAll('#footprint .bytes'));
                const r = top.map(x=>x.getBoundingClientRect());
                const plot = document.querySelector('#homePlot').getBoundingClientRect();
                const grid = innerWidth>=910;
                return top.every(el=>el.scrollWidth<=el.clientWidth+1)
                    && r.every((b,i)=>r.slice(0,i).every(a=>
                        a.right<=b.left+1 || b.right<=a.left+1 ||
                        a.bottom<=b.top+1 || b.bottom<=a.top+1))
                    && (grid ? r.every(b=>b.right<plot.left)
                         : r.every(b=>Math.abs(b.top+b.bottom-r[0].top-r[0].bottom)<2))
                    && plot.top>=0 && plot.top<innerHeight/2;
            }"""), width
        page.set_viewport_size({"width": 320, "height": 730})
        page.locator("#compareTitle").click()
        rows = page.locator("#compareRows button")
        assert rows.count() == 16
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
        assert "C100" in rows.first.inner_text()
        assert (
            str((root / "mini/release/c100.c").stat().st_size)
            in rows.first.inner_text()
        )
        assert page.evaluate(
            "Array.from(document.querySelectorAll('#compareRows button')).every(b=>b.scrollWidth<=b.clientWidth+1)"
        )
        rows.filter(has_text="Weave").click()
        wait_for("modelName==='weave'&&state.ready&&!state.busy")
        assert page.evaluate("!byId('compare').open")
        page.locator("#quick").click()
        wait_for("modelName==='swiftbox'&&state.ready&&!state.busy")
        print("PASS 320 px model table, file sizes and one-click switching")
        page.locator("#quick").click()
        wait_for("modelName==='s10'&&state.ready&&!state.busy")
        assert (
            page.locator("#benchLink").get_attribute("href").endswith("?task=box&a=s10")
        )
        assert page.evaluate(
            "engine.codeBytes===variants.s10.wbytes && engine.paramBytes===0 && variants.s10.cbytes<=10000 && variants.s10.wbytes<=10000"
        )
        page.locator("#variant").select_option("c100")
        wait_for("modelName==='c100'&&state.ready")
        assert page.evaluate(
            "engine.codeBytes===variants.c100.wbytes && engine.paramBytes===0"
        )
        page.locator("#quick").click()
        wait_for("modelName==='swiftbox'&&state.ready")
        page.locator("#language").click()
        assert page.locator("html").get_attribute("lang") == "en"
        assert (
            "32 test groups" in benchmark.inner_text()
            and "评测" not in benchmark.inner_text()
        )
        assert page.evaluate("names[1]") == "bicycle"
        page.locator("#cam").click()
        wait_for("state.kind==='camera'&&state.stream!==null&&state.ready")
        assert page.evaluate("state.mode===1")
        assert page.evaluate("state.stream.getAudioTracks().length===0")
        page.evaluate("window.testTrack=state.stream.getVideoTracks()[0]")
        page.locator("#flip").click()
        wait_for("testTrack.readyState==='ended' && !!state.stream&&state.ready")
        page.evaluate("window.testTrack=state.stream.getVideoTracks()[0]")
        page.locator("#freeze").click()
        wait_for(
            "state.kind==='image' && testTrack.readyState==='ended' && state.ready"
        )
        print(
            "PASS responsive layout, language, synthetic camera, flip, freeze, release"
        )
        page.evaluate("window.dispatchEvent(new Event('languagechange'))")
        assert page.locator("html").get_attribute("lang") == "zh-CN"
        for locale, language in (
            ("en-US", "en"),
            ("zh-HK", "zh-CN"),
            ("zh-TW", "zh-CN"),
            ("de-DE", "en"),
        ):
            check = chrome.new_page(
                locale=locale, viewport={"width": 375, "height": 730}
            )
            # Outdated links should no longer override the system preference.
            check.goto(
                (Path(sys.argv[1]) if len(sys.argv) > 1 else root / "SwiftBox.html")
                .resolve()
                .as_uri()
                + "?lang="
                + ("zh" if language == "en" else "en")
            )
            check.locator("#items li").first.wait_for(timeout=12000)
            assert check.locator("html").get_attribute("lang") == language, locale
            assert check.evaluate("names[1]") == (
                "bicycle" if language == "en" else "自行车"
            )
            assert check.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
            assert check.evaluate("state.mode===3&&state.rasters.length===18")
            if locale == "en-US":
                check.locator("#cam").click()
                check.wait_for_timeout(100)
                until = time.monotonic() + 12
                while (
                    not check.evaluate("state.kind==='camera'&&state.ready")
                    and time.monotonic() < until
                ):
                    check.wait_for_timeout(50)
                assert check.evaluate(
                    "state.kind==='camera'&&state.mode===3&&state.rasters.length===18"
                )
                check.locator("#freeze").click()
                if shutil.which("ffmpeg"):
                    clip = Path(d) / "raster.mp4"
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-loglevel",
                            "error",
                            "-f",
                            "lavfi",
                            "-i",
                            "testsrc2=size=576x320:rate=8",
                            "-t",
                            "6",
                            "-threads",
                            "1",
                            "-an",
                            "-pix_fmt",
                            "yuv420p",
                            "-movflags",
                            "+faststart",
                            str(clip),
                        ],
                        check=True,
                    )
                    check.locator("#file").set_input_files(str(clip))
                    until = time.monotonic() + 20
                    while time.monotonic() < until and not check.evaluate(
                        "state.kind==='video'&&state.ready"
                    ):
                        check.wait_for_timeout(70)
                    assert check.evaluate(
                        "state.kind==='video'&&state.mode===3&&state.rasters.length===18&&state.width===576&&state.height===320"
                    )
                    if not check.evaluate("video.paused"):
                        check.locator("#play").click()
                    assert check.evaluate("video.paused")
                    check.evaluate(
                        "byId('seek').value=500;byId('seek').dispatchEvent(new Event('input'))"
                    )
                    assert check.evaluate("Math.abs(video.currentTime-3)<.2")
                    check.locator("#stop").click()
                    assert check.evaluate("state.kind==='image'")
                    print("PASS 576x320 MP4, default quality, pause, seek and close")
            check.close()
        print("PASS en-US, zh-HK, zh-TW, de-DE fallback and languagechange")
        chrome.close()
