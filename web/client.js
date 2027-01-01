// One worker owns one detector. Transfer pixel buffers, never queue a history of frames.
function workerMain() {
  let run;
  self.onmessage=async event=>{
    const d=event.data;
    try{
      if(d.init){
        run=await startEngine(d.wasm,d.params);
        self.postMessage({labels:run.labels});
      }else{
        const result=run(d.pixels,d.w,d.h,d.mode,undefined,.049);
        self.postMessage(result);
      }
    }catch(e){self.postMessage({error:e.message})}
  };
}

async function connectEngine(wasm,params) {
  let worker;
  try{
    // A blob keeps the downloaded standalone file usable without an HTTP server.
    const code=startEngine.toString()+'\n('+workerMain.toString()+')()';
    const url=URL.createObjectURL(new Blob([code],{type:'text/javascript'}));
    try { worker=new Worker(url) } finally { URL.revokeObjectURL(url) }
    let pending=null;
    const fail=err=>{if(pending){pending.reject(err);pending=null}};
    worker.onerror=e=>{ e.preventDefault();fail(new Error(e.message||'Worker error')) };
    worker.onmessage=e=>{
      if(e.data.error)fail(new Error(e.data.error));
      else if(pending){pending.resolve(e.data);pending=null}
    };
    const send=(args,transfer=[])=>new Promise((resolve,reject)=>{
      if(pending)throw new Error('Frame already running');
      pending={resolve,reject};
      try{worker.postMessage(args,transfer)}catch(e){fail(e)}
    });
    const data=await send({init:true,wasm,params});
    return { labels:data.labels, threaded:true,
      detect:(pixels,w,h,mode)=>send({pixels,w,h,mode},[pixels.buffer]),
      close(){fail(new Error('Worker closed'));worker.terminate()}
    };
  }catch(e){
    worker?.terminate();
    const run=await startEngine(wasm,params);
    return {labels:run.labels,threaded:false,
      detect:async(pixels,w,h,mode)=>run(pixels,w,h,mode,undefined,.049),
      close(){}
    };
  }
}
