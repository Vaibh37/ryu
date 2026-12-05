// A prepared worker contains only the runtime, never a previous user's code.
// One claim, one execution, mandatory teardown. Warm status isn't a security
// boundary and browser results aren't trusted verdicts.
function checkCode(code) {
  if (typeof code !== "string" || code.length > 32768) throw new Error("Code exceeds limit");
}
export function prepareRunner({startupMs=60_000,idleMs=30_000,onStatus=()=>{},profile="full"}={}) {
  if(profile!=="full"&&profile!=="light")throw new Error("Invalid runtime profile");
  const worker=new Worker(new URL("./worker.mjs",import.meta.url),{type:"module"});
  let state="preparing", timer, task, initMs, backend, claimed=false;
  const status = next => {
    state=next;
    try{onStatus(next);}catch{/* callbacks must not block teardown */}
  };
  const close = result => {
    if(state==="closed")return;
    clearTimeout(timer); worker.terminate(); status("closed");
    task?.resolve({...result,initMs,backend,profile,waitMs:task.waitMs,prewarmed:task.prewarmed});
  };
  const execute = () => {
    if(state!=="ready" || !task)return;
    clearTimeout(timer);
    task.waitMs=performance.now()-task.claimedAt;
    status("running");
    if(state!=="running")return;
    timer=setTimeout(()=>close({ok:false,error:"Execution timed out"}),task.executionMs);
    try{task.onReady(initMs);}catch{/* callbacks cannot break lifecycle */}
    if(state!=="running")return;
    try{worker.postMessage({type:"execute",code:task.code});}
    catch(e){close({ok:false,error:String(e)});}
  };
  worker.onmessage=({data})=>{
    if(!data||state==="closed")return;
    if(data.type==="ready" && state==="preparing"){
      clearTimeout(timer);
      initMs=data.initMs; backend=data.backend;
      status("ready");
      if(state!=="ready")return;
      if(task)execute();
      else timer=setTimeout(()=>close({ok:false,error:"Unused runtime expired"}),idleMs);
    }else if(data.type==="result" && (state==="preparing" || state==="running")){
      close({ok:data.ok===true,output:String(data.output??"").slice(0,16384),
        error:data.error?String(data.error).slice(0,4096):undefined,
        truncated:data.truncated===true,runMs:data.runMs});
    }
  };
  worker.onerror=e=>close({ok:false,error:e.message||"Runtime worker failed"});
  timer=setTimeout(()=>close({ok:false,error:"Runtime startup timed out"}),startupMs);
  worker.postMessage({type:"prepare",profile});
  return {
    get state(){return state;},
    get claimed(){return claimed;},
    get profile(){return profile;},
    run(code,{executionMs=5_000,onReady=()=>{}}={}){
      checkCode(code);
      if(claimed||state==="closed")throw new Error("Runtime already consumed or closed");
      claimed=true;
      const claimedAt=performance.now(),prewarmed=state==="ready";
      const promise=new Promise(resolve=>{task={code,executionMs,onReady,resolve,claimedAt,prewarmed};});
      if(state==="ready")execute();
      return {promise,cancel:()=>close({ok:false,error:"Cancelled"})};
    },
    dispose:()=>close({ok:false,error:"Cancelled"})
  };
}
export function runCode(code,{startupMs=60_000,executionMs=5_000,onReady=()=>{},profile="full"}={}){
  checkCode(code);
  return prepareRunner({startupMs,profile}).run(code,{executionMs,onReady});
}
