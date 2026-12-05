// Public-example execution only. Each job has a fresh worker; each example
// has a fresh Rust graph. The Python interpreter is shared within that job.
import {createEngine,selectWasm} from "./native.mjs";
import {validatePractice,sanitizePracticeMessage} from "./practice-protocol.mjs";
const harness=`
import json
import traceback
import sys
import numpy as np
import ryu_torch

def _run_case(p):
    try:
        namespace = {"__name__": "__main__"}
        exec(compile(p["code"], "<solution>", "exec"), namespace)
        fn = namespace.get(p["functionName"])
        if not callable(fn):
            raise TypeError("Required function not found: " + p["functionName"])
        actual = fn(*p["args"])
        if isinstance(actual, ryu_torch.Tensor):
            actual = actual.tolist()
        elif isinstance(actual, (np.ndarray, np.generic)):
            actual = actual.tolist()
        encoded = json.dumps(actual, allow_nan=False)
        if len(encoded) > 16000:
            raise ValueError("Returned output is too large")
        return json.dumps({"actual": json.loads(encoded)}, allow_nan=False)
    except BaseException:
        return json.dumps({"error": traceback.format_exc(limit=4)[-4000:]})
`;
async function asset(name,bytes=false){
  const response=await fetch(new URL(name,import.meta.url),{credentials:"omit",redirect:"error"});
  if(!response.ok)throw new Error("Ryū runtime asset missing: "+name);
  return bytes?response.arrayBuffer():response.text();
}
export function installPracticeWorker(loadPyodide,pyodideURL){
  let claimed=false;
  // Only the transferred, closure-private port can carry legitimate results.
  // Python has access to worker-global JS APIs, including self.postMessage.
  // A caller must treat every message on that public channel as a violation.
  self.onmessage=async ({data,ports})=>{
    if(claimed)return;
    claimed=true;
    self.onmessage=null;
    if(ports.length!==1){self.close();return;}
    const port=ports[0];
    const send=port.postMessage.bind(port);
    let stdout="",stderr="";
    const append=(s,line)=>(s.length>=8000?s:(s+String(line).slice(0,8000)+"\n").slice(0,8000));
    try{
      const request=validatePractice(data);
      const [core,facade,py]=await Promise.all([
        selectWasm(name=>asset(name,true)),asset("./ryu_torch.py"),
        loadPyodide({indexURL:pyodideURL}).then(async p=>{await p.loadPackage("numpy");return p;})
      ]);
      const compiled=await WebAssembly.compile(core.bytes);
      let active=await createEngine(compiled);
      const proxy=Object.fromEntries(Object.keys(active).map(k=>[k,(...args)=>active[k](...args)]));
      py.registerJsModule("_ryu_native",Object.freeze(proxy));
      py.FS.writeFile("/ryu_torch.py",facade);
      py.runPython("import sys; sys.path.insert(0, '/')");
      py.setStdout({batched:line=>{stdout=append(stdout,line);}});
      py.setStderr({batched:line=>{stderr=append(stderr,line);}});
      send({type:"ready",backend:core.backend});
      const start=performance.now(),results=[];
      // User functions execute in a distinct globals dictionary. This is
      // not a trust boundary; the user's Python can manipulate interpreter state.
      py.runPython(harness);
      for(const [i,c] of request.examples.entries()){
          active=await createEngine(compiled);
          // Explicitly reimport and refresh the facade for each example.
          py.runPython("sys.modules.pop('ryu_torch', None); import ryu_torch");
          const payload=JSON.stringify({code:request.code,functionName:request.functionName,args:c.args});
          // Passing JSON directly keeps the harness independent of JS proxies.
          py.globals.set("_tc_case",payload);
          const out=py.runPython("_run_case(json.loads(_tc_case))");
          const item=JSON.parse(out);
          results.push({index:i+1,...item});
      }
      send(sanitizePracticeMessage({type:"result",results,stdout,stderr,elapsedMs:performance.now()-start},request));
    }catch(err){
      send({type:"error",error:String(err?.message??err).slice(0,4000)});
    }finally{
      port.close();
    }
  };
}
