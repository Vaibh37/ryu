import {loadPyodide} from "./vendor/pyodide/pyodide.mjs";
import {createEngine, selectWasm} from "./native.mjs";

const MAX_CODE = 32_768;
const MAX_OUTPUT = 16_384;
const fetchAsset = async (name, bytes = false) => {
  const response = await fetch(new URL(name, import.meta.url), {credentials: "omit"});
  if (!response.ok) throw new Error(`Asset unavailable: ${name}`);
  return bytes ? response.arrayBuffer() : response.text();
};
let state = "idle", py, profile, output = "", truncated = false;
const append = line => {
  if (truncated) return;
  const rest = MAX_OUTPUT - output.length;
  if (line.length + 1 > rest) {
    output += line.slice(0, rest);
    truncated = true;
  } else output += line + "\n";
};
function fail(error) {
  state = "finished";
  let message=String(error?.message??error);
  if(profile==="light" && /ModuleNotFoundError/.test(message) && /numpy/i.test(message)){
    message+="\nNumPy is not preloaded in the lightweight profile. Select Python + NumPy and rerun.";
  }
  self.postMessage({type:"result",ok:false,output,truncated,error:message.slice(0,4096)});
}
self.onmessage = async ({data}) => {
  if (data?.type === "prepare" && state === "idle") {
    state = "preparing";
    const begin = performance.now();
    try {
      profile=data.profile??"full";
      if(profile!=="light"&&profile!=="full")throw new Error("Invalid runtime profile");
      const coreReady=selectWasm(name=>fetchAsset(name,true)).then(async core=>({
        backend:core.backend,native:await createEngine(core.bytes)
      }));
      const pythonReady=loadPyodide({indexURL:new URL("./vendor/pyodide/",import.meta.url).href}).then(async runtime=>{
        if(profile==="full")await runtime.loadPackage("numpy");
        return runtime;
      });
      const [core,facade,runtime]=await Promise.all([coreReady,fetchAsset("./ryu_torch.py"),pythonReady]);
      py=runtime;
      const native=core.native;
      py.registerJsModule("_ryu_native",native);
      py.FS.writeFile("/ryu_torch.py",facade);
      py.runPython("import sys; sys.path.insert(0, '/')");
      py.setStdout({batched:append}); py.setStderr({batched:append});
      state = "ready";
      self.postMessage({type:"ready",initMs:performance.now()-begin,backend:core.backend,profile});
    } catch(error) { fail(error); }
    return;
  }
  if (data?.type !== "execute" || state !== "ready") return;
  // A prepared worker is consumed exactly once. It never executes user code
  // before being claimed and is destroyed after the result, error or timeout.
  state = "running";
  const started = performance.now();
  try {
    if (typeof data.code !== "string" || data.code.length > MAX_CODE) throw new Error("Invalid code or code size exceeds limit");
    const result=await py.runPythonAsync(data.code);
    if(result?.destroy)result.destroy();
    state="finished";
    self.postMessage({type:"result",ok:true,output,truncated,runMs:performance.now()-started});
  } catch(error) { fail(error); }
};
