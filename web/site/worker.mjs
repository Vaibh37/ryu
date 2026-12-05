import {loadPyodide} from "./vendor/pyodide/pyodide.mjs";
import {createEngine, selectWasm} from "./native.mjs";

const MAX_CODE = 32_768;
const MAX_OUTPUT = 16_384;
const fetchAsset = async (name, bytes = false) => {
  const response = await fetch(new URL(name, import.meta.url), {credentials: "omit"});
  if (!response.ok) throw new Error(`Asset unavailable: ${name}`);
  return bytes ? response.arrayBuffer() : response.text();
};
let state = "idle", py, output = "", truncated = false;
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
  self.postMessage({type:"result",ok:false,output,truncated,error:String(error?.message??error).slice(0,4096)});
}
self.onmessage = async ({data}) => {
  if (data?.type === "prepare" && state === "idle") {
    state = "preparing";
    const begin = performance.now();
    try {
      const [core, facade, runtime] = await Promise.all([
        selectWasm(name => fetchAsset(name,true)),fetchAsset("./ryu_torch.py"),
        loadPyodide({indexURL:new URL("./vendor/pyodide/",import.meta.url).href})
      ]);
      py = runtime;
      const [native] = await Promise.all([createEngine(core.bytes),py.loadPackage("numpy")]);
      py.registerJsModule("_ryu_native",native);
      py.FS.writeFile("/ryu_torch.py",facade);
      py.runPython("import sys; sys.path.insert(0, '/')");
      py.setStdout({batched:append}); py.setStderr({batched:append});
      state = "ready";
      self.postMessage({type:"ready",initMs:performance.now()-begin,backend:core.backend});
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
