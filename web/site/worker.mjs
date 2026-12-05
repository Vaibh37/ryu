import {loadPyodide} from "./vendor/pyodide/pyodide.mjs";
import {createEngine, selectWasm} from "./native.mjs";

const MAX_CODE = 32_768;
const MAX_OUTPUT = 16_384;
const fetchAsset = async (name, bytes = false) => {
  const response = await fetch(new URL(name, import.meta.url), {credentials: "omit"});
  if (!response.ok) throw new Error(`Asset unavailable: ${name}`);
  return bytes ? response.arrayBuffer() : response.text();
};
let started = false;
self.onmessage = async ({data}) => {
  if (started) return;
  started = true;
  const begin = performance.now();
  let output = "", truncated = false;
  const append = line => {
    if (truncated) return;
    const rest = MAX_OUTPUT - output.length;
    if (line.length + 1 > rest) {
      output += line.slice(0, rest);
      truncated = true;
    } else output += line + "\n";
  };
  try {
    if (!data || typeof data.code !== "string" || data.code.length > MAX_CODE) {
      throw new Error("Invalid code or code size exceeds limit");
    }
    const [core, facade] = await Promise.all([
      selectWasm(name => fetchAsset(name, true)), fetchAsset("./ryu_torch.py")
    ]);
    const native = await createEngine(core.bytes);
    const py = await loadPyodide({indexURL: new URL("./vendor/pyodide/", import.meta.url).href});
    await py.loadPackage("numpy");
    py.registerJsModule("_ryu_native", native);
    py.FS.writeFile("/ryu_torch.py", facade);
    py.runPython("import sys; sys.path.insert(0, '/')");
    py.setStdout({batched: append});
    py.setStderr({batched: append});
    const initialized = performance.now();
    self.postMessage({type: "ready", initMs: initialized - begin, backend:core.backend});
    // Demo only: fresh isolated worker + no credentials, not a security boundary
    // for potentially hostile submissions. Python-to-JS remains available.
    const result = await py.runPythonAsync(data.code);
    if (result?.destroy) result.destroy();
    self.postMessage({type:"result", ok: true, output, truncated, runMs:performance.now()-initialized});
  } catch (error) {
    self.postMessage({type: "result", ok: false, output, truncated, error: String(error?.message ?? error).slice(0, 4096)});
  }
};
