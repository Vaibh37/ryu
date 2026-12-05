// Test-only baseline: same Pyodide build and NumPy package, no Ryū WASM/facade.
// Staged on the local CI server temporarily; never included in the demo artifact.
import {loadPyodide} from "./vendor/pyodide/pyodide.mjs";
self.onmessage = async ({data}) => {
  let output = "";
  const begin = performance.now();
  try {
    const py = await loadPyodide({indexURL: new URL("./vendor/pyodide/", import.meta.url).href});
    await py.loadPackage("numpy");
    const append = line => {output = (output + line + "\n").slice(0,16384);};
    py.setStdout({batched:append}); py.setStderr({batched:append});
    const initialized = performance.now();
    self.postMessage({type:"ready",initMs:initialized-begin});
    const result = await py.runPythonAsync(data.code);
    if (result?.destroy) result.destroy();
    self.postMessage({type:"result",ok:true,output,runMs:performance.now()-initialized});
  } catch(e) { self.postMessage({type:"result",ok:false,output,error:String(e?.message??e)}); }
};
