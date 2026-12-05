// Each invocation gets its own isolated worker and tensor graph.
// The browser controls timing; nothing here creates authoritative verdicts.
export function runCode(code, {startupMs = 60_000, executionMs = 5_000, onReady = () => {}} = {}) {
  if (typeof code !== "string" || code.length > 32_768) throw new Error("Code exceeds limit");
  const worker = new Worker(new URL("./worker.mjs", import.meta.url), {type: "module"});
  let timer, settled = false, initMs, backend;
  let finish;
  const promise = new Promise(resolve => {
    finish = result => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      worker.terminate();
      resolve({...result, initMs, backend});
    };
    timer = setTimeout(() => finish({ok: false, error: "Runtime startup timed out"}), startupMs);
    worker.onmessage = ({data}) => {
      if (settled || !data) return;
      if (data.type === "ready") {
        clearTimeout(timer);
        initMs = data.initMs;
        backend = data.backend;
        timer = setTimeout(() => finish({ok: false, error: "Execution timed out"}), executionMs);
        try { onReady(initMs); } catch { /* status hooks cannot prevent teardown */ }
      } else if (data.type === "result") {
        finish({ok: data.ok === true, output: String(data.output ?? "").slice(0, 16384),
          error: data.error ? String(data.error).slice(0, 4096) : undefined,
          truncated: data.truncated === true, runMs: data.runMs});
      }
    };
    worker.onerror = e => finish({ok: false, error: e.message || "Runtime worker failed"});
    worker.postMessage({code});
  });
  return {promise, cancel: () => finish({ok: false, error: "Cancelled"})};
}
