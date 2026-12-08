// Bound, synchronous binary bridge between the independent Python and Ryū
// WebAssembly memories. No live Rust memory view escapes a bridge call.
const ERRORS = [null, "invalid tensor handle", "unsupported tensor shape", "tensor budget exceeded",
  "non-finite input or result", "tensor does not require gradients", "unsupported operation", "invalid input", "invalid graph scope", "optimizer requires reclaimed graph", "invalid or dirty compiled training tape", "training transaction active"];
const MAX_ELEMENTS = 262144;
function withF64Buffer(value, n, writable, fn) {
  if (value instanceof Float64Array) {
    if (value.length !== n) throw new Error("Invalid buffer length");
    return fn(value);
  }
  if (!value || typeof value.getBuffer !== "function") throw new Error("Expected float64 buffer");
  // Pyodide exposes a temporary view into its own WASM memory; never retain it
  // or perform a Python call while a view is borrowed.
  const b = value.getBuffer();
  try {
    if (!(b.data instanceof Float64Array) || !b.c_contiguous || b.ndim !== 1 ||
        b.offset !== 0 || b.nbytes !== n * 8 || b.data.length !== n ||
        (writable && b.readonly)) throw new Error("Invalid contiguous float64 buffer");
    return fn(b.data);
  } finally { b.release(); }
}
// Feature detection by validating the actual compiled SIMD module; no
// user-agent assumptions. Fetch a scalar build on older browsers.
export async function selectWasm(fetchBytes) {
  const simd = await fetchBytes("./ryu_web_core_simd.wasm");
  if (WebAssembly.validate(new Uint8Array(simd))) return {bytes:simd, backend:"simd128"};
  return {bytes:await fetchBytes("./ryu_web_core.wasm"), backend:"scalar"};
}
export async function createEngine(bytes) {
  const instantiated = await WebAssembly.instantiate(bytes, {});
  const w = (instantiated.instance ?? instantiated).exports;
  const fail = () => {
    const n = w.ryu_last_error();
    if (n !== 0) throw new Error(ERRORS[n] ?? "Ryū core error");
  };
  const check = x => { fail(); return x; };
  const size = id => check(w.ryu_len(id));
  const dimensions = id => {
    const rank = check(w.ryu_rank(id));
    return Array.from({length: rank}, (_, axis) => check(w.ryu_dim(id, axis)));
  };
  const dataView = (id,n=size(id)) => {
    const ptr = check(w.ryu_data(id));
    if (!ptr) throw new Error("Missing tensor data");
    return new Float64Array(w.memory.buffer, ptr, n);
  };
  const withHandles=(data,n,fn)=>{
    if(!Number.isInteger(n)||n<1||n>256)throw new Error("Invalid parameter count");
    return withF64Buffer(data,n,false,src=>{
      const ptr=check(w.ryu_handle_input(n));
      new Float64Array(w.memory.buffer,ptr,n).set(src);
      return check(fn());
    });
  };
  return Object.freeze({
    create(rank, d0, d1, requiresGrad, data) {
      if (!Number.isInteger(rank) || rank < 0 || rank > 2 ||
          !Number.isInteger(d0) || !Number.isInteger(d1) ||
          d0 <= 0 || d1 <= 0 || d0 > MAX_ELEMENTS || d1 > MAX_ELEMENTS ||
          d0 * d1 > MAX_ELEMENTS ||
          (rank === 0 && (d0 !== 1 || d1 !== 1)) || (rank === 1 && d1 !== 1)) {
        throw new Error("Invalid tensor shape");
      }
      const n = d0*d1;
      return withF64Buffer(data, n, false, src => {
        const ptr = check(w.ryu_input(n));
        // Rust and Pyodide own different WASM heaps: one bulk copy is needed.
        new Float64Array(w.memory.buffer, ptr, n).set(src);
        return check(w.ryu_create(rank, d0, d1, requiresGrad ? 1 : 0));
      });
    },
    binary: (op, a, b) => check(w.ryu_binary(op, a, b)),
    unary: (op, a) => check(w.ryu_unary(op, a)),
    shape: dimensions,
    copy_values(id, target) {
      const n = size(id);
      withF64Buffer(target, n, true, dest => dest.set(dataView(id,n)));
    },
    item(id) {
      if (size(id) !== 1) throw new Error("item() requires one element");
      return dataView(id,1)[0];
    },
    gradient: id => check(w.ryu_grad_tensor(id)),
    requires_grad: id => Boolean(check(w.ryu_requires_grad(id))),
    backward: id => check(w.ryu_backward(id)),
    begin_scope: () => check(w.ryu_begin_scope()),
    end_scope: token => check(w.ryu_end_scope(token)),
    sgd_step: lr => check(w.ryu_sgd_step(lr)),
    selected_step: (data,n,lr) => withHandles(data,n,()=>w.ryu_selected_step(lr)),
    selected_zero: (data,n) => withHandles(data,n,()=>w.ryu_selected_zero()),
    fit(id,steps,lr,chunk=-1) {
      if (!Number.isInteger(steps) || steps < 1 || steps > 10000 ||
          !Number.isFinite(lr) || lr <= 0 || !Number.isInteger(chunk) || chunk < -1 || chunk > 64) throw new Error("Invalid fit arguments");
      // Empirical browser tuning: medium/large tapes benefit from returning
      // to JS between batches; tiny tapes avoid the extra calls. No hardware
      // claim or runtime-specific tiering guarantee; users can override.
      if (chunk===-1) chunk=steps>=16&&check(w.ryu_live_values())>=8192?8:0;
      if (!chunk) return check(w.ryu_fit(id,steps,lr));
      check(w.ryu_fit_begin(id,steps,lr));
      try {
        let remaining=steps;
        while(remaining) remaining=check(w.ryu_fit_advance(chunk));
        return check(w.ryu_fit_finish());
      } catch(error) {
        w.ryu_fit_abort();
        throw error;
      }
    },
    live_nodes: () => check(w.ryu_live_nodes()),
    live_values: () => check(w.ryu_live_values()),
  });
}
