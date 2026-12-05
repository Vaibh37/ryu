// Dependency-free WebAssembly bridge. Never expose raw memory or handles to
// the application origin. Python receives an explicitly limited JS module.
const ERRORS = [null, "invalid tensor handle", "unsupported tensor shape", "tensor budget exceeded",
  "non-finite input or result", "tensor does not require gradients", "unsupported operation", "invalid input"];
export async function createEngine(bytes) {
  const {instance} = await WebAssembly.instantiate(bytes, {});
  const w = instance.exports;
  const fail = () => {
    const n = w.ryu_last_error();
    if (n !== 0) throw new Error(ERRORS[n] ?? "Ryū core error");
  };
  const check = x => { fail(); return x; };
  const dimensions = id => {
    const rank = check(w.ryu_rank(id));
    return Array.from({length: rank}, (_, axis) => check(w.ryu_dim(id, axis)));
  };
  const values = (id, gradient = false) => {
    const n = check(w.ryu_len(id));
    const ptr = check(gradient ? w.ryu_grad(id) : w.ryu_data(id));
    if (!ptr) {
      if (gradient) return null;
      throw new Error("Missing tensor data");
    }
    // Copy now because growing WASM memory invalidates the views.
    return Array.from(new Float64Array(w.memory.buffer, ptr, n));
  };
  return Object.freeze({
    create(rank, d0, d1, requiresGrad, dataJson) {
      const data = JSON.parse(dataJson);
      if (!Number.isInteger(rank) || rank < 0 || rank > 2 ||
          !Number.isInteger(d0) || !Number.isInteger(d1) ||
          d0 <= 0 || d1 <= 0 || !Array.isArray(data) ||
          data.length !== d0 * d1 || data.length > 262144 ||
          !data.every(v => typeof v === "number" && Number.isFinite(v))) {
        throw new Error("Invalid tensor input");
      }
      const ptr = check(w.ryu_input(data.length));
      new Float64Array(w.memory.buffer, ptr, data.length).set(data);
      return check(w.ryu_create(rank, d0, d1, requiresGrad ? 1 : 0));
    },
    binary: (op, a, b) => check(w.ryu_binary(op, a, b)),
    unary: (op, a) => check(w.ryu_unary(op, a)),
    shape: id => JSON.stringify(dimensions(id)),
    values: id => JSON.stringify(values(id)),
    gradient: id => JSON.stringify(values(id, true)),
    requires_grad: id => Boolean(check(w.ryu_requires_grad(id))),
    backward: id => check(w.ryu_backward(id)),
  });
}
