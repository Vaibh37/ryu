# Ryū Web — experimental browser execution lab

This is **not** the native Docker/gVisor engine compiled to WASM, an official
PyTorch port, a trusted grader or a deployment. It is an independent,
browser-native research prototype sharing Ryū's bounded-execution philosophy.
The native engine, security gates, TenseiCode production and WASI paths remain
untouched. Preview runs consume the user's browser compute, not cloud CPUs.

## What's implemented

- A dependency-free Rust tensor graph compiled to WebAssembly, CPU f64
  (not PyTorch's default float32).
- Scalars, nonempty vectors and rectangular matrices; identical-shape
  elementwise add/subtract/multiply, scalar and row-bias broadcasting; 2-D matmul.
- Sum/mean across all elements, ReLU, sigmoid, scalar backward;
  repeated backward accumulates leaf gradients.
- Python/NumPy through pinned Pyodide, with an explicit educational Python
  module `ryu_torch`. Use `import ryu_torch as torch` in this lab; it is not
  `import torch`. Unsupported ops, shapes and budgets fail visibly.
- Fresh Web Worker and Wasm graph per run, execution timeout/cancel, output
  limit and static local demo. Optional one-shot prewarm on editor interaction;
  no persistent cross-run Python interpreter.
- Native Rust tests, direct WASM ABI tests, and real Chromium browser tests.

## Build locally

Prerequisites: Rust stable, Node 24+, Python 3, and Chromium (Playwright tests).
From the repository root:

```sh
rustup target add wasm32-unknown-unknown
cargo test --locked --manifest-path web/core/Cargo.toml
RUSTFLAGS="-C target-feature=-simd128" cargo build --locked --release --target wasm32-unknown-unknown --manifest-path web/core/Cargo.toml
RUSTFLAGS="-C target-feature=+simd128" cargo build --locked --release --target wasm32-unknown-unknown --manifest-path web/core/Cargo.toml --target-dir web/core/target/simd
cd web
npm install --no-save --no-package-lock --ignore-scripts pyodide@314.0.8 playwright@1.58.2
node scripts/stage-assets.mjs
python3 scripts/serve.py
```

Open http://127.0.0.1:8765/. No application sign-in or payment credentials
should be present on this origin. The build stages static Pyodide assets and
hash-verifies the NumPy package and its dependencies using the versioned
Pyodide lockfile. Normal runs require no third-party CDN requests.

Example:

```python
import ryu_torch as torch
x = torch.tensor([1, 2, 3], requires_grad=True)
y = (x * x).sum()
y.backward()
print(y.item(), x.grad.tolist())  # 14.0 [2.0, 4.0, 6.0]
```

## What this does NOT claim

No full PyTorch, GPU/WebGPU, arbitrary broadcasting, dtype/device support,
axis reductions, full PyTorch optimizer API, general neural-network layer coverage or
official hidden-fixture grading yet. The worker timeout is not a rigorous
memory/time/capability sandbox for hostile Python: Pyodide includes JS access,
and a worker on an origin can access same-origin resources. Keep this on a
dedicated credential-free local test origin and use only trusted synthetic
or self-authored demo code. Never persist local verdicts as official scores.
No native runtime privilege or network access is granted by the Rust core,
but that is not a security certification for the surrounding browser.

Before public embedding: separate runner origin, restrictive iframe and
worker CSP, no credentials, allowlisted message schema, anti-spoofing and
resource-abuse testing, browser compatibility, dependency provenance and
independent review. Keep official grading server-side. Benchmark comparable
workloads against existing Pyodide/WASI before claiming speedups; cold bootstrap
and Python bridge overhead must be separately measured.

Next research gates: numerical parity with actual
PyTorch; WebGPU prototype (feature-detected, honest CPU fallback); more
autograd operators; and a TenseiCode public-fixture-only preview behind a
separate opt-in until independent review.

## Reproducible browser benchmarks

CI runs three float64 workloads (8,192-value MSE, 128×128 matmul, and
4,096-value sigmoid/MSE backward) against same-version Pyodide/NumPy.
NumPy uses the equivalent analytical derivative, not automatic differentiation.
Three fresh workers per workload and engine each discard three warmups and
measure 15 repetitions. Both paths take identical Python lists and return
Python scalars/lists; kernel-only and full list-to-result timing are separate.
The original three list-based workloads are retained; an additional three use
contiguous ndarray inputs and independent scalar/ndarray results in both engines.
A seventh case measures 128×128 matmul plus both input gradients; the eighth and ninth measure 256×256 forward and forward plus both gradients.
Two additional ndarray cases compare the explicit and fused MSE and
sigmoid/MSE gradient paths, using the same NumPy fixtures.
Every output is checked against NumPy. Five new-context starts per engine
measure time until ready (local static HTTP, not internet download speed).
The CI run records raw samples, p50/p95 and machine/browser metadata. This
is not a benchmark against native PyTorch, native Ryū or a deployed WASI judge.

### Binary transfer and SIMD

The Python facade packs numeric lists into standard-library contiguous float64 buffers without importing NumPy;
contiguous NumPy inputs can be passed without Python-side repacking.
The JS bridge borrows Pyodide buffer views for a single synchronous bulk copy
into or out of Ryū's separate WASM memory, checking dtype, size, contiguity,
and writable output buffers. No live Rust memory view is returned to Python.
`tensor.numpy()` and `tensor.grad` return independent snapshots; a gradient
snapshot is cloned directly in the Rust graph instead of serialized twice.
The Rust tensor loops use contiguous rows and scalar/same-shape specializations.
Builds include SIMD128 and scalar modules; the worker validates the SIMD
module and falls back to scalar on unsupported browsers. Both ABIs are tested.

### Scoped training and one-shot prewarm

A tensor graph now supports repeated training with bounded live values.
Create persistent inputs and trainable leaves before entering a scope, then:

```python
for epoch in range(1000):
    with torch.graph_scope():
        prediction = X @ W + bias
        error = prediction - Y
        loss = (error * error).mean()
        loss.backward()
    torch.sgd_step(0.1)
```

Scope exit discards every newly created tensor; use .item(), .tolist() or
.numpy() inside the scope if results must survive. Handles are monotonic and
expired tensors cannot alias replacement tensors. SGD atomically updates all
persistent leaves with gradients and clears those gradients; it rejects a
surviving computation tape. This is an educational optimizer, not torch.optim.
Live nodes/values are measured via graph_stats(), not browser RSS. A demo
trains XOR for 1,000 epochs with a fixed six-leaf persistent graph.
Three independent training runs per model and engine compare eager Ryū,
compiled Ryū (ordinary, fused, chunked, fused+chunked, and auto-selected variants) and the same NumPy analytical-gradient algorithm, including
all trained parameters and every prediction. XOR, 128×16 → 32-hidden → 4-output regression, and a deeper 256×32 → 64 → 32 → 8 regression network (4,456 trainable parameters, 2,048 predictions) are tested.

The UI prepares at most one unused worker, skipping hidden tabs/low-memory
devices; an unused worker expires after 30s. A claimed worker executes exactly
once and is terminated. Cold initialization is still paid in advance; benchmark
reports five separate prewarmed click-to-ready and click-to-result measurements.
Use ?cold=1 for comparison with previous cold measurements.

### Compiled training tape (0.4 experimental)

Within a single graph scope, construct a scalar loss once and call:

```python
with torch.graph_scope():
    pred = (X @ W + bias).relu()
    d = pred - Y
    loss = (d*d).mean()
    final_loss = loss.fit(steps=200, lr=0.1)
    print(final_loss, pred.tolist())
```

The captured Rust computation graph is replayed with allocated-once forward
and gradient buffers. No per-epoch Python/JS calls or new graph nodes are
needed. The working tape is private; all captured updates are committed only
on success, including a final forward pass to keep retained graph nodes
consistent with the updated parameters. Fit rejects pending gradients,
nested scopes, unrelated operation nodes, temporary trainable leaves, and
non-scalar or non-final loss nodes. Persistent parameters must be created
before the scope. Maximum 10,000 steps and a checked 500M weighted graph-work
budget per call; browser timeout still applies. This is explicit full-batch
SGD on the supported graph subset, **not** torch.compile or native PyTorch.
A four-row matrix microtile reuses each source row across output rows without
changing output accumulation order.

### Register-blocked SIMD128 matrix kernels

The SIMD128 build uses a 4×4 register tile for matrix multiply and weight
gradients, with explicit double-precision multiply/add (no reduced precision
or fast-math). Each output element's reduction order is preserved. The
weight-gradient kernel reads a logical transpose of the input without copying.
Odd dimensions use disjoint scalar tails. The scalar module and tiny matrices
retain the previous row-streamed kernels.

### Full SIMD adjoints and scheduled replay (0.4)

Both matrix adjoints now use register blocking on SIMD128. For dA = dC Bᵀ,
a bounded scratch buffer packs the transposed weights before the multiply.
The compiled tape reserves the largest required scratch capacity before any
training steps; the eager path reuses it within one backward pass. A dot
product is reduced from zero and summed into the existing adjoint once, so
shared branches retain the original floating-point contribution order.
Odd dimensions use disjoint scalar tails. Shape-specialized elementwise
adjoints use contiguous buffers and ordered scalar/row reductions instead of
checking broadcast/opcode cases per element. Scalar fallback is preserved.

The captured tape precomputes its forward/reverse traversal and retains
parameter-independent operations from initial capture; only dependent
operations replay each step. The initial forward computation is reused.
Work limits remain conservative and unchanged. Tests verify repeated fit,
constant expressions, broadcast combinations, exact fan-out gradients and
transactional failure behavior.

In 0.4 CI built an otherwise identical SIMD128 module with the
`previous-gradients` feature (the validated 0.3 adjoints/replay). The
direct WASM A/B alternated the old and new builds for 128/256 square forward,
both gradients, broadcast/sigmoid backward, dense 200-step and deep 80-step
training, and 100-step training with a fixed preprocessing projection.
It records raw samples in `matrix-control-results.json`; these direct ABI
timings exclude Python/browser startup and are separate from Chromium.
Both builds' training parameter values and loss must agree. The historical
`legacy-matrix` feature remains available for the row-streamed forward
control (combine with `previous-gradients` to disable the newer adjoints).

### Packed SIMD panels, fused loss adjoint and startup profiles (0.5)

Large-enough SIMD128 matmuls pack full four-row and four-column groups in
reduction-major order. This avoids strided panel reads and address
multiplication inside the 4×4 register tile. The same kernel serves forward,
left and right gradients; scalar tails read the original layout. Packing
is used only when all dimensions are at least 64 and the matmul work is at
least 4,194,304. This conservative cutoff follows the controlled 0.5 results:
packing was beneficial for large matrices but hurt medium training shapes. Eager scratch is reused for the lifetime of the one-shot worker;
compiled scratch is reserved before training only when the captured operations need it. Each of the two panel buffers
and the transpose buffer is individually bounded by MAX_ELEMENTS (262,144
float64 values, 2 MiB each); the graph's live value counter excludes scratch.
No relaxed arithmetic or reordered reduction is used.

The replay scheduler recognizes a root sum/mean of a self-multiply (the usual
squared-error loss). It drops the two intermediate backward buffers and
seeds the input with the two ordered contributions directly. Forward nodes
remain available after fit, and the existing finite-result and transaction
checks still apply. Nonmatching graphs continue through generic replay.

The **light** profile prepares Python + the Rust/WASM runtime without loading
NumPy. The demo defaults to light for list-based examples and selects full
for NumPy-based examples. An explicit runtime selector permits either; the
full profile is still the runner API default (`runCode(code,{profile:"full"})`).
Light mode does not retry code or silently install dependencies: choose full
before using NumPy arrays or `.numpy()`. Both modes retain the one-shot worker,
timeout, cancellation, and idle-expiry behavior, and both remain experimental.

CI compares the identical float64 workloads with the new and unpacked/unfused
controls (`previous-packing,previous-fusion`) on one runner. The A/B control
uses the same scratch lifetime; it isolates panel packing and loss fusion.
It adds an odd rectangular matrix case and an 8,192-value regression graph
replayed 500 times. Separate cold and prewarmed measurements compare the full
and light profiles without hiding initialization.

### Native fused losses and bounded chunked replay (experimental)

For equal-shaped inputs, `torch.mse_loss(pred, target)` replaces subtraction,
self-multiplication and mean with one native scalar loss node;
`torch.sigmoid_mse_loss(logits, target)` also absorbs the sigmoid.
These functions support gradients for either input, including aliased
operands. They reject mismatched shapes instead of broadcasting; use the
ordinary expression for broadcasting. Both the explicit and fused paths
remain available and are timed separately, with matching float64 inputs.
The fused sigmoid backward recomputes its activation to avoid retaining a
separate full-size tensor; this is a memory/speed tradeoff.

```python
with torch.graph_scope():
    prediction = X @ W + bias
    loss = torch.mse_loss(prediction, Y)
    final_loss = loss.fit(steps=200, lr=0.1, chunk_size=8)
```

`chunk_size=None` (default) selects eight-epoch batches for tapes with at
least 8,192 live values and at least 16 requested epochs; otherwise it uses
a single call. This is an empirical heuristic based on the 0.6 dense/deep
benchmarks, not a universal optimal cutoff. `chunk_size=0` explicitly
selects the monolithic call. Sizes 1–64 split execution into bounded epoch
batches on a single private tape.
The transaction rejects graph mutations while active, aborts on failure,
and publishes final parameter and tensor values only after all batches
finish. This is synchronous, does not yield to Python, and does not waive
the overall work budget or worker timeout. The benchmark measures all
five compiled configurations independently, including the automatic default.
The 0.6 same-run Chromium test measured 48.7 ms fused+chunked vs 63.3 ms
monolithic for the deep model, and 19.9 ms vs 24.7 ms for the dense model;
small XOR was 3.1 ms fused monolithic vs 3.3 ms fused+chunked.
Raw historical results: GitHub Actions run 47500600816. Actual times vary
by browser and device.

For ordinary `d = prediction - Y; loss = (d*d).mean()` graphs whose
operands have identical shapes, capture recognizes the terminal loss pattern
automatically. Private replay skips the difference/square buffers and their
adjoints; both retained tensors are recomputed before atomic commit. Generic
broadcasting and other expressions retain their original path. The
`previous-mse` build isolates the transparent rewrite in a same-run A/B
control, independently from matrix packing and square-seed fusion.


## 0.7 educational compatibility and public browser practice

The learning runtime now supports rank-2 transpose, Tanh, square expressions,
tensor factories, a limited `nn.Module` parameter traversal, `nn.Linear`,
`nn.Sequential`, `nn.ReLU/Sigmoid/Tanh`, `nn.MSELoss` and parameter-scoped
`optim.SGD`. This is still explicitly `ryu_torch`, CPU float64, not the
upstream PyTorch package. No Adam, momentum, GPU, general dtype/device,
axis reductions, arbitrary tensor ranks, or implicit autograd tape reclamation
yet. Random seeding does not match upstream PyTorch. Linear handles rank-2
minibatches and uses the same [out, in] weight layout.

```python
import ryu_torch as torch
from ryu_torch import nn

torch.manual_seed(37)
x = torch.tensor([[0.,0.], [0.,1.], [1.,0.], [1.,1.]])
y = torch.tensor([[0.], [1.], [1.], [0.]])
model = nn.Sequential(nn.Linear(2,4), nn.Tanh(), nn.Linear(4,1), nn.Sigmoid())
optimizer = torch.optim.SGD(model.parameters(), lr=.5)
for _ in range(100):
    optimizer.zero_grad()
    with torch.graph_scope():
        loss = nn.MSELoss()(model(x), y)
        loss.backward()
    optimizer.step()
with torch.graph_scope():
    print(model(x).tolist())
```

SGD only updates its selected persistent leaves and retains their gradients
until zero_grad; the existing legacy sgd_step retains its prior clear-on-step
semantics. Steps are atomic on overflow. Scope exit is necessary before
parameter updates. CI generates an independent CPU PyTorch 2.8.0 float64
reference and evaluates every gradient, trained weight and prediction in
Chromium with the same fixed inputs and initialization.

The public-fixture worker (`practice-core.mjs`) reuses pinned Pyodide and
verified NumPy assets and creates a fresh Rust graph for every example.
The protocol bounds source size, case count, JSON depth/size, result payloads,
stdout/stderr and validates output values. The receiver reconstructs results
rather than reflecting arbitrary worker messages. The dedicated runner must
be served from a credential-free static origin (never the application
origin), with an allowlisted parent, independent Worker deadline, strict
CSP, no application credentials and restricted permissions. Never send
private fixtures or authentication tokens to the runtime. No native OS or
server compute required for public practice. Local verdicts are self-assessed,
not official scores; this is not a sandbox certification or a hard browser
memory quota, and hostile scripts remain a browser/platform threat.
