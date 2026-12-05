import {prepareRunner,runCode} from "./runner.mjs";
const examples = {
  grad: 'import ryu_torch as torch\nx = torch.tensor([1, 2, 3], requires_grad=True)\nloss = (x * x).sum()\nloss.backward()\nprint("loss:", loss.item())\nprint("gradient:", x.grad.tolist())',
  matmul: 'import ryu_torch as torch\nX = torch.tensor([[1, 2], [3, 4]])\nw = torch.tensor([[0.5], [1]], requires_grad=True)\ny = torch.tensor([[3], [7]])\ndiff = X @ w - y\nloss = (diff * diff).mean()\nloss.backward()\nprint("MSE:", loss.item())\nprint("dw:", w.grad.tolist())',
  train: `import ryu_torch as torch
import time
X = torch.tensor([[0,0],[0,1],[1,0],[1,1]])
Y = torch.tensor([[0],[1],[1],[0]])
W = torch.tensor([[.3,-1.2,.7,.5],[-1.2,.5,.8,-.6]], requires_grad=True)
b = torch.tensor([.1,-.4,.5,.6], requires_grad=True)
V = torch.tensor([[.8],[-.7],[1.2],[-.8]], requires_grad=True)
c = torch.tensor([.1], requires_grad=True)
start = time.perf_counter()
with torch.graph_scope():
    h = (X @ W + b).sigmoid()
    p = (h @ V + c).sigmoid()
    d = p-Y
    loss = (d*d).mean()
    print("initial loss:", loss.item())
    # One Rust/WASM call, 1000 full forward/backward/SGD steps.
    print("final loss:", loss.fit(1000, 2.0))
    print("predictions:", p.tolist())
print("training ms:", round((time.perf_counter()-start)*1000, 3))
print("live graph:", torch.graph_stats())`,
  deep: `import numpy as np
import ryu_torch as torch
import time

# Train a three-layer network on a deterministic synthetic regression task.
rng = np.random.default_rng(20261206)
x = rng.normal(size=(256,32))
t1 = rng.normal(size=(32,64))*.18
t2 = rng.normal(size=(64,32))*.14
t3 = rng.normal(size=(32,8))*.18
y = np.maximum(np.maximum(x@t1,0)@t2,0)@t3
X, Y = torch.tensor(x), torch.tensor(y)
W = torch.tensor(rng.normal(size=(32,64))*.12, requires_grad=True)
b = torch.tensor(np.zeros(64), requires_grad=True)
V = torch.tensor(rng.normal(size=(64,32))*.12, requires_grad=True)
c = torch.tensor(np.zeros(32), requires_grad=True)
U = torch.tensor(rng.normal(size=(32,8))*.12, requires_grad=True)
e = torch.tensor(np.zeros(8), requires_grad=True)
start = time.perf_counter()
with torch.graph_scope():
    h1 = (X @ W + b).relu()
    h2 = (h1 @ V + c).relu()
    p = h2 @ U + e
    d = p-Y
    loss = (d*d).mean()
    print("initial loss:", loss.item())
    print("final loss:", loss.fit(80, .2))
    print("prediction shape:", p.shape)
print("trained parameters: 4456")
print("training ms:", round((time.perf_counter()-start)*1000, 3))
print("live graph:", torch.graph_stats())`,
  train_eager: `import ryu_torch as torch
# A two-layer network learns XOR, entirely in your browser.
X = torch.tensor([[0,0],[0,1],[1,0],[1,1]])
Y = torch.tensor([[0],[1],[1],[0]])
W = torch.tensor([[.3,-1.2,.7,.5],[-1.2,.5,.8,-.6]], requires_grad=True)
b = torch.tensor([.1,-.4,.5,.6], requires_grad=True)
V = torch.tensor([[.8],[-.7],[1.2],[-.8]], requires_grad=True)
c = torch.tensor([.1], requires_grad=True)
for epoch in range(1000):
    with torch.graph_scope():
        h = (X @ W + b).sigmoid()
        p = (h @ V + c).sigmoid()
        d = p-Y
        loss = (d*d).mean()
        loss.backward()
        if epoch in (0, 99, 499, 999):
            print("epoch", epoch+1, "loss", round(loss.item(), 6))
    torch.sgd_step(2.0)
with torch.graph_scope():
    p = ((X @ W + b).sigmoid() @ V + c).sigmoid()
    print("predictions:", p.tolist())
print("live graph:", torch.graph_stats())`,
  numpy: 'import numpy as np\na = np.array([[1,2],[3,4]])\nprint(a @ a)\nprint("mean:", a.mean())',
  python: 'print("Hello from Ryū Web")\nprint(sum(i*i for i in range(10)))'
};
const el = id => document.getElementById(id);
const code = el("code"), output = el("output"), timing = el("timing");
const run = el("run"), stop = el("stop"), state = el("state"), profile=el("runtime"), example=el("example");
let active, prepared;
function warm() {
  // Bound idle memory to one never-used worker; skip low-memory devices and
  // hidden tabs. Expired workers are replaced only on editor interaction.
  if(active || document.hidden || new URL(location.href).searchParams.has("cold") ||
      (navigator.deviceMemory && navigator.deviceMemory<4))return;
  if(prepared && prepared.state!=="closed" && prepared.profile===profile.value)return;
  releaseIdle();
  try{prepared=prepareRunner({profile:profile.value,idleMs:30000,onStatus:next=>{
    if(!active && next==="ready" && state.dataset.state==="idle")status("Runtime ready","idle");
  }});}catch{/* cold run remains available */}
}
function releaseIdle(){prepared?.dispose();prepared=undefined;}
document.addEventListener("visibilitychange",()=>{if(document.hidden)releaseIdle();else warm();});
window.addEventListener("pagehide",()=>{releaseIdle();active?.cancel();});
code.addEventListener("focus",warm);
code.addEventListener("input",warm);
function status(text, name) {state.textContent=text; state.dataset.state=name;}
function load() {
  code.value=examples[example.value];
  const next=["deep","numpy"].includes(example.value)?"full":"light";
  if(profile.value!==next){releaseIdle();profile.value=next;}
  warm();
}
example.addEventListener("change",load);
profile.addEventListener("change",()=>{releaseIdle();status("Ready","idle");warm();});
load();
warm();
run.addEventListener("click", async () => {
  if (active) return;
  output.textContent = ""; timing.textContent = ""; status("Loading runtime", "loading");
  run.disabled = true; stop.disabled = false; profile.disabled=true;example.disabled=true;
  try {
    const opts={profile:profile.value,onReady:()=>status("Executing","running")};
    const candidate=prepared;prepared=undefined;
    if(candidate && candidate.state!=="closed" && candidate.profile===profile.value){
      try{active=candidate.run(code.value,opts);}
      catch(e){candidate.dispose();throw e;}
    }else {candidate?.dispose();active=runCode(code.value,opts);}
    const r = await active.promise;
    output.textContent = [r.output ?? "", r.truncated ? "[output truncated]" : "", r.error ?? ""].filter(Boolean).join("\n") || "(no output)";
    timing.textContent = [Number.isFinite(r.waitMs) ? `click-to-ready ${r.waitMs.toFixed(1)} ms` : "",
      Number.isFinite(r.initMs) ? `${r.profile==="light"?"light":"full"} runtime initialization ${r.initMs.toFixed(0)} ms${r.prewarmed?" (prepared)":""}` : "",
      Number.isFinite(r.runMs) ? `execution ${r.runMs.toFixed(1)} ms` : ""].filter(Boolean).join(" · ");
    status(r.ok ? "Finished" : "Stopped / error", r.ok ? "success" : "error");
  } catch (err) {output.textContent=String(err);status("Error","error");}
  finally {active=undefined;run.disabled=false;stop.disabled=true;profile.disabled=false;example.disabled=false;warm();}
});
stop.addEventListener("click",()=>active?.cancel());
