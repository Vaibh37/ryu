import {runCode} from "./runner.mjs";
const examples = {
  grad: 'import ryu_torch as torch\nx = torch.tensor([1, 2, 3], requires_grad=True)\nloss = (x * x).sum()\nloss.backward()\nprint("loss:", loss.item())\nprint("gradient:", x.grad.tolist())',
  matmul: 'import ryu_torch as torch\nX = torch.tensor([[1, 2], [3, 4]])\nw = torch.tensor([[0.5], [1]], requires_grad=True)\ny = torch.tensor([[3], [7]])\ndiff = X @ w - y\nloss = (diff * diff).mean()\nloss.backward()\nprint("MSE:", loss.item())\nprint("dw:", w.grad.tolist())',
  numpy: 'import numpy as np\na = np.array([[1,2],[3,4]])\nprint(a @ a)\nprint("mean:", a.mean())',
  python: 'print("Hello from Ryū Web")\nprint(sum(i*i for i in range(10)))'
};
const el = id => document.getElementById(id);
const code = el("code"), output = el("output"), timing = el("timing");
const run = el("run"), stop = el("stop"), state = el("state");
let active;
function status(text, name) {state.textContent=text; state.dataset.state=name;}
function load() {code.value=examples[el("example").value];}
el("example").addEventListener("change",load);
load();
run.addEventListener("click", async () => {
  if (active) return;
  output.textContent = ""; timing.textContent = ""; status("Loading runtime", "loading");
  run.disabled = true; stop.disabled = false;
  try {
    active = runCode(code.value,{onReady:()=>status("Executing", "running")});
    const r = await active.promise;
    output.textContent = [r.output ?? "", r.truncated ? "[output truncated]" : "", r.error ?? ""].filter(Boolean).join("\n") || "(no output)";
    timing.textContent = [Number.isFinite(r.initMs) ? `startup ${r.initMs.toFixed(0)} ms` : "",
      Number.isFinite(r.runMs) ? `execution ${r.runMs.toFixed(1)} ms` : ""].filter(Boolean).join(" · ");
    status(r.ok ? "Finished" : "Stopped / error", r.ok ? "success" : "error");
  } catch (err) {output.textContent=String(err);status("Error","error");}
  finally {active=undefined;run.disabled=false;stop.disabled=true;}
});
stop.addEventListener("click",()=>active?.cancel());
