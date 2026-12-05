import assert from "node:assert/strict";
import {chromium} from "playwright";
const browser = await chromium.launch({headless:true});
try {
  const page = await browser.newPage();
  page.on("console",m => {if (m.type()==="error") console.error("PAGE",m.text());});
  page.on("pageerror",e => console.error("PAGEERROR",e));
  await page.goto("http://127.0.0.1:8765/",{waitUntil:"load"});
  assert.equal(await page.locator("#runtime").inputValue(),"light");
  await page.locator("#run").click();
  await page.waitForFunction(()=>document.querySelector("#state").dataset.state === "success" ||
    document.querySelector("#state").dataset.state === "error",{},{timeout:90_000});
  const ui = await page.locator("#output").textContent();
  assert.equal(await page.locator("#state").getAttribute("data-state"),"success",ui);
  assert.match(ui,/loss: 14\.0/);
  assert.match(ui,/gradient: \[2\.0, 4\.0, 6\.0\]/);
  console.log("BROWSER_EDITOR_OK", await page.locator("#timing").textContent());
  await page.locator("#example").selectOption("deep");
  assert.equal(await page.locator("#runtime").inputValue(),"full");
  await page.locator("#run").click();
  await page.waitForFunction(()=>["success","error"].includes(document.querySelector("#state").dataset.state),{},{timeout:90_000});
  const deepUI=await page.locator("#output").textContent();
  assert.equal(await page.locator("#state").getAttribute("data-state"),"success",deepUI);
  assert.match(deepUI,/trained parameters: 4456/);
  assert.match(deepUI,/final loss: 0\.110529/);
  console.log("BROWSER_DEEP_DEMO_OK",await page.locator("#timing").textContent());
  // Disable the UI's independent warm worker before API-only tests.
  await page.goto("http://127.0.0.1:8765/?cold=1",{waitUntil:"load"});
  const warm = await page.evaluate(async()=>{
    const {prepareRunner}=await import("./runner.mjs");
    const p=prepareRunner({idleMs:60000});
    const end=performance.now()+60000;
    while(p.state==="preparing" && performance.now()<end)await new Promise(r=>setTimeout(r,20));
    if(p.state!=="ready")throw new Error("prewarm did not reach ready");
    const first=p.run("prewarm_marker=123\nprint('warm ready')");
    let secondRejected=false;
    try{p.run("print('unexpected')");}catch{secondRejected=true;}
    const result=await first.promise;
    return {result,secondRejected,state:p.state};
  });
  assert.equal(warm.result.ok,true,JSON.stringify(warm));
  assert.equal(warm.result.prewarmed,true);
  assert.equal(warm.secondRejected,true);
  assert.equal(warm.state,"closed");
  assert.match(warm.result.output,/warm ready/);
  console.log("BROWSER_PREWARM_OK",JSON.stringify({waitMs:warm.result.waitMs,runMs:warm.result.runMs,initMs:warm.result.initMs}));
  const execute = (code, opts={}) => page.evaluate(async ({code,opts})=>{
    const {runCode}=await import("./runner.mjs");
    return await runCode(code,opts).promise;
  },{code,opts});
  // Explicit profiles preserve compatibility; the light runtime never loads
  // the NumPy wheel and does not silently retry arbitrary user code.
  const lightRequests=[];
  const record=req=>lightRequests.push(req.url());
  page.on("request",record);
  const light=await execute(`import ryu_torch as t
import sys
assert "numpy" not in sys.modules
x=t.tensor([1,2,3], requires_grad=True)
(x*x).sum().backward()
assert x.grad.tolist()==[2.,4.,6.]
print("LIGHT_PROFILE_OK")`,{profile:"light"});
  page.off("request",record);
  assert.equal(light.ok,true,JSON.stringify(light));
  assert.equal(light.profile,"light");assert.match(light.output,/LIGHT_PROFILE_OK/);
  assert(!lightRequests.some(url=>/numpy.*\.whl/i.test(url)));
  const missing=await execute("import numpy",{profile:"light"});
  assert.equal(missing.ok,false);assert.match(missing.error,/lightweight profile/i);
  const dynamic=await execute("n=__import__('numpy'); print(n.arange(5).sum())",{profile:"full"});
  assert.equal(dynamic.ok,true,JSON.stringify(dynamic));assert.match(dynamic.output,/10/);
  console.log("BROWSER_PROFILES_OK",JSON.stringify({lightInitMs:light.initMs,fullInitMs:dynamic.initMs}));
  const lightweight = await execute(`import sys
import ryu_torch as torch
assert "numpy" not in sys.modules
assert torch.tensor([1,2,3]).tolist() == [1.,2.,3.]
assert torch.tensor(5).item() == 5
assert "numpy" not in sys.modules
print("LIST_NO_NUMPY_IMPORT_OK")`);
  assert.equal(lightweight.ok,true,JSON.stringify(lightweight));
  assert.match(lightweight.output,/LIST_NO_NUMPY_IMPORT_OK/);
  console.log("BROWSER_LIGHTWEIGHT_OK", JSON.stringify({executionMs:lightweight.runMs}));
  const ml = await execute(`import ryu_torch as torch
import numpy as np
x = torch.tensor([[1,2],[3,4]], requires_grad=True)
w = torch.tensor([[2],[-1]], requires_grad=True)
bias = torch.tensor(3, requires_grad=True)
y = ((x @ w) + bias).mean()
assert y.item() == 4
y.backward()
assert x.grad.tolist() == [[1,-0.5],[1,-0.5]]
assert w.grad.tolist() == [[2],[3]]
assert bias.grad.item() == 1
assert np.array([1,2,3]).dot(np.array([1,2,3])) == 14
v = torch.tensor([-2,0,2], requires_grad=True)
r = v.relu().sum()
r.backward()
assert v.grad.tolist() == [0,0,1]
s = torch.tensor(0, requires_grad=True)
s.sigmoid().backward()
assert s.grad.item() == .25
# Snapshot and buffer parity, including non-contiguous NumPy inputs.
a = np.arange(18, dtype=np.float64).reshape(3,6)[:,::2]
t = torch.tensor(a)
assert t.tolist() == a.tolist()
a[0,0] = 999
assert t.tolist()[0][0] == 0
snapshot = t.numpy()
snapshot[0,0] = 123
assert t.tolist()[0][0] == 0
assert torch.tensor(np.array(3)).shape == ()
assert torch.tensor((1,2,3)).tolist() == [1.,2.,3.]
g = torch.tensor([1,2,3], requires_grad=True)
risk = (g*g).sum()
risk.backward()
first = g.grad
risk.backward()
assert first.tolist() == [2.,4.,6.]
assert not first.requires_grad
assert g.grad.tolist() == [4.,8.,12.]
for bad in ([True,1],["1"],[float("nan")],[float("inf")],np.array([True]),np.array([0+1j])):
    try:
        torch.tensor(bad)
    except Exception:
        pass
    else:
        raise AssertionError("invalid input accepted")
# Rectangular matrix gradients versus analytical NumPy reference.
rng = np.random.default_rng(42)
aa = rng.normal(size=(11,7)); bb = rng.normal(size=(7,9))
A = torch.tensor(aa, requires_grad=True); B = torch.tensor(bb, requires_grad=True)
L = (A @ B).sum(); L.backward()
assert np.allclose(A.grad.numpy(), np.ones((11,9)) @ bb.T, rtol=1e-10)
assert np.allclose(B.grad.numpy(), aa.T @ np.ones((11,9)), rtol=1e-10)
print("NUMPY_AND_AUTOGRAD_OK")
`);
  assert.equal(ml.ok,true,JSON.stringify(ml)); assert.equal(ml.backend,"simd128"); assert.match(ml.output,/NUMPY_AND_AUTOGRAD_OK/);
  console.log("BROWSER_ML_OK",JSON.stringify({startupMs:ml.initMs,executionMs:ml.runMs,backend:ml.backend}));
  const compiled=await execute(`import ryu_torch as torch
import numpy as np
# The same general graph can be replayed and evaluated after update.
w=torch.tensor([1.,-2.,3.], requires_grad=True)
x=torch.tensor([.3,.7,-1.1])
target=torch.tensor([.5,1.2,-.1])
with torch.graph_scope():
    q=(w*x-target)
    loss=(q*q).mean()
    result=loss.fit(20,.1)
    assert result==loss.item()
    assert w.grad is None
    assert result<1
    loss.backward()
    ref=2*(np.array(w.tolist())*np.array(x.tolist())-np.array(target.tolist()))*np.array(x.tolist())/3
    assert np.allclose(w.grad.numpy(),ref,rtol=1e-10)
torch.sgd_step(.1)
# Entire call rolls back if a later epoch overflows.
z=torch.tensor(1.,requires_grad=True)
with torch.graph_scope():
    loss=z*z
    try: loss.fit(3,1e150)
    except Exception as exc: assert "non-finite" in str(exc)
    else: raise AssertionError("overflow fit accepted")
    assert z.item()==1 and loss.item()==1 and z.grad is None
    assert loss.fit(10,.1)<.02
assert torch.graph_stats()["nodes"]==4
print("COMPILED_TAPE_OK")`);
  assert.equal(compiled.ok,true,JSON.stringify(compiled));
  assert.match(compiled.output,/COMPILED_TAPE_OK/);
  console.log("BROWSER_COMPILED_TAPE_OK",JSON.stringify({executionMs:compiled.runMs}));
  const err=await execute("import ryu_torch as t\nt.tensor([[1],[2,3]])");
  assert.equal(err.ok,false); assert.match(err.error,/Ragged/);
  const isolated=await execute("assert 'x' not in globals() and 'prewarm_marker' not in globals()\nprint('fresh runtime')");
  assert.equal(isolated.ok,true,JSON.stringify(isolated)); assert.match(isolated.output,/fresh runtime/);
  const timed=await execute("while True: pass",{executionMs:100});
  assert.equal(timed.ok,false);assert.match(timed.error,/timed out/);
  const after=await execute("print(42)");
  assert.equal(after.ok,true,JSON.stringify(after)); assert.match(after.output,/42/);
  console.log("BROWSER_LIFECYCLE_OK: errors, fresh state, timeout and recovery");
} finally {await browser.close();}
