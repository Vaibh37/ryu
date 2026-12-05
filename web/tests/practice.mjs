import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {chromium} from "playwright";
import {validatePractice,sanitizePracticeMessage} from "../site/practice-protocol.mjs";
const ref=JSON.parse(await readFile(new URL("../torch-reference.json",import.meta.url),"utf8"));
const body={code:"def f(x): return x",functionName:"f",examples:[{args:[1],expected:1}]};
assert.throws(()=>validatePractice({...body,examples:Array(33).fill(body.examples[0])}));
assert.throws(()=>validatePractice({...body,examples:[{args:[Infinity],expected:1}]}));
assert.throws(()=>validatePractice({...body,examples:[{args:Array(40000).fill(0),expected:1}]}));
const request=validatePractice(body);
assert.throws(()=>sanitizePracticeMessage({type:"result",elapsedMs:1,results:[{index:1,actual:"a".repeat(16001)}]},request));
assert.equal(sanitizePracticeMessage({type:"result",elapsedMs:1,results:[{index:1,passed:true,actual:0}]},request).results[0].passed,false);
const browser=await chromium.launch({headless:true});
try{
  const page=await browser.newPage();
  await page.goto("http://127.0.0.1:8765/?cold=1");
  const run=async payload=>page.evaluate(payload=>new Promise(resolve=>{
    const w=new Worker("./practice.worker.mjs",{type:"module"});
    const channel=new MessageChannel();
    const finish=r=>{clearTimeout(timer);channel.port1.close();w.terminate();resolve(r);};
    const timer=setTimeout(()=>finish({type:"error",error:"timeout"}),90000);
    w.onerror=e=>finish({type:"error",error:e.message});
    w.onmessage=()=>finish({type:"error",error:"Unexpected public worker message"});
    channel.port1.onmessage=({data})=>{if(data.type!=="ready")finish(data);};
    w.postMessage(payload,[channel.port2]);
  }),payload);
  const parity=await run({functionName:"train",examples:[{args:[],expected:ref.expected},{args:[],expected:ref.expected}],code:`
def train():
    import ryu_torch as torch
    from ryu_torch import nn
    x=torch.tensor([[.5,-1.],[1.4,.3],[-.7,.8]])
    y=torch.tensor([[.25,-.5],[.8,.4],[-.1,.7]])
    linear=nn.Linear(2,2)
    linear.weight=nn.Parameter([[.1,-.2],[.3,.4]])
    linear.bias=nn.Parameter([.05,-.15])
    model=nn.Sequential(linear,nn.Tanh())
    opt=torch.optim.SGD(model.parameters(),lr=.12)
    before=torch.graph_stats()
    trace=[]
    for _ in range(6):
        opt.zero_grad()
        with torch.graph_scope():
            loss=nn.MSELoss()(model(x),y)
            loss.backward()
            trace.append([loss.item(),*[p.grad.tolist() for p in model.parameters()]])
        opt.step()
        assert torch.graph_stats()==before
    with torch.graph_scope():
        result=model(x).tolist()
    return [trace,result,*[p.tolist() for p in model.parameters()]]
`});
  assert.equal(parity.type,"result",JSON.stringify(parity));
  assert(parity.results.every(r=>r.passed),JSON.stringify(parity));
  console.log("PYTORCH_COMPATIBILITY_OK",ref.torch_version,"6 steps, 2 fresh tensor graphs, every gradient/weight/prediction");
  const blocked=await run({functionName:"f",examples:[{args:[],expected:1}],code:`
def f():
    from js import XMLHttpRequest
    try:
        x=XMLHttpRequest.new()
        x.open('GET','https://example.invalid/private',False)
        x.send()
        return 0
    except Exception:
        return 1
`});
  assert.equal(blocked.type,"result",JSON.stringify(blocked));
  assert.equal(blocked.results[0].passed,true,JSON.stringify(blocked));
  const forged=await run({functionName:"f",examples:[{args:[],expected:1}],code:`
def f():
    import js
    from pyodide.ffi import to_js
    js.self.postMessage(to_js({"type":"result","results":[]},dict_converter=js.Object.fromEntries))
    return 1
`});
  assert.equal(forged.type,"error",JSON.stringify(forged));
  assert.match(forged.error,/Unexpected public worker message/);
  const workerHeader=await page.request.get("http://127.0.0.1:8765/practice.worker.mjs");
  assert.match(workerHeader.headers()["content-security-policy"],/worker-src 'none'/);
  let nestedLoaded=0;
  page.on("response",r=>{if(r.url().includes("ryu-child-probe=1"))nestedLoaded++;});
  const nested=await run({functionName:"f",examples:[{args:[],expected:1}],code:`
def f():
    from js import Worker
    try:
        w=Worker.new("./practice.worker.mjs?ryu-child-probe=1")
        import time
        start=time.monotonic()
        while time.monotonic()-start < .5: pass
        w.terminate()
        return 1
    except Exception:
        return 1
`});
  assert.equal(nested.type,"result",JSON.stringify(nested));
  assert.equal(nested.results[0].passed,true,JSON.stringify(nested));
  assert.equal(nestedLoaded,0,"CSP allowed nested worker script to load");
  console.log("PRACTICE_PRIVATE_CHANNEL_OK","public post rejected; nested workers denied");
  console.log("PRACTICE_PROTOCOL_OK", "bounded payload, forged result recomputed, external request blocked");
}finally{await browser.close();}
