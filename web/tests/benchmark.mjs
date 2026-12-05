import assert from "node:assert/strict";
import {readFile,writeFile} from "node:fs/promises";
import {chromium} from "playwright";
import os from "node:os";

const listCases = ["mse", "matmul", "sigmoid_backward"];
const cases = [...listCases, ...listCases.map(c=>c+"_ndarray"),"matmul_backward_ndarray","matmul_256_ndarray","matmul_backward_256_ndarray","mse_fused_ndarray","sigmoid_backward_fused_ndarray"];
const engines = ["numpy", "ryu"];
const startupEngines = [...engines,"light"];
const trainEngines = ["numpy","ryu","compiled","chunked","fused","fused_chunked","auto"];
const models=["xor","dense","deep"];
const origin = "http://127.0.0.1:8765";
const program = await readFile(new URL("./benchmark.py",import.meta.url),"utf8");
const trainingProgram = await readFile(new URL("./training.py",import.meta.url),"utf8");
const browser = await chromium.launch({headless:true});
const report = {environment:{browser:browser.version(), platform:os.platform(),
  arch:os.arch(), cpu:os.cpus()[0]?.model, logicalCpus:os.cpus().length},
  methodology:{warmupPerWorker:3,samplesPerWorker:15,rounds:3,
    startupPerEngine:5, precision:"float64", baseline:"Pyodide/NumPy; analytical gradient, not NumPy autograd",
    timing:"local static HTTP, new Chromium context per cold startup; kernel excludes input/output marshaling; total includes matching list or ndarray input/output; validation excluded"},
  startup:{numpy:[],ryu:[],light:[]}, prepared:{full:[],light:[]}, training:Object.fromEntries(models.map(m=>[m,Object.fromEntries(trainEngines.map(e=>[e,[]]))])), cases:Object.fromEntries(cases.map(c=>[c,{numpy:[],ryu:[]}]))};
const stats = xs => {
  assert(xs.length > 0 && xs.every(x=>Number.isFinite(x)&&x>=0));
  const s = [...xs].sort((a,b)=>a-b);
  return {n:s.length,min:s[0],p50:s[Math.floor(s.length/2)],p95:s[Math.ceil(s.length*.95)-1],max:s.at(-1)};
};
async function execute(page, engine, code) {
  return page.evaluate(async ({engine, code}) => {
    const start = performance.now();
    let readyMs;
    if (engine !== "numpy") {
      const {runCode}=await import("./runner.mjs");
      const res = await runCode(code,{profile:engine==="light"?"light":"full",startupMs:90_000,executionMs:60_000,onReady:()=>{readyMs=performance.now()-start;}}).promise;
      return {...res,readyMs,wallMs:performance.now()-start};
    }
    const w = new Worker("./bench-baseline-worker.mjs",{type:"module"});
    return new Promise(resolve=>{
      let initMs, timer;
      const finish = data=>{clearTimeout(timer);w.terminate();resolve({...data,initMs,readyMs,wallMs:performance.now()-start});};
      timer=setTimeout(()=>finish({ok:false,error:"startup timeout"}),90000);
      w.onerror=e=>finish({ok:false,error:e.message});
      w.onmessage=({data})=>{
        if(data.type==="ready"){
          initMs=data.initMs;readyMs=performance.now()-start;
          clearTimeout(timer);timer=setTimeout(()=>finish({ok:false,error:"execution timeout"}),60000);
        } else if(data.type==="result")finish(data);
      };
      w.postMessage({code});
    });
  },{engine,code});
}
async function newPage() {
  const ctx = await browser.newContext();
  const page = await ctx.newPage();
  await page.goto(origin+"/?cold=1",{waitUntil:"load"});
  return {ctx,page};
}
try {
  // Alternate ordering to mitigate machine load and cache-order bias.
  for(let i=0;i<5;i++) {
    for(const engine of i%2 ? [...startupEngines].reverse() : startupEngines) {
      const {ctx,page}=await newPage();
      try{
        const res=await execute(page,engine,"print('BOOT_OK')");
        assert.equal(res.ok,true,JSON.stringify(res));
        assert.match(res.output,/BOOT_OK/);
        assert(Number.isFinite(res.readyMs));
        report.startup[engine].push({ready_ms:res.readyMs,init_ms:res.initMs,wall_ms:res.wallMs});
        console.log("BENCH_BOOT",engine,i+1,JSON.stringify(report.startup[engine].at(-1)));
      }finally{await ctx.close();}
    }
  }
  // A separate prewarm measurement: full initialization is still paid before
  // the click, never hidden or represented as a faster cold start.
  const {ctx,page}=await newPage();
  try{
    for(let i=0;i<5;i++)for(const profile of i%2?["light","full"]:["full","light"]){
      const data=await page.evaluate(async(profile)=>{
        const {prepareRunner}=await import("./runner.mjs");
        const p=prepareRunner({startupMs:90000,idleMs:30000,profile});
        const until=performance.now()+90000;
        while(p.state==="preparing" && performance.now()<until)await new Promise(r=>setTimeout(r,20));
        if(p.state!=="ready")throw new Error("warm runtime failed");
        const start=performance.now();
        const r=await p.run("print('BOOT_OK')").promise;
        return {...r,click_to_result_ms:performance.now()-start};
      },profile);
      assert.equal(data.ok,true,JSON.stringify(data));
      assert.equal(data.prewarmed,true);
      assert.match(data.output,/BOOT_OK/);
      assert.equal(data.profile,profile);
      report.prepared[profile].push({ready_ms:data.waitMs,wall_ms:data.click_to_result_ms,init_ms:data.initMs,run_ms:data.runMs});
      console.log("BENCH_PREPARED",profile,i+1,JSON.stringify(report.prepared[profile].at(-1)));
    }
    for(let round=0;round<3;round++){
      for(const c of cases){
        for(const engine of round%2 ? [...engines].reverse() : engines){
          const res=await execute(page,engine,`ENGINE = ${JSON.stringify(engine)}\nCASE = ${JSON.stringify(c)}\n${program}`);
          assert.equal(res.ok,true,JSON.stringify(res));
          const line=res.output.split("\n").find(x=>x.startsWith("BENCH_PAYLOAD "));
          assert(line,res.output);
          const data=JSON.parse(line.slice("BENCH_PAYLOAD ".length));
          assert.equal(data.samples.length,15);
          report.numpyVersion=data.numpy_version;
          report.cases[c][engine].push(...data.samples);
          console.log("BENCH_ROUND",c,engine,round+1,JSON.stringify({kernel:stats(data.samples.map(s=>s.kernel_ms)),total:stats(data.samples.map(s=>s.total_ms))}));
        }
      }
      for(const model of models){
        for(const engine of round%2 ? [...trainEngines].reverse() : trainEngines){
          const res=await execute(page,engine,`ENGINE = ${JSON.stringify(engine)}\nMODEL = ${JSON.stringify(model)}\n${trainingProgram}`);
          assert.equal(res.ok,true,JSON.stringify(res));
          const line=res.output.split("\n").find(x=>x.startsWith("TRAIN_PAYLOAD "));
          assert(line,res.output);
          const data=JSON.parse(line.slice("TRAIN_PAYLOAD ".length));
          assert.equal(data.epochs,{xor:1000,dense:200,deep:80}[model]);
          assert(data.loss<data.initial_loss);
          assert(data.max_parameter_error<1e-8 && data.max_prediction_error<1e-8);
          report.training[model][engine].push(data);
          console.log("BENCH_TRAIN",model,engine,round+1,JSON.stringify(data));
        }
      }
    }
    for(const model of models){
      const ref=report.training[model].numpy[0];
      for(const engine of trainEngines){
        for(const result of report.training[model][engine]){
          assert(Math.abs(result.loss-ref.loss)<1e-10);
          assert(result.predictions.every((v,i)=>Math.abs(v-ref.predictions[i])<1e-9));
        }
      }
    }
  }finally{await ctx.close();}
  report.summary = {startup:Object.fromEntries(startupEngines.map(e=>[e,stats(report.startup[e].map(x=>x.ready_ms))])),
    prepared:Object.fromEntries(["full","light"].map(p=>[p,{ready_ms:stats(report.prepared[p].map(x=>x.ready_ms)),wall_ms:stats(report.prepared[p].map(x=>x.wall_ms)),init_ms:stats(report.prepared[p].map(x=>x.init_ms))}])),
    training:Object.fromEntries(models.map(m=>[m,Object.fromEntries(trainEngines.map(e=>[e,{elapsed_ms:stats(report.training[m][e].map(x=>x.elapsed_ms)),loss:report.training[m][e][0].loss,graph:report.training[m][e][0].graph,max_parameter_error:Math.max(...report.training[m][e].map(x=>x.max_parameter_error))}]))])),
    cases:Object.fromEntries(cases.map(c=>[c,Object.fromEntries(engines.map(e=>[e,Object.fromEntries(
      ["kernel_ms","total_ms","input_ms","output_ms"].map(k=>[k,stats(report.cases[c][e].map(x=>x[k]))]))]))]))};
  console.log("BENCHMARK_SUMMARY "+JSON.stringify(report.summary));
  await writeFile(new URL("../benchmark-results.json",import.meta.url),JSON.stringify(report,null,2)+"\n");
  console.log("BENCHMARK_OK: validated all "+(cases.length*2*45)+" measured workload samples; 15 cold starts, 10 prewarmed clicks, "+(3*trainEngines.length*1280)+" training epochs");
}finally{await browser.close();}
