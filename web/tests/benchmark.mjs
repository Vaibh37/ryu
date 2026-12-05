import assert from "node:assert/strict";
import {readFile,writeFile} from "node:fs/promises";
import {chromium} from "playwright";
import os from "node:os";

const listCases = ["mse", "matmul", "sigmoid_backward"];
const cases = [...listCases, ...listCases.map(c=>c+"_ndarray")];
const engines = ["numpy", "ryu"];
const origin = "http://127.0.0.1:8765";
const program = await readFile(new URL("./benchmark.py",import.meta.url),"utf8");
const browser = await chromium.launch({headless:true});
const report = {environment:{browser:browser.version(), platform:os.platform(),
  arch:os.arch(), cpu:os.cpus()[0]?.model, logicalCpus:os.cpus().length},
  methodology:{warmupPerWorker:3,samplesPerWorker:15,rounds:3,
    startupPerEngine:5, precision:"float64", baseline:"Pyodide/NumPy; analytical gradient, not NumPy autograd",
    timing:"local static HTTP, new Chromium context per cold startup; kernel excludes input/output marshaling; total includes matching list or ndarray input/output; validation excluded"},
  startup:{numpy:[],ryu:[]}, cases:Object.fromEntries(cases.map(c=>[c,{numpy:[],ryu:[]}]))};
const stats = xs => {
  assert(xs.length > 0 && xs.every(x=>Number.isFinite(x)&&x>=0));
  const s = [...xs].sort((a,b)=>a-b);
  return {n:s.length,min:s[0],p50:s[Math.floor(s.length/2)],p95:s[Math.ceil(s.length*.95)-1],max:s.at(-1)};
};
async function execute(page, engine, code) {
  return page.evaluate(async ({engine, code}) => {
    const start = performance.now();
    let readyMs;
    if (engine === "ryu") {
      const {runCode}=await import("./runner.mjs");
      const res = await runCode(code,{startupMs:90_000,executionMs:60_000,onReady:()=>{readyMs=performance.now()-start;}}).promise;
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
  await page.goto(origin,{waitUntil:"load"});
  return {ctx,page};
}
try {
  // Alternate ordering to mitigate machine load and cache-order bias.
  for(let i=0;i<5;i++) {
    for(const engine of i%2 ? [...engines].reverse() : engines) {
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
  const {ctx,page}=await newPage();
  try{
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
    }
  }finally{await ctx.close();}
  report.summary = {startup:Object.fromEntries(engines.map(e=>[e,stats(report.startup[e].map(x=>x.ready_ms))])),
    cases:Object.fromEntries(cases.map(c=>[c,Object.fromEntries(engines.map(e=>[e,Object.fromEntries(
      ["kernel_ms","total_ms","input_ms","output_ms"].map(k=>[k,stats(report.cases[c][e].map(x=>x[k]))]))]))]))};
  console.log("BENCHMARK_SUMMARY "+JSON.stringify(report.summary));
  await writeFile(new URL("../benchmark-results.json",import.meta.url),JSON.stringify(report,null,2)+"\n");
  console.log("BENCHMARK_OK: validated all "+(cases.length*2*45)+" measured workload samples; 10 cold starts");
}finally{await browser.close();}
