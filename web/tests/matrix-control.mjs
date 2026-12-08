// Same-run A/B of unpacked/unfused 0.4 kernels vs the new packed/fused path.
// Same compiler flags, ABI and scratch lifetime in both builds. All timings
// are direct WASM, not Python.
import assert from "node:assert/strict";
import {readFile,writeFile} from "node:fs/promises";
import {createEngine} from "../site/native.mjs";
const previous=await readFile(new URL("../core/target/previous/wasm32-unknown-unknown/release/ryu_web_core.wasm",import.meta.url));
const optimized=await readFile(new URL("../site/ryu_web_core_simd.wasm",import.meta.url));
const modules={previous,optimized};
const order=round=>round%2?["optimized","previous"]:["previous","optimized"];
const results={};
const stats=xs=>{const s=[...xs].sort((a,b)=>a-b);return {n:s.length,p50:s[Math.floor(s.length/2)],p95:s[Math.ceil(s.length*.95)-1]};};
const fixture=(size,seed)=>Float64Array.from({length:size},(_,i)=>((i*seed)%127-63)/64);
const make=(w,m,n,req,seed)=>w.create(2,m,n,req,fixture(m*n,seed));
const read=(w,id)=>{
  const value=new Float64Array(w.shape(id).reduce((a,b)=>a*b,1));
  w.copy_values(id,value);return [...value];
};
function forward(n){return w=>{
  const a=make(w,n,n,false,17),b=make(w,n,n,false,31);
  return()=>{const t=w.begin_scope();w.binary(4,a,b);w.end_scope(t);};
};}
function gradient(n){return w=>{
  const a=fixture(n*n,17),b=fixture(n*n,31);
  return()=>{const t=w.begin_scope();
    const aa=w.create(2,n,n,true,a),bb=w.create(2,n,n,true,b);
    const m=w.binary(4,aa,bb),loss=w.unary(1,m);
    w.backward(loss);w.end_scope(t);};
};}
const kernels={
  matmul128:forward(128),matmul256:forward(256),
  gradient128:gradient(128),gradient256:gradient(256),
  rectangular(w){
    const a=make(w,129,193,false,17),b=make(w,193,169,false,31);
    return()=>{const t=w.begin_scope();w.binary(4,a,b);w.end_scope(t);};
  },

  broadcast_backward(w){
    const x=fixture(256*64,17),y=fixture(64,31);
    return()=>{const t=w.begin_scope();
      const a=w.create(2,256,64,true,x),b=w.create(1,64,1,true,y);
      const d=w.binary(3,a,b),s=w.unary(4,d);
      const loss=w.unary(2,w.binary(3,s,s));
      w.backward(loss);w.end_scope(t);};
  },
};
for(const [name,build] of Object.entries(kernels)){
  const samples={previous:[],optimized:[]};
  for(let round=0;round<3;round++){
    for(const kind of order(round)){
      const w=await createEngine(modules[kind]),run=build(w);
      for(let i=0;i<5;i++)run();
      for(let i=0;i<15;i++){const t=performance.now();run();samples[kind].push(performance.now()-t);}
    }
  }
  results[name]={samples,summary:Object.fromEntries(Object.entries(samples).map(([k,x])=>[k,stats(x)]))};
}
function training(w,rows,widths,steps,projection=false){
  const x=make(w,rows,widths[0],false,17);
  const target=make(w,rows,widths.at(-1),false,31);
  const params=[];
  for(let i=0;i<widths.length-1;i++){
    const [k,n]=widths.slice(i,i+2);
    const vals=Float64Array.from(fixture(k*n,13+i*2),x=>x*.15);
    params.push(w.create(2,k,n,true,vals),w.create(1,n,1,true,new Float64Array(n)));
  }
  let proj;
  if(projection)proj=make(w,widths[0],widths[0],false,19);
  const nLeaves=w.live_nodes(),nValues=w.live_values();
  const start=performance.now(),token=w.begin_scope();
  let hidden=projection?w.binary(4,x,proj):x;
  for(let i=0;i<params.length;i+=2){
    hidden=w.binary(1,w.binary(4,hidden,params[i]),params[i+1]);
    if(i<params.length-2)hidden=w.unary(3,hidden);
  }
  const err=w.binary(2,hidden,target);
  const loss=w.unary(2,w.binary(3,err,err));
  const initial=w.item(loss),final=w.fit(loss,steps,projection ? .001 : .03,0);
  w.end_scope(token);
  const elapsed=performance.now()-start;
  assert(final<initial,JSON.stringify({initial,final,widths}));
  assert.equal(w.live_nodes(),nLeaves);
  assert.equal(w.live_values(),nValues);
  return {elapsed,final,params:params.flatMap(id=>read(w,id))};
}
const models={
  dense200:[128,[16,32,4],200,false],
  deep80:[256,[32,64,32,8],80,false],
  fixed_projection100:[128,[64,4],100,true],
};
for(const [name,args] of Object.entries(models)){
  const samples={previous:[],optimized:[]};let reference;
  for(let round=0;round<3;round++){
    for(const kind of order(round)){
      for(let rep=0;rep<3;rep++){
        const current=training(await createEngine(modules[kind]),...args);
        if(!reference)reference=current;
        assert(Math.abs(reference.final-current.final)<1e-10);
        assert(current.params.every((v,i)=>Math.abs(v-reference.params[i])<1e-10));
        samples[kind].push(current.elapsed);
      }
    }
  }
  results[name]={samples,summary:Object.fromEntries(Object.entries(samples).map(([k,x])=>[k,stats(x)]))};
}
const regression={previous:[],optimized:[]};
let regressionRef;
for(let round=0;round<3;round++){
  for(const kind of order(round)){
    for(let rep=0;rep<3;rep++){
      const w=await createEngine(modules[kind]);
      const n=8192;
      const x=w.create(1,n,1,true,fixture(n,17)),target=w.create(1,n,1,false,fixture(n,31));
      const start=performance.now(),t=w.begin_scope();
      const d=w.binary(2,x,target),loss=w.unary(2,w.binary(3,d,d));
      const initial=w.item(loss),final=w.fit(loss,500,2.0,0);
      w.end_scope(t);
      const elapsed=performance.now()-start;
      assert(final<initial);
      const values=read(w,x);
      if(!regressionRef)regressionRef={final,values};
      assert.equal(final,regressionRef.final);
      assert.deepEqual(values,regressionRef.values);
      regression[kind].push(elapsed);
    }
  }
}
results.vector500={samples:regression,summary:Object.fromEntries(Object.entries(regression).map(([k,x])=>[k,stats(x)]))};
// Isolate just the new transparent MSE rewrite: same packed kernels,
// same root-square fusion, same fixtures and exact float64 results.
const preMse=await readFile(new URL("../core/target/pre-mse/wasm32-unknown-unknown/release/ryu_web_core.wasm",import.meta.url));
const fusionModels={...models,vector500:[8192,[],500,false]};
const autoMse={};
async function vectorFit(bytes){
  const w=await createEngine(bytes),n=8192;
  const x=w.create(1,n,1,true,fixture(n,17)),target=w.create(1,n,1,false,fixture(n,31));
  const start=performance.now(),t=w.begin_scope();
  const d=w.binary(2,x,target),sq=w.binary(3,d,d),loss=w.unary(2,sq);
  const final=w.fit(loss,500,2.,0);
  const elapsed=performance.now()-start;
  const weights=read(w,x),diff=read(w,d),square=read(w,sq),targets=read(w,target);
  assert.deepEqual(diff,weights.map((v,i)=>v-targets[i]));
  assert.deepEqual(square,diff.map(v=>v*v));
  w.end_scope(t);
  return {elapsed,final,params:weights};
}
for(const [name,args] of Object.entries(fusionModels)){
  const samples={previous:[],optimized:[]};let ref;
  for(let round=0;round<3;round++){
    for(const kind of order(round)){
      const bytes=kind==="previous"?preMse:optimized;
      for(let rep=0;rep<3;rep++){
        const result=name==="vector500"?await vectorFit(bytes):training(await createEngine(bytes),...args);
        if(!ref)ref=result;
        assert.equal(result.final,ref.final);
        assert.deepEqual(result.params,ref.params);
        samples[kind].push(result.elapsed);
      }
    }
  }
  autoMse[name]={samples,summary:Object.fromEntries(Object.entries(samples).map(([k,x])=>[k,stats(x)]))};
}
console.log("AUTO_MSE_CONTROL "+JSON.stringify(Object.fromEntries(Object.entries(autoMse).map(([k,v])=>[k,v.summary]))));
console.log("MATRIX_CONTROL "+JSON.stringify(Object.fromEntries(Object.entries(results).map(([k,v])=>[k,v.summary]))));
results.automatic_mse=autoMse;
await writeFile(new URL("../matrix-control-results.json",import.meta.url),JSON.stringify(results,null,2)+"\n");
