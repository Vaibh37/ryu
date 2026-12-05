// Same-run A/B: previous streamed SIMD kernels vs new register-blocked SIMD.
// Both modules use identical compiler flags and graph API, only the kernels differ.
import assert from "node:assert/strict";
import {readFile,writeFile} from "node:fs/promises";
import {createEngine} from "../site/native.mjs";
const legacy = await readFile(new URL("../core/target/legacy/wasm32-unknown-unknown/release/ryu_web_core.wasm",import.meta.url));
const blocked = await readFile(new URL("../site/ryu_web_core_simd.wasm",import.meta.url));
const modules={legacy,blocked};
const results={};
const stats=xs=>{const s=[...xs].sort((a,b)=>a-b);return {n:s.length,p50:s[Math.floor(s.length/2)],p95:s[Math.ceil(s.length*.95)-1]};};
const fixture=(size,seed)=>Float64Array.from({length:size},(_,i)=>((i*seed)%127-63)/64);
const kernels={
  matmul128(w){
    const a=w.create(2,128,128,false,fixture(128*128,17));
    const b=w.create(2,128,128,false,fixture(128*128,31));
    return()=>{const t=w.begin_scope();const out=w.binary(4,a,b);
      w.end_scope(t);return out;};
  },
  matmul256(w){
    const a=w.create(2,256,256,false,fixture(256*256,17));
    const b=w.create(2,256,256,false,fixture(256*256,31));
    return()=>{const t=w.begin_scope();const out=w.binary(4,a,b);
      w.end_scope(t);return out;};
  },
  gradient128(w){
    const a=fixture(128*128,17),b=fixture(128*128,31);
    return()=>{const t=w.begin_scope();
      const aa=w.create(2,128,128,true,a),bb=w.create(2,128,128,true,b);
      const m=w.binary(4,aa,bb), loss=w.unary(1,m);
      w.backward(loss);w.end_scope(t);};
  },
};
for(const [name,build] of Object.entries(kernels)){
  const samples={legacy:[],blocked:[]};
  for(let round=0;round<3;round++){
    for(const kind of round%2?["blocked","legacy"]:["legacy","blocked"]){
      const w=await createEngine(modules[kind]),run=build(w);
      for(let i=0;i<5;i++)run();
      for(let i=0;i<15;i++){const t=performance.now();run();samples[kind].push(performance.now()-t);}
    }
  }
  results[name]={samples,summary:Object.fromEntries(Object.entries(samples).map(([k,x])=>[k,stats(x)]))};
}
// Identical full training graphs from the direct ABI to isolate kernel changes
// from Python/JS overhead. Fixture creation and parity checks are not timed.
const dense={legacy:[],blocked:[]};
let reference;
for(let round=0;round<3;round++){
  for(const kind of round%2?["blocked","legacy"]:["legacy","blocked"]){
    for(let rep=0;rep<3;rep++){
      const w=await createEngine(modules[kind]);
      const x=w.create(2,128,16,false,fixture(128*16,17));
      const target=w.create(2,128,4,false,fixture(128*4,31));
      const W=w.create(2,16,32,true,Float64Array.from(fixture(16*32,13),x=>x*.15));
      const b=w.create(1,32,1,true,new Float64Array(32));
      const V=w.create(2,32,4,true,Float64Array.from(fixture(32*4,7),x=>x*.15));
      const c=w.create(1,4,1,true,new Float64Array(4));
      const start=performance.now(),token=w.begin_scope();
      const hidden=w.unary(3,w.binary(1,w.binary(4,x,W),b));
      const output=w.binary(1,w.binary(4,hidden,V),c);
      const err=w.binary(2,output,target);
      const loss=w.unary(2,w.binary(3,err,err));
      const initial=w.item(loss),final=w.fit(loss,200,.03);
      w.end_scope(token);
      const elapsed=performance.now()-start;
      assert(final<initial);
      assert.equal(w.live_nodes(),6);
      const params=[W,b,V,c].flatMap(id=>{
        const value=new Float64Array(w.shape(id).reduce((a,b)=>a*b,1));
        w.copy_values(id,value);return [...value];
      });
      if(!reference)reference={final,params};
      assert(Math.abs(reference.final-final)<1e-10);
      assert(params.every((v,i)=>Math.abs(v-reference.params[i])<1e-10));
      dense[kind].push(elapsed);
    }
  }
}
results.dense200={samples:dense,summary:Object.fromEntries(Object.entries(dense).map(([k,x])=>[k,stats(x)]))};
console.log("MATRIX_CONTROL "+JSON.stringify(Object.fromEntries(Object.entries(results).map(([k,v])=>[k,v.summary]))));
await writeFile(new URL("../matrix-control-results.json",import.meta.url),JSON.stringify(results,null,2)+"\n");
