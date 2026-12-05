import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {createEngine,selectWasm} from "../site/native.mjs";
const read = name => readFile(new URL("../site/"+name,import.meta.url));
const scalar = await read("ryu_web_core.wasm");
const simd = await read("ryu_web_core_simd.wasm");
assert.equal((await selectWasm(async()=>simd)).backend,"simd128");
assert.equal((await selectWasm(async name=>name.includes("simd")?new Uint8Array():scalar)).backend,"scalar");
for (const [kind,wasm] of [["scalar",scalar],["simd128",simd]]) {
  const w = await createEngine(wasm);
  const make = (r,d0,d1,req,data) => w.create(r,d0,d1,req,Float64Array.from(data));
  const values = id => {
    const dims=w.shape(id);
    const out=new Float64Array(dims.reduce((a,b)=>a*b,1));
    w.copy_values(id,out); return Array.from(out);
  };
  const grad = id => {const g=w.gradient(id);return g?values(g):null;};
  const x = make(1,3,1,true,[1,2,3]);
  const sq = w.binary(3,x,x), loss = w.unary(1,sq);
  assert.equal(w.item(loss),14); assert.deepEqual(values(loss),[14]);
  w.backward(loss);
  const first = w.gradient(x);
  assert.deepEqual(values(first),[2,4,6]); assert.equal(w.requires_grad(first),false);
  assert.equal(grad(sq),null);
  w.backward(loss);
  assert.deepEqual(grad(x),[4,8,12]);
  assert.deepEqual(values(first),[2,4,6]); // snapshot independent of accumulation
  const a = make(2,2,2,true,[1,2,3,4]), b = make(2,2,1,true,[2,-1]);
  const y = w.binary(4,a,b); assert.deepEqual(w.shape(y),[2,1]);
  assert.deepEqual(values(y),[0,2]);
  w.backward(w.unary(2,y)); assert.deepEqual(grad(a),[1,-0.5,1,-0.5]);
  assert.deepEqual(grad(b),[2,3]);
  assert.throws(()=>w.binary(4,x,x),/shape/);
  assert.throws(()=>w.backward(x),/shape/);
  assert.throws(()=>w.item(x),/one element/);
  assert.throws(()=>w.copy_values(999,new Float64Array(1)),/handle/);
  assert.throws(()=>w.copy_values(x,new Float64Array(2)),/length/);
  assert.throws(()=>w.create(1,3,1,false,new Float32Array(3)),/float64/);
  assert.throws(()=>make(1,1,1,false,[Infinity]),/non-finite/);
  assert.throws(()=>make(0,2,1,false,[1,2]),/shape/);
  // Borrowed view release happens on both success and failed validation.
  let releases=0;
  const proxy = data=>({getBuffer:()=>({data,c_contiguous:true,ndim:1,offset:0,
    nbytes:data.byteLength,readonly:false,release:()=>{releases++;}})});
  const source=new Float64Array([7,8,9]);
  const t=w.create(1,3,1,false,proxy(source));source[0]=42;
  assert.deepEqual(values(t),[7,8,9]);
  assert.throws(()=>w.copy_values(t,proxy(new Float64Array(2))),/buffer/);
  assert.equal(releases,2);
  // Exact binary-fraction fixtures cover all four-row/column tile tails,
  // transposed weight gradients and repeated accumulation in both builds.
  for(const [m,k,n] of [[1,3,1],[3,4,5],[4,4,4],[4,5,7],[5,7,4],[7,5,9],[8,9,8],[9,8,11],[16,5,32],[33,65,35],[32,64,32],[129,193,169]]){
    const token=w.begin_scope();
    const A=Array.from({length:m*k},(_,i)=>((i*7)%19-9)/8);
    const B=Array.from({length:k*n},(_,i)=>((i*11)%23-11)/4);
    const aa=make(2,m,k,true,A),bb=make(2,k,n,true,B);
    const cc=w.binary(4,aa,bb);
    const ref=Array.from({length:m*n},(_,i)=>{
      const r=Math.floor(i/n),c=i%n;let v=0;
      for(let p=0;p<k;p++)v+=A[r*k+p]*B[p*n+c];
      return v;
    });
    const dA=Array.from({length:m*k},(_,i)=>B.slice((i%k)*n,(i%k+1)*n).reduce((a,b)=>a+b,0));
    const dB=Array.from({length:k*n},(_,i)=>{
      let x=0;for(let r=0;r<m;r++)x+=A[r*k+Math.floor(i/n)];return x;
    });
    assert.deepEqual(values(cc),ref);
    const ll=w.unary(1,cc);
    w.backward(ll);w.backward(ll);
    assert.deepEqual(grad(aa),dA.map(x=>x*2));
    assert.deepEqual(grad(bb),dB.map(x=>x*2));
    w.end_scope(token);
  }
  // Nonbinary fractions and a pre-existing branch contribution exercise
  // exact reduction order for dA, even when both tiled and scalar tails run.
  for (const [m,k,n] of [[4,4,4],[5,9,7],[8,11,5],[33,65,35],[129,193,169]]){
    const token=w.begin_scope();
    const A=Array.from({length:m*k},(_,i)=>((i*7)%19-9)/7);
    const B=Array.from({length:k*n},(_,i)=>((i*11)%23-11)/13);
    const G=Array.from({length:m*n},(_,i)=>((i*13)%29-14)/11);
    const H=Array.from({length:m*k},(_,i)=>i%2?1e16:-1e16);
    const aa=make(2,m,k,true,A),bb=make(2,k,n,true,B);
    const gg=make(2,m,n,false,G),hh=make(2,m,k,false,H);
    const mat=w.binary(4,aa,bb);
    const ml=w.unary(1,w.binary(3,mat,gg));
    const branch=w.unary(1,w.binary(3,aa,hh));
    w.backward(w.binary(1,ml,branch));
    const da=A.map((_,i)=>{
      const r=Math.floor(i/k),c=i%k;let v=0;
      for(let p=0;p<n;p++)v+=G[r*n+p]*B[c*n+p];
      return H[i]+v;
    });
    const db=B.map((_,i)=>{
      const r=Math.floor(i/n),c=i%n;let v=0;
      for(let p=0;p<m;p++)v+=A[p*k+r]*G[p*n+c];
      return v;
    });
    assert.deepEqual(grad(aa),da);
    assert.deepEqual(grad(bb),db);
    w.end_scope(token);
  }
  const training=await createEngine(wasm);
  const weight=training.create(0,1,1,true,new Float64Array([3]));
  for(let i=0;i<1000;i++){
    const token=training.begin_scope();
    const loss=training.binary(3,weight,weight);
    training.backward(loss);
    assert.throws(()=>training.sgd_step(.1),/optimizer/);
    training.end_scope(token);
    assert.throws(()=>training.item(loss),/handle/);
    assert.equal(training.sgd_step(.1),1);
    assert.equal(training.live_nodes(),1);
    assert.equal(training.live_values(),1);
  }
  assert(Math.abs(training.item(weight))<1e-10);
  const outer=training.begin_scope(), inner=training.begin_scope();
  assert.throws(()=>training.end_scope(outer),/scope/);
  training.end_scope(inner);training.end_scope(outer);
  const compiled=await createEngine(wasm);
  const cw=compiled.create(0,1,1,true,new Float64Array([3]));
  const ct=compiled.begin_scope();
  const cl=compiled.binary(3,cw,cw);
  const final=compiled.fit(cl,1000,.1);
  assert(final<1e-20);
  assert.equal(compiled.item(cl),final);
  assert.equal(compiled.gradient(cw),0);
  assert.throws(()=>compiled.fit(cl,0,.1),/fit arguments/);
  compiled.end_scope(ct);
  assert.equal(compiled.live_nodes(),1);
  const rollback=await createEngine(wasm);
  const rw=rollback.create(0,1,1,true,new Float64Array([1]));
  const rt=rollback.begin_scope();
  const rl=rollback.binary(3,rw,rw);
  assert.throws(()=>rollback.fit(rl,3,1e150),/non-finite/);
  assert.equal(rollback.item(rw),1);
  assert.equal(rollback.item(rl),1);
  rollback.end_scope(rt);
  // Compare fused and explicit graphs (including both operand gradients).
  for (const code of [5,6]) {
    const fixture=async fused=>{
      const f=await createEngine(wasm);
      const a=f.create(1,5,1,true,Float64Array.from([-9,-1,0,.123,8]));
      const b=f.create(1,5,1,true,Float64Array.from([.2,.3,.4,-.1,.7]));
      let loss;
      if (fused) loss=f.binary(code,a,b);
      else {
        const pred=code===6?f.unary(4,a):a;
        const d=f.binary(2,pred,b);
        loss=f.unary(2,f.binary(3,d,d));
      }
      f.backward(loss);
      const get=id=>{const v=new Float64Array(5);f.copy_values(f.gradient(id),v);return [...v];};
      return {loss:f.item(loss),a:get(a),b:get(b)};
    };
    assert.deepEqual(await fixture(true),await fixture(false));
  }
  // Exercise the transaction ABI directly: no intermediate updates visible,
  // no mutation allowed, abort/unlock and later failure rollback.
  const {instance:{exports:raw}}=await WebAssembly.instantiate(wasm,{});
  const input=(v,req)=>{
    const ptr=raw.ryu_input(1);new Float64Array(raw.memory.buffer,ptr,1)[0]=v;
    return raw.ryu_create(0,1,1,req);
  };
  const p=input(1,1),scope=raw.ryu_begin_scope(),l=raw.ryu_binary(3,p,p);
  const item=id=>new Float64Array(raw.memory.buffer,raw.ryu_data(id),1)[0];
  assert.equal(raw.ryu_fit_begin(l,10,.1),1);
  assert.equal(raw.ryu_fit_advance(3),7);
  assert.equal(item(p),1);assert.equal(item(l),1);
  assert.equal(raw.ryu_input(1),0);assert.equal(raw.ryu_last_error(),11);
  assert.equal(raw.ryu_end_scope(scope),0);assert.equal(raw.ryu_last_error(),11);
  assert(Number.isNaN(raw.ryu_fit_finish()));assert.equal(raw.ryu_last_error(),10);
  assert.equal(raw.ryu_fit_abort(),1);
  assert.equal(item(p),1);
  assert.equal(raw.ryu_fit_begin(l,3,1e150),1);
  assert.equal(raw.ryu_fit_advance(1),2);
  assert.equal(raw.ryu_fit_advance(1),0);assert.equal(raw.ryu_last_error(),4);
  assert.equal(item(p),1);assert.equal(item(l),1);
  assert.equal(raw.ryu_fit_begin(l,10,.1),1);
  assert.equal(raw.ryu_fit_advance(8),2);
  assert.equal(raw.ryu_fit_advance(8),0);assert.equal(raw.ryu_last_error(),0);
  assert(raw.ryu_fit_finish()<.02);
  assert.equal(raw.ryu_end_scope(scope),1);
  const fresh = await createEngine(wasm); assert.throws(()=>fresh.item(x),/handle/);
  for (let i=0;i<256;i++) fresh.create(0,1,1,false,new Float64Array([1]));
  assert.throws(()=>fresh.create(0,1,1,false,new Float64Array([1])),/budget/);
  console.log("WASM_ABI_OK",kind,"binary transfer, forward, backward, snapshots, shape, odd-sized and packed matrix forward/gradients and exact fan-out, scoped+compiled training 1000 steps, transactional rollback, limits, fresh instance");
}
