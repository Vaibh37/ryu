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
  const fresh = await createEngine(wasm); assert.throws(()=>fresh.item(x),/handle/);
  for (let i=0;i<256;i++) fresh.create(0,1,1,false,new Float64Array([1]));
  assert.throws(()=>fresh.create(0,1,1,false,new Float64Array([1])),/budget/);
  console.log("WASM_ABI_OK",kind,"binary transfer, forward, backward, snapshots, shape, scoped training 1000 steps, limits, fresh instance");
}
