//! Bounded experimental f64 tensor graph for a browser-only teaching runtime.
//! No OS access, dependencies, native PyTorch or production security boundary.
use std::cell::RefCell;
mod plan;
mod loss;
#[cfg(not(feature="previous-gradients"))]
mod grad;
#[cfg(all(target_arch="wasm32",target_feature="simd128",not(feature="legacy-matrix")))]
mod simd;

const MAX_NODES: usize = 256;
const MAX_ELEMENTS: usize = 262_144;
const MAX_VALUES: usize = 1_048_576;
const MAX_MATMUL: usize = 16_777_216;
const MAX_SCOPES: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape { rank: u32, d0: usize, d1: usize }
impl Shape {
    fn new(rank: u32, d0: usize, d1: usize) -> Result<Self, Error> {
        let s = Self { rank, d0, d1 };
        match rank {
            0 if d0 == 1 && d1 == 1 => (),
            1 if d0 > 0 && d1 == 1 => (),
            2 if d0 > 0 && d1 > 0 => (),
            _ => return Err(Error::Shape),
        }
        if d0.checked_mul(d1).filter(|&n| n <= MAX_ELEMENTS).is_none() {
            return Err(Error::Limit);
        }
        Ok(s)
    }
    fn len(self) -> usize { self.d0 * self.d1 }
    fn scalar() -> Self { Self { rank: 0, d0: 1, d1: 1 } }
    fn broadcast(self, rhs: Self) -> Result<Self, Error> {
        if self == rhs { Ok(self) }
        else if self.rank == 0 { Ok(rhs) }
        else if rhs.rank == 0 { Ok(self) }
        else if self.rank == 2 && rhs.rank == 1 && self.d1 == rhs.d0 { Ok(self) }
        else if rhs.rank == 2 && self.rank == 1 && rhs.d1 == self.d0 { Ok(rhs) }
        else { Err(Error::Shape) }
    }
    #[cfg(feature="previous-gradients")]
    fn index(self, i: usize) -> usize {
        match self.rank { 0 => 0, 1 => if i < self.d0 { i } else { i % self.d0 }, _ => i }
    }
}

// Reusable matrix workspaces. Each allocation is bounded by a validated
// matrix shape (at most MAX_ELEMENTS elements), separate from live graph data.
#[derive(Default)]
struct MatrixScratch{
    #[cfg(all(target_arch="wasm32",target_feature="simd128",not(feature="legacy-matrix")))]
    panels:simd::Panels,
    #[cfg(all(target_arch="wasm32",target_feature="simd128",not(feature="legacy-matrix"),not(feature="previous-gradients")))]
    transpose:Vec<f64>,
}

impl MatrixScratch{
    // A compiled tape reserves any scratch needed before executing epochs.
    fn for_plan(_nodes:&[Node],_active:&[bool])->Self{
        #[cfg(all(target_arch="wasm32",target_feature="simd128",not(feature="legacy-matrix")))]
        let max_size=_nodes.iter().enumerate().filter_map(|(i,node)|{
            if _active[i]{
                if let Op::Matmul(a,b)=node.op{
                    let (lhs,rhs)=(&_nodes[a],&_nodes[b]);
                    if simd::packing_eligible(lhs.shape.d0,lhs.shape.d1,rhs.shape.d1){
                        return Some(lhs.data.len().max(rhs.data.len()).max(node.data.len()));
                    }
                }
            }
            None
        }).max().unwrap_or(0);
        #[cfg(all(target_arch="wasm32",target_feature="simd128",not(feature="legacy-matrix"),not(feature="previous-gradients")))]
        let max_transpose=_nodes.iter().enumerate().filter_map(|(i,node)|{
            if _active[i]{
                if let Op::Matmul(a,b)=node.op{
                    let (lhs,rhs)=(&_nodes[a],&_nodes[b]);
                    if lhs.requires_grad&&lhs.shape.d0>=4&&lhs.shape.d1>=4&&rhs.shape.d1>=4{
                        return Some(rhs.data.len());
                    }
                }
            }
            None
        }).max().unwrap_or(0);
        Self{
            #[cfg(all(target_arch="wasm32",target_feature="simd128",not(feature="legacy-matrix")))] panels:simd::Panels::with_capacity(max_size),
            #[cfg(all(target_arch="wasm32",target_feature="simd128",not(feature="legacy-matrix"),not(feature="previous-gradients")))]
            transpose:Vec::with_capacity(max_transpose),
        }
    }
}

// Four-row microtile: reuse each B row for four output rows. The inner
// contiguous operations can auto-vectorize on SIMD128; accumulation order
// within each output element remains unchanged.
fn transpose_into(data:&[f64],out:&mut[f64],rows:usize,cols:usize){
    for (r,row) in data.chunks_exact(cols).enumerate(){
        for (c,&v) in row.iter().enumerate(){out[c*rows+r]=v;}
    }
}
fn transpose_grad(g:&[f64],dst:&mut[f64],rows:usize,cols:usize){
    for (r,row) in dst.chunks_exact_mut(cols).enumerate(){
        for (c,v) in row.iter_mut().enumerate(){*v+=g[c*rows+r];}
    }
}

fn matmul_into(a:&[f64],b:&[f64],out:&mut [f64],m:usize,k:usize,n:usize,_scratch:&mut MatrixScratch) {
    out.fill(0.);
    #[cfg(all(target_arch="wasm32",target_feature="simd128",not(feature="legacy-matrix")))]
    if m>=4 && k>=4 && n>=4{
        simd::accumulate::<false>(a,b,out,m,k,n,false,&mut _scratch.panels);
        return;
    }
    let tiled=(m/4)*4;
    for (arows,crows) in a[..tiled*k].chunks_exact(4*k).zip(out[..tiled*n].chunks_exact_mut(4*n)){
        let (c0,rest)=crows.split_at_mut(n);
        let (c1,rest)=rest.split_at_mut(n);
        let (c2,c3)=rest.split_at_mut(n);
        for (j,brow) in b.chunks_exact(n).enumerate(){
            let (x0,x1,x2,x3)=(arows[j],arows[k+j],arows[2*k+j],arows[3*k+j]);
            for ((((v0,v1),v2),v3),&y) in c0.iter_mut().zip(&mut *c1).zip(&mut *c2).zip(&mut *c3).zip(brow) {
                *v0+=x0*y;*v1+=x1*y;*v2+=x2*y;*v3+=x3*y;
            }
        }
    }
    for (arow,crow) in a[tiled*k..].chunks_exact(k).zip(out[tiled*n..].chunks_exact_mut(n)){
        for (&x,brow) in arow.iter().zip(b.chunks_exact(n)){
            for (v,&y) in crow.iter_mut().zip(brow){*v+=x*y;}
        }
    }
}

// dB=A^T*dC, accumulating onto an existing adjoint. The SIMD path reads
// A with a logical transpose, avoiding a materialized transpose or copies.
fn matmul_grad_b(a:&[f64],g:&[f64],db:&mut[f64],_m:usize,k:usize,n:usize,_scratch:&mut MatrixScratch){
    #[cfg(all(target_arch="wasm32",target_feature="simd128",not(feature="legacy-matrix")))]
    if k>=4 && _m>=4 && n>=4{
        simd::accumulate::<false>(a,g,db,k,_m,n,true,&mut _scratch.panels);
        return;
    }
    for (arow,grow) in a.chunks_exact(k).zip(g.chunks_exact(n)){
        for (&x,dbrow) in arow.iter().zip(db.chunks_exact_mut(n)){
            for (d,&v) in dbrow.iter_mut().zip(grow){*d+=x*v;}
        }
    }
}

// dA=dC*B^T. Pack the transposed weights into caller-owned reusable scratch.
// Compute each dot from zero, then add once to the existing adjoint, just as
// the scalar implementation does (observable for shared graph branches).
fn matmul_grad_a(b:&[f64],g:&[f64],da:&mut[f64],_m:usize,k:usize,n:usize,_scratch:&mut MatrixScratch){
    #[cfg(all(target_arch="wasm32",target_feature="simd128",not(feature="legacy-matrix"),not(feature="previous-gradients")))]
    if _m>=4 && k>=4 && n>=4{
        _scratch.transpose.resize(k*n,0.);
        // Small blocks keep both source and destination reasonably local.
        for i in (0..k).step_by(16){
            for j in (0..n).step_by(16){
                for r in i..(i+16).min(k){
                    for c in j..(j+16).min(n){
                        _scratch.transpose[c*k+r]=b[r*n+c];
                    }
                }
            }
        }
        simd::accumulate::<true>(g,&_scratch.transpose,da,_m,n,k,false,&mut _scratch.panels);
        return;
    }
    for (grow,darow) in g.chunks_exact(n).zip(da.chunks_exact_mut(k)){
        for (brow,dx) in b.chunks_exact(n).zip(darow){
            *dx+=grow.iter().zip(brow).map(|(&v,&y)|v*y).sum::<f64>();
        }
    }
}


#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Error { Handle = 1, Shape = 2, Limit = 3, NonFinite = 4, NoGrad = 5, Opcode = 6, Input = 7, Scope = 8, Optimizer = 9, Plan = 10, Busy = 11 }
#[derive(Clone, Copy, Debug)]
enum Op { Leaf, Add(usize,usize), Sub(usize,usize), Mul(usize,usize), Matmul(usize,usize), Mse(usize,usize), SigmoidMse(usize,usize), Sum(usize), Mean(usize), Relu(usize), Sigmoid(usize), Transpose(usize), Tanh(usize) }
#[derive(Clone)]
struct Node { handle: u32, shape: Shape, data: Vec<f64>, requires_grad: bool, op: Op, grad: Option<Vec<f64>> }
#[derive(Default)]
struct Engine {
    nodes: Vec<Node>, values: usize, input: Vec<f64>,
    matrix_scratch:MatrixScratch,
    active_fit:Option<plan::FitSession>,
    // Handles are monotonic across tape reclamation, never reused after scope exit.
    next_handle: u32, next_scope: u32, scopes: Vec<(u32,usize)>,
}
impl Engine {
    fn idle(&self)->Result<(),Error>{if self.active_fit.is_some(){Err(Error::Busy)}else{Ok(())}}
    fn get(&self, id: usize) -> Result<&Node, Error> { self.nodes.get(id).ok_or(Error::Handle) }
    fn resolve(&self, handle: u32) -> Result<usize, Error> {
        let guess = handle.wrapping_sub(1) as usize;
        if self.nodes.get(guess).is_some_and(|n| n.handle == handle) { return Ok(guess); }
        self.nodes.binary_search_by_key(&handle, |n| n.handle).map_err(|_| Error::Handle)
    }
    fn by_handle(&self, handle: u32) -> Result<&Node, Error> { self.get(self.resolve(handle)?) }
    fn append(&mut self, shape: Shape, data: Vec<f64>, requires_grad: bool, op: Op) -> Result<usize, Error> {
        self.idle()?;
        self.reserve(shape.len())?;
        if data.len() != shape.len() { return Err(Error::Shape); }
        if !data.iter().all(|x| x.is_finite()) { return Err(Error::NonFinite); }
        let id = self.nodes.len();
        let handle = self.next_handle.checked_add(1).filter(|&h| h <= i32::MAX as u32).ok_or(Error::Limit)?;
        self.next_handle = handle;
        self.values += data.len();
        self.nodes.push(Node { handle, shape, data, requires_grad, op, grad: None });
        Ok(id)
    }
    fn reserve(&self, n: usize) -> Result<(), Error> {
        if self.nodes.len() >= MAX_NODES || n > MAX_ELEMENTS || self.values.checked_add(n).filter(|&v| v <= MAX_VALUES).is_none() {
            Err(Error::Limit)
        } else { Ok(()) }
    }
    fn leaf(&mut self, shape: Shape, data: Vec<f64>, req: bool) -> Result<usize, Error> { self.append(shape, data, req, Op::Leaf) }
    fn binary(&mut self, code: u32, a: usize, b: usize) -> Result<usize, Error> {
        self.idle()?;
        let lhs = self.nodes.get(a).ok_or(Error::Handle)?;
        let rhs = self.nodes.get(b).ok_or(Error::Handle)?;
        let req = lhs.requires_grad || rhs.requires_grad;
        if code == 5 || code == 6 {
            if lhs.shape != rhs.shape {return Err(Error::Shape);}
            self.reserve(1)?;
            let (value,op)=if code==5{(loss::forward::<false>(lhs,rhs)?,Op::Mse(a,b))}
                else{(loss::forward::<true>(lhs,rhs)?,Op::SigmoidMse(a,b))};
            return self.append(Shape::scalar(),vec![value],req,op);
        }
        if code == 4 {
            if lhs.shape.rank != 2 || rhs.shape.rank != 2 || lhs.shape.d1 != rhs.shape.d0 { return Err(Error::Shape); }
            let (m,k,n) = (lhs.shape.d0, lhs.shape.d1, rhs.shape.d1);
            let shape = Shape::new(2,m,n)?;
            self.reserve(shape.len())?;
            if m.checked_mul(k).and_then(|x| x.checked_mul(n)).filter(|&x| x <= MAX_MATMUL).is_none() { return Err(Error::Limit); }
            let mut data = vec![0.; shape.len()];
            matmul_into(&lhs.data,&rhs.data,&mut data,m,k,n,&mut self.matrix_scratch);
            return self.append(shape,data,req,Op::Matmul(a,b));
        }
        let shape = lhs.shape.broadcast(rhs.shape)?;
        self.reserve(shape.len())?;
        let op = match code { 1 => Op::Add(a,b), 2 => Op::Sub(a,b), 3 => Op::Mul(a,b), _ => return Err(Error::Opcode) };
        // Keep the opcode and broadcasting branches outside the inner loop.
        // These same-shape/ scalar loops are friendly to auto-vectorization.
        fn map2<F: Fn(f64, f64) -> f64>(lhs: &Node, rhs: &Node, f: F) -> Vec<f64> {
            if lhs.shape == rhs.shape {
                lhs.data.iter().zip(&rhs.data).map(|(&x,&y)| f(x,y)).collect()
            } else if lhs.shape.rank == 0 {
                let x = lhs.data[0];
                rhs.data.iter().map(|&y| f(x,y)).collect()
            } else if rhs.shape.rank == 0 {
                let y = rhs.data[0];
                lhs.data.iter().map(|&x| f(x,y)).collect()
            } else if lhs.shape.rank == 2 {
                let mut out = Vec::with_capacity(lhs.data.len());
                for row in lhs.data.chunks_exact(lhs.shape.d1) {
                    out.extend(row.iter().zip(&rhs.data).map(|(&x,&y)| f(x,y)));
                }
                out
            } else {
                let mut out = Vec::with_capacity(rhs.data.len());
                for row in rhs.data.chunks_exact(rhs.shape.d1) {
                    out.extend(lhs.data.iter().zip(row).map(|(&x,&y)| f(x,y)));
                }
                out
            }
        }
        let data = match code {
            1 => map2(lhs,rhs,|x,y| x+y),
            2 => map2(lhs,rhs,|x,y| x-y),
            3 => map2(lhs,rhs,|x,y| x*y),
            _ => unreachable!(),
        };
        self.append(shape,data,req,op)
    }
    fn unary(&mut self, code: u32, a: usize) -> Result<usize, Error> {
        self.idle()?;
        let x = self.get(a)?;
        let req = x.requires_grad;
        let shape = if code == 1 || code == 2 { Shape::scalar() }
            else if code==5 {
                if x.shape.rank!=2{return Err(Error::Shape);}
                Shape::new(2,x.shape.d1,x.shape.d0)?
            } else { x.shape };
        self.reserve(shape.len())?;
        let (data,op) = match code {
            1 => (vec![x.data.iter().sum()],Op::Sum(a)),
            2 => (vec![x.data.iter().sum::<f64>() / x.data.len() as f64],Op::Mean(a)),
            3 => (x.data.iter().map(|v| v.max(0.)).collect(),Op::Relu(a)),
            4 => (x.data.iter().map(|&v| if v >= 0. { 1. / (1. + (-v).exp()) } else { let y = v.exp(); y / (1. + y) }).collect(),Op::Sigmoid(a)),
            5 => {let mut data=vec![0.;shape.len()];transpose_into(&x.data,&mut data,x.shape.d0,x.shape.d1);(data,Op::Transpose(a))},
            6 => (x.data.iter().map(|v|v.tanh()).collect(),Op::Tanh(a)),
            _ => return Err(Error::Opcode),
        };
        self.append(shape,data,req,op)
    }
    fn grad_tensor(&mut self, id: usize) -> Result<u32, Error> {
        self.idle()?;
        let node = self.get(id)?;
        let Some(g) = &node.grad else { return Ok(0); };
        let shape = node.shape;
        self.reserve(shape.len())?;
        // Snapshot directly inside Rust, not Rust -> Python -> Rust.
        let data = g.clone();
        self.leaf(shape, data, false).map(|i| self.nodes[i].handle)
    }
    fn begin_scope(&mut self) -> Result<u32, Error> {
        self.idle()?;
        if self.scopes.len() >= MAX_SCOPES { return Err(Error::Limit); }
        let token = self.next_scope.checked_add(1).filter(|&t| t <= i32::MAX as u32).ok_or(Error::Limit)?;
        self.next_scope = token;
        self.scopes.push((token,self.nodes.len()));
        Ok(token)
    }
    fn end_scope(&mut self, token: u32) -> Result<(), Error> {
        self.idle()?;
        let &(expected, mark) = self.scopes.last().ok_or(Error::Scope)?;
        if token != expected { return Err(Error::Scope); }
        for node in &self.nodes[mark..] { self.values -= node.data.len(); }
        self.nodes.truncate(mark);
        self.input.clear();
        self.scopes.pop();
        Ok(())
    }
    fn sgd_step(&mut self, lr: f64) -> Result<u32, Error> {
        self.idle()?;
        // Updating a leaf while a surviving op references its old value would
        // invalidate backward semantics. Require a fully reclaimed tape.
        if !self.scopes.is_empty() || self.nodes.iter().any(|n| !matches!(n.op, Op::Leaf)) {
            return Err(Error::Optimizer);
        }
        if !lr.is_finite() || lr <= 0. { return Err(Error::Input); }
        // Validate all parameters before mutating any, including overflow.
        for node in &self.nodes {
            if let Some(g) = &node.grad {
                if !node.data.iter().zip(g).all(|(&v,&d)| (v-lr*d).is_finite()) {
                    return Err(Error::NonFinite);
                }
            }
        }
        let mut updated = 0;
        for node in &mut self.nodes {
            if let Some(g) = node.grad.take() {
                for (v,d) in node.data.iter_mut().zip(g) { *v -= lr*d; }
                updated += 1;
            }
        }
        Ok(updated)
    }
    // The selected optimizer is deliberately restricted to persistent leaves.
    // Validate the complete handle set and arithmetic before mutating anything.
    fn selected_leaves(&self,handles:&[f64])->Result<Vec<usize>,Error>{
        self.idle()?;
        if !self.scopes.is_empty()||self.nodes.iter().any(|n|!matches!(n.op,Op::Leaf)){
            return Err(Error::Optimizer);
        }
        if handles.is_empty()||handles.len()>MAX_NODES{return Err(Error::Input);}
        let mut ids=Vec::with_capacity(handles.len());
        for &h in handles{
            if !h.is_finite()||h.fract()!=0.||h<1.||h>i32::MAX as f64{return Err(Error::Handle);}
            let id=self.resolve(h as u32)?;
            if !self.nodes[id].requires_grad||ids.contains(&id){return Err(Error::Optimizer);}
            ids.push(id);
        }
        Ok(ids)
    }
    fn selected_step(&mut self,handles:&[f64],lr:f64)->Result<u32,Error>{
        let ids=self.selected_leaves(handles)?;
        if !lr.is_finite()||lr<=0.{return Err(Error::Input);}
        for &id in &ids{
            let node=&self.nodes[id];
            if let Some(g)=&node.grad{
                if !node.data.iter().zip(g).all(|(&v,&d)|(v-lr*d).is_finite()){return Err(Error::NonFinite);}
            }
        }
        let mut updated=0;
        for id in ids{
            let node=&mut self.nodes[id];
            if let Some(g)=&node.grad{
                for (v,&d) in node.data.iter_mut().zip(g){*v-=lr*d;}
                updated+=1;
            }
        }
        // Unlike legacy sgd_step, retain gradients until explicit zero_grad.
        Ok(updated)
    }
    fn selected_zero(&mut self,handles:&[f64])->Result<u32,Error>{
        let ids=self.selected_leaves(handles)?;
        let n=ids.len() as u32;
        for id in ids{self.nodes[id].grad=None;}
        Ok(n)
    }
    fn backward(&mut self, root: usize) -> Result<(), Error> {
        self.idle()?;
        let output = self.get(root)?;
        if output.shape.rank != 0 { return Err(Error::Shape); }
        if !output.requires_grad { return Err(Error::NoGrad); }
        // Separate per-pass adjoints: multiple paths add correctly, and a failed
        // backward (overflow, worker cancellation) cannot partially update leaves.
        let mut adjoints: Vec<Option<Vec<f64>>> = (0..self.nodes.len()).map(|_| None).collect();
        adjoints[root] = Some(vec![1.]);
        #[cfg(feature="previous-gradients")]
        fn add(adj: &mut [Option<Vec<f64>>], nodes: &[Node], id: usize, index: usize, value: f64) {
            if nodes[id].requires_grad {
                let g = adj[id].get_or_insert_with(|| vec![0.; nodes[id].shape.len()]);
                g[index] += value;
            }
        }
        for id in (0..=root).rev() {
            let Some(g) = adjoints[id].take() else { continue; };
            if !g.iter().all(|x| x.is_finite()) { return Err(Error::NonFinite); }
            let node = &self.nodes[id];
            match node.op {
                Op::Leaf => { adjoints[id] = Some(g); }
                Op::Add(a,b) | Op::Sub(a,b) | Op::Mul(a,b) => {
                    let lhs = &self.nodes[a]; let rhs = &self.nodes[b];
                    #[cfg(feature="previous-gradients")]
                    for (i, &v) in g.iter().enumerate() {
                        let ia = lhs.shape.index(i); let ib = rhs.shape.index(i);
                        let (da,db) = match node.op {
                            Op::Add(..) => (v,v), Op::Sub(..) => (v,-v),
                            Op::Mul(..) => (v*rhs.data[ib], v*lhs.data[ia]), _ => unreachable!(),
                        };
                        add(&mut adjoints,&self.nodes,a,ia,da);
                        add(&mut adjoints,&self.nodes,b,ib,db);
                    }
                    #[cfg(not(feature="previous-gradients"))]
                    {
                        if lhs.requires_grad{
                            let da=adjoints[a].get_or_insert_with(||vec![0.;lhs.data.len()]);
                            if matches!(node.op,Op::Mul(..)){grad::multiply(da,lhs.shape,&g,rhs);}
                            else{grad::linear::<false>(da,lhs.shape,&g);}
                        }
                        if rhs.requires_grad{
                            let db=adjoints[b].get_or_insert_with(||vec![0.;rhs.data.len()]);
                            match node.op{
                                Op::Mul(..)=>grad::multiply(db,rhs.shape,&g,lhs),
                                Op::Sub(..)=>grad::linear::<true>(db,rhs.shape,&g),
                                _=>grad::linear::<false>(db,rhs.shape,&g),
                            }
                        }
                    }
                }
                Op::Mse(a,b)=>loss::backward::<false>(&self.nodes,&mut adjoints,a,b,g[0],true)?,
                Op::SigmoidMse(a,b)=>loss::backward::<true>(&self.nodes,&mut adjoints,a,b,g[0],true)?,
                Op::Matmul(a,b) => {
                    let lhs = &self.nodes[a]; let rhs = &self.nodes[b];
                    let (m,k,n) = (lhs.shape.d0,lhs.shape.d1,rhs.shape.d1);
                    // dA = dC * B^T; dB = A^T * dC. Build each adjoint
                    // once, skip unneeded operands, and walk contiguous rows.
                    if lhs.requires_grad {
                        let da = adjoints[a].get_or_insert_with(|| vec![0.; m*k]);
                        matmul_grad_a(&rhs.data,&g,da,m,k,n,&mut self.matrix_scratch);
                    }
                    if rhs.requires_grad {
                        let db = adjoints[b].get_or_insert_with(|| vec![0.; k*n]);
                        matmul_grad_b(&lhs.data,&g,db,m,k,n,&mut self.matrix_scratch);
                    }
                }
                Op::Sum(a) | Op::Mean(a) => {
                    let len = self.nodes[a].shape.len();
                    let v = if matches!(node.op,Op::Mean(..)) { g[0] / len as f64 } else { g[0] };
                    #[cfg(feature="previous-gradients")]
                    for i in 0..len { add(&mut adjoints,&self.nodes,a,i,v); }
                    #[cfg(not(feature="previous-gradients"))]
                    if self.nodes[a].requires_grad{
                        let da=adjoints[a].get_or_insert_with(||vec![0.;len]);
                        for d in da{*d+=v;}
                    }
                }
                Op::Transpose(a)=>{
                    let src=&self.nodes[a];
                    if src.requires_grad{
                        let da=adjoints[a].get_or_insert_with(||vec![0.;src.data.len()]);
                        transpose_grad(&g,da,src.shape.d0,src.shape.d1);
                    }
                }
                Op::Tanh(a)=>{
                    let src=&self.nodes[a];
                    if src.requires_grad{
                        let da=adjoints[a].get_or_insert_with(||vec![0.;src.data.len()]);
                        for ((d,&v),&y) in da.iter_mut().zip(&g).zip(&node.data){*d+=v*(1.-y*y);}
                    }
                }
                Op::Relu(a) | Op::Sigmoid(a) => {
                    #[cfg(feature="previous-gradients")]
                    for (i,&v) in g.iter().enumerate() {
                        let factor = if matches!(node.op,Op::Relu(..)) { if self.nodes[a].data[i] > 0. { 1. } else { 0. } }
                        else { node.data[i] * (1. - node.data[i]) };
                        add(&mut adjoints,&self.nodes,a,i,v*factor);
                    }
                    #[cfg(not(feature="previous-gradients"))]
                    if self.nodes[a].requires_grad{
                        let da=adjoints[a].get_or_insert_with(||vec![0.;self.nodes[a].data.len()]);
                        if matches!(node.op,Op::Relu(..)){
                            for ((d,&v),&x) in da.iter_mut().zip(&g).zip(&self.nodes[a].data){
                                *d+=v*if x>0.{1.}else{0.};
                            }
                        }else{
                            for ((d,&v),&y) in da.iter_mut().zip(&g).zip(&node.data){*d+=v*(y*(1.-y));}
                        }
                    }
                }
            }
        }
        for (id,g) in adjoints.iter().enumerate() {
            if let Some(g) = g {
                if !g.iter().enumerate().all(|(i,v)| (v+self.nodes[id].grad.as_ref().map_or(0.,|old|old[i])).is_finite()) { return Err(Error::NonFinite); }
            }
        }
        for (id,g) in adjoints.into_iter().enumerate() {
            if let Some(g) = g {
                match &mut self.nodes[id].grad {
                    Some(old) => old.iter_mut().zip(g).for_each(|(x,y)| *x += y),
                    slot @ None => *slot = Some(g),
                }
            }
        }
        Ok(())
    }
}

thread_local! { static ENGINE: RefCell<Engine> = RefCell::new(Engine::default()); static LAST_ERROR: std::cell::Cell<u32> = const { std::cell::Cell::new(0) }; }
fn result<T>(r: Result<T,Error>, fallback: T) -> T {
    match r { Ok(v) => { LAST_ERROR.with(|e| e.set(0)); v }, Err(err) => { LAST_ERROR.with(|e| e.set(err as u32)); fallback } }
}
#[no_mangle] pub extern "C" fn ryu_last_error() -> u32 { LAST_ERROR.with(|e| e.get()) }
#[no_mangle] pub extern "C" fn ryu_input(n: u32) -> usize {
    ENGINE.with(|e| {
        let mut e = e.borrow_mut();
        if let Err(err)=e.idle(){return result(Err(err),0);}
        let n = n as usize;
        if n == 0 { return result(Err(Error::Input),0); }
        if let Err(err) = e.reserve(n) { return result(Err(err),0); }
        e.input = vec![0.;n];
        result(Ok(e.input.as_mut_ptr() as usize),0)
    })
}
#[no_mangle] pub extern "C" fn ryu_create(rank:u32,d0:u32,d1:u32,req:u32) -> u32 {
    ENGINE.with(|e| {
        let mut e=e.borrow_mut();
        if let Err(err)=e.idle(){return result(Err(err),0);}
        let data=std::mem::take(&mut e.input);
        let r=Shape::new(rank,d0 as usize,d1 as usize).and_then(|s| e.leaf(s,data,req!=0)).map(|i| e.nodes[i].handle);
        result(r,0)
    })
}
#[no_mangle] pub extern "C" fn ryu_binary(code:u32,a:u32,b:u32) -> u32 {
    ENGINE.with(|e| {
        let mut e=e.borrow_mut();
        let r=e.resolve(a).and_then(|a| e.resolve(b).and_then(|b| e.binary(code,a,b))).map(|i| e.nodes[i].handle);
        result(r,0)
    })
}
#[no_mangle] pub extern "C" fn ryu_unary(code:u32,a:u32) -> u32 {
    ENGINE.with(|e| {
        let mut e=e.borrow_mut();
        let r=e.resolve(a).and_then(|a| e.unary(code,a)).map(|i|e.nodes[i].handle);
        result(r,0)
    })
}
#[no_mangle] pub extern "C" fn ryu_backward(a:u32) -> u32 {
    ENGINE.with(|e| {
        let mut e=e.borrow_mut();
        let r=e.resolve(a).and_then(|a|e.backward(a)).map(|()|1);
        result(r,0)
    })
}
#[no_mangle] pub extern "C" fn ryu_rank(a:u32) -> u32 { ENGINE.with(|e| result(e.borrow().by_handle(a).map(|n|n.shape.rank),u32::MAX)) }
#[no_mangle] pub extern "C" fn ryu_dim(a:u32,axis:u32) -> u32 {
    ENGINE.with(|e| result(e.borrow().by_handle(a).and_then(|n| match axis {0 if n.shape.rank>0 => Ok(n.shape.d0 as u32),1 if n.shape.rank==2 => Ok(n.shape.d1 as u32),_=>Err(Error::Shape)}),0))
}
#[no_mangle] pub extern "C" fn ryu_len(a:u32) -> u32 { ENGINE.with(|e| result(e.borrow().by_handle(a).map(|n|n.shape.len() as u32),0)) }
#[no_mangle] pub extern "C" fn ryu_data(a:u32) -> usize { ENGINE.with(|e| result(e.borrow().by_handle(a).map(|n|n.data.as_ptr() as usize),0)) }
#[no_mangle] pub extern "C" fn ryu_grad_tensor(a:u32) -> u32 {
    ENGINE.with(|e| {
        let mut e=e.borrow_mut(); let r=e.resolve(a).and_then(|a|e.grad_tensor(a)); result(r,0)
    })
}
#[no_mangle] pub extern "C" fn ryu_begin_scope() -> u32 { ENGINE.with(|e|result(e.borrow_mut().begin_scope(),0)) }
#[no_mangle] pub extern "C" fn ryu_end_scope(token:u32) -> u32 { ENGINE.with(|e|result(e.borrow_mut().end_scope(token).map(|()|1),0)) }
#[no_mangle] pub extern "C" fn ryu_sgd_step(lr:f64) -> u32 { ENGINE.with(|e|result(e.borrow_mut().sgd_step(lr),0)) }
#[no_mangle] pub extern "C" fn ryu_handle_input(n:u32)->usize{
    ENGINE.with(|e|{let mut e=e.borrow_mut();
        if let Err(err)=e.idle(){return result(Err(err),0);}
        if n==0||n as usize>MAX_NODES{return result(Err(Error::Input),0);}
        e.input=vec![0.;n as usize];result(Ok(e.input.as_mut_ptr() as usize),0)})
}
#[no_mangle] pub extern "C" fn ryu_selected_step(lr:f64)->u32{
    ENGINE.with(|e|{let mut e=e.borrow_mut();
        if let Err(err)=e.idle(){return result(Err(err),0);}
        let handles=std::mem::take(&mut e.input);result(e.selected_step(&handles,lr),0)})
}
#[no_mangle] pub extern "C" fn ryu_selected_zero()->u32{
    ENGINE.with(|e|{let mut e=e.borrow_mut();
        if let Err(err)=e.idle(){return result(Err(err),0);}
        let handles=std::mem::take(&mut e.input);result(e.selected_zero(&handles),0)})
}
#[no_mangle] pub extern "C" fn ryu_fit(root:u32,steps:u32,lr:f64) -> f64 {
    ENGINE.with(|e| {
        let mut e=e.borrow_mut();
        let r=e.resolve(root).and_then(|root|e.fit(root,steps,lr));
        result(r,f64::NAN)
    })
}
#[no_mangle] pub extern "C" fn ryu_fit_begin(root:u32,steps:u32,lr:f64)->u32{
    ENGINE.with(|e|{let mut e=e.borrow_mut();let r=e.resolve(root).and_then(|root|e.fit_begin(root,steps,lr));result(r.map(|()|1),0)})
}
#[no_mangle] pub extern "C" fn ryu_fit_advance(steps:u32)->u32{
    ENGINE.with(|e|result(e.borrow_mut().fit_advance(steps),0))
}
#[no_mangle] pub extern "C" fn ryu_fit_finish()->f64{
    ENGINE.with(|e|result(e.borrow_mut().fit_finish(),f64::NAN))
}
#[no_mangle] pub extern "C" fn ryu_fit_abort()->u32{
    ENGINE.with(|e|{e.borrow_mut().active_fit=None;result(Ok(1),0)})
}
#[no_mangle] pub extern "C" fn ryu_live_nodes() -> u32 { ENGINE.with(|e|result(Ok(e.borrow().nodes.len() as u32),0)) }
#[no_mangle] pub extern "C" fn ryu_live_values() -> u32 { ENGINE.with(|e|result(Ok(e.borrow().values as u32),0)) }
#[no_mangle] pub extern "C" fn ryu_requires_grad(a:u32) -> u32 { ENGINE.with(|e| result(e.borrow().by_handle(a).map(|n|u32::from(n.requires_grad)),0)) }

#[cfg(test)]
mod tests {
    use super::*;
    fn leaf(e:&mut Engine,rank:u32,d0:usize,d1:usize,data:&[f64],req:bool)->usize { e.leaf(Shape::new(rank,d0,d1).unwrap(),data.to_vec(),req).unwrap() }
    #[test] fn tiled_matrix_matches_scalar_reference_on_odd_shapes() {
        for m in [1,3,4,5,7,16] {
            for k in [1,3,8] {
                for n in [1,3,5,16] {
                    let a:Vec<_>=(0..m*k).map(|i| ((i*17%23) as f64-11.)/7.).collect();
                    let b:Vec<_>=(0..k*n).map(|i| ((i*11%19) as f64-9.)/5.).collect();
                    let mut c=vec![0.;m*n];matmul_into(&a,&b,&mut c,m,k,n,&mut MatrixScratch::default());
                    for i in 0..m {for j in 0..n {
                        let reference=(0..k).map(|p|a[i*k+p]*b[p*n+j]).sum::<f64>();
                        assert_eq!(c[i*n+j],reference);
                    }}
                }
            }
        }
    }
    #[test] fn shared_paths_and_accumulation() {
        let mut e=Engine::default(); let x=leaf(&mut e,1,3,1,&[1.,2.,3.],true);
        let y=e.binary(3,x,x).unwrap(); let z=e.unary(1,y).unwrap();
        e.backward(z).unwrap(); assert_eq!(e.nodes[x].grad.as_deref(),Some(&[2.,4.,6.][..]));
        assert!(e.nodes[y].grad.is_none());
        e.backward(z).unwrap(); assert_eq!(e.nodes[x].grad.as_deref(),Some(&[4.,8.,12.][..]));
    }
    #[test] fn matrix_and_scalar_broadcast() {
        let mut e=Engine::default(); let a=leaf(&mut e,2,2,2,&[1.,2.,3.,4.],true);
        let b=leaf(&mut e,2,2,1,&[2.,-1.],true);
        let bias=leaf(&mut e,0,1,1,&[3.],true);
        let y=e.binary(4,a,b).unwrap(); assert_eq!(e.nodes[y].data,[0.,2.]);
        let y=e.binary(1,y,bias).unwrap(); let loss=e.unary(2,y).unwrap(); e.backward(loss).unwrap();
        assert_eq!(e.nodes[a].grad.as_deref(),Some(&[1.,-0.5,1.,-0.5][..]));
        assert_eq!(e.nodes[b].grad.as_deref(),Some(&[2.,3.][..]));
        assert_eq!(e.nodes[bias].grad.as_deref(),Some(&[1.][..]));
    }
    #[test] fn activations_and_invalid_inputs() {
        let mut e=Engine::default(); let x=leaf(&mut e,1,3,1,&[-1.,0.,2.],true);
        let y=e.unary(3,x).unwrap(); let s=e.unary(1,y).unwrap(); e.backward(s).unwrap();
        assert_eq!(e.nodes[x].grad.as_deref(),Some(&[0.,0.,1.][..]));
        let y=e.unary(4,x).unwrap(); let s=e.unary(1,y).unwrap(); e.backward(s).unwrap();
        assert!((e.nodes[x].grad.as_ref().unwrap()[1]-0.25).abs() < 1e-10);
        assert_eq!(e.binary(4,x,x),Err(Error::Shape)); assert_eq!(e.backward(x),Err(Error::Shape));
        assert_eq!(e.leaf(Shape::scalar(),vec![f64::NAN],false),Err(Error::NonFinite));
        assert_eq!(Shape::new(2,usize::MAX,2),Err(Error::Limit));
    }
    #[test] fn bounded_graph_and_no_grad() {
        let mut e=Engine::default(); let x=leaf(&mut e,0,1,1,&[0.],false);
        assert_eq!(e.backward(x),Err(Error::NoGrad));
        for _ in 1..MAX_NODES { leaf(&mut e,0,1,1,&[1.],false); }
        assert_eq!(e.leaf(Shape::scalar(),vec![1.],false),Err(Error::Limit));
    }
    #[test] fn scoped_training_reclaims_and_does_not_reuse_handles() {
        let mut e=Engine::default();
        let x=leaf(&mut e,0,1,1,&[3.],true);
        let before=e.values;
        let start=e.nodes[x].handle;
        let mut stale=0;
        for _ in 0..1000 {
            let token=e.begin_scope().unwrap();
            let y=e.binary(3,x,x).unwrap();
            let new=e.nodes[y].handle;
            assert!(new>stale); stale=new;
            e.backward(y).unwrap();
            assert_eq!(e.sgd_step(0.1),Err(Error::Optimizer));
            e.end_scope(token).unwrap();
            assert_eq!(e.resolve(stale),Err(Error::Handle));
            assert_eq!(e.resolve(start),Ok(x));
            assert_eq!(e.values,before);
            assert_eq!(e.sgd_step(0.1),Ok(1));
            assert!(e.nodes[x].grad.is_none());
        }
        assert!(e.nodes[x].data[0].abs()<1e-10);
        assert_eq!(e.nodes.len(),1);
        let a=e.begin_scope().unwrap(); let b=e.begin_scope().unwrap();
        assert_eq!(e.end_scope(a),Err(Error::Scope));
        e.end_scope(b).unwrap(); e.end_scope(a).unwrap();
    }
    #[test] fn bias_broadcast_and_shared_matmul_gradient() {
        let mut e=Engine::default();
        let a=leaf(&mut e,2,2,2,&[1.,2.,3.,4.],true);
        let b=leaf(&mut e,1,2,1,&[5.,6.],true);
        let biased=e.binary(1,b,a).unwrap();
        assert_eq!(e.nodes[biased].data,[6.,8.,8.,10.]);
        let loss=e.unary(1,biased).unwrap(); e.backward(loss).unwrap();
        assert_eq!(e.nodes[b].grad.as_deref(),Some(&[2.,2.][..]));
        let x=leaf(&mut e,2,2,2,&[1.,2.,3.,4.],true);
        let m=e.binary(4,x,x).unwrap(); let l=e.unary(1,m).unwrap();
        e.backward(l).unwrap();
        assert_eq!(e.nodes[x].grad.as_deref(),Some(&[7.,11.,9.,13.][..]));
    }
    #[test] fn broadcast_backward_all_supported_shapes_and_orders(){
        let shapes=[Shape::scalar(),Shape::new(1,4,1).unwrap(),Shape::new(2,3,4).unwrap(),Shape::new(2,1,4).unwrap()];
        for sa in shapes{for sb in shapes{
            let Ok(out)=sa.broadcast(sb)else{continue;};
            for code in 1..=3{
                let mut e=Engine::default();
                let aa:Vec<_>=(0..sa.len()).map(|i|(i as f64-3.)/4.).collect();
                let bb:Vec<_>=(0..sb.len()).map(|i|(i as f64+1.)/8.).collect();
                let a=e.leaf(sa,aa.clone(),true).unwrap();let b=e.leaf(sb,bb.clone(),true).unwrap();
                let value=e.binary(code,a,b).unwrap();
                let weights:Vec<_>=(0..out.len()).map(|i|(i as f64-2.)/4.).collect();
                let w=e.leaf(out,weights.clone(),false).unwrap();
                let z=e.binary(3,value,w).unwrap();let loss=e.unary(1,z).unwrap();
                e.backward(loss).unwrap();
                let mut ga=vec![0.;sa.len()];let mut gb=vec![0.;sb.len()];
                for i in 0..out.len(){
                    let ia=if sa.rank==0{0}else if sa.rank==1{i%sa.d0}else{i};
                    let ib=if sb.rank==0{0}else if sb.rank==1{i%sb.d0}else{i};
                    let g=weights[i];
                    ga[ia]+=if code==3{g*bb[ib]}else{g};
                    gb[ib]+=if code==3{g*aa[ia]}else if code==2{-g}else{g};
                }
                assert_eq!(e.nodes[a].grad.as_ref().unwrap(),&ga);
                assert_eq!(e.nodes[b].grad.as_ref().unwrap(),&gb);
            }
        }}
    }
    #[test] fn optimizer_rejects_overflow_atomically() {
        let mut e=Engine::default();
        let a=leaf(&mut e,0,1,1,&[1.],true);
        let b=leaf(&mut e,0,1,1,&[f64::MAX],true);
        e.nodes[a].grad=Some(vec![1.]);
        e.nodes[b].grad=Some(vec![-f64::MAX]);
        assert_eq!(e.sgd_step(2.),Err(Error::NonFinite));
        assert_eq!(e.nodes[a].data,[1.]);
        assert_eq!(e.nodes[a].grad.as_deref(),Some(&[1.][..]));
        assert_eq!(e.nodes[b].data,[f64::MAX]);
    }
    #[test] fn rejects_overflow_without_partial_gradient_update() {
        let mut e=Engine::default(); let x=leaf(&mut e,0,1,1,&[0.],true);
        let c=leaf(&mut e,0,1,1,&[f64::MAX],false);
        let y=e.binary(3,x,c).unwrap(); let z=e.binary(3,y,c).unwrap();
        assert_eq!(e.backward(z),Err(Error::NonFinite));
        assert!(e.nodes[x].grad.is_none());
    }
}

#[cfg(test)]
mod compatibility_tests {
    use super::*;
    #[test]
    fn transpose_and_tanh_backward_and_replay(){
        let mut e=Engine::default();
        let x=e.leaf(Shape::new(2,2,3).unwrap(),vec![-2.,-1.,0.,1.,2.,3.],true).unwrap();
        let scope=e.begin_scope().unwrap();
        let t=e.unary(5,x).unwrap();
        assert_eq!(e.nodes[t].data,[-2.,1.,-1.,2.,0.,3.]);
        let v=e.unary(6,t).unwrap();let loss=e.unary(2,v).unwrap();
        let before=e.nodes[loss].data[0];
        e.fit(loss,3,0.1).unwrap();
        assert!(e.nodes[loss].data[0]<before);
        e.backward(loss).unwrap();
        let g=e.nodes[x].grad.as_ref().unwrap();
        for (&d,&a) in g.iter().zip(&e.nodes[x].data){
            assert!((d-(1.-a.tanh().powi(2))/6.).abs()<1e-15);
        }
        e.end_scope(scope).unwrap();
    }
    #[test]
    fn selected_optimizer_is_atomic_and_keeps_other_grads(){
        let mut e=Engine::default();
        let a=e.leaf(Shape::scalar(),vec![2.],true).unwrap();
        let b=e.leaf(Shape::scalar(),vec![3.],true).unwrap();
        let ah=e.nodes[a].handle as f64;let bh=e.nodes[b].handle as f64;
        let t=e.begin_scope().unwrap();
        let product=e.binary(3,a,b).unwrap();
        e.backward(product).unwrap();
        assert_eq!(e.selected_step(&[ah],0.1),Err(Error::Optimizer));
        e.end_scope(t).unwrap();
        assert_eq!(e.selected_step(&[ah,ah],0.1),Err(Error::Optimizer));
        assert_eq!(e.selected_step(&[ah,bh],f64::MAX),Err(Error::NonFinite));
        assert_eq!(e.nodes[a].data,[2.]);assert_eq!(e.nodes[b].data,[3.]);
        assert_eq!(e.selected_step(&[ah],0.1),Ok(1));
        assert_eq!(e.nodes[a].data,[1.7]);assert_eq!(e.nodes[b].data,[3.]);
        assert_eq!(e.nodes[a].grad.as_deref(),Some(&[3.][..]));
        assert_eq!(e.selected_zero(&[ah]),Ok(1));
        assert!(e.nodes[a].grad.is_none());
        assert_eq!(e.nodes[b].grad.as_deref(),Some(&[2.][..]));
    }
}
