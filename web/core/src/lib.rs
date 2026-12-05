//! Bounded experimental f64 tensor graph for a browser-only teaching runtime.
//! No OS access, dependencies, native PyTorch or production security boundary.
use std::cell::RefCell;

const MAX_NODES: usize = 256;
const MAX_ELEMENTS: usize = 262_144;
const MAX_VALUES: usize = 1_048_576;
const MAX_MATMUL: usize = 16_777_216;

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
        else { Err(Error::Shape) }
    }
    fn index(self, i: usize) -> usize { if self.rank == 0 { 0 } else { i } }
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Error { Handle = 1, Shape = 2, Limit = 3, NonFinite = 4, NoGrad = 5, Opcode = 6, Input = 7 }
#[derive(Clone, Copy, Debug)]
enum Op { Leaf, Add(usize,usize), Sub(usize,usize), Mul(usize,usize), Matmul(usize,usize), Sum(usize), Mean(usize), Relu(usize), Sigmoid(usize) }
struct Node { shape: Shape, data: Vec<f64>, requires_grad: bool, op: Op, grad: Option<Vec<f64>> }
#[derive(Default)]
struct Engine { nodes: Vec<Node>, values: usize, input: Vec<f64> }
impl Engine {
    fn get(&self, id: usize) -> Result<&Node, Error> { self.nodes.get(id).ok_or(Error::Handle) }
    fn append(&mut self, shape: Shape, data: Vec<f64>, requires_grad: bool, op: Op) -> Result<usize, Error> {
        self.reserve(shape.len())?;
        if data.len() != shape.len() { return Err(Error::Shape); }
        if !data.iter().all(|x| x.is_finite()) { return Err(Error::NonFinite); }
        let id = self.nodes.len();
        self.values += data.len();
        self.nodes.push(Node { shape, data, requires_grad, op, grad: None });
        Ok(id)
    }
    fn reserve(&self, n: usize) -> Result<(), Error> {
        if self.nodes.len() >= MAX_NODES || n > MAX_ELEMENTS || self.values.checked_add(n).filter(|&v| v <= MAX_VALUES).is_none() {
            Err(Error::Limit)
        } else { Ok(()) }
    }
    fn leaf(&mut self, shape: Shape, data: Vec<f64>, req: bool) -> Result<usize, Error> { self.append(shape, data, req, Op::Leaf) }
    fn binary(&mut self, code: u32, a: usize, b: usize) -> Result<usize, Error> {
        let lhs = self.get(a)?;
        let rhs = self.get(b)?;
        let req = lhs.requires_grad || rhs.requires_grad;
        if code == 4 {
            if lhs.shape.rank != 2 || rhs.shape.rank != 2 || lhs.shape.d1 != rhs.shape.d0 { return Err(Error::Shape); }
            let (m,k,n) = (lhs.shape.d0, lhs.shape.d1, rhs.shape.d1);
            let shape = Shape::new(2,m,n)?;
            self.reserve(shape.len())?;
            if m.checked_mul(k).and_then(|x| x.checked_mul(n)).filter(|&x| x <= MAX_MATMUL).is_none() { return Err(Error::Limit); }
            let mut data = vec![0.; shape.len()];
            // Contiguous rows + zip avoid repeated index/bounds work and allow
            // LLVM to vectorize the independent output lanes on SIMD builds.
            for (a_row, c_row) in lhs.data.chunks_exact(k).zip(data.chunks_exact_mut(n)) {
                for (&x, b_row) in a_row.iter().zip(rhs.data.chunks_exact(n)) {
                    for (out, &y) in c_row.iter_mut().zip(b_row) {
                        *out += x * y;
                    }
                }
            }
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
            } else {
                let y = rhs.data[0];
                lhs.data.iter().map(|&x| f(x,y)).collect()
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
        let x = self.get(a)?;
        let req = x.requires_grad;
        let shape = if code == 1 || code == 2 { Shape::scalar() } else { x.shape };
        self.reserve(shape.len())?;
        let (data,op) = match code {
            1 => (vec![x.data.iter().sum()],Op::Sum(a)),
            2 => (vec![x.data.iter().sum::<f64>() / x.data.len() as f64],Op::Mean(a)),
            3 => (x.data.iter().map(|v| v.max(0.)).collect(),Op::Relu(a)),
            4 => (x.data.iter().map(|&v| if v >= 0. { 1. / (1. + (-v).exp()) } else { let y = v.exp(); y / (1. + y) }).collect(),Op::Sigmoid(a)),
            _ => return Err(Error::Opcode),
        };
        self.append(shape,data,req,op)
    }
    fn grad_tensor(&mut self, id: usize) -> Result<u32, Error> {
        let node = self.get(id)?;
        let Some(g) = &node.grad else { return Ok(0); };
        let shape = node.shape;
        self.reserve(shape.len())?;
        // Snapshot directly inside Rust, not Rust -> Python -> Rust.
        let data = g.clone();
        self.leaf(shape, data, false).map(|i| i as u32 + 1)
    }
    fn backward(&mut self, root: usize) -> Result<(), Error> {
        let output = self.get(root)?;
        if output.shape.rank != 0 { return Err(Error::Shape); }
        if !output.requires_grad { return Err(Error::NoGrad); }
        // Separate per-pass adjoints: multiple paths add correctly, and a failed
        // backward (overflow, worker cancellation) cannot partially update leaves.
        let mut adjoints: Vec<Option<Vec<f64>>> = (0..self.nodes.len()).map(|_| None).collect();
        adjoints[root] = Some(vec![1.]);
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
                    for (i, &v) in g.iter().enumerate() {
                        let ia = lhs.shape.index(i); let ib = rhs.shape.index(i);
                        let (da,db) = match node.op {
                            Op::Add(..) => (v,v), Op::Sub(..) => (v,-v),
                            Op::Mul(..) => (v*rhs.data[ib], v*lhs.data[ia]), _ => unreachable!(),
                        };
                        add(&mut adjoints,&self.nodes,a,ia,da);
                        add(&mut adjoints,&self.nodes,b,ib,db);
                    }
                }
                Op::Matmul(a,b) => {
                    let lhs = &self.nodes[a]; let rhs = &self.nodes[b];
                    let (m,k,n) = (lhs.shape.d0,lhs.shape.d1,rhs.shape.d1);
                    for i in 0..m { for j in 0..k { for l in 0..n {
                        let v = g[i*n+l];
                        add(&mut adjoints,&self.nodes,a,i*k+j,v*rhs.data[j*n+l]);
                        add(&mut adjoints,&self.nodes,b,j*n+l,v*lhs.data[i*k+j]);
                    }}}
                }
                Op::Sum(a) | Op::Mean(a) => {
                    let len = self.nodes[a].shape.len();
                    let v = if matches!(node.op,Op::Mean(..)) { g[0] / len as f64 } else { g[0] };
                    for i in 0..len { add(&mut adjoints,&self.nodes,a,i,v); }
                }
                Op::Relu(a) | Op::Sigmoid(a) => {
                    for (i,&v) in g.iter().enumerate() {
                        let factor = if matches!(node.op,Op::Relu(..)) { if self.nodes[a].data[i] > 0. { 1. } else { 0. } }
                        else { node.data[i] * (1. - node.data[i]) };
                        add(&mut adjoints,&self.nodes,a,i,v*factor);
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
fn id(handle: u32) -> usize { handle.wrapping_sub(1) as usize }
#[no_mangle] pub extern "C" fn ryu_last_error() -> u32 { LAST_ERROR.with(|e| e.get()) }
#[no_mangle] pub extern "C" fn ryu_reset() { ENGINE.with(|e| *e.borrow_mut() = Engine::default()); LAST_ERROR.with(|e| e.set(0)); }
#[no_mangle] pub extern "C" fn ryu_input(n: u32) -> usize {
    ENGINE.with(|e| {
        let mut e = e.borrow_mut();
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
        let data=std::mem::take(&mut e.input);
        let r=Shape::new(rank,d0 as usize,d1 as usize).and_then(|s| e.leaf(s,data,req!=0)).map(|i| i as u32+1);
        result(r,0)
    })
}
#[no_mangle] pub extern "C" fn ryu_binary(code:u32,a:u32,b:u32) -> u32 {
    ENGINE.with(|e| result(e.borrow_mut().binary(code,id(a),id(b)).map(|i|i as u32+1),0))
}
#[no_mangle] pub extern "C" fn ryu_unary(code:u32,a:u32) -> u32 {
    ENGINE.with(|e| result(e.borrow_mut().unary(code,id(a)).map(|i|i as u32+1),0))
}
#[no_mangle] pub extern "C" fn ryu_backward(a:u32) -> u32 {
    ENGINE.with(|e| result(e.borrow_mut().backward(id(a)).map(|()|1),0))
}
#[no_mangle] pub extern "C" fn ryu_rank(a:u32) -> u32 { ENGINE.with(|e| result(e.borrow().get(id(a)).map(|n|n.shape.rank),u32::MAX)) }
#[no_mangle] pub extern "C" fn ryu_dim(a:u32,axis:u32) -> u32 {
    ENGINE.with(|e| result(e.borrow().get(id(a)).and_then(|n| match axis {0 if n.shape.rank>0 => Ok(n.shape.d0 as u32),1 if n.shape.rank==2 => Ok(n.shape.d1 as u32),_=>Err(Error::Shape)}),0))
}
#[no_mangle] pub extern "C" fn ryu_len(a:u32) -> u32 { ENGINE.with(|e| result(e.borrow().get(id(a)).map(|n|n.shape.len() as u32),0)) }
#[no_mangle] pub extern "C" fn ryu_data(a:u32) -> usize { ENGINE.with(|e| result(e.borrow().get(id(a)).map(|n|n.data.as_ptr() as usize),0)) }
#[no_mangle] pub extern "C" fn ryu_grad_tensor(a:u32) -> u32 { ENGINE.with(|e| result(e.borrow_mut().grad_tensor(id(a)),0)) }
#[no_mangle] pub extern "C" fn ryu_requires_grad(a:u32) -> u32 { ENGINE.with(|e| result(e.borrow().get(id(a)).map(|n|u32::from(n.requires_grad)),0)) }

#[cfg(test)]
mod tests {
    use super::*;
    fn leaf(e:&mut Engine,rank:u32,d0:usize,d1:usize,data:&[f64],req:bool)->usize { e.leaf(Shape::new(rank,d0,d1).unwrap(),data.to_vec(),req).unwrap() }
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
    #[test] fn rejects_overflow_without_partial_gradient_update() {
        let mut e=Engine::default(); let x=leaf(&mut e,0,1,1,&[0.],true);
        let c=leaf(&mut e,0,1,1,&[f64::MAX],false);
        let y=e.binary(3,x,c).unwrap(); let z=e.binary(3,y,c).unwrap();
        assert_eq!(e.backward(z),Err(Error::NonFinite));
        assert!(e.nodes[x].grad.is_none());
    }
}
