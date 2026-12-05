//! Bounded, allocation-free-per-epoch replay of a captured autograd tape.
//! The working graph is private: commit only after every epoch succeeds.
use super::*;

const MAX_TRAIN_STEPS: u32 = 10_000;
const MAX_TRAIN_WORK: u64 = 500_000_000;

fn parents(op: Op) -> [Option<usize>; 2] {
    match op {
        Op::Leaf => [None,None],
        Op::Add(a,b)|Op::Sub(a,b)|Op::Mul(a,b)|Op::Matmul(a,b) => [Some(a),Some(b)],
        Op::Sum(a)|Op::Mean(a)|Op::Relu(a)|Op::Sigmoid(a) => [Some(a),None],
    }
}

// All shapes have already been validated on capture. These loops reuse the
// assigned output buffers instead of creating fresh graph nodes per epoch.
fn elementwise<F: Fn(f64,f64)->f64>(out: &mut [f64], lhs: &Node, rhs: &Node, f: F) {
    if lhs.shape == rhs.shape {
        for ((v,&x),&y) in out.iter_mut().zip(&lhs.data).zip(&rhs.data) {*v=f(x,y);}
    } else if lhs.shape.rank == 0 {
        let x=lhs.data[0];
        for (v,&y) in out.iter_mut().zip(&rhs.data) {*v=f(x,y);}
    } else if rhs.shape.rank == 0 {
        let y=rhs.data[0];
        for (v,&x) in out.iter_mut().zip(&lhs.data) {*v=f(x,y);}
    } else if lhs.shape.rank == 2 {
        for (dst,row) in out.chunks_exact_mut(lhs.shape.d1).zip(lhs.data.chunks_exact(lhs.shape.d1)) {
            for ((v,&x),&y) in dst.iter_mut().zip(row).zip(&rhs.data) {*v=f(x,y);}
        }
    } else {
        for (dst,row) in out.chunks_exact_mut(rhs.shape.d1).zip(rhs.data.chunks_exact(rhs.shape.d1)) {
            for ((v,&x),&y) in dst.iter_mut().zip(&lhs.data).zip(row) {*v=f(x,y);}
        }
    }
}
fn evaluate(nodes:&mut [Node], id:usize) -> Result<(),Error> {
    let (prev,tail)=nodes.split_at_mut(id);
    let cur=&mut tail[0];
    let out=&mut cur.data;
    match cur.op {
        Op::Leaf => (),
        Op::Add(a,b)=>elementwise(out,&prev[a],&prev[b],|x,y|x+y),
        Op::Sub(a,b)=>elementwise(out,&prev[a],&prev[b],|x,y|x-y),
        Op::Mul(a,b)=>elementwise(out,&prev[a],&prev[b],|x,y|x*y),
        Op::Matmul(a,b)=>{
            let (lhs,rhs)=(&prev[a],&prev[b]);
            matmul_into(&lhs.data,&rhs.data,out,lhs.shape.d0,lhs.shape.d1,rhs.shape.d1);
        }
        Op::Sum(a)=>out[0]=prev[a].data.iter().sum(),
        Op::Mean(a)=>out[0]=prev[a].data.iter().sum::<f64>()/prev[a].data.len() as f64,
        Op::Relu(a)=>for (v,&x) in out.iter_mut().zip(&prev[a].data){*v=x.max(0.);},
        Op::Sigmoid(a)=>for (v,&x) in out.iter_mut().zip(&prev[a].data){
            *v=if x>=0.{1./(1.+(-x).exp())}else{let y=x.exp();y/(1.+y)};
        },
    }
    if out.iter().all(|v|v.is_finite()){Ok(())}else{Err(Error::NonFinite)}
}

// Accumulate one binary operand's gradient, including broadcast reductions.
fn accumulate<F:Fn(usize,f64)->f64>(target:&mut [f64],shape:Shape,g:&[f64],f:F){
    if target.len()==g.len(){
        for (i,(d,&v)) in target.iter_mut().zip(g).enumerate(){*d+=f(i,v);}
    }else if shape.rank==0{
        for (i,&v) in g.iter().enumerate(){target[0]+=f(i,v);}
    }else{
        for (r,row) in g.chunks_exact(target.len()).enumerate(){
            let base=r*target.len();
            for (i,(d,&v)) in target.iter_mut().zip(row).enumerate(){*d+=f(base+i,v);}
        }
    }
}

struct Plan {
    nodes:Vec<Node>,
    active:Vec<bool>,
    grads:Vec<Option<Vec<f64>>>,
    params:Vec<usize>,
    root:usize,
}
impl Plan {
    fn capture(engine:&Engine,root:usize,steps:u32,lr:f64)->Result<Self,Error>{
        if steps==0||steps>MAX_TRAIN_STEPS||!lr.is_finite()||lr<=0.{return Err(Error::Input);}
        if engine.scopes.len()!=1{return Err(Error::Plan);}
        let mark=engine.scopes[0].1;
        let node=engine.get(root)?;
        if root<mark || root+1!=engine.nodes.len() || node.shape.rank!=0 || !node.requires_grad{
            return Err(Error::Plan);
        }
        if engine.nodes[..mark].iter().any(|n|!matches!(n.op,Op::Leaf))
           || engine.nodes.iter().any(|n|n.grad.is_some())
           || engine.nodes[mark..].iter().any(|n|matches!(n.op,Op::Leaf)&&n.requires_grad){
            return Err(Error::Plan);
        }
        let mut active=vec![false;engine.nodes.len()];
        active[root]=true;
        for id in (0..=root).rev(){
            if active[id]{
                for p in parents(engine.nodes[id].op).into_iter().flatten(){active[p]=true;}
            }
        }
        // Disallow unrelated operation nodes: all retained scope computations
        // must describe the final parameter values after fit.
        if engine.nodes[mark..].iter().zip(&active[mark..]).any(|(n,a)|!*a&&!matches!(n.op,Op::Leaf)){
            return Err(Error::Plan);
        }
        let params:Vec<_>=(0..mark).filter(|&i|active[i]&&engine.nodes[i].requires_grad).collect();
        if params.is_empty(){return Err(Error::Plan);}
        let mut work=0u64;
        for (i,n) in engine.nodes.iter().enumerate(){
            if !active[i]{continue;}
            let mut cost=(n.data.len() as u64)*8;
            match n.op{
                Op::Matmul(a,b)=>{
                    let lhs=&engine.nodes[a];let rhs=&engine.nodes[b];
                    cost=cost.checked_add((lhs.shape.d0 as u64)*(lhs.shape.d1 as u64)*(rhs.shape.d1 as u64)*4).ok_or(Error::Limit)?;
                }
                Op::Sum(a)|Op::Mean(a)=>cost+=engine.nodes[a].data.len() as u64*3,
                _=>(),
            }
            work=work.checked_add(cost).ok_or(Error::Limit)?;
        }
        if work.checked_mul(steps as u64+1).filter(|&v|v<=MAX_TRAIN_WORK).is_none(){return Err(Error::Limit);}
        let grads=engine.nodes.iter().enumerate().map(|(i,n)|
            if active[i]&&n.requires_grad{Some(vec![0.;n.data.len()])}else{None}
        ).collect();
        Ok(Self{nodes:engine.nodes.clone(),active,grads,params,root})
    }
    fn forward(&mut self)->Result<(),Error>{
        for id in 0..=self.root{
            if self.active[id]&&!matches!(self.nodes[id].op,Op::Leaf){evaluate(&mut self.nodes,id)?;}
        }
        Ok(())
    }
    fn backward(&mut self)->Result<(),Error>{
        for g in self.grads.iter_mut().flatten(){g.fill(0.);}
        self.grads[self.root].as_mut().ok_or(Error::Plan)?[0]=1.;
        for id in (0..=self.root).rev(){
            let (prev,cur)=self.grads.split_at_mut(id);
            let Some(g)=cur[0].as_ref()else{continue;};
            if !g.iter().all(|v|v.is_finite()){return Err(Error::NonFinite);}
            let n=&self.nodes[id];
            match n.op{
                Op::Leaf=>(),
                Op::Add(a,b)|Op::Sub(a,b)|Op::Mul(a,b)=>{
                    let (lhs,rhs)=(&self.nodes[a],&self.nodes[b]);
                    if let Some(da)=prev[a].as_mut(){
                        if matches!(n.op,Op::Mul(..)){
                            accumulate(da,lhs.shape,g,|i,v|v*rhs.data[rhs.shape.index(i)]);
                        }else{accumulate(da,lhs.shape,g,|_,v|v);}
                    }
                    if let Some(db)=prev[b].as_mut(){
                        match n.op{
                            Op::Mul(..)=>accumulate(db,rhs.shape,g,|i,v|v*lhs.data[lhs.shape.index(i)]),
                            Op::Sub(..)=>accumulate(db,rhs.shape,g,|_,v|-v),
                            _=>accumulate(db,rhs.shape,g,|_,v|v),
                        }
                    }
                }
                Op::Matmul(a,b)=>{
                    let (lhs,rhs)=(&self.nodes[a],&self.nodes[b]);
                    let (k,n)=(lhs.shape.d1,rhs.shape.d1);
                    if let Some(da)=prev[a].as_mut(){
                        for (grow,darow) in g.chunks_exact(n).zip(da.chunks_exact_mut(k)){
                            for (brow,dx) in rhs.data.chunks_exact(n).zip(darow){
                                *dx+=grow.iter().zip(brow).map(|(&v,&y)|v*y).sum::<f64>();
                            }
                        }
                    }
                    if let Some(db)=prev[b].as_mut(){
                        for (arow,grow) in lhs.data.chunks_exact(k).zip(g.chunks_exact(n)){
                            for (&x,dbrow) in arow.iter().zip(db.chunks_exact_mut(n)){
                                for (d,&v) in dbrow.iter_mut().zip(grow){*d+=x*v;}
                            }
                        }
                    }
                }
                Op::Sum(a)|Op::Mean(a)=>{
                    if let Some(da)=prev[a].as_mut(){
                        let v=if matches!(n.op,Op::Mean(..)){g[0]/da.len() as f64}else{g[0]};
                        for d in da{*d+=v;}
                    }
                }
                Op::Relu(a)=>{
                    if let Some(da)=prev[a].as_mut(){
                        for ((d,&v),&x) in da.iter_mut().zip(g).zip(&self.nodes[a].data){
                            *d+=if x>0.{v}else{0.};
                        }
                    }
                }
                Op::Sigmoid(a)=>{
                    if let Some(da)=prev[a].as_mut(){
                        for ((d,&v),&y) in da.iter_mut().zip(g).zip(&n.data){*d+=v*(y*(1.-y));}
                    }
                }
            }
        }
        Ok(())
    }
    fn step(&mut self,lr:f64)->Result<(),Error>{
        for &i in &self.params{
            let g=self.grads[i].as_ref().ok_or(Error::Plan)?;
            for (v,&d) in self.nodes[i].data.iter_mut().zip(g){
                *v-=lr*d;
                if !v.is_finite(){return Err(Error::NonFinite);}
            }
        }
        Ok(())
    }
}
impl Engine{
    pub(super) fn fit(&mut self,root:usize,steps:u32,lr:f64)->Result<f64,Error>{
        let mut plan=Plan::capture(self,root,steps,lr)?;
        // All intermediate mutation happens only on the private copy.
        for _ in 0..steps{
            plan.forward()?;
            plan.backward()?;
            plan.step(lr)?;
        }
        plan.forward()?;
        let loss=plan.nodes[root].data[0];
        // All retained operations were recomputed for final parameters.
        for (i,node) in plan.nodes.into_iter().enumerate(){
            if plan.active[i]{self.nodes[i].data=node.data;}
        }
        Ok(loss)
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    fn scalar(e:&mut Engine,v:f64,req:bool)->usize{
        e.leaf(Shape::scalar(),vec![v],req).unwrap()
    }
    #[test]
    fn replay_matches_eager_and_retains_final_tape(){
        let mut compiled=Engine::default();
        let w=scalar(&mut compiled,3.,true);
        let token=compiled.begin_scope().unwrap();
        let y=compiled.binary(3,w,w).unwrap();
        let final_loss=compiled.fit(y,100,0.1).unwrap();
        let mut eager=Engine::default();
        let x=scalar(&mut eager,3.,true);
        for _ in 0..100{
            let t=eager.begin_scope().unwrap();
            let l=eager.binary(3,x,x).unwrap();
            eager.backward(l).unwrap();
            eager.end_scope(t).unwrap();eager.sgd_step(0.1).unwrap();
        }
        assert!((compiled.nodes[w].data[0]-eager.nodes[x].data[0]).abs()<1e-14);
        assert_eq!(final_loss,compiled.nodes[y].data[0]);
        compiled.backward(y).unwrap();
        assert!((compiled.nodes[w].grad.as_ref().unwrap()[0]-2.*compiled.nodes[w].data[0]).abs()<1e-14);
        compiled.end_scope(token).unwrap();
        assert_eq!(compiled.nodes.len(),1);
    }
    #[test]
    fn replay_rolls_back_after_later_overflow(){
        let mut e=Engine::default();let w=scalar(&mut e,1.,true);
        let token=e.begin_scope().unwrap();
        let loss=e.binary(3,w,w).unwrap();
        assert_eq!(e.fit(loss,3,1e150),Err(Error::NonFinite));
        assert_eq!(e.nodes[w].data,[1.]);assert_eq!(e.nodes[loss].data,[1.]);
        assert!(e.nodes[w].grad.is_none());
        assert_eq!(e.fit(loss,0,0.1),Err(Error::Input));
        assert_eq!(e.fit(loss,10001,0.1),Err(Error::Input));
        e.end_scope(token).unwrap();
    }
    #[test]
    fn rejects_ambiguous_or_dirty_tape(){
        let mut e=Engine::default();let w=scalar(&mut e,1.,true);
        assert_eq!(e.fit(w,1,0.1),Err(Error::Plan));
        let t=e.begin_scope().unwrap();
        let loss=e.binary(3,w,w).unwrap();e.backward(loss).unwrap();
        assert_eq!(e.fit(loss,1,0.1),Err(Error::Plan));
        e.end_scope(t).unwrap();
        e.sgd_step(0.1).unwrap();
        let t=e.begin_scope().unwrap();
        let inner=e.begin_scope().unwrap();
        let loss=e.binary(3,w,w).unwrap();
        assert_eq!(e.fit(loss,1,0.1),Err(Error::Plan));
        e.end_scope(inner).unwrap();e.end_scope(t).unwrap();
    }
    #[test]
    fn rejects_work_budget(){
        let mut e=Engine::default();
        let a=e.leaf(Shape::new(2,128,128).unwrap(),vec![1.;16384],true).unwrap();
        let b=e.leaf(Shape::new(2,128,128).unwrap(),vec![1.;16384],true).unwrap();
        let _t=e.begin_scope().unwrap();let out=e.binary(4,a,b).unwrap();
        let loss=e.unary(2,out).unwrap();
        assert_eq!(e.fit(loss,10000,0.01),Err(Error::Limit));
    }
}
