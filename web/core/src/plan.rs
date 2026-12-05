//! Bounded, allocation-free-per-epoch replay of a captured autograd tape.
//! The working graph is private: commit only after every epoch succeeds.
use super::*;

const MAX_TRAIN_STEPS: u32 = 10_000;
const MAX_TRAIN_WORK: u64 = 500_000_000;

fn parents(op: Op) -> [Option<usize>; 2] {
    match op {
        Op::Leaf => [None,None],
        Op::Add(a,b)|Op::Sub(a,b)|Op::Mul(a,b)|Op::Matmul(a,b)|Op::Mse(a,b)|Op::SigmoidMse(a,b) => [Some(a),Some(b)],
        Op::Sum(a)|Op::Mean(a)|Op::Relu(a)|Op::Sigmoid(a)|Op::Transpose(a)|Op::Tanh(a) => [Some(a),None],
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
fn evaluate(nodes:&mut [Node], id:usize,scratch:&mut MatrixScratch) -> Result<(),Error> {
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
            matmul_into(&lhs.data,&rhs.data,out,lhs.shape.d0,lhs.shape.d1,rhs.shape.d1,scratch);
        }
        Op::Mse(a,b)=>out[0]=loss::forward::<false>(&prev[a],&prev[b])?,
        Op::SigmoidMse(a,b)=>out[0]=loss::forward::<true>(&prev[a],&prev[b])?,
        Op::Transpose(a)=>transpose_into(&prev[a].data,out,prev[a].shape.d0,prev[a].shape.d1),
        Op::Tanh(a)=>for (v,&x) in out.iter_mut().zip(&prev[a].data){*v=x.tanh();},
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
#[cfg(feature="previous-gradients")]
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
    scratch:MatrixScratch,
    // (input, square, adjoint scale): reduce(square(input)) at the root.
    square_seed:Option<(usize,usize,f64)>,
    // Ordinary mean(square(sub(lhs,rhs))) with identical operand shapes.
    // Private replay can omit the intermediate buffers until final commit.
    mse_seed:Option<(usize,usize,usize,usize)>,
    #[cfg(not(feature="previous-gradients"))]
    forward_ids:Vec<usize>,
    #[cfg(not(feature="previous-gradients"))]
    backward_ids:Vec<usize>,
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
                Op::Mse(a,_)=>cost+=engine.nodes[a].data.len() as u64*24,
                Op::SigmoidMse(a,_)=>cost+=engine.nodes[a].data.len() as u64*64,
                Op::Sum(a)|Op::Mean(a)=>cost+=engine.nodes[a].data.len() as u64*3,
                _=>(),
            }
            work=work.checked_add(cost).ok_or(Error::Limit)?;
        }
        if work.checked_mul(steps as u64+1).filter(|&v|v<=MAX_TRAIN_WORK).is_none(){return Err(Error::Limit);}
        // The root has one predecessor; if it is a self-multiply, that
        // predecessor has no other active consumer. Seed its operand directly.
        // Keep both forward nodes and their values for post-fit inspection.
        #[cfg(not(any(feature="previous-gradients",feature="previous-fusion")))]
        let square_seed=match node.op{
            Op::Sum(sq)|Op::Mean(sq)=>match engine.nodes[sq].op{
                Op::Mul(a,b) if a==b=>{
                    let scale=if matches!(node.op,Op::Mean(..)){1./engine.nodes[sq].data.len() as f64}else{1.};
                    Some((a,sq,scale))
                }
                _=>None,
            },
            _=>None,
        };
        #[cfg(any(feature="previous-gradients",feature="previous-fusion"))]
        let square_seed:Option<(usize,usize,f64)>=None;
        #[cfg(not(any(feature="previous-gradients",feature="previous-fusion",feature="previous-mse")))]
        let mse_seed=match (node.op,square_seed){
            (Op::Mean(sq),Some((diff,_,_)))=>match engine.nodes[diff].op{
                Op::Sub(a,b) if engine.nodes[a].shape==engine.nodes[b].shape=>Some((a,b,diff,sq)),
                _=>None,
            },
            _=>None,
        };
        #[cfg(any(feature="previous-gradients",feature="previous-fusion",feature="previous-mse"))]
        let mse_seed:Option<(usize,usize,usize,usize)>=None;
        let grads:Vec<Option<Vec<f64>>>=engine.nodes.iter().enumerate().map(|(i,n)|
            if active[i]&&n.requires_grad&&!square_seed.is_some_and(|(_,sq,_)|i==root||i==sq)&&!mse_seed.is_some_and(|(_,_,diff,_)|i==diff){Some(vec![0.;n.data.len()])}else{None}
        ).collect();
        #[cfg(not(feature="previous-gradients"))]
        let forward_ids=(0..=root).filter(|&i|active[i]&&engine.nodes[i].requires_grad&&!matches!(engine.nodes[i].op,Op::Leaf)&&!mse_seed.is_some_and(|(_,_,diff,sq)|i==diff||i==sq||i==root)).collect();
        #[cfg(not(feature="previous-gradients"))]
        let backward_ids=(0..=root).rev().filter(|&i|grads[i].is_some()).collect();
        let scratch=MatrixScratch::for_plan(&engine.nodes,&active);
        Ok(Self{nodes:engine.nodes.clone(),active,grads,params,root,scratch,square_seed,mse_seed,
            #[cfg(not(feature="previous-gradients"))] forward_ids,
            #[cfg(not(feature="previous-gradients"))] backward_ids,
        })
    }
    fn forward(&mut self)->Result<(),Error>{
        #[cfg(feature="previous-gradients")]
        for id in 0..=self.root{
            if self.active[id]&&!matches!(self.nodes[id].op,Op::Leaf){evaluate(&mut self.nodes,id,&mut self.scratch)?;}
        }
        #[cfg(not(feature="previous-gradients"))]
        for &id in &self.forward_ids{evaluate(&mut self.nodes,id,&mut self.scratch)?;}
        if let Some((a,b,_,_))=self.mse_seed{
            let value=loss::forward::<false>(&self.nodes[a],&self.nodes[b])?;
            self.nodes[self.root].data[0]=value;
        }
        Ok(())
    }
    fn backward(&mut self)->Result<(),Error>{
        for g in self.grads.iter_mut().flatten(){g.fill(0.);}
        if let Some((a,b,_,_))=self.mse_seed{
            loss::backward::<false>(&self.nodes,&mut self.grads,a,b,1.,false)?;
        }else if let Some((input,_square,scale))=self.square_seed{
            let dst=self.grads[input].as_mut().ok_or(Error::Plan)?;
            for (d,&x) in dst.iter_mut().zip(&self.nodes[input].data){
                // Preserve both contributions and their order, not 2*x*scale.
                let v=scale*x;
                *d+=v;*d+=v;
            }
        }else{
            self.grads[self.root].as_mut().ok_or(Error::Plan)?[0]=1.;
        }
        #[cfg(feature="previous-gradients")]
        let ids=(0..=self.root).rev();
        #[cfg(not(feature="previous-gradients"))]
        let ids=self.backward_ids.iter().copied();
        for id in ids{
            let (prev,cur)=self.grads.split_at_mut(id);
            let Some(g)=cur[0].as_ref()else{continue;};
            if !g.iter().all(|v|v.is_finite()){return Err(Error::NonFinite);}
            let n=&self.nodes[id];
            match n.op{
                Op::Leaf=>(),
                Op::Add(a,b)|Op::Sub(a,b)|Op::Mul(a,b)=>{
                    let (lhs,rhs)=(&self.nodes[a],&self.nodes[b]);
                    #[cfg(feature="previous-gradients")]
                    {                    if let Some(da)=prev[a].as_mut(){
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
                    #[cfg(not(feature="previous-gradients"))]
                    {
                        if let Some(da)=prev[a].as_mut(){
                            if matches!(n.op,Op::Mul(..)){grad::multiply(da,lhs.shape,g,rhs);}
                            else{grad::linear::<false>(da,lhs.shape,g);}
                        }
                        if let Some(db)=prev[b].as_mut(){
                            match n.op{
                                Op::Mul(..)=>grad::multiply(db,rhs.shape,g,lhs),
                                Op::Sub(..)=>grad::linear::<true>(db,rhs.shape,g),
                                _=>grad::linear::<false>(db,rhs.shape,g),
                            }
                        }
                    }
                }
                Op::Mse(a,b)=>loss::backward::<false>(&self.nodes,prev,a,b,g[0],false)?,
                Op::SigmoidMse(a,b)=>loss::backward::<true>(&self.nodes,prev,a,b,g[0],false)?,
                Op::Matmul(a,b)=>{
                    let (lhs,rhs)=(&self.nodes[a],&self.nodes[b]);
                    let (k,n)=(lhs.shape.d1,rhs.shape.d1);
                    if let Some(da)=prev[a].as_mut(){
                        matmul_grad_a(&rhs.data,g,da,lhs.shape.d0,k,n,&mut self.scratch);
                    }
                    if let Some(db)=prev[b].as_mut(){
                        matmul_grad_b(&lhs.data,g,db,lhs.shape.d0,k,n,&mut self.scratch);
                    }
                }
                Op::Sum(a)|Op::Mean(a)=>{
                    if let Some(da)=prev[a].as_mut(){
                        let v=if matches!(n.op,Op::Mean(..)){g[0]/da.len() as f64}else{g[0]};
                        for d in da{*d+=v;}
                    }
                }
                Op::Transpose(a)=>{
                    if let Some(da)=prev[a].as_mut(){let src=&self.nodes[a];transpose_grad(g,da,src.shape.d0,src.shape.d1);}
                }
                Op::Tanh(a)=>{
                    if let Some(da)=prev[a].as_mut(){
                        for ((d,&v),&y) in da.iter_mut().zip(g).zip(&n.data){*d+=v*(1.-y*y);}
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
pub(super) struct FitSession{plan:Plan,remaining:u32,lr:f64}
impl FitSession{
    fn advance(&mut self,steps:u32)->Result<u32,Error>{
        let steps=steps.min(self.remaining);
        for _ in 0..steps{
            self.plan.backward()?;
            self.plan.step(self.lr)?;
            self.plan.forward()?;
        }
        self.remaining-=steps;
        Ok(self.remaining)
    }
    fn commit(mut self,engine:&mut Engine)->Result<f64,Error>{
        // Refresh the skipped intermediate nodes before exposing any update.
        // If validation fails, dropping this private tape rolls everything back.
        if let Some((_,_,diff,sq))=self.plan.mse_seed{
            for id in [diff,sq,self.plan.root]{
                evaluate(&mut self.plan.nodes,id,&mut self.plan.scratch)?;
            }
        }
        let loss=self.plan.nodes[self.plan.root].data[0];
        for (i,node) in self.plan.nodes.into_iter().enumerate(){
            if self.plan.active[i]{engine.nodes[i].data=node.data;}
        }
        Ok(loss)
    }
}
impl Engine{
    pub(super) fn fit_begin(&mut self,root:usize,steps:u32,lr:f64)->Result<(),Error>{
        self.idle()?;
        self.active_fit=Some(FitSession{plan:Plan::capture(self,root,steps,lr)?,remaining:steps,lr});
        Ok(())
    }
    pub(super) fn fit_advance(&mut self,steps:u32)->Result<u32,Error>{
        if !(1..=64).contains(&steps){return Err(Error::Input);}
        let mut session=self.active_fit.take().ok_or(Error::Plan)?;
        // Any arithmetic failure permanently discards this private transaction.
        let remaining=session.advance(steps)?;
        self.active_fit=Some(session);
        Ok(remaining)
    }
    pub(super) fn fit_finish(&mut self)->Result<f64,Error>{
        if self.active_fit.as_ref().ok_or(Error::Plan)?.remaining!=0{return Err(Error::Plan);}
        self.active_fit.take().unwrap().commit(self)
    }
    pub(super) fn fit(&mut self,root:usize,steps:u32,lr:f64)->Result<f64,Error>{
        self.idle()?;
        let mut session=FitSession{plan:Plan::capture(self,root,steps,lr)?,remaining:steps,lr};
        #[cfg(feature="previous-gradients")]
        {
            for _ in 0..steps{session.plan.forward()?;session.plan.backward()?;session.plan.step(lr)?;}
            session.plan.forward()?;
        }
        #[cfg(not(feature="previous-gradients"))]
        session.advance(steps)?;
        session.commit(self)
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
    fn constant_subgraph_and_repeated_fit_are_exact(){
        let mut e=Engine::default();
        let x=scalar(&mut e,2.,false);let y=scalar(&mut e,3.,false);
        let w=scalar(&mut e,4.,true);
        let t=e.begin_scope().unwrap();
        let constant=e.binary(3,x,y).unwrap();
        let d=e.binary(2,w,constant).unwrap();
        let loss=e.binary(3,d,d).unwrap();
        let first=e.fit(loss,5,0.1).unwrap();
        let second=e.fit(loss,5,0.1).unwrap();
        let expected=6.-2.*0.8f64.powi(10);
        assert!((e.nodes[w].data[0]-expected).abs()<1e-14);
        assert!(second<first);assert_eq!(e.nodes[constant].data,[6.]);
        assert_eq!(e.nodes[loss].data[0],second);
        e.end_scope(t).unwrap();assert_eq!(e.nodes.len(),3);
    }
    #[test]
    fn square_reduction_fusion_matches_eager_for_sum_and_mean(){
        for reduction in [1,2]{
            let mut c=Engine::default();let mut e=Engine::default();
            let shape=Shape::new(1,5,1).unwrap();
            let init=vec![0.123, -0.725, 1.93, 0.001, -0.11];
            let w=c.leaf(shape,init.clone(),true).unwrap();
            let x=e.leaf(shape,init,true).unwrap();
            let scope=c.begin_scope().unwrap();
            let square=c.binary(3,w,w).unwrap();
            let loss=c.unary(reduction,square).unwrap();
            let plan=Plan::capture(&c,loss,40,0.07).unwrap();
            #[cfg(not(any(feature="previous-gradients",feature="previous-fusion")))]
            {
                assert_eq!(plan.square_seed.map(|s|s.0),Some(w));
                assert!(plan.grads[square].is_none()&&plan.grads[loss].is_none());
            }
            let _=plan;
            c.fit(loss,40,0.07).unwrap();
            for _ in 0..40{
                let t=e.begin_scope().unwrap();
                let s=e.binary(3,x,x).unwrap();let l=e.unary(reduction,s).unwrap();
                e.backward(l).unwrap();e.end_scope(t).unwrap();e.sgd_step(0.07).unwrap();
            }
            assert_eq!(c.nodes[w].data,e.nodes[x].data);
            assert_eq!(c.nodes[square].data,c.nodes[w].data.iter().map(|v|v*v).collect::<Vec<_>>());
            c.end_scope(scope).unwrap();
        }
    }
    #[test]
    fn automatic_mse_fusion_refreshes_all_intermediates(){
        let make=||{
            let mut e=Engine::default();
            let sh=Shape::new(1,3,1).unwrap();
            let a=e.leaf(sh,vec![0.13,-2.4,1.9],true).unwrap();
            let b=e.leaf(sh,vec![1.2,0.1,-0.4],true).unwrap();
            (e,a,b)
        };
        let(mut c,a,b)=make();let(mut e,x,y)=make();
        let t=c.begin_scope().unwrap();
        let diff=c.binary(2,a,b).unwrap();
        let sq=c.binary(3,diff,diff).unwrap();
        let l=c.unary(2,sq).unwrap();
        let plan=Plan::capture(&c,l,23,0.1).unwrap();
        #[cfg(not(any(feature="previous-gradients",feature="previous-fusion",feature="previous-mse")))]
        {
            assert_eq!(plan.mse_seed,Some((a,b,diff,sq)));
            assert!(plan.grads[diff].is_none()&&plan.grads[sq].is_none());
            assert!(plan.forward_ids.is_empty());
        }
        drop(plan);
        c.fit_begin(l,23,0.1).unwrap();
        assert_eq!(c.fit_advance(7),Ok(16));
        assert_eq!(c.fit_advance(16),Ok(0));
        let loss=c.fit_finish().unwrap();
        for _ in 0..23{
            let t=e.begin_scope().unwrap();
            let d=e.binary(2,x,y).unwrap();let q=e.binary(3,d,d).unwrap();let l=e.unary(2,q).unwrap();
            e.backward(l).unwrap();e.end_scope(t).unwrap();e.sgd_step(0.1).unwrap();
        }
        assert_eq!(c.nodes[a].data,e.nodes[x].data);
        assert_eq!(c.nodes[b].data,e.nodes[y].data);
        let delta:Vec<_>=c.nodes[a].data.iter().zip(&c.nodes[b].data).map(|(x,y)|x-y).collect();
        assert_eq!(c.nodes[diff].data,delta);
        assert_eq!(c.nodes[sq].data,delta.iter().map(|v|v*v).collect::<Vec<_>>());
        assert_eq!(loss,c.nodes[l].data[0]);
        assert_eq!(loss,delta.iter().map(|v|v*v).sum::<f64>()/3.);
        c.end_scope(t).unwrap();
    }
    #[test]
    fn chunked_fit_has_exact_commit_and_private_progress(){
        let build=||{
            let mut e=Engine::default();let w=scalar(&mut e,3.,true);
            let target=scalar(&mut e,0.5,false);
            let scope=e.begin_scope().unwrap();let loss=e.binary(5,w,target).unwrap();
            (e,w,scope,loss)
        };
        let(mut c,w,t,l)=build();let(mut e,x,_,r)=build();
        c.fit_begin(l,19,0.1).unwrap();
        assert_eq!(c.fit_advance(8),Ok(11));
        assert_eq!(c.nodes[w].data,[3.]);assert_eq!(c.nodes[l].data,[6.25]);
        assert_eq!(c.fit_finish(),Err(Error::Plan));
        assert_eq!(c.fit_advance(0),Err(Error::Input));
        assert_eq!(c.begin_scope(),Err(Error::Busy));
        assert_eq!(c.end_scope(t),Err(Error::Busy));
        assert_eq!(c.backward(l),Err(Error::Busy));
        assert_eq!(c.sgd_step(0.1),Err(Error::Busy));
        assert_eq!(c.binary(3,w,w),Err(Error::Busy));
        assert_eq!(c.fit(l,1,0.1),Err(Error::Busy));
        assert_eq!(c.fit_advance(64),Ok(0));
        let loss=c.fit_finish().unwrap();
        assert_eq!(loss,e.fit(r,19,0.1).unwrap());
        assert_eq!(c.nodes[w].data,e.nodes[x].data);
        assert_eq!(c.nodes[l].data,[loss]);
        c.end_scope(t).unwrap();
    }
    #[test]
    fn chunked_fit_abort_and_late_overflow_preserve_graph(){
        let mut e=Engine::default();let w=scalar(&mut e,1.,true);
        let t=e.begin_scope().unwrap();let l=e.binary(3,w,w).unwrap();
        e.fit_begin(l,10,0.1).unwrap();assert_eq!(e.fit_advance(3),Ok(7));
        e.active_fit=None;
        assert_eq!(e.nodes[w].data,[1.]);assert_eq!(e.nodes[l].data,[1.]);
        e.fit_begin(l,3,1e150).unwrap();assert_eq!(e.fit_advance(1),Ok(2));
        assert_eq!(e.fit_advance(1),Err(Error::NonFinite));
        assert!(e.active_fit.is_none());assert_eq!(e.nodes[w].data,[1.]);
        assert_eq!(e.nodes[l].data,[1.]);e.end_scope(t).unwrap();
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
