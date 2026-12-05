//! Native loss kernels: one scalar output, no difference/square tape buffers.
//! Identical-shape operands; generic expressions remain available for broadcasts.
use super::*;

#[inline]
fn activation<const SIGMOID:bool>(x:f64)->f64{
    if !SIGMOID{x}else if x>=0.{1./(1.+(-x).exp())}else{let y=x.exp();y/(1.+y)}
}

pub(super) fn forward<const SIG:bool>(lhs:&Node,rhs:&Node)->Result<f64,Error>{
    debug_assert_eq!(lhs.shape,rhs.shape);
    let sum=lhs.data.iter().zip(&rhs.data).map(|(&x,&y)|{
        let d=activation::<SIG>(x)-y;
        d*d
    }).sum::<f64>();
    // A non-finite difference or square necessarily makes this nonnegative
    // sum non-finite. No overflowing intermediate can be concealed.
    if !sum.is_finite(){return Err(Error::NonFinite);}
    Ok(sum/lhs.data.len() as f64)
}

pub(super) fn backward<const SIG:bool>(nodes:&[Node],grads:&mut[Option<Vec<f64>>],a:usize,b:usize,seed:f64,allocate:bool)->Result<(),Error>{
    let (lhs,rhs)=(&nodes[a],&nodes[b]);
    let scale=seed/lhs.data.len() as f64;
    // Separate operands preserve fan-out/alias accumulation order. Keep the
    // two contributions of d*d, not a reassociated 2*d*scale.
    // Sigmoid backward visits the target before the activation input.
    let operands=if SIG{[(b,false),(a,true)]}else{[(a,true),(b,false)]};
    for (id,left) in operands{
        if !nodes[id].requires_grad{continue;}
        if allocate && grads[id].is_none(){grads[id]=Some(vec![0.;nodes[id].data.len()]);}
        let dst=grads[id].as_mut().ok_or(Error::Plan)?;
        for ((g,&x),&y) in dst.iter_mut().zip(&lhs.data).zip(&rhs.data){
            let p=activation::<SIG>(x);
            let v=scale*(p-y);
            let d=v+v;
            // Reject overflow before sigmoid multiplication, even when its
            // derivative is zero (the unfused square backward would fail).
            if !d.is_finite(){return Err(Error::NonFinite);}
            *g+=if left{if SIG{d*(p*(1.-p))}else{d}}else{-d};
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn exact_forward_backward_both_inputs_and_alias(){
        for sigmoid in [false,true]{
            for alias in [false,true]{
                let make=||{
                    let mut e=Engine::default();
                    let s=Shape::new(1,5,1).unwrap();
                    let a=e.leaf(s,vec![-8.,0.,0.123,8.,2.1],true).unwrap();
                    let b=if alias{a}else{e.leaf(s,vec![0.5,0.1,-0.23,1.2,2.],true).unwrap()};
                    (e,a,b)
                };
                let(mut f,a,b)=make();let(mut e,x,y)=make();
                let l=f.binary(if sigmoid{6}else{5},a,b).unwrap();
                let pred=if sigmoid{e.unary(4,x).unwrap()}else{x};
                let d=e.binary(2,pred,y).unwrap();
                let q=e.binary(3,d,d).unwrap();let r=e.unary(2,q).unwrap();
                assert_eq!(f.nodes[l].data,e.nodes[r].data);
                // Non-unit upstream gradient and fan-out.
                let k=f.leaf(Shape::scalar(),vec![3.1],false).unwrap();
                let j=e.leaf(Shape::scalar(),vec![3.1],false).unwrap();
                let fl=f.binary(3,l,k).unwrap();let el=e.binary(3,r,j).unwrap();
                f.backward(fl).unwrap();e.backward(el).unwrap();
                for (fi,ei) in [(a,x),(b,y)]{
                    let g=f.nodes[fi].grad.as_ref().unwrap();
                    let h=e.nodes[ei].grad.as_ref().unwrap();
                    for (&u,&v) in g.iter().zip(h){assert!((u-v).abs()<1e-15);}
                }
            }
        }
    }
    #[test]
    fn fused_shape_and_overflow_reject_without_new_node(){
        let mut e=Engine::default();
        let a=e.leaf(Shape::scalar(),vec![1e200],true).unwrap();
        let b=e.leaf(Shape::scalar(),vec![-1e200],true).unwrap();
        let c=e.leaf(Shape::new(1,1,1).unwrap(),vec![0.],false).unwrap();
        assert_eq!(e.binary(5,a,b),Err(Error::NonFinite));
        assert_eq!(e.binary(6,a,b),Err(Error::NonFinite));
        assert_eq!(e.binary(5,a,c),Err(Error::Shape));
        assert_eq!(e.nodes.len(),3);
    }
}
