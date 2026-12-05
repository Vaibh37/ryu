//! Shape-specialized adjoints for elementwise operations. Dispatch once per
//! operand, not per element. Broadcast reductions preserve contribution order.
use super::*;

pub(super) fn linear<const NEG:bool>(target:&mut[f64],shape:Shape,g:&[f64]){
    #[inline]
    fn signed<const NEG:bool>(v:f64)->f64{if NEG{-v}else{v}}
    if target.len()==g.len(){
        for (d,&v) in target.iter_mut().zip(g){*d+=signed::<NEG>(v);}
    }else if shape.rank==0{
        for &v in g{target[0]+=signed::<NEG>(v);}
    }else{
        for row in g.chunks_exact(target.len()){
            for (d,&v) in target.iter_mut().zip(row){*d+=signed::<NEG>(v);}
        }
    }
}

pub(super) fn multiply(target:&mut[f64],shape:Shape,g:&[f64],other:&Node){
    let y=&other.data;
    if target.len()==g.len(){
        if y.len()==g.len(){
            for ((d,&v),&x) in target.iter_mut().zip(g).zip(y){*d+=v*x;}
        }else if other.shape.rank==0{
            let x=y[0];
            for (d,&v) in target.iter_mut().zip(g){*d+=v*x;}
        }else{
            for (dst,row) in target.chunks_exact_mut(y.len()).zip(g.chunks_exact(y.len())){
                for ((d,&v),&x) in dst.iter_mut().zip(row).zip(y){*d+=v*x;}
            }
        }
    }else if shape.rank==0{
        for (&v,&x) in g.iter().zip(y){target[0]+=v*x;}
    }else{
        for (gr,yr) in g.chunks_exact(target.len()).zip(y.chunks_exact(target.len())){
            for ((d,&v),&x) in target.iter_mut().zip(gr).zip(yr){*d+=v*x;}
        }
    }
}
