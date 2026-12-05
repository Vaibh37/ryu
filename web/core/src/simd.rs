//! SIMD128 matrix multiply with 4×4 register blocking. A and C can be
//! non-square. The reduction dimension is traversed in its original order.
use std::arch::wasm32::*;

// A is either row-major (m×k), or viewed transposed from row-major (k×m).
// B and C are contiguous. All callers' dimensions derive from checked Shapes.
// In this module every vector load/store covers two elements within a
// complete four-column tile; v128_load/store allow unaligned addresses.
pub(super) fn accumulate<const REDUCE_FIRST:bool>(a:&[f64],b:&[f64],c:&mut [f64],m:usize,k:usize,n:usize,transposed:bool){
    assert_eq!(a.len(),m*k);
    assert_eq!(b.len(),k*n);
    assert_eq!(c.len(),m*n);
    let (row,depth)=if transposed{(1,m)}else{(k,1)};
    let tiled_m=m/4*4;
    let tiled_n=n/4*4;
    // SAFETY: checked lengths, i..i+4<=m, j..j+4<=n, p<k.
    // Input slices are immutable and C is a separate exclusive mutable slice.
    unsafe{
        let ap=a.as_ptr();
        let bp=b.as_ptr();
        let cp=c.as_mut_ptr();
        for i in (0..tiled_m).step_by(4){
            for j in (0..tiled_n).step_by(4){
                let c0=cp.add(i*n+j);
                let c1=c0.add(n);
                let c2=c1.add(n);
                let c3=c2.add(n);
                let mut z00=if REDUCE_FIRST{f64x2_splat(0.)}else{v128_load(c0.cast())};
                let mut z01=if REDUCE_FIRST{f64x2_splat(0.)}else{v128_load(c0.add(2).cast())};
                let mut z10=if REDUCE_FIRST{f64x2_splat(0.)}else{v128_load(c1.cast())};
                let mut z11=if REDUCE_FIRST{f64x2_splat(0.)}else{v128_load(c1.add(2).cast())};
                let mut z20=if REDUCE_FIRST{f64x2_splat(0.)}else{v128_load(c2.cast())};
                let mut z21=if REDUCE_FIRST{f64x2_splat(0.)}else{v128_load(c2.add(2).cast())};
                let mut z30=if REDUCE_FIRST{f64x2_splat(0.)}else{v128_load(c3.cast())};
                let mut z31=if REDUCE_FIRST{f64x2_splat(0.)}else{v128_load(c3.add(2).cast())};
                for p in 0..k{
                    let ai=ap.add(i*row+p*depth);
                    let x0=f64x2_splat(*ai);
                    let x1=f64x2_splat(*ai.add(row));
                    let x2=f64x2_splat(*ai.add(2*row));
                    let x3=f64x2_splat(*ai.add(3*row));
                    let bj=bp.add(p*n+j);
                    let y0=v128_load(bj.cast());
                    let y1=v128_load(bj.add(2).cast());
                    z00=f64x2_add(z00,f64x2_mul(x0,y0));
                    z01=f64x2_add(z01,f64x2_mul(x0,y1));
                    z10=f64x2_add(z10,f64x2_mul(x1,y0));
                    z11=f64x2_add(z11,f64x2_mul(x1,y1));
                    z20=f64x2_add(z20,f64x2_mul(x2,y0));
                    z21=f64x2_add(z21,f64x2_mul(x2,y1));
                    z30=f64x2_add(z30,f64x2_mul(x3,y0));
                    z31=f64x2_add(z31,f64x2_mul(x3,y1));
                }
                if REDUCE_FIRST{
                    z00=f64x2_add(v128_load(c0.cast()),z00);
                    z01=f64x2_add(v128_load(c0.add(2).cast()),z01);
                    z10=f64x2_add(v128_load(c1.cast()),z10);
                    z11=f64x2_add(v128_load(c1.add(2).cast()),z11);
                    z20=f64x2_add(v128_load(c2.cast()),z20);
                    z21=f64x2_add(v128_load(c2.add(2).cast()),z21);
                    z30=f64x2_add(v128_load(c3.cast()),z30);
                    z31=f64x2_add(v128_load(c3.add(2).cast()),z31);
                }
                v128_store(c0.cast(),z00);v128_store(c0.add(2).cast(),z01);
                v128_store(c1.cast(),z10);v128_store(c1.add(2).cast(),z11);
                v128_store(c2.cast(),z20);v128_store(c2.add(2).cast(),z21);
                v128_store(c3.cast(),z30);v128_store(c3.add(2).cast(),z31);
            }
        }
    }
    // Disjoint tails, including dimensions below the tile size.
    for i in 0..m{
        let first=if i<tiled_m{tiled_n}else{0};
        if first==n{continue;}
        if REDUCE_FIRST{
            for j in first..n{
                let mut sum=0.;
                for p in 0..k{sum+=a[i*row+p*depth]*b[p*n+j];}
                c[i*n+j]+=sum;
            }
            continue;
        }
        for p in 0..k{
            let x=a[i*row+p*depth];
            for (z,&y) in c[i*n+first..(i+1)*n].iter_mut().zip(&b[p*n+first..(p+1)*n]){
                *z+=x*y;
            }
        }
    }
}
