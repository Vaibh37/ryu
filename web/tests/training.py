"""Same deterministic full-batch SGD for NumPy, eager Ryū and compiled Ryū.
Use three distinct networks, check the final predictions/parameter values,
and time the actual training loop including capture for the compiled path.
"""
import json
import time
import numpy as np
if MODEL == "xor":
    X = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=np.float64)
    Y = np.array([[0],[1],[1],[0]], dtype=np.float64)
    initial = (np.array([[.3,-1.2,.7,.5],[-1.2,.5,.8,-.6]]),
               np.array([.1,-.4,.5,.6]),np.array([[.8],[-.7],[1.2],[-.8]]),np.array([.1]))
    epochs,lr,limit = 1000,2.,.005
elif MODEL == "dense":
    rng = np.random.default_rng(20261205)
    X = rng.normal(size=(128,16))
    teacher=rng.normal(size=(16,32))*.2
    teacher_v=rng.normal(size=(32,4))*.2
    Y=np.maximum(X@teacher,0)@teacher_v
    initial=(rng.normal(size=(16,32))*.15,np.zeros(32),
             rng.normal(size=(32,4))*.15,np.zeros(4))
    epochs,lr,limit=200,.1,.06
elif MODEL == "deep":
    rng = np.random.default_rng(20261206)
    X = rng.normal(size=(256,32))
    t1=rng.normal(size=(32,64))*.18
    t2=rng.normal(size=(64,32))*.14
    t3=rng.normal(size=(32,8))*.18
    Y=np.maximum(np.maximum(X@t1,0)@t2,0)@t3
    initial=(rng.normal(size=(32,64))*.12,np.zeros(64),
             rng.normal(size=(64,32))*.12,np.zeros(32),
             rng.normal(size=(32,8))*.12,np.zeros(8))
    epochs,lr,limit=80,.2,.14
else:
    raise ValueError(MODEL)
sigmoid=lambda x:1/(1+np.exp(-x))
def deep_forward(W,b,V,c,U,d):
    h1=np.maximum(X@W+b,0)
    h2=np.maximum(h1@V+c,0)
    return h1,h2,h2@U+d

def numpy_forward(W,b,V,c):
    h=(sigmoid(X@W+b) if MODEL=="xor" else np.maximum(X@W+b,0))
    z=h@V+c
    return h,(sigmoid(z) if MODEL=="xor" else z)
initial_loss=float(np.mean(((deep_forward(*initial)[-1] if MODEL=="deep" else numpy_forward(*initial)[1])-Y)**2))

def numpy_train():
    if MODEL=="deep":
        W,b,V,c,U,e=[x.copy() for x in initial]
        start=time.perf_counter()
        for epoch in range(epochs):
            h1,h2,p=deep_forward(W,b,V,c,U,e)
            d=2*(p-Y)/Y.size
            d2=(d@U.T)*(h2>0)
            d1=(d2@V.T)*(h1>0)
            W-=lr*(X.T@d1); b-=lr*d1.sum(0)
            V-=lr*(h1.T@d2); c-=lr*d2.sum(0)
            U-=lr*(h2.T@d); e-=lr*d.sum(0)
        elapsed=(time.perf_counter()-start)*1000
        return [W,b,V,c,U,e],deep_forward(W,b,V,c,U,e)[-1],elapsed
    W,b,V,c=[x.copy() for x in initial]
    start=time.perf_counter()
    for epoch in range(epochs):
        h,p=numpy_forward(W,b,V,c)
        d=2*(p-Y)/Y.size
        if MODEL=="xor":
            d=d*p*(1-p)
            dh=(d@V.T)*h*(1-h)
        else:
            dh=(d@V.T)*(h>0)
        W-=lr*(X.T@dh); b-=lr*dh.sum(0)
        V-=lr*(h.T@d); c-=lr*d.sum(0)
    elapsed=(time.perf_counter()-start)*1000
    return [W,b,V,c],numpy_forward(W,b,V,c)[1],elapsed


if ENGINE in ("ryu","compiled","chunked","fused","fused_chunked","auto"):
    import ryu_torch as torch
    X_, Y_ = torch.tensor(X), torch.tensor(Y)
    tensors = [torch.tensor(p,requires_grad=True) for p in initial]
    W,b,V,c=tensors[:4]
    initial_stats = torch.graph_stats()
    def tensor_forward():
        z=X_@W+b
        h=z.sigmoid() if MODEL=="xor" else z.relu()
        o=h@V+c
        if MODEL=="deep":
            U,e=tensors[4:]
            return o.relu()@U+e
        return o.sigmoid() if MODEL=="xor" else o
    def capture():
        p=tensor_forward()
        if ENGINE in ("fused","fused_chunked"):
            return torch.mse_loss(p,Y_)
        d=p-Y_
        return (d*d).mean()
    peak_nodes=peak_values=0
    start=time.perf_counter()
    if ENGINE!="ryu":
        with torch.graph_scope():
            loss=capture()
            final_value=loss.fit(epochs,lr,chunk_size=None if ENGINE=="auto" else (8 if ENGINE in ("chunked","fused_chunked") else 0))
            assert loss.item()==final_value
            st=torch.graph_stats()
            peak_nodes,peak_values=st["nodes"],st["values"]
    else:
        for epoch in range(epochs):
            with torch.graph_scope():
                loss=capture()
                loss.backward()
                if epoch in (0,epochs-1):
                    st=torch.graph_stats()
                    peak_nodes=max(peak_nodes,st["nodes"])
                    peak_values=max(peak_values,st["values"])
            assert torch.sgd_step(lr)==len(tensors)
    elapsed=(time.perf_counter()-start)*1000
    assert torch.graph_stats()==initial_stats
    with torch.graph_scope():
        predictions=tensor_forward().numpy()
    final_stats=torch.graph_stats()
    parameters=[p.numpy() for p in tensors]
    stats={"initial":initial_stats,"final":final_stats,"sampled_peak_nodes":peak_nodes,"sampled_peak_values":peak_values}
else:
    parameters,predictions,elapsed=numpy_train()
    stats=None
# Independently verify every parameter and prediction in each Ryū worker,
# outside the timed section; only summary output crosses the worker boundary.
if ENGINE in ("ryu","compiled","chunked","fused","fused_chunked","auto"):
    ref_params,ref_predictions,_=numpy_train()
    assert np.allclose(predictions,ref_predictions,rtol=1e-9,atol=1e-10)
    for a,b in zip(parameters,ref_params):
        assert np.allclose(a,b,rtol=1e-9,atol=1e-10)
    max_parameter_error=max(float(np.max(np.abs(a-b))) for a,b in zip(parameters,ref_params))
    max_prediction_error=float(np.max(np.abs(predictions-ref_predictions)))
else:
    max_parameter_error=max_prediction_error=0.
loss=float(np.mean((predictions-Y)**2))
assert loss<limit
if MODEL=="xor":
    assert np.array_equal(predictions>=.5,Y.astype(bool))
# Every parameter is independently compared above, not just an aggregate loss.
print("TRAIN_PAYLOAD "+json.dumps({"model":MODEL,"epochs":epochs,"elapsed_ms":elapsed,
      "initial_loss":initial_loss,"loss":loss,"predictions":predictions.ravel()[:8].tolist(),
      "max_parameter_error":max_parameter_error,"max_prediction_error":max_prediction_error,
      "verified_parameters":sum(a.size for a in parameters),"verified_predictions":predictions.size,"graph":stats}))
