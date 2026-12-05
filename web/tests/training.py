"""Identical deterministic 2-layer XOR training, no server ML execution."""
import json
import time
import numpy as np
X = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=np.float64)
Y = np.array([[0],[1],[1],[0]], dtype=np.float64)
initial = (np.array([[.3,-1.2,.7,.5],[-1.2,.5,.8,-.6]]),
           np.array([.1,-.4,.5,.6]),np.array([[.8],[-.7],[1.2],[-.8]]),np.array([.1]))
epochs = 1000
lr = 2.
sigmoid=lambda x: 1/(1+np.exp(-x))
if ENGINE == "ryu":
    import ryu_torch as torch
    X_, Y_ = torch.tensor(X), torch.tensor(Y)
    W,b,V,c = [torch.tensor(p,requires_grad=True) for p in initial]
    initial_stats = torch.graph_stats()
    peak_nodes, peak_values = 0,0
    start = time.perf_counter()
    for epoch in range(epochs):
        with torch.graph_scope():
            h=(X_@W+b).sigmoid()
            p=(h@V+c).sigmoid()
            d=p-Y_
            loss=(d*d).mean()
            loss.backward()
            # Only sample graph size on first/last epoch to avoid benchmark noise.
            if epoch in (0,epochs-1):
                st=torch.graph_stats()
                peak_nodes=max(peak_nodes,st["nodes"])
                peak_values=max(peak_values,st["values"])
        assert torch.sgd_step(lr)==4
    elapsed=(time.perf_counter()-start)*1000
    assert torch.graph_stats()==initial_stats
    with torch.graph_scope():
        predictions=((X_@W+b).sigmoid()@V+c).sigmoid().numpy()
    final_stats=torch.graph_stats()
    # Stale handles must not alias newly allocated tensors.
    with torch.graph_scope():
        stale=torch.tensor(99)
    with torch.graph_scope():
        replacement=torch.tensor(100)
        assert replacement.item()==100
        try: stale.item()
        except Exception as err: assert "handle" in str(err)
        else: raise AssertionError("stale handle reused")
    stats={"initial":initial_stats,"final":final_stats,"sampled_peak_nodes":peak_nodes,"sampled_peak_values":peak_values}
else:
    W,b,V,c=[x.copy() for x in initial]
    start=time.perf_counter()
    for epoch in range(epochs):
        h=sigmoid(X@W+b); p=sigmoid(h@V+c)
        d=2*(p-Y)/Y.size*p*(1-p)
        dh=(d@V.T)*h*(1-h)
        W-=lr*(X.T@dh); b-=lr*dh.sum(0)
        V-=lr*(h.T@d); c-=lr*d.sum(0)
    elapsed=(time.perf_counter()-start)*1000
    predictions=sigmoid(sigmoid(X@W+b)@V+c)
    stats=None
loss=float(np.mean((predictions-Y)**2))
assert loss<.005
assert np.array_equal(predictions>=.5,Y.astype(bool))
print("TRAIN_PAYLOAD "+json.dumps({"epochs":epochs,"elapsed_ms":elapsed,"loss":loss,
      "predictions":predictions.ravel().tolist(),"graph":stats}))
