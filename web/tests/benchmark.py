"""Same deterministic float64 data + list input/output for both implementations.
Each round is an isolated worker, 3 warmups + 15 samples. Kernel excludes
input/output marshaling but includes Python dispatch, graph ops/backward.
Validate each result against NumPy outside timing. No production changes.
"""
import json
import time
import numpy as np
if ENGINE == "ryu":
    import ryu_torch as torch
array_io = CASE.endswith("_ndarray")
CASE = CASE.removesuffix("_ndarray")
fused = CASE.endswith("_fused")
CASE = CASE.removesuffix("_fused")
rng = np.random.default_rng(20261205)
if CASE == "mse":
    X = rng.normal(size=8192); Y = rng.normal(size=8192)
    reference = np.mean((X - Y) ** 2)
elif CASE in ("matmul", "matmul_backward", "matmul_256","matmul_backward_256"):
    n = 256 if CASE.endswith("_256") else 128
    X = rng.normal(size=(n,n)); Y = rng.normal(size=(n,n))
    reference = X @ Y
    if CASE.startswith("matmul_backward"):
        G = np.ones((n,n), dtype=np.float64)/(n*n)
        reference = (np.mean(reference), G @ Y.T, X.T @ G)
elif CASE == "sigmoid_backward":
    X = rng.normal(size=4096); Y = rng.uniform(size=4096)
    S = 1 / (1 + np.exp(-X)); D = S - Y
    reference = (np.mean(D * D), 2 * D * S * (1-S) / X.size)
else:
    raise ValueError(CASE)
xx, yy = (X, Y) if array_io else (X.tolist(), Y.tolist())
samples = []
for i in range(18):
    start = time.perf_counter()
    if ENGINE == "ryu":
        # Only new backward case needs scopes because gradient snapshots
        # increase live data above the 1M-element budget over 18 samples.
        if CASE in ("matmul_backward","matmul_256","matmul_backward_256"):
            scope = torch.graph_scope()
            scope.__enter__()
        a = torch.tensor(xx, requires_grad=CASE in ("sigmoid_backward","matmul_backward","matmul_backward_256"))
        b = torch.tensor(yy, requires_grad=CASE.startswith("matmul_backward"))
    else:
        a = np.array(xx, dtype=np.float64); b = np.array(yy, dtype=np.float64)
    ready = time.perf_counter()
    if CASE == "mse":
        if ENGINE == "ryu" and fused:
            result = torch.mse_loss(a,b)
        else:
            d = a - b
            result = (d*d).mean()
    elif CASE in ("matmul","matmul_256"):
        result = a @ b
    elif CASE.startswith("matmul_backward"):
        loss = (a @ b).mean()
        if ENGINE == "ryu":
            loss.backward()
        else:
            g = np.ones((n,n), dtype=np.float64)/(n*n)
            ga,gb = g @ b.T, a.T @ g
    elif ENGINE == "ryu":
        if fused:
            loss = torch.sigmoid_mse_loss(a,b)
        else:
            s = a.sigmoid(); d = s-b
            loss = (d*d).mean()
        loss.backward()
    else:
        s = 1/(1+np.exp(-a)); d = s-b
        loss = (d*d).mean()
        grad = 2*d*s*(1-s)/a.size
    computed = time.perf_counter()
    if CASE == "mse":
        value = result.item()
    elif CASE in ("matmul","matmul_256"):
        value = (result.numpy() if ENGINE == "ryu" else result) if array_io else result.tolist()
        if ENGINE=="ryu" and CASE=="matmul_256":
            scope.__exit__(None,None,None)
    elif CASE.startswith("matmul_backward"):
        value = (loss.item(), a.grad.numpy(), b.grad.numpy()) if ENGINE == "ryu" else (loss.item(),ga,gb)
        if ENGINE == "ryu":
            scope.__exit__(None,None,None)
    elif ENGINE == "ryu":
        g = a.grad
        value = (loss.item(), g.numpy() if array_io else g.tolist())
    else:
        value = (loss.item(), grad if array_io else grad.tolist())
    ended = time.perf_counter()

    # Verification deliberately excluded from the timings.
    if CASE.startswith("matmul_backward"):
        for v, ref in zip(value,reference):
            assert np.allclose(v,ref,rtol=1e-10,atol=1e-12)
    elif CASE == "sigmoid_backward":
        assert np.allclose(value[0], reference[0], rtol=1e-10, atol=1e-12)
        assert np.allclose(value[1], reference[1], rtol=1e-10, atol=1e-12)
    else:
        assert np.allclose(value, reference, rtol=1e-10, atol=1e-12)
    if i >= 3:
        samples.append({"kernel_ms":(computed-ready)*1000,
                        "total_ms":(ended-start)*1000,
                        "input_ms":(ready-start)*1000,
                        "output_ms":(ended-computed)*1000})
print("BENCH_PAYLOAD " + json.dumps({"samples":samples, "numpy_version":np.__version__}))
