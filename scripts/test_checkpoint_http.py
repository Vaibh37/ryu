#!/usr/bin/env python3
"""End-to-end validation of the opt-in local Rust checkpoint API."""
import concurrent.futures
import http.client
import json
import math
import os
import statistics
import time
import urllib.error
import urllib.request

BASE="http://127.0.0.1:18090"
TOKEN=os.environ["RYU_API_TOKEN"]
HEADERS={"Authorization":"Bearer "+TOKEN,"Content-Type":"application/json"}


def call(path,body=None,auth=True,timeout=110):
    req=urllib.request.Request(BASE+path,
        data=None if body is None else json.dumps(body).encode(),
        headers=HEADERS if auth else {"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req,timeout=timeout) as r:
            return r.status,json.load(r)
    except urllib.error.HTTPError as e:
        # Axum's extractor rejections may be plain text; preserve status.
        raw=e.read(8192)
        try:
            detail=json.loads(raw)
        except (ValueError,UnicodeError):
            detail={"error":raw.decode("utf-8","replace")}
        return e.code,detail


def execute(code,stdin="",timeout=3000,memory=1024):
    started=time.monotonic()
    status,r=call("/v1/execute/torch",{"code":code,"stdin":stdin,
        "timeout_ms":timeout,"memory_mib":memory})
    if status!=200:
        raise AssertionError((status,r))
    assert r["execution_mode"]=="checkpoint" and r["ml_preloaded"]
    assert r["sandbox_runtime"]=="runsc" and r["runtime"]=="ml"
    return r,(time.monotonic()-started)*1000


def main():
    time.sleep(1)  # health has a separate, deliberately small budget
    status,health=call("/health")
    assert status==200 and health["backend"]=="checkpoint"
    assert call("/v1/execute/torch",{"code":"pass"},auth=False)[0]==401
    assert call("/v1/execute/torch",{"code":"pass","memory_mib":512})[0]==422
    assert call("/v1/execute/torch",{"code":"pass","memory_mib":1024,"network":True})[0]==422
    assert call("/v1/execute/python",{"code":"pass","memory_mib":1024})[0]==404
    # Saturate the service-wide request budget using rejected, non-executing
    # requests. Invalid input must never reach the broker or evade admission.
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        statuses=list(pool.map(lambda i:call(
            "/v1/execute" if i%2 else "/v1/execute/torch",
            {"code":"pass","memory_mib":512})[0],range(64)))
    assert set(statuses)<={422,429} and 429 in statuses,(statuses,)
    time.sleep(3)  # allow full budget recovery
    prefix="from pathlib import Path; assert not Path('/tmp/previous').exists(); Path('/tmp/previous').write_text('private'); "
    workloads=[
        ("torch_grad",prefix+"import torch; x=torch.tensor([1.,2.,3.],requires_grad=True); (x*x).sum().backward(); print(x.grad.tolist())","", "[2.0, 4.0, 6.0]\n"),
        ("torch_attention",prefix+"import torch; q=torch.tensor([[[[1.,0.],[0.,1.]]]]); print(float(torch.nn.functional.scaled_dot_product_attention(q,q,q).sum()))","", "2.0\n"),
        ("numpy",prefix+"import numpy as np; print(float(np.mean((np.array([1,2])-np.array([2,3]))**2)))","","1.0\n"),
        ("stdin",prefix+"import sys; print(sys.stdin.read(),end='')","checkpoint input\n","checkpoint input\n"),
    ]
    def job(i):
        name,code,input_data,expected=workloads[i%len(workloads)]
        r,elapsed=execute(code,input_data)
        assert r["verdict"]=="success" and r["stdout"]==expected and r["stderr"]=="",(name,r)
        return name,elapsed,r["prepare_ms"],r["elapsed_ms"],r["cleanup_ms"],r["id"]

    # Saturated concurrency, bounded Rust ingress and broker worker limits.
    began=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(job,range(40)))
    assert len({r[5] for r in results})==40
    elapsed=time.monotonic()-began
    lat=sorted(r[1] for r in results)
    data={"successes":len(results),"concurrency":4,"workers":2,
          "p50_ms":round(statistics.median(lat),2),"p95_ms":round(lat[math.ceil(.95*len(lat))-1],2),
          "prepare_p50_ms":round(statistics.median(r[2] for r in results),2),
          "execute_p50_ms":round(statistics.median(r[3] for r in results),2),
          "cleanup_p50_ms":round(statistics.median(r[4] for r in results),2),
          "jobs_per_second":round(len(results)/elapsed,3)}
    print("CHECKPOINT_HTTP_STRESS",json.dumps(data),flush=True)

    # Additional sustained batches share the same broker and checkpoint.
    # Never use untrusted external inputs or raise the configured worker cap.
    all_ids={r[5] for r in results}
    for batch in range(3):
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            extended=list(pool.map(job,range(40)))
        ids={r[5] for r in extended}
        assert len(ids)==40 and not ids.intersection(all_ids)
        all_ids.update(ids)
    assert len(all_ids)==160
    print("CHECKPOINT_SUSTAINED_OK",len(all_ids),flush=True)

    # Negative verdicts and failure recovery.
    r,_=execute("while True: pass",timeout=200)
    assert r["verdict"]=="time_limit_exceeded",r
    r,_=execute("while True: print('x'*8192)")
    assert r["verdict"]=="output_limit_exceeded" and r["output_truncated"],r
    assert len(r["stdout"].encode())+len(r["stderr"].encode())<=65536
    r,_=execute("raise RuntimeError('fixed-error')")
    assert r["verdict"]=="runtime_error" and "fixed-error" in r["stderr"],r
    r,_=execute("import os; print(os.getuid()); print(os.getgid()); print(os.environ.get('RYU_API_TOKEN'))")
    assert r["verdict"]=="success" and r["stdout"]=="65534\n65534\nNone\n",r

    r,_=execute("""import pathlib,socket
assert not pathlib.Path('/tmp/previous').exists()
assert not pathlib.Path('/var/run/docker.sock').exists()
try: pathlib.Path('/usr/local/bin/ryu-test').write_text('x')
except OSError: pass
else: raise AssertionError('writable root')
assert all(name=='lo' for _,name in socket.if_nameindex())
print('safe')
""")
    assert r["verdict"]=="success" and r["stdout"]=="safe\n",r

    # A bounded allocation exceeding the 1 GiB cgroup must not complete.
    # Each touched allocation is guest-only; the host cgroup was checked
    # independently by the broker before dispatch.
    r,_=execute("""blocks=[]
for _ in range(96):
    chunk=bytearray(16*1024*1024)
    for offset in range(0,len(chunk),4096):
        chunk[offset]=1
    blocks.append(chunk)
print('unexpected-allocation-success')
""",timeout=15000)
    assert r["verdict"]=="memory_limit_exceeded" or (
        r["verdict"]=="runtime_error" and "MemoryError" in r["stderr"]),r
    assert "unexpected-allocation-success" not in r["stdout"]
    r,_=execute("print('recovered')")
    assert r["verdict"]=="success" and r["stdout"]=="recovered\n",r
    print("CHECKPOINT_MEMORY_BOUND_OK",flush=True)

    # Abandoned HTTP request: job must still own cleanup and bounded admission.
    c=http.client.HTTPConnection("127.0.0.1",18090,timeout=.12)
    c.request("POST","/v1/execute/torch",json.dumps({"code":"import time; time.sleep(.5); print(1)","memory_mib":1024,"timeout_ms":3000}),HEADERS)
    try:
        c.getresponse()
    except TimeoutError:
        pass
    finally:
        c.close()
    deadline=time.monotonic()+15
    while time.monotonic()<deadline:
        status,s=call("/v1/stats")
        if status==200 and s["running"]==0 and s["queued"]==0:
            break
        time.sleep(.1)
    else:
        raise AssertionError("job did not drain")
    r,_=execute("print(42)")
    assert r["verdict"]=="success" and r["stdout"]=="42\n"
    assert call("/health")[0]==200
    print("CHECKPOINT_HTTP_FAILURES_OK",flush=True)


if __name__=="__main__":
    main()
