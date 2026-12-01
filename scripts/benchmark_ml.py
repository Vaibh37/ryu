"""Benchmark trusted deterministic NumPy and CPU PyTorch code on Ryū 0.7.2."""
import argparse
import concurrent.futures
import json
import math
import statistics
import sys
import time
from http_client import request_json

WORKLOADS = {
    "numpy_mse": (
        """import numpy as np
a = np.array([1.,2.,3.,4.])
b = np.array([1.,4.,2.,0.])
print(float(np.mean((a-b)**2)))""", 5.25,
    ),
    "numpy_matmul": (
        """import numpy as np, json
a = np.array([[1.,2.],[3.,4.]])
b = np.array([[2.,0.],[1.,3.]])
print(json.dumps((a@b).tolist()))""", [[4.,6.],[10.,12.]],
    ),
    "torch_autograd": (
        """import torch, json
assert torch.version.cuda is None
torch.set_num_threads(1)
x = torch.tensor([1.,2.,3.], requires_grad=True)
loss = (x*x).sum()
loss.backward()
print(json.dumps(x.grad.tolist()))""", [2.,4.,6.],
    ),
    "torch_attention": (
        """import torch, json
assert torch.version.cuda is None
torch.set_num_threads(1)
q = torch.tensor([[1.,0.]])
k = torch.tensor([[0.,1.],[0.,1.]])
v = torch.tensor([[2.,4.],[6.,8.]])
w = torch.softmax(q@k.T/(2**0.5), dim=-1)
print(json.dumps((w@v).tolist()))""", [[4.,6.]],
    ),
}
VERSIONS = (
    "import numpy as np, torch, json; "
    "print(json.dumps({'numpy':np.__version__, 'torch':torch.__version__, 'cuda':torch.version.cuda}))"
)
IMPORT_PROBE = """import sys, time, json
already = {"numpy":"numpy" in sys.modules,"torch":"torch" in sys.modules}
start = time.perf_counter()
import numpy
numpy_ms=(time.perf_counter()-start)*1000
start=time.perf_counter()
import torch
torch_ms=(time.perf_counter()-start)*1000
print(json.dumps({"already_loaded":already,"numpy_ms":numpy_ms,"torch_ms":torch_ms}))
"""
BASE = "http://127.0.0.1:8090"


def request(path, data=None):
    return request_json(BASE + path, data)


def execute(code, memory):
    return request("/v1/execute", {"code":code,"timeout_ms":15000,"memory_mib":memory})


def equal(actual, expected):
    if type(actual) in (int,float) and type(expected) in (int,float):
        return math.isfinite(actual) and math.isclose(actual,expected,rel_tol=1e-6,abs_tol=1e-7)
    return (isinstance(actual,list) and isinstance(expected,list) and
            len(actual)==len(expected) and all(equal(a,b) for a,b in zip(actual,expected)))


def verified(code, expected, memory, require_warm, preload_enabled):
    start = time.perf_counter()
    result = execute(code,memory)
    latency = (time.perf_counter()-start)*1000
    if result.get("verdict") != "success" or result.get("output_truncated"):
        raise RuntimeError(f"{result.get('verdict')}: {result.get('stderr','')[-500:]}")
    if require_warm and result.get("execution_mode") != "warm":
        raise RuntimeError("Execution was not warm")
    expected_preload = preload_enabled and result.get("execution_mode") == "warm"
    if result.get("ml_preloaded") is not expected_preload:
        raise RuntimeError("Actual preload mode did not match the server configuration")
    if not equal(json.loads(result["stdout"]),expected):
        raise RuntimeError("Wrong numerical output")
    return latency,result


def summary(values):
    if not values:
        return {"p50_ms":None,"p95_ms":None}
    values=sorted(values)
    return {"p50_ms":round(statistics.median(values),2),
            "p95_ms":round(values[math.ceil(.95*len(values))-1],2)}


def configuration():
    health=request("/health")
    stats=request("/v1/stats")
    if health.get("status")!="ok" or health.get("version")!="0.7.2":
        raise RuntimeError("Start Ryū v0.7.2")
    if stats.get("runtime_profile")!="ml" or stats.get("max_memory_mib")!=2048 or stats.get("warm_memory_mib")!=1024:
        raise RuntimeError("Start the ML profile (RYU_PROFILE=ml)")
    if type(stats.get("ml_preload")) is not bool:
        raise RuntimeError("Server did not report ML preload configuration")
    return stats


def wait_ready():
    deadline=time.monotonic()+40
    while time.monotonic()<deadline:
        state=configuration()
        if state.get("warm_disabled"):
            raise RuntimeError("Warm pool is disabled")
        if state["warm_target"]>0 and state["warm_ready"]==state["warm_target"] and not state["running"] and not state["queued"]:
            return state
        time.sleep(.25)
    raise RuntimeError("Pool did not become ready and idle")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=12,help="Total jobs across all four workloads (multiple of 4)")
    parser.add_argument("--concurrency",type=int,default=2)
    parser.add_argument("--memory-mib",type=int,default=1024)
    parser.add_argument("--require-warm",action="store_true")
    parser.add_argument("--expect-preload", choices=("on","off"), help="Verify the server and each completed job")
    parser.add_argument("--idle-probes", type=int, default=0,
                        help="Samples per workload starting from a full ready pool (outside sustained timing)")
    parser.add_argument("--output")
    args=parser.parse_args()
    if not 4<=args.jobs<=400 or args.jobs%4 or not 1<=args.concurrency<=4 or not 32<=args.memory_mib<=2048:
        parser.error("jobs: multiple of 4 in 4..400; concurrency: 1..4; memory: 32..2048")
    if not 0<=args.idle_probes<=10:
        parser.error("idle-probes must be 0..10")
    if args.idle_probes and not args.require_warm:
        parser.error("idle probes require --require-warm")
    if args.require_warm and args.memory_mib!=1024:
        parser.error("Warm ML requests must use 1024 MiB")
    try:
        initial=configuration()
        if initial["running"] or initial["queued"]:
            raise RuntimeError("Stop competing jobs before benchmarking")
        preload_enabled=initial["ml_preload"]
        if args.expect_preload is not None and preload_enabled != (args.expect_preload=="on"):
            raise RuntimeError("Unexpected RYU_ML_PRELOAD configuration")
        version_result=execute(VERSIONS,args.memory_mib)
        if version_result.get("verdict")!="success" or version_result.get("output_truncated"):
            raise RuntimeError("ML import probe failed: "+str(version_result.get("verdict"))+" "+version_result.get("stderr","")[-500:])
        versions=json.loads(version_result["stdout"])
        if versions!={"numpy":"2.4.6","torch":"2.15.0+cpu","cuda":None}:
            raise RuntimeError(f"Unexpected runtime packages: {versions}")
        for name,(code,expected) in WORKLOADS.items():
            print("Preflight: "+name,file=sys.stderr,flush=True)
            verified(code,expected,args.memory_mib,args.require_warm,preload_enabled)
        import_probe=None
        idle_results={}
        if args.require_warm:
            wait_ready()
            probe=execute(IMPORT_PROBE,args.memory_mib)
            if (probe.get("verdict")!="success" or probe.get("output_truncated")
                or probe.get("execution_mode")!="warm" or probe.get("ml_preloaded") is not preload_enabled):
                raise RuntimeError("Import timing probe failed")
            import_probe=json.loads(probe["stdout"])
            if import_probe["already_loaded"] != {"numpy":preload_enabled,"torch":preload_enabled}:
                raise RuntimeError("Unexpected module state before imports")
            for key in ("numpy_ms","torch_ms"):
                v=import_probe[key]
                if type(v) not in (int,float) or not math.isfinite(v) or v<0:
                    raise RuntimeError("Invalid import timing")
            for name,(code,expected) in WORKLOADS.items():
                samples=[]
                for _ in range(args.idle_probes):
                    wait_ready()
                    latency,body=verified(code,expected,args.memory_mib,True,preload_enabled)
                    samples.append((latency,body.get("prepare_ms",0),body.get("elapsed_ms",0)))
                if samples:
                    idle_results[name]={"samples":len(samples),**summary([r[0] for r in samples]),
                                        "prepare_ms":summary([r[1] for r in samples]),
                                        "elapsed_ms":summary([r[2] for r in samples])}
        before=wait_ready() if args.require_warm else configuration()
    except Exception as exc:
        parser.error(str(exc))
    names=list(WORKLOADS)
    def job(index):
        name=names[index%len(names)]
        try:
            latency,result=verified(*WORKLOADS[name],args.memory_mib,args.require_warm,preload_enabled)
            return name,latency,result,None
        except Exception as exc:
            return name,None,{},str(exc)[:700]
    start=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        rows=list(pool.map(job,range(args.jobs)))
    elapsed=time.perf_counter()-start
    successes=[r for r in rows if r[3] is None]
    failures=[r for r in rows if r[3] is not None]
    report={
        "runtime":versions,"pool_before":before,
        "ml_preload":preload_enabled,"import_probe":import_probe,
        "fully_ready_pool_samples":idle_results,
        "preloaded_jobs":sum(r[2].get("ml_preloaded") is True for r in successes),
        "jobs":args.jobs,"concurrency":args.concurrency,"memory_mib":args.memory_mib,
        "successes":len(successes),"failures":len(failures),
        "elapsed_seconds":round(elapsed,3),"jobs_per_second":round(len(successes)/elapsed,3),
        **summary([r[1] for r in successes]),
        "by_workload":{name:{"successes":sum(r[0]==name for r in successes),
                             **summary([r[1] for r in successes if r[0]==name])} for name in names},
        "execution_modes":{mode:sum(r[2].get("execution_mode")==mode for r in successes) for mode in ("warm","cold")},
        "server_stage_ms":{stage:summary([r[2][stage] for r in successes if type(r[2].get(stage)) in (int,float)])
                           for stage in ("queue_ms","prepare_ms","elapsed_ms","inspect_ms","cleanup_ms","end_to_end_ms")},
        "sample_errors":[{"workload":r[0],"error":r[3]} for r in failures[:5]],
    }
    try:
        after=configuration()
        report["pool_after"]=after
        keys=("runtime_image","runtime_profile","workers","warm_target","warm_memory_mib","max_memory_mib","docker_control","ml_preload")
        report["configuration_changed"]=any(before.get(k)!=after.get(k) for k in keys)
    except Exception as exc:
        report["configuration_changed"]=True
        report["configuration_error"]=str(exc)
    output=json.dumps(report,indent=2)
    print(output)
    if args.output:
        with open(args.output,"w",encoding="utf-8") as file:
            file.write(output+"\n")
    return int(bool(failures or report["configuration_changed"]))


if __name__=="__main__":
    raise SystemExit(main())
