"""Ryū 0.6 mixed ML benchmark, with explicit runtime routes and module checks."""
import argparse
import concurrent.futures
import json
import sys
import time

from benchmark_ml import WORKLOADS, request, equal, summary

MEM = {"python":256,"numpy":512,"torch":1024}
PROBES = {
    "python": (
        "import sys, json; print(json.dumps([int('numpy' in sys.modules),int('torch' in sys.modules),sum(range(10))]))",
        [0,0,45],
    ),
    "numpy": (
        """import sys, json
flags=[int('numpy' in sys.modules),int('torch' in sys.modules)]
import numpy as np
assert np.__version__=='2.4.6'
print(json.dumps(flags+[float(np.dot([1,2],[3,4]))]))""", [1,0,11.0],
    ),
    "torch": (
        """import sys, json
flags=[int('numpy' in sys.modules),int('torch' in sys.modules)]
import numpy as np, torch
assert np.__version__=='2.4.6' and torch.__version__=='2.15.0+cpu' and torch.version.cuda is None
print(json.dumps(flags+[torch.tensor([1,2]).sum().item()]))""", [1,1,3],
    ),
}


def configuration():
    state=request("/v1/stats")
    if state.get("runtime_profile")!="multi" or not isinstance(state.get("pools"),dict):
        raise RuntimeError("Start Ryū with RYU_PROFILE=multi")
    if state.get("cleanup_uncertain") is not False:
        raise RuntimeError("Service cleanup is uncertain")
    if state.get("memory_ceiling_mib",8193)>8192:
        raise RuntimeError("Unexpected multi memory ceiling")
    for lane,memory in MEM.items():
        p=state["pools"][lane]
        if (p.get("ml_preload") is not (lane!="python") or
            p.get("warm_memory_mib")!=memory or p.get("warm_disabled") or
            p.get("warm_target",0)<1):
            raise RuntimeError("Unexpected configuration for "+lane)
    return state


def wait_ready():
    deadline=time.monotonic()+40
    while time.monotonic()<deadline:
        s=configuration()
        if not s["running"] and not s["queued"] and all(
            x["warm_ready"]==x["warm_target"] and not x["warm_preparing"]
            for x in s["pools"].values()):
            return s
        time.sleep(.2)
    raise RuntimeError("Pools did not become ready and idle")


def run(lane,code,expected):
    start=time.perf_counter()
    r=request("/v1/execute/"+lane,{"code":code,"timeout_ms":15000,"memory_mib":MEM[lane]})
    latency=(time.perf_counter()-start)*1000
    if r.get("verdict")!="success" or r.get("output_truncated"):
        raise RuntimeError(str(r.get("verdict"))+": "+r.get("stderr","")[-500:])
    if r.get("runtime")!=lane or r.get("execution_mode")!="warm" or r.get("ml_preloaded") is not (lane!="python"):
        raise RuntimeError("Wrong route, warm mode or preload")
    if not equal(json.loads(r["stdout"]),expected):
        raise RuntimeError("Incorrect numerical result")
    return latency,r


def fingerprint(state):
    return (state["workers"], state["docker_control"],state["sandbox_runtime"],state["memory_ceiling_mib"],
            tuple((name,p["runtime_image"],p["warm_target"],p["warm_memory_mib"],p["max_memory_mib"],p["ml_preload"])
                  for name,p in sorted(state["pools"].items())))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=12,help="Total ML jobs, multiple of four")
    parser.add_argument("--concurrency",type=int,default=2)
    parser.add_argument("--output")
    args=parser.parse_args()
    if not 4<=args.jobs<=400 or args.jobs%4 or not 1<=args.concurrency<=4:
        parser.error("jobs must be a multiple of four in 4..400; concurrency 1..4")
    try:
        health=request("/health")
        if health.get("version")!="0.7.2" or health.get("status")!="ok":
            raise RuntimeError("Start Ryū v0.7.2")
        initial=wait_ready()
        probes={}
        for lane,(code,expected) in PROBES.items():
            print("Preflight: "+lane,file=sys.stderr,flush=True)
            wait_ready()
            latency,body=run(lane,code,expected)
            probes[lane]={"latency_ms":round(latency,2),
                          "module_and_numeric_values":json.loads(body["stdout"])}
        before=wait_ready()
        if fingerprint(initial)!=fingerprint(before):
            raise RuntimeError("Configuration changed during preflight")
    except Exception as exc:
        parser.error(str(exc))
    names=list(WORKLOADS)
    def task(index):
        name=names[index%len(names)]
        lane=name.split("_",1)[0]
        try:
            latency,result=run(lane,*WORKLOADS[name])
            return name,latency,result,None
        except Exception as exc:
            return name,None,{},str(exc)[:800]
    start=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        rows=list(pool.map(task,range(args.jobs)))
    elapsed=time.perf_counter()-start
    ok=[row for row in rows if row[3] is None]
    failures=[row for row in rows if row[3] is not None]
    report={
        "version":"0.7.2","pool_before":before,
        "note":"Same four ML workloads as 0.4/0.5. NumPy uses 512 MiB; Torch uses 1024 MiB. Different standby configuration; not an isolated version-only comparison.",
        "preflight":probes,"jobs":args.jobs,"concurrency":args.concurrency,
        "successes":len(ok),"failures":len(failures),"elapsed_seconds":round(elapsed,3),
        "jobs_per_second":round(len(ok)/elapsed,3),**summary([r[1] for r in ok]),
        "by_workload":{name:{"successes":sum(r[0]==name for r in ok),
                            **summary([r[1] for r in ok if r[0]==name])} for name in names},
        "runtime_jobs":{lane:sum(r[2]["runtime"]==lane for r in ok) for lane in MEM},
        "preloaded_jobs":sum(r[2].get("ml_preloaded") is True for r in ok),
        "server_stage_ms":{stage:summary([r[2][stage] for r in ok if type(r[2].get(stage)) in (int,float)])
                           for stage in ("queue_ms","prepare_ms","elapsed_ms","inspect_ms","cleanup_ms","end_to_end_ms")},
        "sample_errors":[{"workload":row[0],"error":row[3]} for row in failures[:5]],
    }
    try:
        after=configuration()
        report["pool_after"]=after
        report["configuration_changed"]=fingerprint(before)!=fingerprint(after)
    except Exception as exc:
        report["configuration_changed"]=True
        report["configuration_error"]=str(exc)
    result=json.dumps(report,indent=2)
    print(result)
    if args.output:
        with open(args.output,"w",encoding="utf-8") as f:
            f.write(result+"\n")
    return int(bool(failures or report["configuration_changed"]))


if __name__=="__main__":
    raise SystemExit(main())
