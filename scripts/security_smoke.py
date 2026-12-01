"""Live authenticated runtime smoke test using only trusted fixtures. No attack or production traffic."""
import argparse
import json
import urllib.error
from http_client import request_json, credential

BASE = "http://127.0.0.1:8090"
MEM = {"python":256,"numpy":512,"torch":1024}


def expect_error(path, data, token, status):
    try:
        request_json(BASE+path, data, token=token, timeout=10)
    except urllib.error.HTTPError as exc:
        if exc.code == status:
            return
        raise RuntimeError(f"Expected HTTP {status}, got {exc.code}") from exc
    raise RuntimeError(f"Expected HTTP {status}, got success")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-runtime", choices=("runc","runsc"), required=True)
    args=parser.parse_args()
    try:
        token=credential()
        wrong=("0" if token[0]!="0" else "1")+token[1:]
        for path,payload in (("/health",None),("/v1/stats",None),
                ("/v1/execute/python",{"code":"pass"}),
                ("/v1/execute/numpy",{"code":"pass"}),
                ("/v1/execute/torch",{"code":"pass"})):
            expect_error(path,payload,None,401)
            expect_error(path,payload,wrong,401)
        health=request_json(BASE+"/health")
        if health.get("version")!="0.7.2" or health.get("status")!="ok":
            raise RuntimeError("Expected healthy Ryū 0.7.2")
        state=request_json(BASE+"/v1/stats")
        if (state.get("runtime_profile")!="multi" or state.get("sandbox_runtime")!=args.expect_runtime
                or state.get("cleanup_uncertain") is not False):
            raise RuntimeError("Wrong multi-profile sandbox runtime or cleanup uncertain")
        expect_error("/v1/execute/python",{"code":"pass","sandbox_runtime":"runc"},token,422)
        results={}
        codes={
            "python":"import os; assert 'RYU_API_TOKEN' not in os.environ; print(sum(range(10)))",
            "numpy":"import os,numpy as np; assert 'RYU_API_TOKEN' not in os.environ; print(int(np.dot([1,2],[3,4])))",
            "torch":"import os,torch; assert 'RYU_API_TOKEN' not in os.environ; print(int(torch.tensor([1,2,3]).sum()))",
        }
        for lane,memory in MEM.items():
            for mem,mode in ((memory,"warm"),(memory//2,"cold")):
                # Torch cold at 512 MiB may fail imports; use an ordinary
                # trusted Python expression to test explicit cold isolation.
                code=codes[lane] if mode=="warm" else codes["python"]
                expected={"python":"45","numpy":"11","torch":"6"}[lane] if mode=="warm" else "45"
                result=request_json(BASE+"/v1/execute/"+lane,
                    {"code":code,"timeout_ms":15000,"memory_mib":mem})
                if (result.get("verdict")!="success" or result.get("runtime")!=lane
                        or result.get("sandbox_runtime")!=args.expect_runtime
                        or result.get("execution_mode")!=mode
                        or result.get("output_truncated") is not False
                        or result.get("stdout","").strip()!=expected):
                    raise RuntimeError("Execution check failed for "+lane+"/"+mode)
                results[lane+"/"+mode]={"sandbox_runtime":result["sandbox_runtime"],"verified":True,
                    "end_to_end_ms":result.get("end_to_end_ms")}
        after=request_json(BASE+"/v1/stats")
        if after.get("cleanup_uncertain") is not False or after.get("sandbox_runtime")!=args.expect_runtime:
            raise RuntimeError("Runtime changed or cleanup became uncertain")
        print(json.dumps({"version":"0.7.2","authentication_checks":10,
            "client_runtime_override_rejected":True,"sandbox_runtime":args.expect_runtime,
            "successful_execution_checks":len(results),"results":results,
            "scope":"Local trusted fixtures; not a penetration test or production security certification."},indent=2))
    except (OSError,ValueError,RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
