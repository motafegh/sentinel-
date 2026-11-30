"""Actual T1 control replay using same-invocation compiled and detector receipts."""
import hashlib,json,sys,time
from pathlib import Path
E=Path(__file__).resolve().parent
R=Path.cwd()
sys.path.insert(0,str(R/"agents"))
from src.orchestration.tool_adapters.wake import run_wake
def main():
    root=R/"data_module/data/s4-tool-static-v1"
    cases=json.loads((E.parent/"2026-11-30_tool_static_pilot/cases.json").read_text())["cases"]
    rows=[]
    for case in cases+[dict(cases[1],id="unsupported-detector-01")]:
        requested=["sentinel-nonexistent-detector"] if case["id"]=="unsupported-detector-01" else None
        start=time.monotonic()
        result=run_wake(case["files"],python=root/"wake/.venv/bin/python",compiler_cache=root/"compiler-cache",
                        requested=requested,trusted_fixture=True)
        rows.append({"case":case["id"],"seconds":round(time.monotonic()-start,3),"receipt":result})
        print(case["id"],result["completed"],result["reason"],len(result.get("executed_detectors",[])),[(o["detector"],o["suppressed"]) for o in result.get("observations",[])],str(result.get("worker_receipt",{}).get("detail",""))[:300],flush=True)
    with (E/"wake_receipts.json").open("x") as f:json.dump(rows,f,indent=2);f.write("\n")
if __name__=="__main__":main()
