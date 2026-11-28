from pathlib import Path
import json, hashlib, subprocess as sp, tempfile, shutil, concurrent.futures
repo=Path.cwd()
base=repo/"data_module/data"
ledger=base/"s4-dive-observations-v1"
out=base/"s4-dive-primary-review-v1"
ev=repo/"docs/plan/system-modernization/evidence/2026-11-28_s4_03_l3b0c"
helper=ev.parent/"2026-11-27_s4_03_l1b/return_inventory_capture.py"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m=json.loads((ledger/"manifest.json").read_text())
q=json.loads((ledger/"review_queue.json").read_text())
assert sha(ledger/"review_queue.json")==m["artifacts"]["review_queue.json"]["sha256"]
assert len(q["cases"])==len({x["group_id"] for x in q["cases"]})==21
def guard():
    assert sha(base/"r4-v2-build/source_claims.jsonl")==m["input_claims_sha256"]
    assert sha(base/"exports/sentinel-r4-vnext-v3/ml_targets.parquet")==m["input_targets_sha256"]
guard()
assert sp.run(["git","check-ignore","-q",str(out/"inventory.json")]).returncode==0
out.mkdir(mode=0o700,exist_ok=False)
def run(x):
    src=repo/x["source_path"]
    assert sha(src)==x["contract_id"]
    v=x["compiler_version"]
    compiler=Path.home()/".solc-select/artifacts"/("solc-"+v)/("solc-"+v)
    with tempfile.TemporaryDirectory(prefix="sentinel-l3b0c-") as tmp:
        p=Path(tmp);home=p/"home";home.mkdir();target=p/"target.sol";shutil.copyfile(src,target)
        env={"HOME":str(home),"PATH":"/usr/local/bin:/usr/bin:/bin","LANG":"C.UTF-8","PYTHONNOUSERSITE":"1","PYTHONDONTWRITEBYTECODE":"1","OMP_NUM_THREADS":"1"}
        cmd=["unshare","-Urn","--",str(repo/"agents/.venv/bin/python"),str(helper),"--compiler",str(compiler),"--source",str(target)]
        try:
            r=sp.run(cmd,cwd=p,env=env,text=True,capture_output=True,timeout=30)
            result=json.loads(r.stdout.splitlines()[-1]) if r.returncode==0 else {"status":"PROCESS_FAILED"}
            result["exit_code"]=r.returncode
            result["stderr_sha256"]=hashlib.sha256(r.stderr.encode()).hexdigest()
        except sp.TimeoutExpired:
            result={"status":"TIMEOUT"}
        except (ValueError,IndexError) as exc:
            result={"status":"OUTPUT_INVALID","error_type":type(exc).__name__}
    result["case_id"]=x["case_id"]
    print(x["case_id"],result["status"],len(result.get("functions",[])),len(result.get("direct_candidates",[])),len(result.get("unused_return_detector_findings",[])),flush=True)
    return result
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    results=list(pool.map(run,q["cases"]))
guard()
(out/"inventory.json").write_text(json.dumps({"queue_sha256":sha(ledger/"review_queue.json"),"helper_sha256":sha(helper),"results":results},indent=2)+"\n")
print("inventory saved",sha(out/"inventory.json"),flush=True)
