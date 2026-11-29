"""Verify narrow patch candidate source origins and exact host install delta."""
import argparse,hashlib,json,re,subprocess,tempfile,tomllib
from pathlib import Path
EV=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    a=argparse.ArgumentParser();a.add_argument("--uv",required=True);a.add_argument("--output",type=Path,required=True);a.add_argument("--python",default="/usr/bin/python3.12");args=a.parse_args()
    p=EV/"web";lock=p/"uv.lock";digest=sha(lock)
    entries=tomllib.loads(lock.read_text())["package"]
    for x in entries:
        expected={"virtual":"."} if x["name"]=="sentinel-agents-web-candidate" else {"registry":"https://download.pytorch.org/whl/cpu"} if x["name"]=="torch" else {"registry":"https://pypi.org/simple"}
        assert x["source"]==expected
        for f in [*x.get("wheels",[]),*([x["sdist"]] if "sdist" in x else [])]:
            allowed=("https://download-r2.pytorch.org/whl/cpu/","https://download.pytorch.org/whl/cpu/") if x["name"]=="torch" else ("https://files.pythonhosted.org/",)
            assert f["url"].startswith(allowed) and re.fullmatch(r"sha256:[0-9a-f]{64}",f["hash"])
    with tempfile.TemporaryDirectory(prefix="sentinel-tranche-check-") as cache:
        cmd=[args.uv,"--no-config","--cache-dir",cache]
        subprocess.run(cmd+["lock","--check","--offline","--python",args.python],cwd=p,check=True,timeout=30)
        r=subprocess.run(cmd+["sync","--locked","--offline","--no-build","--dry-run","--python",args.python],cwd=p,capture_output=True,text=True,check=True,timeout=30)
    plan=r.stdout+"\n"+r.stderr;pairs=re.findall(r"^\s*\+ ([\w.-]+)==(\S+)\s*$",plan,re.M)
    actual=dict(pairs);assert len(actual)==len(pairs)==int(re.search(r"Would install (\d+) packages",plan)[1])
    baseline=json.loads((EV.parent/"2026-11-29_s4_02_004/verification.json").read_text())["installation_plan"]
    changes=json.loads((EV/"web_requested.json").read_text())
    assert set(actual)-set(baseline)=={"opentelemetry-api"} and not set(baseline)-set(actual)
    assert actual["opentelemetry-api"]=="1.45.2"
    assert {k:{"old":baseline[k],"new":v} for k,v in actual.items() if k in baseline and v!=baseline[k]}==changes
    assert sha(lock)==digest
    result={"lock_sha256":digest,"host_packages":len(actual),"changes":changes,"added":{"opentelemetry-api":actual["opentelemetry-api"]},"installation_plan":actual,"offline_check":"PASS","security_acceptance":False}
    with args.output.open("x") as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print("verified",len(actual),"packages",len(changes),"changes")
if __name__=="__main__":
    if not __debug__:raise RuntimeError("assertions required")
    main()
