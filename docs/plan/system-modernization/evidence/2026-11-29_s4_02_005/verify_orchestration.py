"""Validate exact delta, origin/hash fields and offline host install plan."""
import argparse,hashlib,json,re,subprocess,tempfile,tomllib
from pathlib import Path
EV=Path(__file__).resolve().parent
def main():
    a=argparse.ArgumentParser();a.add_argument("--uv",required=True);a.add_argument("--python",default="/usr/bin/python3.12");a.add_argument("--output",type=Path,required=True);args=a.parse_args()
    p=EV/"orchestration";lock=p/"uv.lock";digest=hashlib.sha256(lock.read_bytes()).hexdigest()
    entries=tomllib.loads(lock.read_text())["package"]
    for x in entries:
        expected={"virtual":"."} if x["name"]=="sentinel-agents-orchestration-candidate" else {"registry":"https://download.pytorch.org/whl/cpu"} if x["name"]=="torch" else {"registry":"https://pypi.org/simple"}
        assert x["source"]==expected
        for f in [*x.get("wheels",[]),*([x["sdist"]] if "sdist" in x else [])]:
            allowed=("https://download-r2.pytorch.org/whl/cpu/","https://download.pytorch.org/whl/cpu/") if x["name"]=="torch" else ("https://files.pythonhosted.org/",)
            assert f["url"].startswith(allowed) and re.fullmatch(r"sha256:[0-9a-f]{64}",f["hash"])
    with tempfile.TemporaryDirectory(prefix="sentinel-orchestration-check-") as cache:
        cmd=[args.uv,"--no-config","--cache-dir",cache]
        subprocess.run(cmd+["lock","--check","--offline","--python",args.python],cwd=p,check=True,timeout=30)
        r=subprocess.run(cmd+["sync","--locked","--offline","--no-build","--dry-run","--python",args.python],cwd=p,capture_output=True,text=True,check=True,timeout=30)
    plan=r.stdout+"\n"+r.stderr;pairs=re.findall(r"^\s*\+ ([\w.-]+)==(\S+)\s*$",plan,re.M)
    actual=dict(pairs);assert len(actual)==len(pairs)==int(re.search(r"Would install (\d+) packages",plan)[1])
    baseline=json.loads((EV/"web_verification.json").read_text())["installation_plan"]
    changes=json.loads((EV/"orchestration_requested.json").read_text())
    changes.update({"certifi":{"old":"2026.10.18","new":"2026.10.19"},"langchain-protocol":{"old":"0.0.15","new":"0.0.20"}})
    added={"httpcore2":"2.16.2","httpx2":"2.16.2","truststore":"0.10.5"}
    assert not set(baseline)-set(actual) and {k:v for k,v in actual.items() if k not in baseline}==added
    assert {k:{"old":baseline[k],"new":v} for k,v in actual.items() if k in baseline and v!=baseline[k]}==changes
    assert hashlib.sha256(lock.read_bytes()).hexdigest()==digest and not (p/".venv").exists()
    result={"lock_sha256":digest,"host_packages":len(actual),"changes":changes,"added":added,"installation_plan":actual,"offline_check":"PASS","security_acceptance":False}
    with args.output.open("x") as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print("verified",len(actual),"packages",len(changes),"changes",len(added),"added")
if __name__=="__main__":
    if not __debug__:raise RuntimeError("assertions required")
    main()
