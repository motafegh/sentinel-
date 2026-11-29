"""Compare host install plans with prior observed closure and verify artifact origin."""
import argparse,hashlib,json,re,subprocess,tempfile,tomllib
from pathlib import Path
EV=Path(__file__).resolve().parent
PREV=EV.parent/"2026-11-28_s4_02_002"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    a=argparse.ArgumentParser();a.add_argument("--uv",required=True);a.add_argument("--output",type=Path,required=True);a.add_argument("--python",default="/usr/bin/python3.12");args=a.parse_args()
    baseline=json.loads((PREV/"runtime_closure.json").read_text())["packages"]
    results={}
    for profile in ("parity","cpu"):
        p=EV/profile;lock=p/"uv.lock";original=sha(lock)
        entries=tomllib.loads(lock.read_text())["package"]
        for x in entries:
            expected={"virtual":"."} if x["name"]==f"sentinel-agents-{profile}-candidate" else {"registry":"https://download.pytorch.org/whl/cpu"} if profile=="cpu" and x["name"]=="torch" else {"registry":"https://pypi.org/simple"}
            assert x["source"]==expected
            for f in [*x.get("wheels",[]),*([x["sdist"]] if "sdist" in x else [])]:
                allowed=("https://download-r2.pytorch.org/whl/cpu/","https://download.pytorch.org/whl/cpu/") if profile=="cpu" and x["name"]=="torch" else ("https://files.pythonhosted.org/",)
                assert f["url"].startswith(allowed) and re.fullmatch(r"sha256:[0-9a-f]{64}",f["hash"])
        with tempfile.TemporaryDirectory(prefix="sentinel-profile-check-") as cache:
            cmd=[args.uv,"--no-config","--cache-dir",cache]
            subprocess.run(cmd+["lock","--check","--offline","--python",args.python],cwd=p,check=True,timeout=30)
            r=subprocess.run(cmd+["sync","--locked","--offline","--no-build","--dry-run","--python",args.python],cwd=p,capture_output=True,text=True,check=True,timeout=30)
        plan=r.stdout+"\n"+r.stderr
        pairs=re.findall(r"^\s*\+ ([\w.-]+)==(\S+)\s*$",plan,re.M)
        actual=dict(pairs);assert len(actual)==len(pairs)==int(re.search(r"Would install (\d+) packages",plan)[1])
        changed={k:{"old":baseline[k]["version"],"new":actual[k]} for k in sorted(actual.keys()&baseline.keys()) if baseline[k]["version"]!=actual[k]}
        removed=sorted(baseline.keys()-actual.keys());added=sorted(actual.keys()-baseline.keys())
        assert not added and sha(lock)==original and not (p/".venv").exists()
        if profile=="parity":assert not changed and not removed
        else:assert changed=={"torch":{"old":"2.11.0","new":"2.11.0+cpu"}} and len(removed)==19 and all(k.startswith(("cuda-","nvidia-")) or k=="triton" for k in removed)
        results[profile]={"manifest_sha256":sha(p/"pyproject.toml"),"lock_sha256":original,"lock_entries":len(entries),"host_packages":len(actual),"changed":changed,"added":added,"removed":removed,"source_and_hash_fields":"PASS","offline_lock_and_no_build_dry_run":"PASS","installation_plan":actual}
        print(profile,len(actual),len(changed),len(removed))
    with args.output.open("x") as f:json.dump(results,f,indent=2,sort_keys=True);f.write("\n")
if __name__=="__main__":
    if not __debug__:raise RuntimeError("assertions required")
    main()
