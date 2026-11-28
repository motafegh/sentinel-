"""Check frozen uv candidate and compare its actual host install plan with observed closure."""
import argparse, hashlib, json, re, subprocess, tempfile, tomllib
from pathlib import Path

EV=Path(__file__).resolve().parent

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--uv",required=True)
    p.add_argument("--python",default="/usr/bin/python3.12")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    candidate=EV/"candidate"
    expected=json.loads((EV/"candidate_input.json").read_text())
    assert sha(candidate/"pyproject.toml")==expected["candidate_sha256"]
    lock=candidate/"uv.lock"
    original=sha(lock)
    data=tomllib.loads(lock.read_text())
    assert all(x["source"] in ({"registry":"https://pypi.org/simple"},{"virtual":"."}) for x in data["package"])
    for package in data["package"]:
        for artifact in [*package.get("wheels",[]), *([package["sdist"]] if "sdist" in package else [])]:
            assert artifact["url"].startswith("https://files.pythonhosted.org/")
            assert re.fullmatch(r"sha256:[0-9a-f]{64}",artifact["hash"])
    with tempfile.TemporaryDirectory(prefix="sentinel-uv-check-") as tmp:
        cmd=[args.uv,"--no-config","--cache-dir",tmp]
        subprocess.run(cmd+["lock","--check","--offline","--python",args.python],cwd=candidate,check=True,timeout=30)
        r=subprocess.run(cmd+["sync","--locked","--offline","--dry-run","--no-install-project","--python",args.python],cwd=candidate,check=True,capture_output=True,text=True,timeout=30)
    plan=r.stdout+"\n"+r.stderr
    entries=re.findall(r"^\s*\+ ([a-zA-Z0-9_.-]+)==([^\s]+)\s*$",plan,re.M)
    selected=dict(entries)
    count=int(re.search(r"Would install (\d+) packages",plan)[1])
    assert len(entries)==len(selected)==count
    observed=json.loads((EV/"runtime_closure.json").read_text())["packages"]
    differences={k:{"observed":observed[k]["version"],"locked":selected[k]} for k in sorted(selected.keys() & observed.keys()) if observed[k]["version"]!=selected[k]}
    assert sha(lock)==original and not (candidate/".venv").exists()
    result={"uv":subprocess.check_output([args.uv,"--version"],text=True).strip(),"lock_sha256":original,
            "lock_entries":len(data["package"]),"selected_host_packages":count,"observed_closure_packages":len(observed),
            "changed_common_versions":differences,"lock_only":sorted(selected.keys()-observed.keys()),"observed_only":sorted(observed.keys()-selected.keys()),
            "fresh_cache_offline_check":"PASS","dry_run":"PASS","environment_created":False,"clean_install":False,"training_authorized":False}
    with args.output.open("x") as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print("lock entries",len(data["package"]),"host",count,"changed common",len(differences),"lock only",len(result["lock_only"]),"observed only",len(result["observed_only"]))

if __name__=="__main__":
    if not __debug__:raise RuntimeError("assertions required")
    main()
