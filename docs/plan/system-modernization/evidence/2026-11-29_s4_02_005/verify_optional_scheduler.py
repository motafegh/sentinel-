"""Prove default and scheduler extra select identical versions for shared packages."""
import argparse,hashlib,json,re,subprocess,tempfile,tomllib
from pathlib import Path
E=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser();p.add_argument("--uv",required=True);p.add_argument("--python",default="/usr/bin/python3.12");p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    root=E/"optional-scheduler";lock=root/"uv.lock";digest=hashlib.sha256(lock.read_bytes()).hexdigest()
    def registry(path):
        return {x["name"]:x for x in tomllib.loads(path.read_text())["package"] if x["source"]!={"virtual":"."}}
    assert registry(lock)==registry(E/"orchestration/uv.lock")
    base=json.loads((E/"orchestration_verification.json").read_text())["installation_plan"]
    with tempfile.TemporaryDirectory(prefix="sentinel-optional-") as cache:
        cmd=[a.uv,"--no-config","--cache-dir",cache]
        subprocess.run(cmd+["lock","--check","--offline","--python",a.python],cwd=root,check=True,timeout=30)
        def plan(extra):
            r=subprocess.run(cmd+["sync","--locked","--offline","--no-build","--dry-run","--python",a.python]+extra,cwd=root,check=True,capture_output=True,text=True,timeout=30)
            t=r.stdout+"\n"+r.stderr;rows=re.findall(r"^\s*\+ ([\w.-]+)==(\S+)\s*$",t,re.M);d=dict(rows)
            assert len(d)==len(rows)==int(re.search(r"Would install (\d+) packages",t)[1]);return d
        default=plan([]);full=plan(["--extra","scheduler"])
    assert full==base and all(base[k]==v for k,v in default.items()) and len(default)==145 and len(full)==177
    assert hashlib.sha256(lock.read_bytes()).hexdigest()==digest and not (root/".venv").exists()
    result={"lock_sha256":digest,"installation_plan":default,"host_packages":len(default),"scheduler_packages":len(full),"excluded":sorted(base.keys()-default.keys()),"full_registry_exact_parity":True,"offline_check":"PASS","security_acceptance":False}
    with a.output.open("x") as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print("default",len(default),"scheduler",len(full))
if __name__=="__main__":
    if not __debug__:raise RuntimeError("assertions required")
    main()
