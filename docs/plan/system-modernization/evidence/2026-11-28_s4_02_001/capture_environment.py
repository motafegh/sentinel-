"""Read-only dependency metadata capture. No package installation or secret reads."""
import hashlib
import json
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path.cwd()
EV = Path(__file__).resolve().parent
METADATA = """
import importlib.metadata as m, json, sys
from collections import defaultdict
d=defaultdict(set)
for p in m.distributions():
 n=p.metadata.get('Name')
 if n: d[n.lower().replace('_','-').replace('.','-')].add(p.version)
print(json.dumps({'python':sys.version.split()[0],'packages':{k:sorted(v) for k,v in d.items()}}))
"""

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=90)
    return {"exit":r.returncode,"stdout":r.stdout.strip(),"stderr":r.stderr.strip()}

def canonical(n):
    import re
    return re.sub(r"[-_.]+","-",n).lower()

def main():
    results = {}
    for name in (".","agents","data_module","ml"):
        p=ROOT/name
        lock=tomllib.loads((p/"poetry.lock").read_text())
        manifest=tomllib.loads((p/"pyproject.toml").read_text())["tool"]["poetry"]
        versions={}
        for package in lock["package"]:
            versions.setdefault(canonical(package["name"]),set()).add(package["version"])
        python=p/".venv/bin/python"
        meta=run([str(python),"-c",METADATA],p)
        if meta["exit"] != 0:
            raise RuntimeError("metadata capture failed")
        installed=json.loads(meta["stdout"])
        actual={k:set(v) for k,v in installed["packages"].items()}
        diff={k:{"installed":sorted(actual[k]),"locked":sorted(versions[k])}
              for k in sorted(actual.keys() & versions.keys()) if not actual[k] <= versions[k]}
        direct={k:{"constraint":v,"locked":sorted(versions.get(canonical(k),set())),
                   "installed":sorted(actual.get(canonical(k),set()))}
                for k,v in manifest["dependencies"].items() if k!="python"}
        results[name]={"manifest_sha256":sha(p/"pyproject.toml"),"lock_sha256":sha(p/"poetry.lock"),
                       "lock_version":lock["metadata"]["lock-version"],"python_constraint":manifest["dependencies"]["python"],
                       "python":installed["python"],"locked_names":len(versions),"installed_names":len(actual),
                       "common_names":len(actual.keys() & versions.keys()),"common_version_mismatches":diff,
                       "direct_dependencies":direct,"poetry_check":run(["poetry","check","--lock"],p),
                       "pip_check":run([str(python),"-m","pip","check"],p)}
    result={"schema":"s4-environment-baseline-v1","baseline":run(["git","rev-parse","HEAD"],ROOT)["stdout"],
            "poetry":run(["poetry","--version"],ROOT)["stdout"],"modules":results,
            "limitations":"Metadata comparison not marker/group-aware; no clean installation or runtime parity."}
    with (EV/"environment_baseline.json").open("x") as f:
        json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    for k,v in results.items():
        print(k,"lock",v["poetry_check"]["exit"],"pip",v["pip_check"]["exit"],"mismatches",len(v["common_version_mismatches"]),
              "pip diagnostics",len(v["pip_check"]["stdout"].splitlines()) if v["pip_check"]["exit"] else 0,flush=True)

if __name__ == "__main__":
    main()
