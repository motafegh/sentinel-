"""Build identical resolver input from observed direct requirements, not a lock."""
import hashlib
import json
import subprocess
import tomllib
from pathlib import Path
from poetry.core.constraints.version import Version, parse_constraint

ROOT = Path.cwd()
EV = Path(__file__).resolve().parent

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    manifest = ROOT/"agents/pyproject.toml"
    cfg = tomllib.loads(manifest.read_text())["tool"]["poetry"]
    code = "import importlib.metadata as m,json; print(json.dumps({d.metadata['Name'].lower().replace('_','-'):d.version for d in m.distributions() if d.metadata.get('Name')}))"
    installed = json.loads(subprocess.check_output([str(ROOT/"agents/.venv/bin/python"),"-c",code],text=True))
    requirements = {}
    checks = []
    for group, declarations in (("runtime",cfg["dependencies"]),("dev",cfg["group"]["dev"]["dependencies"])):
        requirements[group] = []
        for name, spec in declarations.items():
            if name == "python":
                continue
            version = installed[name]
            bound = spec if isinstance(spec,str) else spec["version"]
            extras = [] if isinstance(spec,str) else spec.get("extras",[])
            if not isinstance(spec,str) and set(spec) - {"version","extras"}:
                raise ValueError("unsupported declaration fields")
            allowed = parse_constraint(bound).allows(Version.parse(version))
            if not allowed:
                raise ValueError(f"observed version outside declaration: {name}")
            req = name + ("["+",".join(extras)+"]" if extras else "") + "==" + version
            requirements[group].append(req)
            checks.append({"name":name,"declared":bound,"observed":version,"extras":extras,"group":group})
    lines = ['[project]','name = "sentinel-agents-candidate"','version = "0.1.0"','requires-python = ">=3.12,<3.13"','dependencies = [']
    lines += ["  "+json.dumps(r)+"," for r in requirements["runtime"]]+["]","","[dependency-groups]","dev = ["]
    lines += ["  "+json.dumps(r)+"," for r in requirements["dev"]]+["]","","[tool.poetry]","package-mode = false","","[tool.uv]","package = false",""]
    p=EV/"candidate/pyproject.toml"
    p.parent.mkdir(exist_ok=True)
    with p.open("x") as f:f.write("\n".join(lines))
    result={"manifest_sha256":sha(manifest),"candidate_sha256":sha(p),"constraints_verified":len(checks),"requirements":checks,"python_scope":">=3.12,<3.13","lock":False,"training_authorized":False}
    with (EV/"candidate_input.json").open("x") as f:json.dump(result,f,indent=2);f.write("\n")
    print("verified direct pins",len(checks),"candidate",sha(p))

if __name__=="__main__":
    main()
