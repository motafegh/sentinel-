"""Construct separate host-parity and CPU research profiles from frozen observations."""
import hashlib,json,tomllib
from pathlib import Path
EV=Path(__file__).resolve().parent
PRIOR=EV.parent/"2026-11-28_s4_02_002"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    source=PRIOR/"candidate/pyproject.toml"
    assert sha(source)==json.loads((PRIOR/"candidate_input.json").read_text())["candidate_sha256"]
    closure=json.loads((PRIOR/"runtime_closure.json").read_text())
    assert closure["status"]=="PASS" and closure["platform"]=="linux" and closure["machine"]=="x86_64"
    pins={k:v["version"] for k,v in closure["packages"].items()}
    assert len(pins)==192
    for profile in ("parity","cpu"):
        p=EV/profile;p.mkdir(exist_ok=False)
        text=source.read_text().replace('name = "sentinel-agents-candidate"',f'name = "sentinel-agents-{profile}-candidate"')
        constraints=pins.copy()
        if profile=="cpu":
            text=text.replace('"torch==2.11.0"','"torch==2.11.0+cpu"')
            constraints["torch"]="2.11.0+cpu"
            # Constraints do not install packages. Remove GPU-only constraints
            # from the CPU profile rather than relying on them to be ignored.
            constraints={k:v for k,v in constraints.items() if not k.startswith(("nvidia-","cuda-")) and k not in {"triton","cuda-python"}}
        text += '''environments = ["sys_platform == 'linux' and platform_machine == 'x86_64'"]\nconstraint-dependencies = [\n'''
        text += "".join(f'  "{k}=={v}",\n' for k,v in sorted(constraints.items()))+"]\n"
        if profile=="cpu":
            text+='''\n[tool.uv.sources]\ntorch = { index = "pytorch-cpu" }\n\n[[tool.uv.index]]\nname = "pytorch-cpu"\nurl = "https://download.pytorch.org/whl/cpu"\nexplicit = true\n'''
        (p/"pyproject.toml").write_text(text)
        print(profile,len(constraints),sha(p/"pyproject.toml"))
if __name__=="__main__":
    main()
