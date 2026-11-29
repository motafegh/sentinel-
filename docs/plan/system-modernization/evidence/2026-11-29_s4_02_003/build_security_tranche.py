"""Prepare a narrow remediation candidate without changing the CPU baseline."""
import json,re,tomllib
from pathlib import Path
EV=Path(__file__).resolve().parent
def main():
    rows={r["package"]:r for r in json.loads((EV/"patch_candidates.json").read_text())["packages"]}
    names=["langgraph-checkpoint","langgraph-checkpoint-sqlite","mcp","pyjwt","python-multipart","urllib3"]
    changes={}
    p=EV/"cpu/pyproject.toml"
    text=p.read_text().replace("sentinel-agents-cpu-candidate","sentinel-agents-security-tranche")
    for name in names:
        row=rows[name];old=row["old"];new=row["candidate_within_original_direct_constraint"]
        if not new:raise ValueError(f"no supported candidate for {name}")
        assert any(x["version"]==new and x["ids"]==[] for x in row["queried"])
        needle=f'"{name}=={old}"'
        assert needle in text
        text=text.replace(needle,f'"{name}=={new}"')
        changes[name]={"old":old,"new":new}
    out=EV/"security-tranche";out.mkdir(exist_ok=False)
    (out/"pyproject.toml").write_text(text)
    (EV/"security_tranche_changes.json").write_text(json.dumps(changes,indent=2)+"\n")
    print(changes)
if __name__=="__main__":main()
