"""Select only explicit, observed no-match versions for bounded transitive tranche."""
import json
from pathlib import Path
E=Path(__file__).resolve().parent
P=E.parent/"2026-11-29_s4_02_003"
def main():
    prior=json.loads((P/"security_tranche_verification.json").read_text())["installation_plan"]
    q=json.loads((P/"patch_candidates.json").read_text())["packages"]
    result={(r["package"],x["version"]):x["ids"] for r in q for x in r["queried"]}
    result.update({(x["package"],x["version"]):x["ids"] for b in json.loads((E/"requery.json").read_text())["batches"] for x in b["results"]})
    chosen={"aiohttp":"3.14.4","anyio":"4.14.2","certifi":"2026.10.18","fsspec":"2026.6.0","graphql-core":"3.2.12","mako":"1.4.2","multidict":"6.9.1","pydantic-settings":"2.14.2"}
    text=(P/"security-tranche-v2/pyproject.toml").read_text().replace("sentinel-agents-security-tranche-v2","sentinel-agents-security-tranche-v3")
    changes={}
    for n,v in chosen.items():
        assert result[n,v]==[]
        old=prior[n];needle=f'"{n}=={old}"';assert needle in text
        text=text.replace(needle,f'"{n}=={v}"');changes[n]={"old":old,"new":v}
    p=E/"candidate";p.mkdir(exist_ok=False)
    (p/"pyproject.toml").write_text(text)
    (E/"changes.json").write_text(json.dumps(changes,indent=2)+"\n")
    print(changes)
if __name__=="__main__":main()
