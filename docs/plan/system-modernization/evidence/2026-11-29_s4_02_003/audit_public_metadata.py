"""Public package metadata/advisory probe, no application package imports."""
import json,urllib.request,concurrent.futures,hashlib
from pathlib import Path
EV=Path(__file__).resolve().parent
PREV=EV.parent/"2026-11-28_s4_02_002"
def fetch(url,data=None):
    req=urllib.request.Request(url,data=data,headers={"Content-Type":"application/json","User-Agent":"Sentinel-public-dependency-audit/1.0"})
    with urllib.request.urlopen(req,timeout=12) as r:
        b=r.read(8_000_001)
        if len(b)>8_000_000:raise ValueError("response too large")
        return json.loads(b),hashlib.sha256(b).hexdigest()
def inspect(pair):
    n,v=pair
    try:
        result,digest=fetch(f"https://pypi.org/pypi/{n}/{v}/json")
        info=result["info"]
        return {"name":n,"version":v,"status":"METADATA_RETRIEVED","response_sha256":digest,"project_urls":info.get("project_urls"),"summary":info.get("summary"),"release_file_count":len(result["urls"]),"all_yanked":all(x["yanked"] for x in result["urls"]),"upload_times":sorted({x["upload_time_iso_8601"] for x in result["urls"]}),"pypi_vulnerability_ids":[x["id"] for x in result.get("vulnerabilities",[])]}
    except Exception as e:
        return {"name":n,"version":v,"status":"UNAVAILABLE","error_type":type(e).__name__}
def main():
    import tomllib
    lock=tomllib.loads((PREV/"candidate/uv.lock").read_text())
    names=json.loads((PREV/"lock_comparison.json").read_text())["lock_only"]
    pairs=[(r["name"],r["version"]) for r in lock["package"] if r["name"] in names]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        metadata=list(pool.map(inspect,pairs))
    closure=json.loads((PREV/"runtime_closure.json").read_text())["packages"]
    queries=[{"package":{"ecosystem":"PyPI","name":n},"version":v["version"]} for n,v in sorted(closure.items())]
    try:
        response,digest=fetch("https://api.osv.dev/v1/querybatch",json.dumps({"queries":queries}).encode())
        assert len(response["results"])==len(queries)
        advisory={"status":"COMPLETED","response_sha256":digest,"queried":len(queries),"matches":[{"package":q["package"]["name"],"version":q["version"],"ids":[v["id"] for v in r["vulns"]]} for q,r in zip(queries,response["results"]) if r.get("vulns")]}
    except Exception as e:
        advisory={"status":"UNAVAILABLE","requested":len(queries),"error_type":type(e).__name__}
    result={"new_packages_prior_unconstrained_candidate":metadata,"observed_closure_osv":advisory,"limitations":"Self-reported metadata and public advisory lookup do not establish trust, exploitability or absence of vulnerabilities. No code imported."}
    with (EV/"public_metadata.json").open("x") as f:json.dump(result,f,indent=2);f.write("\n")
    print([(r["name"],r["status"]) for r in metadata],advisory)
if __name__=="__main__":main()
