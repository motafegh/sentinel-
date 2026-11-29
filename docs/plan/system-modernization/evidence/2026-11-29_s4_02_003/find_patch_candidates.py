"""Find bounded advisory-free-by-query version candidates; not a claim of safety."""
import concurrent.futures, json, urllib.request, hashlib, time
from pathlib import Path
from packaging.specifiers import SpecifierSet
from packaging.version import Version, InvalidVersion
from poetry.core.constraints.version import parse_constraint, Version as PoetryVersion
import tomllib

EV=Path(__file__).resolve().parent
def fetch(url, data=None):
    req=urllib.request.Request(url,data=data,headers={"Content-Type":"application/json","User-Agent":"Sentinel-public-dependency-audit/1.0"})
    with urllib.request.urlopen(req,timeout=15) as r:
        b=r.read(20_000_001)
    if len(b)>20_000_000:raise ValueError("response size")
    return json.loads(b),hashlib.sha256(b).hexdigest()
def candidates(row):
    name=row["package"];old=Version(row["version"])
    try:
        doc,digest=fetch(f"https://pypi.org/pypi/{name}/json")
        options=[]
        for raw,files in doc["releases"].items():
            try:v=Version(raw)
            except InvalidVersion:continue
            if v<=old or v.is_prerelease or v.is_devrelease:continue
            # Python metadata only; host wheel and dependency availability checked at resolution.
            if not any(not f.get("yanked",False) and (not f.get("requires_python") or SpecifierSet(f["requires_python"]).contains("3.12.3")) for f in files):continue
            options.append(v)
        options=sorted(set(options))
        # Preserve both nearest updates and later stable releases for a bounded query.
        selected=sorted(set(options[:8]+options[-4:]))
        return {"package":name,"old":str(old),"status":"RETRIEVED","available_newer":len(options),"versions":[str(v) for v in selected],"sha256":digest}
    except Exception as e:
        return {"package":name,"old":str(old),"status":"UNAVAILABLE","versions":[],"error":type(e).__name__}
def main():
    matches=json.loads((EV/"public_metadata.json").read_text())["observed_closure_osv"]["matches"]
    manifest=tomllib.loads(Path("agents/pyproject.toml").read_text())["tool"]["poetry"]
    declared={**manifest["dependencies"],**manifest["group"]["dev"]["dependencies"]}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool: rows=list(pool.map(candidates,matches))
    queries=[{"package":{"ecosystem":"PyPI","name":r["package"]},"version":v} for r in rows for v in r["versions"]]
    results={};batches=[]
    for start in range(0,len(queries),80):
        q=queries[start:start+80]
        try:
            response,digest=fetch("https://api.osv.dev/v1/querybatch",json.dumps({"queries":q}).encode())
            assert len(response["results"])==len(q)
            for item,answer in zip(q,response["results"]):
                results[(item["package"]["name"],item["version"])]=[v["id"] for v in answer.get("vulns",[])]
            batches.append({"count":len(q),"status":"COMPLETED","sha256":digest})
        except Exception as exc:
            batches.append({"count":len(q),"status":"UNAVAILABLE","error":type(exc).__name__})
    for r in rows:
        n=r["package"];spec=declared.get(n);bound=spec if isinstance(spec,str) else spec.get("version") if isinstance(spec,dict) else None
        r["direct_constraint"]=bound
        r["queried"]=[{"version":v,"ids":results.get((n,v))} for v in r.pop("versions")]
        clean=[x["version"] for x in r["queried"] if x["ids"]==[]]
        within=[v for v in clean if bound is None or parse_constraint(bound).allows(PoetryVersion.parse(v))]
        r["candidate_within_original_direct_constraint"]=within[0] if within else None
        r["candidate_even_if_constraint_changes"]=clean[0] if clean else None
    result={"packages":rows,"queries":len(queries),"batches":batches,"limitations":"Nearest eight and latest four compatible-Python non-yanked stable releases only; OSV no-match is not proof of safety. No resolution, wheel compatibility, direct constraint amendment or reachability acceptance. Torch candidates require CPU index validation separately."}
    with (EV/"patch_candidates.json").open("x") as f:json.dump(result,f,indent=2);f.write("\n")
    print("queries",len(queries),"completed",sum(x["count"] for x in batches if x["status"]=="COMPLETED"))
    for r in rows:print(r["package"],r["old"],r["candidate_within_original_direct_constraint"],r["candidate_even_if_constraint_changes"])
if __name__=="__main__":main()
