"""Compare OSV reported associations before and after the six-package tranche."""
import json, urllib.request, hashlib
from pathlib import Path
EV=Path(__file__).resolve().parent
def main():
    prior=json.loads((EV/"public_metadata.json").read_text())["observed_closure_osv"]
    assert prior["status"]=="COMPLETED"
    versions=json.loads((EV/"installed_security_tranche.json").read_text())["packages"]
    # Local CPU build is conservatively queried at the upstream base release.
    versions["torch"]=versions["torch"].split("+",1)[0]
    queries=[{"package":{"ecosystem":"PyPI","name":n},"version":v} for n,v in sorted(versions.items())]
    matches=[];batches=[]
    for i in range(0,len(queries),20):
        q=queries[i:i+20]
        try:
            req=urllib.request.Request("https://api.osv.dev/v1/querybatch",data=json.dumps({"queries":q}).encode(),headers={"Content-Type":"application/json","User-Agent":"Sentinel-public-dependency-audit/1.0"})
            with urllib.request.urlopen(req,timeout=12) as r:
                b=r.read(8_000_001)
            if len(b)>8_000_000:raise ValueError("response size")
            doc=json.loads(b);assert len(doc["results"])==len(q)
            for item,answer in zip(q,doc["results"]):
                if answer.get("vulns"):matches.append({"package":item["package"]["name"],"version":item["version"],"ids":[v["id"] for v in answer["vulns"]]})
            batches.append({"count":len(q),"status":"COMPLETED","sha256":hashlib.sha256(b).hexdigest()})
        except Exception as exc:batches.append({"count":len(q),"status":"UNAVAILABLE","error":type(exc).__name__})
    completed=sum(x["count"] for x in batches if x["status"]=="COMPLETED")
    result={"queried":len(queries),"completed":completed,"matches":matches,"batches":batches,"status":"COMPLETE" if completed==len(queries) else "PARTIAL","old_affected_packages":len(prior["matches"]),"observed_matched_packages":len(matches),"old_id_associations":sum(len(x["ids"]) for x in prior["matches"]),"observed_id_associations":sum(len(x["ids"]) for x in matches),"torch_query_scope":"upstream base version (conservative)","production_accepted":False}
    with (EV/"security_tranche_rescan.json").open("x") as f:json.dump(result,f,indent=2);f.write("\n")
    print({k:v for k,v in result.items() if k not in ("matches","batches")})
if __name__=="__main__":main()
