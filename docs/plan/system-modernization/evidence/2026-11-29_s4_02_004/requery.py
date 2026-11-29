"""Bounded retry of unobserved alternatives; preserve unknown responses."""
import json,urllib.request,hashlib,concurrent.futures
from pathlib import Path
E=Path(__file__).resolve().parent
P=E.parent/"2026-11-29_s4_02_003"
def request(q):
    try:
        req=urllib.request.Request("https://api.osv.dev/v1/querybatch",data=json.dumps({"queries":q}).encode(),headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=12) as r:b=r.read(8000001)
        assert len(b)<=8000000
        x=json.loads(b)["results"];assert len(x)==len(q)
        return {"status":"COMPLETED","sha256":hashlib.sha256(b).hexdigest(),"results":[{"package":a["package"]["name"],"version":a["version"],"ids":[v["id"] for v in y.get("vulns",[])]} for a,y in zip(q,x)]}
    except Exception as exc:return {"status":"UNAVAILABLE","error":type(exc).__name__,"results":[{"package":a["package"]["name"],"version":a["version"],"ids":None} for a in q]}
def main():
    rows=json.loads((P/"patch_candidates.json").read_text())["packages"]
    remaining={x["package"] for x in json.loads((P/"security_tranche_rescan.json").read_text())["matches"]}
    q=[{"package":{"ecosystem":"PyPI","name":r["package"]},"version":x["version"]} for r in rows if r["package"] in remaining for x in r["queried"] if x["ids"] is None]
    # Specific version alternatives from previously retrieved advisory details; not arbitrary latest upgrades.
    for n,vs in {"cryptography":["48.0.1","49.0.0","50.0.0"],"idna":["3.12","3.13"],"langsmith":["0.7.30","0.7.50","0.8.0"]}.items():
        q.extend({"package":{"ecosystem":"PyPI","name":n},"version":v} for v in vs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:batches=list(pool.map(request,[q[i:i+8] for i in range(0,len(q),8)]))
    r={"requested":len(q),"completed":sum(len(x["results"]) for x in batches if x["status"]=="COMPLETED"),"batches":batches}
    (E/"requery.json").write_text(json.dumps(r,indent=2)+"\n")
    print("coverage",r["completed"],r["requested"])
    for n in sorted(remaining):
        clean=[x["version"] for b in batches for x in b["results"] if x["package"]==n and x["ids"]==[]]
        if clean:print(n,clean)
if __name__=="__main__":main()
