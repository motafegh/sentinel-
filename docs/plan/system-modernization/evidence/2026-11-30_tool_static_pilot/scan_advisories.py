"""Bounded public OSV queries of actual installed tool profiles."""
import concurrent.futures,hashlib,json,urllib.request
from pathlib import Path
E=Path(__file__).resolve().parent
def request(batch):
    q=[{"package":{"ecosystem":"PyPI","name":n},"version":v} for n,v in batch]
    try:
        req=urllib.request.Request("https://api.osv.dev/v1/querybatch",data=json.dumps({"queries":q}).encode(),headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=10) as r:b=r.read(8000001)
        assert len(b)<=8000000
        results=json.loads(b)["results"];assert len(results)==len(q)
        return [{"package":n,"version":v,"ids":[x["id"] for x in a.get("vulns",[])],"response_sha256":hashlib.sha256(b).hexdigest()} for (n,v),a in zip(batch,results)]
    except Exception as x:
        return [{"package":n,"version":v,"ids":None,"error":type(x).__name__} for n,v in batch]
def main():
    profiles=json.loads((E/"installed.json").read_text())
    unique=sorted({(n,v) for profile in profiles.values() for n,v in profile["packages"].items()})
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as p:rows=[x for batch in p.map(request,[unique[i:i+8] for i in range(0,len(unique),8)]) for x in batch]
    failed=[(x["package"],x["version"]) for x in rows if x["ids"] is None]
    if failed:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as p:retry=[x for batch in p.map(request,[failed[i:i+4] for i in range(0,len(failed),4)]) for x in batch]
    else:retry=[]
    by_key={(x["package"],x["version"]):x for x in rows}
    by_key.update({(x["package"],x["version"]):x for x in retry})
    result={}
    for n,p in profiles.items():
        subset=[by_key[k,v] for k,v in sorted(p["packages"].items())]
        result[n]={"requested":len(subset),"completed":sum(x["ids"] is not None for x in subset),"matches":[x for x in subset if x["ids"]],"unavailable":[x for x in subset if x["ids"] is None]}
        print(n,result[n]["completed"],"/",len(subset),[(x["package"],len(x["ids"])) for x in result[n]["matches"]])
    (E/"advisories.json").write_text(json.dumps({"initial":rows,"retry":retry,"profiles":result,"scope":"package-version matches, not reachability or security assurance"},indent=2)+"\n")
if __name__=="__main__":main()
