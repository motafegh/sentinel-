"""Bounded OSV advisory details: retain fixed version candidates and alias evidence."""
import json,urllib.request,concurrent.futures,hashlib
from pathlib import Path
EV=Path(__file__).resolve().parent
def fetch(ident):
    try:
        req=urllib.request.Request("https://api.osv.dev/v1/vulns/"+ident,headers={"User-Agent":"Sentinel-public-dependency-audit/1.0"})
        with urllib.request.urlopen(req,timeout=8) as r:
            b=r.read(2_000_001)
        if len(b)>2_000_000:raise ValueError("size")
        v=json.loads(b)
        affected=[{"package":a.get("package"),"ranges":a.get("ranges",[])} for a in v.get("affected",[]) if a.get("package",{}).get("ecosystem")=="PyPI"]
        return {"id":ident,"status":"RETRIEVED","sha256":hashlib.sha256(b).hexdigest(),"aliases":v.get("aliases",[]),"summary":v.get("summary"),"withdrawn":v.get("withdrawn"),"severity":v.get("severity",[]),"affected":affected}
    except Exception as e:
        return {"id":ident,"status":"UNAVAILABLE","error":type(e).__name__}
def main():
    matches=json.loads((EV/"public_metadata.json").read_text())["observed_closure_osv"]["matches"]
    ids=sorted({i for r in matches for i in r["ids"]})
    # Full list of IDs from batch is already retained. Query details for GHSA
    # first, plus PYSEC entries without a GHSA in the package's result.
    selected=sorted({i for r in matches for i in r["ids"] if i.startswith("GHSA-") or not any(j.startswith("GHSA-") for j in r["ids"])})
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        rows=list(pool.map(fetch,selected))
    result={"all_ids":len(ids),"selected":len(selected),"retrieved":sum(r["status"]=="RETRIEVED" for r in rows),"details":rows,"limitations":"Subset detail query; aliases not fully deduplicated, fixes/reachability not established, advisory silence not safety."}
    with (EV/"advisory_detail.json").open("x") as f:json.dump(result,f,indent=2);f.write("\n")
    print({k:v for k,v in result.items() if k!="details"})
if __name__=="__main__":main()
