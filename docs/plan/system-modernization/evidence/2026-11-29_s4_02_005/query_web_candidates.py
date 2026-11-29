"""Inspect exact web candidate metadata and public advisory query."""
import json,urllib.request,hashlib,concurrent.futures
from pathlib import Path
E=Path(__file__).resolve().parent
pairs=[("fastapi","0.165.0"),("starlette","1.7.0"),("sse-starlette","3.7.1"),("langchain","1.3.9"),("langchain-openai","1.8.2"),("langchain-text-splitters","1.1.2"),("langgraph","1.2.24"),("langgraph-sdk","0.4.6"),("cryptography","50.0.0"),("idna","3.20"),("langsmith","0.16.3")]
def get(pair):
 n,v=pair
 try:
  with urllib.request.urlopen(f"https://pypi.org/pypi/{n}/{v}/json",timeout=12) as r:b=r.read(8000001)
  assert len(b)<=8000000
  j=json.loads(b);i=j["info"]
  return {"name":n,"version":v,"status":"RETRIEVED","requires_dist":i["requires_dist"],"requires_python":i["requires_python"],"sha256":hashlib.sha256(b).hexdigest()}
 except Exception as e:return {"name":n,"version":v,"status":"UNAVAILABLE","error":type(e).__name__}
def query(pairs):
 q=[{"package":{"ecosystem":"PyPI","name":n},"version":v} for n,v in pairs]
 try:
  req=urllib.request.Request("https://api.osv.dev/v1/querybatch",data=json.dumps({"queries":q}).encode(),headers={"Content-Type":"application/json"})
  with urllib.request.urlopen(req,timeout=12) as r:b=r.read(8000001)
  j=json.loads(b)["results"];assert len(j)==len(q)
  return [{"name":n,"version":v,"ids":[x["id"] for x in a.get("vulns",[])]} for (n,v),a in zip(pairs,j)]
 except Exception:return [{"name":n,"version":v,"ids":None} for n,v in pairs]
def main():
 with concurrent.futures.ThreadPoolExecutor(max_workers=5) as p: rows=list(p.map(get,pairs))
 ids=query(pairs[:6])+query(pairs[6:])
 (E/"exact_metadata.json").write_text(json.dumps({"metadata":rows,"advisories":ids},indent=2)+"\n")
 for x in rows: print(x["name"],x["version"],x["status"],[r for r in x.get("requires_dist") or [] if "extra ==" not in r])
 print("advisories",[(x["name"],x["version"],None if x["ids"] is None else len(x["ids"])) for x in ids])
if __name__=="__main__":main()
