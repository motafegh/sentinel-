"""Bounded public metadata lookup of candidate framework releases."""
import json,urllib.request,concurrent.futures,hashlib
from pathlib import Path
E=Path(__file__).resolve().parent
def get(n):
 try:
  with urllib.request.urlopen("https://pypi.org/pypi/"+n+"/json",timeout=12) as r:b=r.read(24000001)
  assert len(b)<=24000000
  j=json.loads(b);i=j["info"]
  return {"name":n,"version":i["version"],"requires_dist":i["requires_dist"],"requires_python":i["requires_python"],"sha256":hashlib.sha256(b).hexdigest(),"status":"RETRIEVED"}
 except Exception as x:return {"name":n,"status":"UNAVAILABLE","error":type(x).__name__}
def main():
 names=["fastapi","starlette","sse-starlette","langchain","langchain-core","langchain-openai","langchain-text-splitters","langgraph","langgraph-sdk","langchain-community","langsmith","openai","dagster","dagster-webserver","dagster-graphql","pytest-asyncio","idna"]
 with concurrent.futures.ThreadPoolExecutor(max_workers=5) as p: rows=list(p.map(get,names))
 (E/"release_metadata.json").write_text(json.dumps(rows,indent=2)+"\n")
 for r in rows:
  print(r["name"],r.get("version",r["status"]),[x for x in r.get("requires_dist") or [] if "extra ==" not in x and any(k in x.lower() for k in ["starlette","langchain","langgraph","langsmith","openai","pytest","dagster","pydantic","httpx"])])
if __name__=="__main__":main()
