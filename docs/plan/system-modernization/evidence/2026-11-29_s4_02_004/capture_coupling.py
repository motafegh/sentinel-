"""Capture active reverse requirements and classify remaining upgrade boundaries."""
import importlib.metadata as md,json
from pathlib import Path
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version
E=Path(__file__).resolve().parent
def main():
    remaining={x["package"]:x for x in json.loads((E/"rescan.json").read_text())["matches"]}
    installed={canonicalize_name(d.metadata["Name"]):d for d in md.distributions()}
    parents={n:[] for n in remaining}
    for name,d in installed.items():
        for raw in d.requires or []:
            q=Requirement(raw);n=canonicalize_name(q.name)
            if n in parents and (q.marker is None or q.marker.evaluate({"extra":""})):
                parents[n].append({"parent":name,"version":d.version,"requirement":str(q)})
    groups={
      "web-framework":["starlette"],
      "llm-orchestration":["langchain","langchain-openai","langchain-text-splitters","langgraph-sdk","langsmith"],
      "ml-and-build":["sentence-transformers","setuptools","torch","transformers"],
      "scheduler":["dagster"],
      "crypto-and-io":["cryptography","filelock","idna"],
      "test-tooling":["pytest"]}
    assert set().union(*map(set,groups.values()))==set(remaining)
    p=E.parent/"2026-11-29_s4_02_003"
    observations={(r["package"],v["version"]):v["ids"] for r in json.loads((p/"patch_candidates.json").read_text())["packages"] for v in r["queried"]}
    observations.update({(x["package"],x["version"]):x["ids"] for b in json.loads((E/"requery.json").read_text())["batches"] for x in b["results"]})
    rows=[]
    for n,old in sorted(remaining.items()):
        candidates=sorted([v for (name,v),ids in observations.items() if name==n and ids==[]],key=Version)
        options=[]
        for v in candidates:
            blockers=[x for x in parents[n] if not Requirement(x["requirement"]).specifier.contains(v,prereleases=True)]
            options.append({"version":v,"blocking_installed_parents":blockers})
        rows.append({"package":n,"version":old["version"],"id_associations":len(old["ids"]),"group":next(g for g,ns in groups.items() if n in ns),"active_base_reverse_requirements":parents[n],"observed_no_match_alternatives":options})
    result={"rows":rows,"limitations":"Active base requirements only, not exhaustive extra-aware resolution; no-match is not safety; parent constraint blockers require coupled solve. Direct manifest pins also need explicit review."}
    with (E/"coupling.json").open("x") as f:json.dump(result,f,indent=2);f.write("\n")
    for r in rows:
        print(r["group"],r["package"],[(x["version"],[v["parent"] for v in x["blocking_installed_parents"]]) for x in r["observed_no_match_alternatives"]][:4])
if __name__=="__main__":main()
