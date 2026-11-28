"""Audit the installed dependency closure for this interpreter and platform.

The output is an observation, not a portable/hash-locked install recipe.
"""
import importlib.metadata as md
import json
import tomllib
from collections import defaultdict, deque
from pathlib import Path
from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

EV=Path(__file__).resolve().parent

def main():
    candidate=tomllib.loads((EV/"candidate/pyproject.toml").read_text())
    roots=[Requirement(r) for r in candidate["project"]["dependencies"]+candidate["dependency-groups"]["dev"]]
    env=default_environment()
    dists=defaultdict(list)
    for dist in md.distributions():
        if dist.metadata.get("Name"):
            dists[canonicalize_name(dist.metadata["Name"])].append(dist)
    extras=defaultdict(set)
    processed={}
    errors=set()
    edges=set()
    queue=deque((None,r) for r in roots)
    while queue:
        parent, req=queue.popleft()
        name=canonicalize_name(req.name)
        edges.add((parent or "<root>",str(req)))
        matches=dists[name]
        if len(matches)!=1:
            errors.add((name,"MISSING_OR_AMBIGUOUS_DISTRIBUTION",str(len(matches))))
            continue
        dist=matches[0]
        if req.url:
            errors.add((name,"URL_REQUIREMENT","not reproduced"))
        if not req.specifier.contains(dist.version,prereleases=True):
            errors.add((name,"VERSION_CONFLICT",str(req.specifier)))
        python_req=dist.metadata.get("Requires-Python")
        if python_req and not SpecifierSet(python_req).contains(env["python_full_version"],prereleases=True):
            errors.add((name,"PYTHON_CONFLICT",python_req))
        provided={canonicalize_name(x) for x in dist.metadata.get_all("Provides-Extra",[])}
        requested={canonicalize_name(x) for x in req.extras}
        if not requested<=provided:
            errors.add((name,"UNKNOWN_EXTRA",",".join(sorted(requested-provided))))
        extras[name].update(requested)
        active=frozenset(extras[name])
        if processed.get(name)==active:
            continue
        processed[name]=active
        for raw in dist.requires or []:
            child=Requirement(raw)
            if child.marker is None or any(child.marker.evaluate({**env,"extra":e}) for e in {"",*active}):
                queue.append((name,child))
    packages={n:{"version":dists[n][0].version,"extras":sorted(processed[n])} for n in sorted(processed)}
    result={"python":env["python_full_version"],"platform":env["sys_platform"],"machine":env["platform_machine"],
            "roots":len(roots),"packages":packages,"active_requirement_edges":len(edges),
            "errors":[list(x) for x in sorted(errors)],"status":"PASS" if not errors else "FAIL",
            "hash_locked":False,"clean_install":False,"scope":"Observed closure only; extras and markers evaluated on current host."}
    with (EV/"runtime_closure.json").open("x") as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print("closure",len(packages),"edges",len(edges),"errors",len(errors),result["status"])
    for x in sorted(errors):print(x)
    if errors:raise SystemExit(1)

if __name__=="__main__":
    main()
