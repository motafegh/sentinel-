"""Fixed fabricated controls + actual read-only positive-only seam comparison."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from fixtures import CONTEXT,cases
from policy import assess,canonical

ROOT=Path(__file__).resolve().parents[2]
POLICY="docs/plan/ml-R4/specs/data_vnext_policy_v1.json"
sys.path.insert(0,str(ROOT/"data_module"))
from sentinel_data.vnext.r4_builder import build_semantic_cells
from sentinel_data.vnext.policy import CLASS_NAMES

def seam_comparison(root):
    # Interface adapter only: fixed generic metadata uses an enabled class
    # identifier to exercise the real function, not an actual vulnerability.
    p=json.loads((ROOT/POLICY).read_bytes())
    cls=next(n for n in CLASS_NAMES if p["class_supervision"][n]["status"]=="ENABLED")
    artifact=hashlib.sha256(b"fabricated generic panel").hexdigest()
    group={"artifact_to_group":{artifact:"fabricated:group"},
           "artifact_sources":{artifact:["fabricated-source-a","fabricated-source-b"]}}
    def claim(n,source,outcome,target,strength):
        return {"artifact_id":artifact,"source":source,"source_record_id":"fabricated:"+n,
                "native_category":"generic-observation","mapped_class_name":cls,
                "outcome_state":outcome,"target_value":target,"training_strength":strength,
                "reason_code":"FABRICATED_INTERFACE_ONLY"}
    pos=claim("a","fabricated-source-a","CONFIRMED_POSITIVE",1,"STRONG")
    weak=claim("w","fabricated-source-b","NOT_REVIEWED",1,"WEAK")
    unknown=claim("u","fabricated-source-b","UNKNOWN",None,"NONE")
    negative=claim("b","fabricated-source-b","CONFIRMED_NEGATIVE",None,"NONE")
    specs=[
        ("strong_only",[pos],"CONFIRMED_POSITIVE",1,"STRONG",1),
        ("weak_only",[weak],"NOT_REVIEWED",1,"WEAK",1),
        ("strong_plus_unknown",[pos,unknown],"CONFIRMED_POSITIVE",1,"STRONG",2),
        ("null_only",[unknown],"NOT_REVIEWED",None,"NONE",1),
        ("unsupported_negative_null_only",[negative],"NOT_REVIEWED",None,"NONE",1),
        ("unsupported_contradictory_null",[pos,negative],"CONFIRMED_POSITIVE",1,"STRONG",2),
        ("explicit_target_zero",[pos,{**negative,"target_value":0}],"REJECTED",None,None,None),
        ("duplicate_source_record",[pos,deepcopy(pos)],"CONFIRMED_POSITIVE",1,"STRONG",2),
        ("same_source_distinct_records",[pos,{**pos,"source_record_id":"fabricated:other"}],"CONFIRMED_POSITIVE",1,"STRONG",2),
        ("same_key_conflicting_rows",[pos,{**negative,"source":pos["source"],"source_record_id":pos["source_record_id"]}],"CONFIRMED_POSITIVE",1,"STRONG",2),
    ]
    rows=[]
    def invoke(claims):
        try:
            result,info=build_semantic_cells(claims,group,p,root)
        except ValueError as exc:
            return {"outcome":"REJECTED","target":None,"strength":None,"retained_count":None,"reason":str(exc)}
        c=next(r for r in result if r["class_name"]==cls)
        return {"outcome":c["outcome_state"],"target":c["target_value"],"strength":c["training_strength"],
                "retained_count":len(c["source_claims"]),"source_claims":c["source_claims"],
                "evidence_ids":c["evidence_ids"],"physical_available":info[artifact]["representation_available"]}
    for name,claims,outcome,target,strength,count in specs:
        result=invoke(claims);rev=invoke(list(reversed(claims)))
        summary_keys=("outcome","target","strength","retained_count")
        summary_stable=all(result[k]==rev[k] for k in summary_keys)
        full_stable=result==rev
        multiset_stable=sorted(map(canonical,result.get("source_claims",[])))==sorted(map(canonical,rev.get("source_claims",[])))
        matched=tuple(result[k] for k in summary_keys)==(outcome,target,strength,count) and summary_stable and multiset_stable and not result.get("physical_available",False)
        if name=="same_key_conflicting_rows":matched=matched and not full_stable
        else:matched=matched and full_stable
        rows.append({"id":name,"input_claims":claims,"expected_summary":list((outcome,target,strength,count)),
                     "observed":result,"summary_order_invariant":summary_stable,
                     "claim_multiset_order_invariant":multiset_stable,"full_record_order_invariant":full_stable,
                     "matched":matched,"authority":"fabricated interface observation only; not accepted labels"})
    return cls,rows

def build_report():
    outcomes=[]
    for name,claims,pairs,wanted in cases():
        original=deepcopy(claims)
        r=assess(CONTEXT,claims,pairs)
        reverse=assess(CONTEXT,list(reversed(claims)),[list(reversed(p)) for p in reversed(pairs)])
        matched=r["disposition"]==wanted and r==reverse and claims==original and r["preserved_rows"]==sorted(original,key=canonical)
        outcomes.append({"id":name,"expected":wanted,"observed":r,"order_invariant":r==reverse,"matched":matched})
    with tempfile.TemporaryDirectory(prefix="sentinel-claim-research-") as t:
        cls,seams=seam_comparison(Path(t))
        assert not list(Path(t).iterdir())
    paths=[POLICY,"data_module/sentinel_data/__init__.py",
           "data_module/sentinel_data/preprocessing/__init__.py",
           "data_module/sentinel_data/preprocessing/r4_versions.py",
           *("data_module/sentinel_data/vnext/"+n+".py" for n in
             ("__init__","builder","loader","policy","publication","r4_builder","representations","validator")),
           "tools/claim_research/policy.py","tools/claim_research/fixtures.py","tools/claim_research/evaluate.py"]
    checks=outcomes+seams
    return {"schema":"sentinel-claim-conflict-research-report-v1","scope":"fabricated generic observations only",
            "source_sha256":{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sorted(set(paths))},
            "observation_controls":outcomes,"seam_interface_class":cls,"actual_seam_controls":seams,
            "matched":sum(r["matched"] for r in checks),"total":len(checks),
            "overall":"PASS_WITH_LIMITATIONS" if all(r["matched"] for r in checks) else "FAIL",
            "accepted_rows_written":0,"real_label_truth_established":False,"independent_review_established":False,"training_authorized":False,
            "limitations":["Generic qualification and provenance relationships are declared inputs, not verified external facts.",
                           "No independent observation or review is authenticated; distinct origin declarations are not corroborated truth.",
                           "Existing positive-only seam comparison is interface-only, not a production admission or successor builder.",
                           "Existing unsupported contradictory null inputs retain strong outcome; same-key conflicting rows preserve input tie order.",
                           "Research evaluator intentionally withholds every decision; no integration or adoption."]}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--json",action="store_true");a=p.parse_args()
    r=build_report()
    if a.json:print(json.dumps(r,sort_keys=True,indent=2))
    else:
        for c in r["observation_controls"]+r["actual_seam_controls"]:print("PASS" if c["matched"] else "FAIL",c["id"])
        print(r["overall"],r["matched"],"/",r["total"])
    raise SystemExit(0 if r["overall"]=="PASS_WITH_LIMITATIONS" else 1)
