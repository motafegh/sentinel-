"""Reproducible synthetic DATA quality qualification, never publication."""
from __future__ import annotations
import argparse
import copy
import csv
import io
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"data_module"))
from fixtures import make_fixture, sha, dump
from qa import claim_errors, partition_errors, lineage_errors, canonical
from sentinel_data.preprocessing.r4_grouping_v3 import build_grouping_v3
from sentinel_data.preprocessing.r4_raw_verifier import verify_manifest_source
from sentinel_data.preprocessing.r4_completeness import require_complete_preprocessed_source
from sentinel_data.vnext.r4_source_claims import build_claim_index, claims_for_meta
from sentinel_data.vnext.r4_builder import build_semantic_cells
from sentinel_data.vnext.r4_logical_v3 import _freeze_roles_v3, _role_semantic_row_v3
from sentinel_data.vnext.policy import CLASS_NAMES
from sentinel_data.vnext.dive_observations import CATEGORIES, COLUMNS, observation_rows, published_labels, category_view
from sentinel_data.vnext.confirmed_negative_evaluation import build_review_queue, validate_adjudications
from sentinel_data.vnext.review_reservations import preflight_review_reservations

POLICY = ROOT/"docs/plan/ml-R4/specs/data_vnext_policy_v1.json"
# Fixed code population for the actual imported seam, including package imports.
SEAM_FILES = (
    "data_module/sentinel_data/__init__.py",
    "data_module/sentinel_data/preprocessing/__init__.py",
    *("data_module/sentinel_data/preprocessing/"+n+".py" for n in
      ("r4_completeness","r4_grouping_v3","r4_raw_verifier","r4_versions")),
    *("data_module/sentinel_data/vnext/"+n+".py" for n in
      ("__init__","builder","confirmed_negative_evaluation","dive_observations","loader","policy",
       "publication","r4_builder","r4_logical_v3","r4_source_claims","r4_v3_versions",
       "representations","review_reservations","validator")),
    *("tools/data_quality/"+n+".py" for n in ("evaluate","fixtures","qa")),
)

def csv_bytes(fields, rows):
    stream=io.StringIO(newline="")
    writer=csv.writer(stream,lineterminator="\n")
    writer.writerow(fields);writer.writerows(rows)
    return stream.getvalue().encode()

def evaluate(root):
    checks=[]
    def check(name, condition, observed=None, seam="actual"):
        checks.append({"id":name,"passed":bool(condition),"seam":seam,"observed":observed})
    def rejects(name, func, expected, seam="actual"):
        try:func()
        except (ValueError,RuntimeError,FileNotFoundError) as exc:
            message=str(exc).replace(str(root),"<scratch>")
            check(name,expected in message,message,seam)
        else:check(name,False,"unexpected acceptance",seam)

    policy=json.loads(POLICY.read_bytes())
    enabled={k for k,v in policy["class_supervision"].items() if v["status"]=="ENABLED"}
    f=make_fixture(root); names=f["names"]; sources=f["sources"]
    # Actual raw verification: one-byte change on fabricated plain text only.
    rawdir=root/"raw"/"solidifi"
    manifest=rawdir/"ingestion.json"
    first=json.loads(manifest.read_bytes())["files"][0]["path"]
    path=rawdir/first; original=path.read_bytes()
    path.write_bytes(bytes([original[0]^1])+original[1:])
    rawbad=verify_manifest_source("solidifi",rawdir,manifest,allowed_resolved_roots=[rawdir])
    path.write_bytes(original)
    check("raw_byte_tamper",not rawbad["passed"] and any(e["reason"]=="sha256_mismatch" for e in rawbad["errors"]),rawbad["errors"])
    for source,report in f["raw_reports"].items():
        check("raw_manifest_"+source,report["passed"] is True,report["manifest_records"])
    mp=sources["solidifi"]/"repaired_preprocessing_manifest.json"
    old=mp.read_bytes();m=json.loads(old);m["complete_source_build"]=False;dump(mp,m)
    rejects("incomplete_preprocessing",lambda:require_complete_preprocessed_source("solidifi",sources["solidifi"]),"incomplete")
    mp.write_bytes(old)
    gp=root/"grouping.json";gresult=build_grouping_v3(sources,gp)
    grouping=json.loads(gp.read_bytes());mapping=grouping["artifact_to_group"]
    check("exact_expected_group_partition",sorted(sorted(x["members"]) for x in grouping["groups"])==f["expected_groups"],gresult.groups)
    check("normalized_identity_join",mapping[names["strong-0-0"]]==mapping[names["normalized-twin"]],gresult.normalized_edges)
    check("declared_family_join",mapping[names["strong-0-0"]]==mapping[names["family-variant"]],gresult.explicit_family_edges)
    check("family_namespace_isolation",mapping[names["strong-0-0"]]!=mapping[names["namespace-reuse"]])
    check("address_nonunion",gresult.address_edges==0 and mapping[names["strong-0-0"]]!=mapping[names["strong-0-1"]]!=mapping[names["unrelated-address"]]
          and mapping[names["strong-0-0"]]!=mapping[names["unrelated-address"]],grouping["address_diagnostics"])
    check("cross_source_exact_identity",names["cross-source-exact"]==names["strong-5-0"] and gresult.cross_source_exact_identities==1)
    # Force inconsistent normalized identity for the same artifact in a copy of metadata.
    meta_path=sources["dive"]/(names["cross-source-exact"]+".meta.json")
    original_meta=meta_path.read_bytes();mm=json.loads(original_meta);mm["normalized_code_sha256"]="f"*64;dump(meta_path,mm)
    rejects("conflicting_exact_identity",lambda:build_grouping_v3(sources,root/"bad-grouping.json"),"conflicting normalized-code identities")
    meta_path.write_bytes(original_meta)

    dive_csv=root/"fabricated-labels.csv"
    dive_csv.write_bytes(csv_bytes(("contractID",*CATEGORIES),[[cid,*[int(c in cats) for c in CATEGORIES]] for cid,cats in sorted(f["dive"].items())]))
    claimpath=root/"claims.jsonl"
    cs=build_claim_index(sources,POLICY,claimpath,dive_labels_csv=dive_csv)
    claims=[json.loads(line) for line in claimpath.read_text().splitlines()]
    reconstructed=[c for (source,_),meta in f["metas"].items() for c in claims_for_meta(source,meta,policy,dive_labels=f["dive"])]
    check("claim_reconstruction",not claim_errors(claims,reconstructed),cs["claims"],"research QA over actual claims")
    record_map={r["source_record_id"]:(source,aid,r) for (source,aid),meta in f["metas"].items() for r in meta["source_records"]}
    verified_lineage=[]
    for c in claims:
        source,aid,r=record_map[c["source_record_id"]]
        verified_lineage.append(c["source"]==source and c["artifact_id"]==aid and c["original_path"]==r["original_path"]
            and c["evidence_ref"]["raw_sha256"]==sha((root/"raw"/source/r["original_path"]).read_bytes())
            and c["evidence_ref"]["flattened_sha256"]==aid)
    check("raw_to_claim_lineage",all(verified_lineage),sum(verified_lineage),"research QA over actual claims")
    # Same native ID: two contrary literal tool observations; explicit zero is
    # not a negative assessment, missing is not zero.
    native=next(iter(f["dive"]))
    obs=csv_bytes(("contractID",*COLUMNS),[[cid,*([1]+[""]*(len(COLUMNS)-1) if cid==native else [""]*len(COLUMNS))]
        for cid in f["dive"]]+[[native,0,*[""]*(len(COLUMNS)-1)]])
    labels=published_labels(dive_csv.read_bytes())
    view=list(category_view(list(observation_rows(obs)),labels))
    conflict=next(r for r in view if r["native_id"]==native and r["native_rank"]==1)
    missing=next(r for r in view if r["native_id"]==native and r["native_rank"]==2)
    zeroobs=csv_bytes(("contractID",*COLUMNS),[[cid,*([0]+[""]*(len(COLUMNS)-1))] for cid in f["dive"]])
    zero=next(r for r in category_view(list(observation_rows(zeroobs)),labels) if r["native_id"]==native and r["native_rank"]==1)
    check("native_conflict_preserved",conflict["MAIAN_state"]=="CONFLICTING" and conflict["conflicting_tools"]==1 and conflict["published_annotation"]==0,conflict)
    check("explicit_zero_distinct_from_missing",zero["MAIAN_state"]=="OBSERVED_ZERO" and missing["MAIAN_state"]=="MISSING",{"zero":zero,"missing":missing})
    emptyrep=root/"no-representations";emptyrep.mkdir()
    semantic,info=build_semantic_cells(claims,grouping,policy,emptyrep)
    check("no_physical_representations",not any(x["representation_available"] for x in info.values()),len(info))
    kwargs={"grouping_sha":sha(gp.read_bytes()),"policy_sha":sha(POLICY.read_bytes())}
    rejects("actual_role_freeze_missing_physical_evidence",lambda:_freeze_roles_v3(semantic,info,grouping,policy,**kwargs),"lacks three represented strong leakage groups")
    def cell(name,cls):
        return next(r for r in semantic if r["contract_id"]==names[name] and r["class_name"]==cls)
    exact=cell("strong-5-0","Reentrancy")
    check("strong_and_no_assertion_coexist",exact["target_value"]==1 and {r["source_claim_state"] for r in exact["source_claims"]}=={"POSITIVE","NO_ASSERTION"} and labels[native]["Reentrancy"]==0 and conflict["native_category"]=="Reentrancy",exact)
    check("group_members_do_not_inherit_labels",all(cell(n,"CallToUnknown")["target_value"] is None for n in ("normalized-twin","family-variant")),None)
    check("unknown_not_negative",cell("unknown","Reentrancy")["outcome_state"]=="UNKNOWN" and cell("unknown","Reentrancy")["target_value"] is None)
    check("unsupported_positive_masked",cell("masked-native","UnusedReturn")["target_value"] is None)
    check("ambiguous_native_mapping_withheld",cell("ambiguous","Timestamp")["target_value"] is None)
    check("no_target_zero",not any(r["target_value"]==0 for r in semantic))
    # Unsupported contradictory input: real positive-only builder rejects target
    # zero but not a negative-state row with null target. Report the gap, never
    # qualify the output as an admitted cell.
    strong=next(r for r in claims if r["artifact_id"]==names["strong-5-0"] and r["training_strength"]=="STRONG")
    contra=copy.deepcopy(strong);contra.update(outcome_state="CONFIRMED_NEGATIVE",training_strength="NONE",target_value=0,source_claim_state="EXPLICIT_NEGATIVE",source_record_id="fabricated:contradiction")
    rejects("target_zero_outside_builder_domain",lambda:build_semantic_cells(claims+[contra],grouping,policy,emptyrep),"target 0")
    contra["target_value"]=None
    unexpected,_=build_semantic_cells(claims+[contra],grouping,policy,emptyrep)
    conflictcell=next(r for r in unexpected if r["contract_id"]==strong["artifact_id"] and r["class_name"]==strong["mapped_class_name"])
    errors=claim_errors(claims+[contra],reconstructed)
    check("out_of_domain_conflict_withheld_by_qa",conflictcell["outcome_state"]=="CONFIRMED_POSITIVE" and "conflicting_outcome_withheld" in errors and "claim_reconstruction_mismatch" in errors,
          {"builder_outcome":conflictcell["outcome_state"],"qa_errors":errors,"disposition":"WITHHELD_UNSUPPORTED_CLAIM_DOMAIN"},"research QA; actual builder gap")
    duplicate=claim_errors(claims+[claims[0]],reconstructed)
    check("duplicate_claim_rejected","duplicate_claim" in duplicate,duplicate,"research QA")
    broken=copy.deepcopy(claims);broken[0]["evidence_ref"]["raw_sha256"]="0"*64
    check("altered_claim_provenance_rejected","claim_reconstruction_mismatch" in claim_errors(broken,reconstructed),None,"research QA")

    # Actual algorithm with explicitly hypothetical availability; no files faked.
    assumed={aid:{**r,"representation_available":True} for aid,r in info.items()}
    group_rows,role_rows,partition=_freeze_roles_v3(semantic,assumed,grouping,policy,**kwargs)
    check("hypothetical_role_assignment_atomic",not partition_errors(role_rows,mapping,group_rows),partition["role_group_counts"],"actual algorithm; assumed availability only")
    group_rows2,role_rows2,p2=_freeze_roles_v3(list(reversed(semantic)),assumed,grouping,policy,**kwargs)
    check("role_assignment_deterministic", (group_rows,role_rows,partition)==(group_rows2,role_rows2,p2),None,"actual algorithm; assumed availability only")
    roles={r["contract_id"]:r["role"] for r in role_rows}
    projected=[_role_semantic_row_v3(r,roles[r["contract_id"]]) for r in semantic]
    check("evidence_to_eligibility",not lineage_errors(projected,claims,roles,CLASS_NAMES,enabled),
          {"cells":len(projected),"effective_loss_cells":sum(r["effective_loss_mask"] for r in projected),"metric_cells":sum(r["outcome_metric_eligible"] for r in projected)},"research QA over actual projection; assumed availability")
    train=[r for r in projected if r["effective_loss_mask"]]
    optimizer=sorted({r["contract_id"] for r in train})
    weak=next(r for r in projected if r["contract_id"]==names["weak-only"] and r["target_value"]==1)
    check("weak_metric_withheld",weak["training_strength"]=="WEAK" and weak["effective_loss_mask"] and not weak["outcome_metric_eligible"],weak,"actual projection; assumed availability")
    badcells=copy.deepcopy(projected);badcells[0]["evidence_ids"]=["fabricated:unbound"]
    check("unbound_cell_evidence_rejected","cell_evidence_id_mismatch" in lineage_errors(badcells,claims,roles,CLASS_NAMES,enabled),None,"research QA")
    badcells=copy.deepcopy(projected);badcells[0]["effective_loss_mask"]=not badcells[0]["effective_loss_mask"]
    check("altered_eligibility_rejected","eligibility_lineage_mismatch" in lineage_errors(badcells,claims,roles,CLASS_NAMES,enabled),None,"research QA")
    reserved=[mapping[names["unknown"]]]
    preflight=preflight_review_reservations(role_rows,reserved,role_rows,optimizer_contract_ids=optimizer)
    check("reservation_preflight",preflight["reserved_contracts"]==1,preflight,"actual validation; fabricated rows")
    split=copy.deepcopy(role_rows);member=next(r for r in split if r["contract_id"]==names["normalized-twin"])
    member["role"]="INTERNAL_AUDIT" if member["role"]!="INTERNAL_AUDIT" else "TRAIN_STRONG"
    check("cross_role_group_detected","cross_role_group_leakage" in partition_errors(split,mapping,group_rows),None,"research QA")
    rejects("same_group_role_conflict_rejected",lambda:preflight_review_reservations(role_rows,reserved,split,optimizer_contract_ids=optimizer),"inconsistent group roles")
    member["group_id"]="fabricated-renamed-group"
    check("missing_partition_member_rejected","partition_population_mismatch" in partition_errors(role_rows[1:],mapping,group_rows),None,"research QA")
    altered_groups=copy.deepcopy(group_rows);altered_groups[0]["contract_ids"]=[]
    check("altered_declared_membership_rejected","declared_group_membership_mismatch" in partition_errors(role_rows,mapping,altered_groups),None,"research QA")
    check("renamed_group_leak_detected","group_identity_mismatch" in partition_errors(split,mapping,group_rows) and "cross_role_group_leakage" in partition_errors(split,mapping,group_rows),None,"research QA")
    merged=copy.deepcopy(role_rows);r=next(r for r in merged if r["contract_id"]==names["unknown"]);trainrow=next(r for r in role_rows if r["contract_id"] in optimizer)
    r.update(group_id=trainrow["group_id"],role=trainrow["role"])
    rejects("reserved_member_training_merge_rejected",lambda:preflight_review_reservations(role_rows,reserved,merged,optimizer_contract_ids=optimizer),"optimizer reservation overlap")
    wide={r["contract_id"]:{**r,"source":"fabricated-only"} for r in role_rows}
    for r in projected:
        w=wide[r["contract_id"]];i=r["class_index"]
        for k,v in {"target":r["target_value"],"source_loss_eligible":r["loss_eligible"],"effective_loss_mask":r["effective_loss_mask"],"outcome_metric_mask":r["outcome_metric_eligible"],"outcome_state":r["outcome_state"]}.items():w[f"{k}_{i}"]=v
    queue=build_review_queue(wide.values(),dataset_version="fabricated-only",partition_version="fabricated-only",
        publication_manifest_sha256=sha(canonical(role_rows).encode()),enabled_class_names=["Reentrancy","Timestamp"],per_class=1)
    check("queue_reservation_not_truth",queue["queued_cells"]==2 and len(queue["reserved_group_ids"])==2 and all(r["current_target_value"] is None and r["negative_truth_claim"] is False for r in queue["candidates"]),queue)
    candidate=queue["candidates"][0]
    review={"reviewer_id":"fabricated-primary","reviewed_at":"2000-01-01T00:00:00Z","rationale":"Fabricated schema test only; no code or real reviewer assessed.",
        "code_scope_complete":True,"all_file_graph_components_reviewed":True,"contradictory_positive_evidence_found":False,
        "evidence":[{"type":"MANUAL_CLASS_SPECIFIC_REVIEW","reference":"fabricated-only","summary":"Invented review fields for validator schema test only.","independent_of_training_label":True}]}
    adjudication={"candidate_id":candidate["candidate_id"],"decision":"CONFIRMED_NEGATIVE","negative_scope":"CLASS_SPECIFIC_ONLY",
        "primary_review":review,"independent_verification":{**review,"reviewer_id":"fabricated-secondary","status":"AGREES"}}
    accepted=validate_adjudications(queue,[adjudication])
    check("synthetic_explicit_assessment_schema",accepted["status"]=="PASS" and accepted["confirmed_negative_cells"]==1 and accepted["accepted_cells"][0]["target_value"]==0 and accepted["training_target_authorized"] is False and accepted["threshold_fit_authorized"] is False,
          {"validator_status":accepted["status"],"synthetic_schema_accepted":accepted["confirmed_negative_cells"],"usage":accepted["accepted_cells"][0]["usage_authority"],"real_admitted_negatives":0},"actual schema validator; invented review fields, not independent evidence")
    uncertain=validate_adjudications(queue,[{"candidate_id":candidate["candidate_id"],"decision":"NOT_CONFIRMED","rationale":"Fabricated unresolved assessment."}])
    check("unconfirmed_assessment_no_target",uncertain["status"]=="PASS" and uncertain["confirmed_negative_cells"]==0)
    for name,field,value in (("contradictory_positive_review","contradictory_positive_evidence_found",True),("incomplete_scope","code_scope_complete",False)):
        bad=copy.deepcopy(adjudication);bad["primary_review"][field]=value
        a=validate_adjudications(queue,[bad]);check(name,a["status"]=="FAIL" and a["confirmed_negative_cells"]==0,a["errors"])
    bad=copy.deepcopy(adjudication);bad["independent_verification"]["reviewer_id"]=review["reviewer_id"]
    a=validate_adjudications(queue,[bad]);check("self_review_rejected",a["status"]=="FAIL" and a["confirmed_negative_cells"]==0,a["errors"])
    # Retain exact representative lineage (fabricated rows only).
    traces=[]
    for name,cls in (("strong-5-0","Reentrancy"),("normalized-twin","CallToUnknown"),
                     ("family-variant","CallToUnknown"),("weak-only","TransactionOrderDependence"),
                     ("masked-native","UnusedReturn"),("unknown","Reentrancy"),("ambiguous","Timestamp")):
        row=next(r for r in projected if r["contract_id"]==names[name] and r["class_name"]==cls)
        traces.append({"fixture":name,"group_id":mapping[row["contract_id"]],"role":roles[row["contract_id"]],"projected":row})
    for role in ("TRAIN_STRONG","MODEL_SELECTION","INTERNAL_AUDIT"):
        row=next(r for r in projected if roles[r["contract_id"]]==role and r["training_strength"]=="STRONG")
        traces.append({"fixture":"strong-role:"+role,"group_id":mapping[row["contract_id"]],"role":role,"projected":row})
    # Only fabricated aggregate metadata and exact input digests leave scratch.
    return {"schema":"sentinel-synthetic-data-quality-v1","scope":"fabricated rows only; no dataset or label admission",
            "overall":"PASS_WITH_LIMITATIONS" if all(c["passed"] for c in checks) else "FAIL",
            "population":{"source_records":len(record_map),"claims":len(claims),"artifacts":len(info),"groups":gresult.groups,"contract_class_cells":len(semantic),"sources":sorted(sources)},
            "digests":{"policy":sha(POLICY.read_bytes()),"grouping":sha(gp.read_bytes()),"claims":sha(claimpath.read_bytes()),"fabricated_label_csv":sha(dive_csv.read_bytes()),"role_rows":sha(canonical(role_rows).encode()),"projected_cells":sha(canonical(projected).encode())},
            "source_code_sha256":{p:sha((ROOT/p).read_bytes()) for p in SEAM_FILES},
            "raw_manifest_sha256":{s:r["manifest_sha256"] for s,r in f["raw_reports"].items()},
            "representative_lineage":traces,
            "grouping":{"normalized_edges":gresult.normalized_edges,"explicit_family_edges":gresult.explicit_family_edges,"address_edges":gresult.address_edges},
            "role_scenario":{"physical_representation_validated":False,"availability_assumption":"hypothetical in-memory role planner input only","role_counts":partition["role_contract_counts"],"target_counts":dict(Counter(str(r["target_value"]) for r in projected)),"effective_loss_cells":len(train),"metric_cells":sum(r["outcome_metric_eligible"] for r in projected)},
            "checks":checks,"checks_passed":sum(c["passed"] for c in checks),"checks_total":len(checks),
            "gaps":["No full physical representation or Parquet publication/binding; actual role freeze refuses missing representation.",
                    "Positive-only builder rejects target 0 but accepts an out-of-domain contradictory null-target claim alongside a strong positive; research QA withholds it. No production change.",
                    "Review validator checks declared fields and distinct IDs, not genuine reviewer independence or source truth.",
                    "Grouping uses supplied normalized and family metadata; no actual normalization, near-duplicate similarity, or family authority verification."],
            "not_run":["source acquisition","Solidity preprocessing/compilation","physical representations","full logical publication","model training","threshold or calibration fitting","T3 campaigns"],
            "real_labels_admitted":0,"training_authorized":False}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--json",action="store_true");a=parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="sentinel-synthetic-quality-") as t:
        report=evaluate(Path(t))
    if a.json:print(json.dumps(report,indent=2,sort_keys=True))
    else:
        for c in report["checks"]:print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['id']} ({c['seam']})")
        print(report["overall"],report["checks_passed"],"/",report["checks_total"])
    return 0 if report["overall"]=="PASS_WITH_LIMITATIONS" else 1
if __name__=="__main__":raise SystemExit(main())
