"""Research-only independent checks; not production admission authority."""
from collections import Counter, defaultdict
import json

def canonical(row):
    return json.dumps(row,sort_keys=True,separators=(",",":"),allow_nan=False)

def claim_errors(actual, reconstructed):
    # Multiplicity matters. Reconstructed claims from the trusted fabricated
    # source metadata are the expected boundary, not arbitrary supplied rows.
    a=Counter(map(canonical,actual));b=Counter(map(canonical,reconstructed))
    errors=[]
    if a!=b:errors.append("claim_reconstruction_mismatch")
    if any(n!=1 for n in a.values()):errors.append("duplicate_claim")
    by=defaultdict(set)
    for r in actual:
        if not r.get("source_record_id") or not r.get("evidence_ref",{}).get("raw_sha256"):
            errors.append("missing_claim_lineage")
        if r.get("mapped_class_name"):
            by[(r["artifact_id"],r["mapped_class_name"])].add(r.get("outcome_state"))
    if any({"CONFIRMED_POSITIVE","CONFIRMED_NEGATIVE"} <= x or "CONFLICTING_EVIDENCE" in x for x in by.values()):
        errors.append("conflicting_outcome_withheld")
    if any(r.get("target_value")==0 for r in actual):
        errors.append("target_zero_outside_positive_only_builder")
    return sorted(set(errors))

def partition_errors(rows, mapping, group_rows):
    errors=[]
    counts=Counter(r["contract_id"] for r in rows)
    if set(counts)!=set(mapping) or any(v!=1 for v in counts.values()):
        errors.append("partition_population_mismatch")
    declared={r["group_id"]:r["role"] for r in group_rows}
    if len(declared)!=len(group_rows) or set(declared)!=set(mapping.values()):
        errors.append("group_role_population_mismatch")
    allowed={"TRAIN_STRONG","TRAIN_WEAK","TRAIN_UNLABELED","MODEL_SELECTION","INTERNAL_AUDIT","EXCLUDED"}
    for g in group_rows:
        expected=sorted(cid for cid,gid in mapping.items() if gid==g["group_id"])
        if sorted(g["contract_ids"])!=expected or g["contract_count"]!=len(expected):
            errors.append("declared_group_membership_mismatch")
        if g["role"] not in allowed:errors.append("invalid_role")
    roles=defaultdict(set)
    for r in rows:
        cid,gid,role=(r[k] for k in ("contract_id","group_id","role"))
        if role not in allowed:errors.append("invalid_role")
        if mapping.get(cid)!=gid:errors.append("group_identity_mismatch")
        if declared.get(gid)!=role:errors.append("group_role_mismatch")
        roles[mapping.get(cid)].add(role)
    if any(len(v)>1 for v in roles.values()):errors.append("cross_role_group_leakage")
    return sorted(set(errors))

def lineage_errors(cells, claims, roles, classes, enabled):
    errors=[]
    by=defaultdict(list)
    for r in claims:by[r["artifact_id"]].append(r)
    keys=Counter((r["contract_id"],r["class_index"]) for r in cells)
    if set(keys)!={(cid,i) for cid in roles for i in range(len(classes))} or any(v!=1 for v in keys.values()):
        errors.append("cell_population_mismatch")
    for r in cells:
        cid,idx=r["contract_id"],r["class_index"]
        if cid not in roles or type(idx) is not int or not 0<=idx<len(classes) or r["class_name"]!=classes[idx]:
            errors.append("cell_identity_mismatch");continue
        originals=by[cid]
        if Counter(map(canonical,r["source_claims"]))!=Counter(map(canonical,originals)):
            errors.append("cell_claim_lineage_mismatch")
        mapped=[c for c in originals if c["mapped_class_name"]==r["class_name"]]
        ids=sorted({"source-record:"+c["source_record_id"] for c in mapped if c["source_record_id"]})
        if r["evidence_ids"]!=ids:errors.append("cell_evidence_id_mismatch")
        strengths={c["training_strength"] for c in mapped if c["target_value"]==1}
        strength=("STRONG" if "STRONG" in strengths else "WEAK" if "WEAK" in strengths else "NONE") if r["class_name"] in enabled else "NONE"
        target=1 if strength!="NONE" else None
        outcome="CONFIRMED_POSITIVE" if strength=="STRONG" else "NOT_REVIEWED" if mapped else "UNKNOWN"
        role=roles[cid]
        loss=(strength=="STRONG" and role=="TRAIN_STRONG") or (strength=="WEAK" and role=="TRAIN_WEAK")
        metric=strength=="STRONG" and role in {"MODEL_SELECTION","INTERNAL_AUDIT"}
        if (r["training_strength"],r["target_value"],r["outcome_state"],r["training_signal"],
            r["loss_eligible"],r["effective_loss_mask"],r["outcome_metric_eligible"]) != (
            strength,target,outcome,"POSITIVE" if strength!="NONE" else "NONE",strength!="NONE",loss,metric):
            errors.append("eligibility_lineage_mismatch")
        if r["role_eligibility"]!=[role]+([] if metric else ["EXCLUDE_OUTCOME_METRICS"]):
            errors.append("role_eligibility_mismatch")
    return sorted(set(errors))
