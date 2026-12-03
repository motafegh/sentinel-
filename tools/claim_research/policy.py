"""Quarantined generic fabricated-observation policy. No admission interface."""
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import re

VERSION="synthetic-observation-conflict-v1"
CONTEXT=("subject","question","scope","revision")
STATES={"SUPPORTS","OPPOSES","UNKNOWN","ABSTAIN","NO_ASSESSMENT"}
FIELDS=set(CONTEXT)|{"record_id","source_id","origin_id","related_family","observation","qualification","text","text_sha256"}
TOKEN=re.compile(r"fabricated:[a-z0-9][a-z0-9-]{0,79}\Z")

def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)

def fingerprint(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def token(x):
    return isinstance(x,str) and TOKEN.fullmatch(x) is not None

def assess(context, rows, distinct_origin_pairs=()):
    """Describe observations, never assign truth. Relationships are declared, not verified."""
    if set(context)!=set(CONTEXT) or not all(token(v) for v in context.values()):
        raise ValueError("invalid fabricated context")
    preserved=sorted(deepcopy(rows),key=canonical)
    reasons=set()
    by_id=defaultdict(set)
    valid=[]
    for r in preserved:
        if not isinstance(r,dict) or set(r)!=FIELDS:
            reasons.add("INVALID_RECORD_SCHEMA");continue
        if not all(token(r[k]) for k in (*CONTEXT,"record_id","source_id","origin_id")) or (r["related_family"] is not None and not token(r["related_family"])):
            reasons.add("INVALID_PROVENANCE_IDENTITY");continue
        if not isinstance(r["observation"],str) or r["observation"] not in STATES or r["qualification"] not in ("QUALIFIED","UNQUALIFIED"):
            reasons.add("INVALID_OBSERVATION_STATE");continue
        if not isinstance(r["text"],str) or not r["text"].startswith("Fabricated observation: ") or fingerprint(r["text"])!=r["text_sha256"]:
            reasons.add("TEXT_IDENTITY_MISMATCH");continue
        by_id[r["record_id"]].add(canonical(r))
        if any(r[k]!=context[k] for k in CONTEXT):
            reasons.add("CONTEXT_MISMATCH");continue
        valid.append(r)
    if any(len(v)>1 for v in by_id.values()):
        reasons.add("RECORD_ID_COLLISION")
    counts=Counter(canonical(r) for r in valid)
    unique=[json.loads(k) for k in sorted(counts)]
    repeats=sum(n-1 for n in counts.values())
    if repeats:reasons.add("EXACT_REPETITIONS_PRESERVED")
    # Same source, same originating observation, declared related family or
    # identical evidence bytes create a conservative dependency component.
    parent=list(range(len(unique)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    for i,a in enumerate(unique):
        for j,b in enumerate(unique[:i]):
            if any(a[k]==b[k] for k in ("source_id","origin_id","text_sha256")) or (
                a["related_family"] is not None and a["related_family"]==b["related_family"]):
                union(i,j)
    components=defaultdict(list)
    for i,r in enumerate(unique):components[find(i)].append(r)
    groups=sorted([sorted(r["record_id"] for r in rs) for rs in components.values()])
    if any(len(rs)>1 for rs in components.values()):reasons.add("RELATED_PROVENANCE_NOT_CORROBORATION")
    origins={r["origin_id"] for r in unique}
    declared=set()
    for pair in distinct_origin_pairs:
        if not isinstance(pair,(list,tuple)) or len(pair)!=2 or not all(token(x) for x in pair) or pair[0]==pair[1] or not set(pair)<=origins:
            reasons.add("INVALID_RELATION_DECLARATION");continue
        declared.add(tuple(sorted(pair)))
    for rs in components.values():
        members={r["origin_id"] for r in rs}
        if any(set(p)<=members for p in declared):reasons.add("CONTRADICTORY_RELATION_DECLARATION")
    qualified=[r for r in unique if r["qualification"]=="QUALIFIED" and r["observation"] in ("SUPPORTS","OPPOSES")]
    directional={r["observation"] for r in qualified}
    all_directional={r["observation"] for r in unique if r["observation"] in ("SUPPORTS","OPPOSES")}
    qcomponents=[rs for rs in components.values() if any(r in qualified for r in rs)]
    if len(qcomponents)<2:
        relationship="NO_MULTIPLE_QUALIFIED_COMPONENTS"
    else:
        pairs={tuple(sorted((a["origin_id"],b["origin_id"]))) for i,rs in enumerate(qcomponents) for ss in qcomponents[:i] for a in rs if a in qualified for b in ss if b in qualified}
        relationship="DECLARED_DISTINCT_ORIGINS_ONLY" if pairs<=declared else "UNRESOLVED_ORIGIN_RELATIONSHIPS"
    if any(r["qualification"]=="UNQUALIFIED" for r in unique):reasons.add("UNQUALIFIED_OBSERVATION")
    for state,reason in (("UNKNOWN","EXPLICIT_UNKNOWN"),("ABSTAIN","EXPLICIT_ABSTENTION"),("NO_ASSESSMENT","NO_ASSESSMENT_RECORDED")):
        if any(r["observation"]==state for r in unique):reasons.add(reason)
    invalid={"INVALID_RECORD_SCHEMA","INVALID_PROVENANCE_IDENTITY","INVALID_OBSERVATION_STATE","TEXT_IDENTITY_MISMATCH","CONTEXT_MISMATCH","RECORD_ID_COLLISION","INVALID_RELATION_DECLARATION","CONTRADICTORY_RELATION_DECLARATION"}
    if reasons & invalid:disposition="WITHHELD_INPUT_INTEGRITY"
    elif directional=={"SUPPORTS","OPPOSES"}:
        disposition="WITHHELD_CONTRADICTORY_OBSERVATIONS"
        reasons.add("OPPOSING_QUALIFIED_OBSERVATIONS")
    elif all_directional=={"SUPPORTS","OPPOSES"}:
        disposition="WITHHELD_INSUFFICIENT_EVIDENCE"
        reasons.add("UNQUALIFIED_OPPOSITION_REQUIRES_REVIEW")
    elif directional:
        disposition="WITHHELD_ONE_SIDED_OBSERVATIONS"
        reasons.add("ONE_SIDED_OBSERVATIONS_NOT_TRUTH")
    else:
        disposition="WITHHELD_INSUFFICIENT_EVIDENCE"
        reasons.add("NO_QUALIFIED_DIRECTIONAL_OBSERVATION")
    return {"schema":VERSION,"context":deepcopy(context),"disposition":disposition,
            "reasons":sorted(reasons),"preserved_rows":preserved,
            "input_multiset_sha256":fingerprint(canonical(preserved)),
            "declared_distinct_origin_pairs":[list(p) for p in sorted(declared)],
            "provenance_components":groups,"relationship_status":relationship,
            "counts":{"input_rows":len(rows),"valid_in_context_rows":len(valid),"unique_in_context_rows":len(unique),
                      "exact_repetitions":repeats,"qualified_directional_components":len(qcomponents),
                      "qualified_support_rows":sum(r["observation"]=="SUPPORTS" for r in qualified),
                      "qualified_oppose_rows":sum(r["observation"]=="OPPOSES" for r in qualified)},
            "decision_withheld":True,"truth_established":False,"independent_review_established":False,
            "accepted_rows_written":0,"training_authorized":False}
