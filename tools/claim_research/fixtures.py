"""Authored generic metadata controls; no contract or vulnerability content."""
from copy import deepcopy
from policy import fingerprint

CONTEXT={"subject":"fabricated:panel","question":"fabricated:indicator-present","scope":"fabricated:front-view","revision":"fabricated:r1"}

def row(n,state,*,source=None,origin=None,family=None,qualification="QUALIFIED",text=None,**change):
    text=text or ("Fabricated observation: generic panel record "+n+".")
    return {**CONTEXT,"record_id":"fabricated:"+n,"source_id":"fabricated:"+(source or n),
            "origin_id":"fabricated:"+(origin or n),"related_family":"fabricated:"+family if family else None,
            "observation":state,"qualification":qualification,"text":text,"text_sha256":fingerprint(text),**change}

def cases():
    a=row("a","SUPPORTS");b=row("b","OPPOSES")
    unknown=row("u","UNKNOWN");abstain=row("x","ABSTAIN");missing=row("m","NO_ASSESSMENT")
    distinct=[["fabricated:a","fabricated:b"]]
    return [
        ("empty",[],[],"WITHHELD_INSUFFICIENT_EVIDENCE"),
        ("unknown_abstain_missing",[unknown,abstain,missing],[],"WITHHELD_INSUFFICIENT_EVIDENCE"),
        ("unqualified_only",[row("a","SUPPORTS",qualification="UNQUALIFIED")],[],"WITHHELD_INSUFFICIENT_EVIDENCE"),
        ("support_only",[a],[],"WITHHELD_ONE_SIDED_OBSERVATIONS"),
        ("oppose_only",[b],[],"WITHHELD_ONE_SIDED_OBSERVATIONS"),
        ("support_with_unknown",[a,unknown,abstain,missing],[],"WITHHELD_ONE_SIDED_OBSERVATIONS"),
        ("qualified_conflict_unknown_relationship",[a,b],[],"WITHHELD_CONTRADICTORY_OBSERVATIONS"),
        ("qualified_conflict_declared_distinct",[a,b],distinct,"WITHHELD_CONTRADICTORY_OBSERVATIONS"),
        ("unqualified_opposition",[a,{**b,"qualification":"UNQUALIFIED"}],[],"WITHHELD_INSUFFICIENT_EVIDENCE"),
        ("both_unqualified",[{**a,"qualification":"UNQUALIFIED"},{**b,"qualification":"UNQUALIFIED"}],[],"WITHHELD_INSUFFICIENT_EVIDENCE"),
        ("same_source_conflict",[a,row("b","OPPOSES",source="a")],[],"WITHHELD_CONTRADICTORY_OBSERVATIONS"),
        ("same_origin_conflict",[a,row("b","OPPOSES",origin="a")],[],"WITHHELD_CONTRADICTORY_OBSERVATIONS"),
        ("related_family_conflict",[row("a","SUPPORTS",family="shared"),row("b","OPPOSES",family="shared")],[],"WITHHELD_CONTRADICTORY_OBSERVATIONS"),
        ("exact_duplicate",[a,deepcopy(a)],[],"WITHHELD_ONE_SIDED_OBSERVATIONS"),
        ("duplicate_plus_conflict",[a,deepcopy(a),b],[],"WITHHELD_CONTRADICTORY_OBSERVATIONS"),
        ("same_text_distinct_ids",[a,row("b","SUPPORTS",text=a["text"])],[],"WITHHELD_ONE_SIDED_OBSERVATIONS"),
        ("transitive_related",[a,row("b","SUPPORTS",source="a",family="shared"),row("c","OPPOSES",family="shared")],[],"WITHHELD_CONTRADICTORY_OBSERVATIONS"),
        ("two_distinct_supports",[a,row("b","SUPPORTS")],distinct,"WITHHELD_ONE_SIDED_OBSERVATIONS"),
        ("same_record_collision",[a,{**a,"observation":"OPPOSES"}],[],"WITHHELD_INPUT_INTEGRITY"),
        ("scope_mismatch",[a,{**b,"scope":"fabricated:rear-view"}],[],"WITHHELD_INPUT_INTEGRITY"),
        ("revision_mismatch",[a,{**b,"revision":"fabricated:r2"}],[],"WITHHELD_INPUT_INTEGRITY"),
        ("subject_mismatch",[a,{**b,"subject":"fabricated:other-panel"}],[],"WITHHELD_INPUT_INTEGRITY"),
        ("question_mismatch",[a,{**b,"question":"fabricated:other-question"}],[],"WITHHELD_INPUT_INTEGRITY"),
        ("bad_text_hash",[a,{**b,"text_sha256":"0"*64}],[],"WITHHELD_INPUT_INTEGRITY"),
        ("invalid_relation",[a,b],[["fabricated:a","fabricated:absent"]],"WITHHELD_INPUT_INTEGRITY"),
        ("contradictory_relation",[a,row("b","OPPOSES",source="a")],distinct,"WITHHELD_INPUT_INTEGRITY"),
        ("invalid_state",[a,{**b,"observation":"NO"}],[],"WITHHELD_INPUT_INTEGRITY"),
        ("missing_identity",[a,{k:v for k,v in b.items() if k!="origin_id"}],[],"WITHHELD_INPUT_INTEGRITY"),
    ]
