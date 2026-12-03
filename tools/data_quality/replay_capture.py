"""Replay only verified historical synthetic evaluator bytes, in a scratch tree.

Internal helper invoked with isolated Python by the research verifier. Captures
fabricated file inventories and selected actual in-memory seam argument hashes.
Not an execution attestation or a general tracer.
"""
from __future__ import annotations
import argparse
import functools
import hashlib
import json
import sys
from collections.abc import Mapping, ValuesView
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)+"\n").encode()


def files(root):
    result={}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("unexpected symlink in generated fixture tree")
        if path.is_file():
            data=path.read_bytes()
            result[path.relative_to(root).as_posix()]={"size":len(data),"sha256":sha(data)}
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("checkout",type=Path)
    parser.add_argument("scratch",type=Path)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    root=a.scratch.resolve()
    sys.path.insert(0,str(a.checkout/"tools/data_quality"))
    import evaluate
    initial={}
    calls=[]
    def normalize(x):
        if isinstance(x,Path):
            return {"path":x.relative_to(root).as_posix()} if x.is_relative_to(root) else {"checkout_path":x.relative_to(a.checkout).as_posix()}
        if isinstance(x,bytes):
            return {"bytes_sha256":sha(x),"size":len(x)}
        if isinstance(x,Mapping):
            if not all(isinstance(k,str) for k in x):raise TypeError("unsupported mapping keys")
            return {k:normalize(v) for k,v in x.items()}
        if isinstance(x,(list,tuple,ValuesView)):
            return [normalize(v) for v in x]
        if isinstance(x,(set,frozenset)):
            return sorted((normalize(v) for v in x),key=lambda v:json.dumps(v,sort_keys=True))
        if x is None or type(x) in (str,int,bool,float):return x
        raise TypeError("unsupported capture value:"+type(x).__name__)
    original=evaluate.make_fixture
    @functools.wraps(original)
    def fixture(*args,**kwargs):
        result=original(*args,**kwargs)
        initial.update(files(root))
        return result
    evaluate.make_fixture=fixture
    selected=("csv_bytes","build_grouping_v3","build_claim_index","claims_for_meta",
              "observation_rows","published_labels","category_view","build_semantic_cells",
              "_freeze_roles_v3","_role_semantic_row_v3","build_review_queue",
              "validate_adjudications","preflight_review_reservations","claim_errors",
              "partition_errors","lineage_errors")
    def wrap(name):
        fn=getattr(evaluate,name)
        @functools.wraps(fn)
        def captured(*args,**kwargs):
            payload=encode({"args":normalize(args),"kwargs":normalize(kwargs)})
            item={"seam":name,"ordinal":len(calls)+1,"input_sha256":sha(payload),"input_bytes":len(payload)}
            calls.append(item)
            result=fn(*args,**kwargs)
            if name=="csv_bytes":
                item.update(output_sha256=sha(result),output_bytes=len(result))
            return result
        setattr(evaluate,name,captured)
    for name in selected:wrap(name)
    report=evaluate.evaluate(root)
    report_bytes=(json.dumps(report,indent=2,sort_keys=True)+"\n").encode()
    final=files(root)
    if not initial or any(final.get(k)!=v for k,v in initial.items()):
        raise ValueError("initial fixture file population changed")
    result={"schema":"sentinel-synthetic-replay-inventory-v1",
            "report_sha256":sha(report_bytes),"report_bytes":len(report_bytes),
            "initial_fixture_files":initial,"final_scratch_files":final,
            "selected_seam_calls":calls,"selected_seams":list(selected),
            "scope":"new deterministic replay; file snapshots and selected argument fingerprints, not historical live execution trace"}
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"quality_report.json").write_bytes(report_bytes)
    (a.output/"replay_inventory.json").write_bytes(encode(result))

if __name__=="__main__":main()
