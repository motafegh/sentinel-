"""Run separately authored plain-text provenance controls; no real corpus data."""
import copy
import json
from provenance import ROOT, Withheld, encode, fingerprint, verify_inventory

def calibrate():
    fixture=json.loads((ROOT/"tools/data_quality/provenance_controls.json").read_bytes())
    if fixture["schema"]!="authored-benign-provenance-controls-v1":
        raise ValueError("unexpected calibration fixture schema")
    rows=[]
    for case in fixture["cases"]:
        files={k:v.encode() for k,v in fixture["current"].items()}
        manifest=copy.deepcopy(fixture["manifest"])
        record="records/alpha.txt";policy="policies/quality.json"
        name=case["id"]
        if name=="missing_artifact":files.pop(record)
        elif name=="extra_artifact":files["extra.txt"]=b"fabricated\n"
        elif name=="missing_manifest_entry":manifest.pop(policy)
        elif name=="extra_manifest_entry":manifest["extra.txt"]=fingerprint(b"fabricated\n")
        elif name=="same_size_mismatch":files[record]=files[record].replace(b"alpha",b"omega")
        elif name=="stale_policy_same_size":files[policy]=fixture["stale_policy"].encode()
        elif name=="malformed_digest":manifest[record]["sha256"]="not-a-digest"
        elif name=="unsafe_manifest_path":manifest["../extra.txt"]=manifest.pop(record)
        elif name!="identical":raise ValueError("unknown control:"+name)
        try:
            verify_inventory(files,manifest,fixture["required"])
            observed="ACCEPT";detail=""
        except Withheld as exc:
            observed=exc.reason;detail=exc.detail
        rows.append({"id":name,"expected":case["expected"],"observed":observed,
                     "detail":detail,"matched":observed==case["expected"]})
    return {"schema":"sentinel-data-provenance-calibration-v1","scope":"separately authored harmless metadata/text controls",
            "checks":rows,"passed":sum(r["matched"] for r in rows),"total":len(rows)}

if __name__=="__main__":
    report=calibrate()
    print(encode(report).decode(),end="")
    raise SystemExit(0 if report["passed"]==report["total"] else 1)
