"""Offline retained-file integrity for one exact T3-C snapshot. Standard library only."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

E = Path(__file__).resolve().parent
BASE = "5888b91d23ba08822dcc05e23ea97c618f4eeede"
C = "2026-12-03_t3_multi_property/"
B = "2026-12-03_t3_receipt_qualification/"
FILES = (C+"Control.sol", C+"capture.py", C+"qualify.py", C+"raw_results.json",
         C+"qualification.json", C+"qualification_checks.json", C+"summary.json",
         B+"raw_results.json", "2026-12-03_t3_property_control/probe.py")
# Reference digest is fixed after comparison to the exact historical Git blobs.
MANIFEST_SHA256 = "b2cc5e6f54aabf2b9386ea6be3cb4427da0b23fb6ab505867e38dc934d67ab3a"

def sha(b):
    return hashlib.sha256(b).hexdigest()

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")

def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode("utf-8")

def strict_json(data):
    def pairs(items):
        result = {}
        for k,v in items:
            if k in result:
                raise ValueError("duplicate JSON key")
            result[k]=v
        return result
    return json.loads(data, object_pairs_hook=pairs, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))

def bindings(files):
    raw = strict_json(files[C+"raw_results.json"])
    q = strict_json(files[C+"qualification.json"])
    assert len(raw["rows"])==len(q)==2
    assert {r["format"] for r in raw["rows"]}=={r["format"] for r in q}=={"text","json"}
    meta = {k:v for k,v in raw.items() if k!="rows"}
    result={}
    for row in raw["rows"]:
        fmt=row["format"]
        qualifier=next(r for r in q if r["format"]==fmt)
        abi=strict_json(row["compile"]["stdout"])
        source=sha(files[C+"Control.sol"])
        assert source==row["source_sha256"]
        result[fmt]={
            "schema":"t3c-retained-receipt-binding-v1", "reference_commit":BASE,
            "campaign_format":fmt, "source_sha256":source,
            "recorded_invocation_sha256":sha(canonical({k:row[k] for k in ("case","format","source_file","compiler_args","campaign_args")})),
            "capture_metadata_sha256":sha(canonical(meta)),
            "abi_and_selectors_sha256":sha(canonical(abi)),
            "compile_record_sha256":sha(canonical(row["compile"])),
            "campaign_record_sha256":sha(canonical(row["campaign"])),
            "compiler_stdout_sha256":sha(row["compile"]["stdout"].encode("utf-8")),
            "compiler_stderr_sha256":sha(row["compile"]["stderr"].encode("utf-8")),
            "campaign_stdout_sha256":sha(row["campaign"]["stdout"].encode("utf-8")),
            "campaign_stderr_sha256":sha(row["campaign"]["stderr"].encode("utf-8")),
            "campaign_row_sha256":sha(canonical(row)),
            "raw_results_file_sha256":sha(files[C+"raw_results.json"]),
            "qualification_record_sha256":sha(canonical(qualifier)),
            "qualification_file_sha256":sha(files[C+"qualification.json"]),
            "qualifier_code_sha256":sha(files[C+"qualify.py"]),
            "qualification":qualifier["result"],
        }
    return result

def make_manifest(files, receipts):
    return {"schema":"t3c-retained-integrity-v1","reference_commit":BASE,
            "files":{k:sha(v) for k,v in files.items()},
            "receipts":{k:sha(v) for k,v in receipts.items()}}

def verify(files, manifest_bytes, receipts):
    """Check all bytes before replay; no tool invocation or network access."""
    if sha(manifest_bytes)!=MANIFEST_SHA256:
        raise ValueError("reference_manifest_mismatch")
    manifest=strict_json(manifest_bytes)
    if set(files)!=set(FILES) or set(manifest["files"])!=set(FILES):
        raise ValueError("file_population_mismatch")
    if set(receipts)!=set(manifest["receipts"]) or set(receipts)!={"text","json"}:
        raise ValueError("receipt_population_mismatch")
    for name in FILES:
        if sha(files[name])!=manifest["files"][name]:
            raise ValueError("file_digest_mismatch:"+name)
    for fmt in ("text","json"):
        if sha(receipts[fmt])!=manifest["receipts"][fmt]:
            raise ValueError("receipt_digest_mismatch:"+fmt)
    expected=bindings(files)
    for fmt in ("text","json"):
        if receipts[fmt]!=encode(expected[fmt]):
            raise ValueError("receipt_binding_mismatch:"+fmt)
    # Execute only the already verified historical qualifier, with its file
    # dependencies reconstructed from checked bytes in a fresh temporary tree.
    with tempfile.TemporaryDirectory(prefix="sentinel-t3d-offline-") as t:
        root=Path(t)
        for name,data in files.items():
            dest=root/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
        ns={"__name__":"retained_qualifier","__file__":str(root/(C+"qualify.py"))}
        exec(compile(files[C+"qualify.py"],ns["__file__"],"exec"),ns)
        raw=strict_json(files[C+"raw_results.json"])
        replay=[{"format":r["format"],"result":ns["qualify"](raw,r)} for r in raw["rows"]]
        if replay!=strict_json(files[C+"qualification.json"]):
            raise ValueError("qualification_replay_mismatch")
    if expected["json"]["qualification"]["qualified"] is not False:
        raise ValueError("ambiguous_json_not_withheld")
    return {"integrity":"VERIFIED_RETAINED_FILES","reference_commit":BASE,
            "manifest_sha256":MANIFEST_SHA256,"file_count":len(files),
            "receipt_count":len(receipts),"qualification_replay":replay,
            "execution_authenticated":False,"general_parser_accepted":False}

def load(root):
    return ({name:(root/name).read_bytes() for name in FILES},
            (E/"manifest.json").read_bytes(),
            {fmt:(E/("receipt_"+fmt+".json")).read_bytes() for fmt in ("text","json")})

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--evidence-root",type=Path,default=E.parent)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=verify(*load(a.evidence_root))
    with a.output.open("xb") as f:f.write(encode(result))
    print(result["integrity"],result["file_count"],result["receipt_count"])
if __name__=="__main__":main()
