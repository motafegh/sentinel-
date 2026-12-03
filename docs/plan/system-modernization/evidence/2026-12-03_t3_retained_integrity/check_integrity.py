"""Offline retained-file tamper and substitution checks; never run a campaign."""
import argparse
import copy
from pathlib import Path
from integrity import (C, FILES, E, bindings, canonical, encode, load,
                       make_manifest, sha, strict_json, verify)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    files,manifest,receipts=load(E.parent)
    initial=verify(files,manifest,receipts)
    checks={}
    def accept(name, f, m, r):
        result=verify(f,m,r)
        checks[name]={"passed":result==initial,"observed":result["integrity"]}
    def reject(name, f, m, r, prefix):
        try:
            verify(f,m,r)
        except ValueError as exc:
            checks[name]={"passed":str(exc).startswith(prefix),"observed":str(exc)}
        else:
            checks[name]={"passed":False,"observed":"unexpected_acceptance"}
    accept("identical_bytes_replay",dict(files),bytes(manifest),dict(receipts))
    accept("different_mapping_order_same_bytes",dict(reversed(list(files.items()))),
           manifest,dict(reversed(list(receipts.items()))))
    for name in FILES:
        changed=dict(files);changed[name]+=b" "
        reject("changed_file:"+name,changed,manifest,receipts,"file_digest_mismatch:"+name)
    for fmt in receipts:
        altered=dict(receipts);altered[fmt]+=b" "
        reject("changed_receipt:"+fmt,files,manifest,altered,"receipt_digest_mismatch:"+fmt)
    reject("changed_manifest",files,manifest+b" ",receipts,"reference_manifest_mismatch")
    altered=dict(receipts);altered["text"]=receipts["json"]
    reject("json_receipt_substituted_for_text",files,manifest,altered,"receipt_digest_mismatch:text")
    altered=dict(receipts);altered["json"]=receipts["text"]
    reject("text_receipt_substituted_for_json",files,manifest,altered,"receipt_digest_mismatch:json")
    reject("both_receipts_swapped",files,manifest,
           {"text":receipts["json"],"json":receipts["text"]},"receipt_digest_mismatch:")
    def mutate_raw(name,fn):
        raw=strict_json(files[C+"raw_results.json"])
        text=next(r for r in raw["rows"] if r["format"]=="text")
        js=next(r for r in raw["rows"] if r["format"]=="json")
        before=canonical(raw)
        fn(raw,text,js)
        assert before!=canonical(raw),name
        altered=dict(files);altered[C+"raw_results.json"]=encode(raw)
        reject(name,altered,manifest,receipts,"file_digest_mismatch:"+C+"raw_results.json")
        return altered
    mutate_raw("changed_source_binding",lambda raw,t,j:t.update(source_sha256="0"*64))
    mutate_raw("changed_invocation",lambda raw,t,j:t["campaign_args"].__setitem__(2,"Other"))
    mutate_raw("changed_abi",lambda raw,t,j:t["compile"].update(stdout=t["compile"]["stdout"].replace("4d4279c5","00000000")))
    mutate_raw("changed_stdout",lambda raw,t,j:t["campaign"].update(stdout=t["campaign"]["stdout"]+"\n"))
    mutate_raw("changed_stderr",lambda raw,t,j:t["campaign"].update(stderr="altered"))
    mutate_raw("changed_exit_code",lambda raw,t,j:t["campaign"].update(exit_code=0))
    mutate_raw("substituted_other_campaign_record",lambda raw,t,j:t.update(campaign=copy.deepcopy(j["campaign"])))
    mutate_raw("swapped_campaign_records",lambda raw,t,j:(t.update(campaign=j["campaign"]),j.update(campaign=strict_json(files[C+"raw_results.json"])["rows"][1]["campaign"])))
    mutate_raw("swapped_full_rows",lambda raw,t,j:raw["rows"].reverse())
    changed=dict(files)
    q=strict_json(changed[C+"qualification.json"]);q[0]["result"],q[1]["result"]=q[1]["result"],q[0]["result"]
    changed[C+"qualification.json"]=encode(q)
    reject("swapped_qualification_records",changed,manifest,receipts,"file_digest_mismatch:"+C+"qualification.json")
    # Re-sealing an otherwise semantically equivalent raw-output change is not
    # authorized: the reference digest is fixed outside the submitted manifest.
    altered=dict(files);altered[C+"raw_results.json"]+=b" "
    new_receipts={k:encode(v) for k,v in bindings(altered).items()}
    new_manifest=encode(make_manifest(altered,new_receipts))
    assert sha(new_manifest)!=sha(manifest)
    reject("recomputed_manifest_and_receipts",altered,new_manifest,new_receipts,"reference_manifest_mismatch")
    reject("missing_file",{k:v for k,v in files.items() if k!=FILES[0]},manifest,receipts,"file_population_mismatch")
    reject("missing_receipt",files,manifest,{"text":receipts["text"]},"receipt_population_mismatch")
    assert all(v["passed"] for v in checks.values()),checks
    result={"scope":"offline exact retained bytes and receipt substitution controls; no new campaigns",
            "checks":checks,"passed":sum(v["passed"] for v in checks.values()),"total":len(checks)}
    with a.output.open("xb") as f:f.write(encode(result))
    print(result["passed"],"/",result["total"],"passed")
if __name__=="__main__":main()
