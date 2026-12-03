"""Build the fixed research reference from exact local Git objects, offline."""
from pathlib import Path
import argparse
from provenance import (ROOT, BASE, CANDIDATE, FILES, CANDIDATE_FILES, REPORT, RECEIPT, POLICY,
                        CAPTURE, SCHEMA, sha, fingerprint, strict_json, encode, git_inputs,
                        git_file, validate_contract, replay, verify_inventory, require)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    files=git_inputs(ROOT)
    # Historical clean-checkout candidate differs only in the working record
    # which was appended after the recorded replay; compare all other bytes.
    candidate={n:git_file(ROOT,CANDIDATE,n) for n in CANDIDATE_FILES}
    changed=[n for n in CANDIDATE_FILES if candidate[n]!=files[n]]
    require(changed==[REPORT.rsplit("/",1)[0]+"/WORKING_RECORD.md"],"HISTORICAL_CANDIDATE_MISMATCH",str(changed))
    r=strict_json(files[REPORT]);pdoc=strict_json(files[POLICY])
    capture=(ROOT/CAPTURE).read_bytes()
    report,inventory=replay(files,capture)
    require(report==files[REPORT],"REPLAY_REPORT_MISMATCH")
    inv=strict_json(inventory)
    m={"schema":"sentinel-data-provenance-manifest-v1","reference_commit":BASE,"candidate_commit":CANDIDATE,
       "files":{n:fingerprint(files[n]) for n in FILES},
       "candidate_files":{n:fingerprint(candidate[n]) for n in CANDIDATE_FILES},
       "candidate_changed_in_handoff":changed,"report_schema":SCHEMA,"policy_version":pdoc["policy_version"],
       "policy_sha256":sha(files[POLICY]),"check_contract":[[x["id"],x["seam"]] for x in r["checks"]],
       "capture_sha256":sha(capture),"replay_inventory_sha256":sha(inventory),
       "initial_fixture_count":len(inv["initial_fixture_files"]),"final_scratch_count":len(inv["final_scratch_files"]),
       "selected_call_count":len(inv["selected_seam_calls"])}
    verify_inventory(files,m["files"],FILES);validate_contract(files,m)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for name,data in (("reference_manifest.json",encode(m)),("replay_inventory.json",inventory)):
        with (a.output_dir/name).open("xb") as f:f.write(data)
    print(sha(encode(m)))
if __name__=="__main__":main()
