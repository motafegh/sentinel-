"""Read-only qualification of the fixed historical synthetic DATA report.

Default: read exact Git object paths, never protected DATA roots. Optional:
verify an exported directory containing exactly the reference files.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

ROOT=Path(__file__).resolve().parents[2]
EVIDENCE="docs/plan/system-modernization/evidence/2026-12-03_s4_data_provenance/"
HIST="docs/plan/system-modernization/evidence/2026-12-03_s4_data_synthetic_quality/"
BASE="11f371e354d44e92d55cd7df7783521304d58381"
CANDIDATE="4f7d3439b7ccb124431582f447717d127939f763"
POLICY="docs/plan/ml-R4/specs/data_vnext_policy_v1.json"
REPORT=HIST+"quality_report.json"
RECEIPT=HIST+"clean_checkout.json"
CAPTURE="tools/data_quality/replay_capture.py"
CODE=(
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
CANDIDATE_FILES=tuple(sorted((*CODE,POLICY,REPORT,HIST+"WORKING_RECORD.md",
    ".github/workflows/data-synthetic-quality.yml","tools/tests/test_synthetic_data_quality.py",
    "docs/plan/system-modernization/CURRENT_STATUS.md",
    "docs/plan/system-modernization/module-audits/S4-03_LABEL_RECOVERY_PROGRAM.md")))
FILES=tuple(sorted((*CANDIDATE_FILES,RECEIPT)))
MANIFEST_SHA256="c95898e6a6c1e4ddfbaf530f442bd4fdf329b6e07873bd0a04efdc04edd0d3a7"
SCHEMA="sentinel-synthetic-data-quality-v1"
REPORT_FIELDS={"schema","scope","overall","population","digests","source_code_sha256",
               "raw_manifest_sha256","representative_lineage","grouping","role_scenario",
               "checks","checks_passed","checks_total","gaps","not_run","real_labels_admitted","training_authorized"}
class Withheld(ValueError):
    def __init__(self,reason,detail=""):
        self.reason=reason
        self.detail=detail
        super().__init__(reason+(": "+detail if detail else ""))

def require(condition,reason,detail=""):
    if not condition:raise Withheld(reason,detail)

def sha(b):return hashlib.sha256(b).hexdigest()

def encode(x):return (json.dumps(x,indent=2,sort_keys=True,ensure_ascii=True,allow_nan=False)+"\n").encode()

def strict_json(data):
    def pairs(items):
        result={}
        for k,v in items:
            require(k not in result,"MALFORMED_JSON","duplicate key: "+k)
            result[k]=v
        return result
    try:
        return json.loads(data,object_pairs_hook=pairs,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (ValueError,UnicodeError) as exc:
        if isinstance(exc,Withheld):raise
        raise Withheld("MALFORMED_JSON",str(exc)) from exc

def fingerprint(data):return {"sha256":sha(data),"size":len(data)}

def is_digest(x):return isinstance(x,str) and re.fullmatch("[0-9a-f]{64}",x) is not None

def safe_name(name):
    if not isinstance(name,str):return False
    p=PurePosixPath(name)
    return bool(p.parts) and not p.is_absolute() and ".." not in p.parts and "\\" not in name and p.as_posix()==name

def verify_inventory(actual,declared,required):
    """Generic exact population and digest check, calibrated on authored controls."""
    require(isinstance(declared,dict),"MALFORMED_MANIFEST","files must be object")
    require(all(safe_name(n) for n in declared),"MALFORMED_MANIFEST","unsafe path")
    require(set(declared)==set(required),"MANIFEST_INCOMPLETE",
            "missing="+str(sorted(set(required)-set(declared)))+" extra="+str(sorted(set(declared)-set(required))))
    require(set(actual)==set(required),"ARTIFACT_POPULATION_MISMATCH",
            "missing="+str(sorted(set(required)-set(actual)))+" extra="+str(sorted(set(actual)-set(required))))
    for n in sorted(required):
        record=declared[n]
        require(isinstance(record,dict) and set(record)=={"size","sha256"} and
                type(record["size"]) is int and record["size"]>=0 and is_digest(record["sha256"]),
                "MALFORMED_MANIFEST",n)
        require(fingerprint(actual[n])==record,"ARTIFACT_DIGEST_MISMATCH",n)

def git_file(repo,commit,name):
    require(name in FILES,"UNEXPECTED_PATH",name)
    env={**os.environ,"GIT_NO_LAZY_FETCH":"1","GIT_OPTIONAL_LOCKS":"0","GIT_TERMINAL_PROMPT":"0"}
    p=subprocess.run(["git","-C",str(repo),"cat-file","blob",commit+":"+name],
                     env=env,capture_output=True,timeout=15,check=False)
    require(p.returncode==0,"REFERENCE_OBJECT_UNAVAILABLE",commit+":"+name)
    return p.stdout

def git_inputs(repo):
    return {name:git_file(repo,BASE,name) for name in FILES}

def directory_inputs(root):
    # Reject symlinks before reading, even if they point inside the bundle.
    require(root.is_dir() and not root.is_symlink(),"ARTIFACT_POPULATION_MISMATCH","bundle root unavailable")
    paths={}
    for path in root.rglob("*"):
        require(not path.is_symlink(),"UNSAFE_ARTIFACT_PATH",path.relative_to(root).as_posix())
        if path.is_dir():continue
        require(path.is_file(),"UNSAFE_ARTIFACT_PATH",path.relative_to(root).as_posix())
        paths[path.relative_to(root).as_posix()]=path
    require(set(paths)==set(FILES),"ARTIFACT_POPULATION_MISMATCH",
            "missing="+str(sorted(set(FILES)-set(paths)))+" extra="+str(sorted(set(paths)-set(FILES))))
    return {name:p.read_bytes() for name,p in paths.items()}

def validate_contract(files,manifest):
    """Specific v1 report contract, independently enforced before replay."""
    r=strict_json(files[REPORT]);p=strict_json(files[POLICY]);c=strict_json(files[RECEIPT])
    require(isinstance(r,dict) and r.get("schema")==SCHEMA,"STALE_REPORT_VERSION")
    require(set(r)==REPORT_FIELDS,"REPORT_SCHEMA_MISMATCH","top-level fields")
    require(manifest["report_schema"]==r["schema"] and manifest["reference_commit"]==BASE and
            manifest["candidate_commit"]==CANDIDATE,"STALE_REFERENCE_VERSION")
    require(p.get("schema")=="sentinel-data-vnext-policy-v1" and p.get("policy_version")=="data-vnext-policy-v1" and
            p.get("status")=="ACCEPTED_G5" and manifest["policy_version"]==p["policy_version"],"STALE_POLICY_VERSION")
    require(r["digests"]["policy"]==sha(files[POLICY])==manifest["policy_sha256"],"POLICY_BINDING_MISMATCH")
    require(r["source_code_sha256"]=={n:sha(files[n]) for n in CODE},"CODE_BINDING_MISMATCH")
    require(set(r["digests"])=={"policy","grouping","claims","fabricated_label_csv","role_rows","projected_cells"} and
            all(is_digest(h) for h in r["digests"].values()),"REPORT_SCHEMA_MISMATCH","derived digests")
    require(set(r["raw_manifest_sha256"])=={"dive","solidifi","smartbugs_curated"} and
            all(is_digest(h) for h in r["raw_manifest_sha256"].values()),"REPORT_SCHEMA_MISMATCH","raw manifests")
    checks=r["checks"]
    require(isinstance(checks,list) and all(isinstance(x,dict) and set(x)=={"id","passed","seam","observed"} and
            isinstance(x["id"],str) and isinstance(x["seam"],str) and type(x["passed"]) is bool for x in checks),
            "REPORT_SCHEMA_MISMATCH","check rows")
    require(len(checks)==47 and len({x["id"] for x in checks})==47 and
            [(x["id"],x["seam"]) for x in checks]==[tuple(x) for x in manifest["check_contract"]] and
            type(r["checks_total"]) is int and type(r["checks_passed"]) is int and
            r["checks_total"]==r["checks_passed"]==47 and all(x["passed"] for x in checks),"CHECK_POPULATION_MISMATCH")
    by={x["id"]:x["observed"] for x in checks}
    require(r["overall"]=="PASS_WITH_LIMITATIONS" and type(r["real_labels_admitted"]) is int and
            r["real_labels_admitted"]==0 and r["training_authorized"] is False and
            r["role_scenario"]["physical_representation_validated"] is False and
            r["role_scenario"]["availability_assumption"]=="hypothetical in-memory role planner input only" and
            by["out_of_domain_conflict_withheld_by_qa"]["disposition"]=="WITHHELD_UNSUPPORTED_CLAIM_DOMAIN" and
            by["synthetic_explicit_assessment_schema"]["real_admitted_negatives"]==0 and
            by["synthetic_explicit_assessment_schema"]["usage"]=="EVALUATION_ONLY_NOT_TRAINING_AUTHORITY" and
            isinstance(r["gaps"],list) and len(r["gaps"])==4,"UNSUPPORTED_CLAIM_PROMOTION")
    require(c["candidate_commit"]==CANDIDATE,"STALE_CHECKOUT_RECEIPT")
    require(c["byte_identical_report_sha256"]==sha(files[REPORT]) and
            c["source_code_hashes_verified"]==len(CODE) and c["materialized_files"]==len(CANDIDATE_FILES),
            "CHECKOUT_BINDING_MISMATCH")
    commands=c["commands"]
    require(all(type(x["exit_code"]) is int and x["exit_code"]==0 for x in commands),"CHECKOUT_COMMAND_FAILURE")
    listings=[x["materialized_files"] for x in commands if "materialized_files" in x]
    require(len(listings)==1 and sorted(listings[0])==list(CANDIDATE_FILES),"CHECKOUT_INVENTORY_MISMATCH")
    json_runs=[x for x in commands if x["command"]==["unshare","-Urn","--","python3","-S","tools/data_quality/evaluate.py","--json"]]
    require(len(json_runs)==1 and json_runs[0]["stdout_sha256"]==sha(files[REPORT]) and
            json_runs[0]["stdout_bytes"]==len(files[REPORT]),"CHECKOUT_BINDING_MISMATCH","report replay command")
    require(all(c[k] is True for k in ("clean_before","clean_after","network_isolated","scratch_removed")) and
            c["network_namespace_probe"]!=c["host_namespace"] and c["training_authorized"] is False and
            c["real_labels_admitted"]==c["new_campaigns"]==c["new_solidity_compilations"]==0,"CHECKOUT_SCOPE_MISMATCH")
    return r

def replay(files,capture):
    # No execution of code directly from the supplied directory: write only
    # already checked bytes to fresh scratch, isolate Python import path.
    with tempfile.TemporaryDirectory(prefix="sentinel-data-provenance-") as t:
        root=Path(t);checkout=root/"checkout";scratch=root/"generated";scratch.mkdir()
        home=root/"home";home.mkdir()
        for name in (*CODE,POLICY):
            dest=checkout/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(files[name])
        helper=root/"capture.py";helper.write_bytes(capture)
        out=root/"output"
        env={"HOME":str(home),"PATH":os.defpath,"LANG":"C.UTF-8","PYTHONNOUSERSITE":"1",
             "PYTHONDONTWRITEBYTECODE":"1"}
        # -I ignores PYTHON* env and cwd imports; -B disables bytecode, -S disables site.
        proc=subprocess.run([sys.executable,"-I","-B","-S",str(helper),str(checkout),str(scratch),str(out)],
                            cwd=root,env=env,capture_output=True,timeout=30,check=False)
        require(proc.returncode==0,"REPLAY_FAILED",proc.stderr.decode(errors="replace").replace(t,"<scratch>")[:1000])
        return (out/"quality_report.json").read_bytes(),(out/"replay_inventory.json").read_bytes()

def verify(files,manifest_bytes,inventory_bytes,capture,*,run_replay=True):
    require(sha(manifest_bytes)==MANIFEST_SHA256,"REFERENCE_MANIFEST_MISMATCH")
    m=strict_json(manifest_bytes)
    require(m["schema"]=="sentinel-data-provenance-manifest-v1" and m["reference_commit"]==BASE and
            m["candidate_commit"]==CANDIDATE,"STALE_REFERENCE_VERSION")
    verify_inventory(files,m["files"],FILES)
    candidate=m["candidate_files"]
    require(set(candidate)==set(CANDIDATE_FILES),"CHECKOUT_INVENTORY_MISMATCH")
    differences=[n for n in CANDIDATE_FILES if candidate[n]!=m["files"][n]]
    require(differences==m["candidate_changed_in_handoff"]==[HIST+"WORKING_RECORD.md"],
            "CHECKOUT_BINDING_MISMATCH","candidate/reference bytes")
    require(sha(capture)==m["capture_sha256"],"CAPTURE_CODE_MISMATCH")
    require(sha(inventory_bytes)==m["replay_inventory_sha256"],"REPLAY_INVENTORY_MISMATCH")
    try:r=validate_contract(files,m)
    except (KeyError,TypeError,IndexError,AttributeError) as exc:raise Withheld("REPORT_SCHEMA_MISMATCH",str(exc)) from exc
    inventory=strict_json(inventory_bytes)
    require(inventory["schema"]=="sentinel-synthetic-replay-inventory-v1" and
            inventory["report_sha256"]==sha(files[REPORT]) and inventory["report_bytes"]==len(files[REPORT]),
            "REPLAY_INVENTORY_MISMATCH")
    require(len(inventory["initial_fixture_files"])==m["initial_fixture_count"] and
            len(inventory["final_scratch_files"])==m["final_scratch_count"] and
            len(inventory["selected_seam_calls"])==m["selected_call_count"],"REPLAY_INVENTORY_MISMATCH")
    initial=inventory["initial_fixture_files"];final=inventory["final_scratch_files"]
    require(all(safe_name(n) and final.get(n)==v for n,v in initial.items()),
            "REPLAY_INVENTORY_MISMATCH","initial snapshot")
    require(set(final)-set(initial)=={"claims.jsonl","fabricated-labels.csv","grouping.json"},
            "REPLAY_INVENTORY_MISMATCH","derived file population")
    for key,name in (("claims","claims.jsonl"),("grouping","grouping.json"),("fabricated_label_csv","fabricated-labels.csv")):
        require(final[name]["sha256"]==r["digests"][key],"REPLAY_INVENTORY_MISMATCH",name)
    for source,digest in r["raw_manifest_sha256"].items():
        require(initial["raw/"+source+"/ingestion.json"]["sha256"]==digest,
                "REPLAY_INVENTORY_MISMATCH",source)
    if run_replay:
        report2,inventory2=replay(files,capture)
        require(report2==files[REPORT],"REPLAY_REPORT_MISMATCH")
        require(inventory2==inventory_bytes,"REPLAY_INVENTORY_MISMATCH")
    return {"schema":"sentinel-data-provenance-verification-v1","disposition":"VERIFIED_REPLAY" if run_replay else "VERIFIED_RETAINED_ONLY",
            "reference_commit":BASE,"historical_candidate_commit":CANDIDATE,"reference_manifest_sha256":MANIFEST_SHA256,
            "report_sha256":sha(files[REPORT]),"report_schema":r["schema"],"policy_version":m["policy_version"],
            "files_verified":len(files),"code_files_verified":len(CODE),"historical_checkout_files":len(CANDIDATE_FILES),
            "initial_fixture_files":m["initial_fixture_count"],"final_scratch_files":m["final_scratch_count"],
            "selected_seam_calls":m["selected_call_count"],"historical_report_checks":r["checks_total"],
            "replay_performed":run_replay,"execution_authenticated":False,"independent_review_established":False,
            "real_label_truth_established":False,"training_authorized":False,
            "withheld":[{"claim":"physical DATA eligibility","reason":"actual role freezer refused missing representation; role outputs hypothetical"},
                        {"claim":"contradictory outcome admission","reason":"positive-only builder domain gap; research QA withheld"},
                        {"claim":"confirmed negative truth","reason":"fabricated review fields only, no genuine independent evidence"},
                        {"claim":"historical execution authentication","reason":"trusted reference bytes and new replay do not attest past execution"}]}

def load_reference():
    return ((ROOT/(EVIDENCE+"reference_manifest.json")).read_bytes(),
            (ROOT/(EVIDENCE+"replay_inventory.json")).read_bytes(),(ROOT/CAPTURE).read_bytes())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",type=Path,help="strict portable historical file directory; otherwise exact Git object")
    p.add_argument("--retained-only",action="store_true",help="verify retained bytes/contract without executing replay")
    a=p.parse_args()
    try:
        m,i,c=load_reference()
        files=directory_inputs(a.bundle) if a.bundle else git_inputs(ROOT)
        result=verify(files,m,i,c,run_replay=not a.retained_only)
    except (Withheld,OSError,subprocess.TimeoutExpired,KeyError,TypeError,ValueError) as exc:
        result={"schema":"sentinel-data-provenance-verification-v1","disposition":"WITHHELD",
                "reason":exc.reason if isinstance(exc,Withheld) else "VERIFICATION_UNAVAILABLE",
                "detail":str(exc),"training_authorized":False,"independent_review_established":False}
        print(encode(result).decode(),end="")
        return 2
    print(encode(result).decode(),end="")
    return 0
if __name__=="__main__":raise SystemExit(main())
