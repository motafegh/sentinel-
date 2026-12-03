"""Fixed public-safe reviewer delivery; only existing offline entry points."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
import zipfile

BASE="d5551f133e7b88a6f023712439ac7e695176a10d"
DATA_BASE="11f371e354d44e92d55cd7df7783521304d58381"
E="docs/plan/system-modernization/evidence/"
R4="docs/plan/ml-R4/"
PORT="docs/plan/portfolio-professionalization/evidence/2026-12-03_offline_reviewer/"
DELIVERY="docs/plan/portfolio-professionalization/evidence/2026-12-03_reviewer_delivery/"
D=E+"2026-12-03_t3_retained_integrity/"
C=E+"2026-12-03_t3_multi_property/"
P=E+"2026-12-03_s4_data_provenance/"
H=E+"2026-12-03_s4_data_synthetic_quality/"
Q=E+"2026-12-03_s4_data_claim_conflicts/"
SCHEMA="sentinel-reviewer-kit-v1"

# Closed, explicit file lists. No glob or directory expansion for delivery.
CORE=(
    "LICENSE",
    "tools/showcase_sentinel.py","tools/reviewer_walkthrough.py","tools/reviewer_label_controls.json",
    "agents/src/orchestration/graph.py","agents/src/mcp/servers/audit/_readonly_handlers.py",
    "zkml/src/distillation/proxy_model.py","zkml/ezkl/settings.json",
    R4+"PLAN_STATUS_MATRIX.md","docs/handbook/_meta/current_r4.json",
    R4+"evidence/2026-09-02_v10_v26_physical_acceptance/acceptance.json",
    R4+"evidence/2026-09-29_guarded_token_physical_acceptance/acceptance.json",
    R4+"evidence/2026-08-15_phase8_logical_v3/logical_v3_acceptance.json",
    R4+"specs/data_vnext_policy_v1.json","data_module/sentinel_data/vnext/policy.py",
    PORT+"showcase.json",PORT+"walkthrough.json",PORT+"clean_checkout.json",
    D+"integrity.py",D+"manifest.json",D+"receipt_text.json",D+"receipt_json.json",D+"HANDOFF.md",
    C+"Control.sol",C+"capture.py",C+"qualify.py",C+"raw_results.json",
    C+"qualification.json",C+"qualification_checks.json",C+"summary.json",
    E+"2026-12-03_t3_receipt_qualification/raw_results.json",
    E+"2026-12-03_t3_property_control/probe.py",
    "tools/data_quality/provenance.py","tools/data_quality/replay_capture.py",
    P+"reference_manifest.json",P+"replay_inventory.json",P+"verification.json",
    Q+"report.json",Q+"clean_checkout.json",
)
HISTORICAL=(
    ".github/workflows/data-synthetic-quality.yml",
    "data_module/sentinel_data/__init__.py",
    "data_module/sentinel_data/preprocessing/__init__.py",
    *("data_module/sentinel_data/preprocessing/"+n+".py" for n in
      ("r4_completeness","r4_grouping_v3","r4_raw_verifier","r4_versions")),
    *("data_module/sentinel_data/vnext/"+n+".py" for n in
      ("__init__","builder","confirmed_negative_evaluation","dive_observations","loader","policy",
       "publication","r4_builder","r4_logical_v3","r4_source_claims","r4_v3_versions",
       "representations","review_reservations","validator")),
    R4+"specs/data_vnext_policy_v1.json",
    "docs/plan/system-modernization/CURRENT_STATUS.md",
    H+"WORKING_RECORD.md",H+"clean_checkout.json",H+"quality_report.json",
    "docs/plan/system-modernization/module-audits/S4-03_LABEL_RECOVERY_PROGRAM.md",
    "tools/data_quality/evaluate.py","tools/data_quality/fixtures.py","tools/data_quality/qa.py",
    "tools/tests/test_synthetic_data_quality.py",
)
LOCAL={"kit.py":"tools/reviewer_delivery/kit.py","START_HERE.md":"tools/reviewer_delivery/START_HERE.md"}
ORIGINS={**{"core/"+n:{"commit":BASE,"path":n} for n in CORE},
         **{"historical/"+n:{"commit":DATA_BASE,"path":n} for n in HISTORICAL},
         **{n:{"commit":None,"path":p} for n,p in LOCAL.items()}}
EXPECTED=set(ORIGINS)
EXPECTED_DIRS={p.as_posix() for n in EXPECTED for p in PurePosixPath(n).parents if p.as_posix()!="."}
# Only these three established CLI invocations are ever executed.
STEPS=(
    ("static_showcase","core/tools/showcase_sentinel.py",["--json"],"core/"+PORT+"showcase.json"),
    ("reviewer_walkthrough","core/tools/reviewer_walkthrough.py",["--json"],"core/"+PORT+"walkthrough.json"),
    ("portable_data_provenance","core/tools/data_quality/provenance.py",["--bundle","historical"],"core/"+P+"verification.json"),
)

class Refusal(ValueError):
    def __init__(self,reason,detail=""):
        self.reason=reason;self.detail=detail
        super().__init__(reason+(": "+detail if detail else ""))

def require(ok,reason,detail=""):
    if not ok:raise Refusal(reason,detail)

def sha(b):return hashlib.sha256(b).hexdigest()

def encode(x):return (json.dumps(x,indent=2,sort_keys=True,ensure_ascii=True,allow_nan=False)+"\n").encode()

def parse(b):
    def pairs(xs):
        result={}
        for k,v in xs:
            require(k not in result,"MALFORMED_MANIFEST","duplicate key "+k)
            result[k]=v
        return result
    try:return json.loads(b,object_pairs_hook=pairs,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (ValueError,UnicodeError) as exc:
        if isinstance(exc,Refusal):raise
        raise Refusal("MALFORMED_MANIFEST",str(exc)) from exc

def fingerprint(data):return {"size":len(data),"sha256":sha(data)}

def digest(x):return isinstance(x,str) and re.fullmatch("[0-9a-f]{64}",x) is not None

def validate_manifest(raw,expected_sha):
    require(digest(expected_sha),"EXPECTED_MANIFEST_DIGEST_REQUIRED")
    require(sha(raw)==expected_sha,"MANIFEST_DIGEST_MISMATCH")
    m=parse(raw)
    require(isinstance(m,dict) and set(m)=={"schema","baseline_commit","historical_data_commit","files"} and
            m["schema"]==SCHEMA and m["baseline_commit"]==BASE and m["historical_data_commit"]==DATA_BASE,
            "MANIFEST_VERSION_MISMATCH")
    require(isinstance(m["files"],dict) and set(m["files"])==EXPECTED,"MANIFEST_POPULATION_MISMATCH")
    for n,r in m["files"].items():
        require(isinstance(r,dict) and set(r)=={"size","sha256","origin"} and
                type(r["size"]) is int and r["size"]>=0 and digest(r["sha256"]) and r["origin"]==ORIGINS[n],
                "MALFORMED_MANIFEST",n)
    return m

def read_path(root,name):
    p=root
    for part in PurePosixPath(name).parts:
        p=p/part
        require(not p.is_symlink(),"UNSAFE_PATH",name)
    require(p.is_file(),"MISSING_REQUIRED_CONTENT",name)
    return p.read_bytes()

def collect(root):
    require(root.is_dir(),"MISSING_REQUIRED_CONTENT","kit directory")
    require(not root.is_symlink(),"UNSAFE_PATH","kit directory")
    entries={};dirs=set()
    # Inspect entry names/types before reading any bytes.
    for p in root.rglob("*"):
        n=p.relative_to(root).as_posix()
        require(not p.is_symlink(),"UNSAFE_PATH",n)
        if p.is_dir():
            dirs.add(n);continue
        require(p.is_file(),"UNSAFE_PATH",n)
        entries[n]=p
    wanted=EXPECTED|{"manifest.json"}
    require(set(entries)==wanted,"KIT_POPULATION_MISMATCH",
            "missing="+str(sorted(wanted-set(entries)))+" extra="+str(sorted(set(entries)-wanted)))
    require(dirs==EXPECTED_DIRS,"KIT_DIRECTORY_MISMATCH",
            "missing="+str(sorted(EXPECTED_DIRS-dirs))+" extra="+str(sorted(dirs-EXPECTED_DIRS)))
    return {n:read_path(root,n) for n in wanted}

def check_bytes(files,raw,expected_sha):
    m=validate_manifest(raw,expected_sha)
    require(set(files)==EXPECTED,"KIT_POPULATION_MISMATCH",
            "missing="+str(sorted(EXPECTED-set(files)))+" extra="+str(sorted(set(files)-EXPECTED)))
    for n in sorted(EXPECTED):
        r=m["files"][n]
        require(fingerprint(files[n])=={"size":r["size"],"sha256":r["sha256"]},"CONTENT_DIGEST_MISMATCH",n)
    return m

def git_blob(repo,commit,name):
    env={**os.environ,"GIT_NO_LAZY_FETCH":"1","GIT_OPTIONAL_LOCKS":"0","GIT_TERMINAL_PROMPT":"0",
         "GIT_CONFIG_NOSYSTEM":"1","GIT_CONFIG_GLOBAL":os.devnull}
    args=["git","-C",str(repo)]
    try:
        # Exact tree entry must be regular tracked blob, not a symlink.
        q=subprocess.run([*args,"ls-tree",commit,"--",name],env=env,capture_output=True,timeout=15,check=False)
        require(q.returncode==0 and q.stdout,"GIT_REFERENCE_UNAVAILABLE",commit+":"+name)
        line=q.stdout.decode("utf-8").strip().split("\t")
        require(len(line)==2 and line[1]==name and line[0].split()[:2] in (["100644","blob"],["100755","blob"]),
                "UNSAFE_GIT_ENTRY",name)
        p=subprocess.run([*args,"cat-file","blob",commit+":"+name],env=env,capture_output=True,timeout=15,check=False)
    except FileNotFoundError as exc:raise Refusal("GIT_UNAVAILABLE","build requires Git and exact local objects") from exc
    require(p.returncode==0,"GIT_REFERENCE_UNAVAILABLE",commit+":"+name)
    return p.stdout

def source_files(repo):
    files={}
    for n,o in sorted(ORIGINS.items()):
        files[n]=git_blob(repo,o["commit"],o["path"]) if o["commit"] else read_path(repo,o["path"])
    return files

def build(repo,output,manifest_raw,expected_sha):
    validate_manifest(manifest_raw,expected_sha)
    require(not output.exists() and not output.is_symlink(),"DESTINATION_EXISTS",str(output))
    files=source_files(repo)
    check_bytes(files,manifest_raw,expected_sha)
    # No output until all required source bytes have passed verification.
    output.mkdir(parents=True,exist_ok=False)
    write_files(output,{**files,"manifest.json":manifest_raw})
    require(verify(output,expected_sha)==files,"BUILD_VERIFICATION_MISMATCH")
    return {"disposition":"BUILT_VERIFIED_KIT","manifest_sha256":expected_sha,"files":len(files)+1,
            "payload_bytes":sum(len(b) for b in files.values()),"git_required_for_build":True}

def write_files(root,files):
    for n,b in sorted(files.items()):
        p=root/n;p.parent.mkdir(parents=True,exist_ok=True)
        with p.open("xb") as f:f.write(b)

def verify(root,expected_sha):
    files=collect(root)
    raw=files.pop("manifest.json")
    check_bytes(files,raw,expected_sha)
    return files

def pack(root,output,expected_sha):
    files=verify(root,expected_sha)
    raw=read_path(root,"manifest.json")
    check_bytes(files,raw,expected_sha)
    require(not output.exists() and not output.is_symlink(),"DESTINATION_EXISTS",str(output))
    # Fixed ZIP_STORED metadata avoids compressor-version variability.
    with zipfile.ZipFile(output,"x",compression=zipfile.ZIP_STORED) as z:
        for name,data in sorted({**files,"manifest.json":raw}.items()):
            info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
            info.create_system=3
            info.external_attr=0o100644 << 16
            z.writestr(info,data)
    with zipfile.ZipFile(output,"r") as z:
        expected={**files,"manifest.json":raw}
        require(z.namelist()==sorted(expected) and all(z.read(n)==b for n,b in expected.items()),
                "ARCHIVE_VERIFICATION_MISMATCH")
    return {"disposition":"PACKED_VERIFIED_KIT","files":len(files)+1,
            "manifest_sha256":expected_sha,"archive_sha256":sha(output.read_bytes()),"archive_bytes":output.stat().st_size,
            "format":"ZIP_STORED_FIXED_METADATA"}

def replay(files):
    # Caller passes already verified bytes. Only fixed steps, no arbitrary command inputs.
    with tempfile.TemporaryDirectory(prefix="sentinel-reviewer-kit-") as t:
        root=Path(t);home=root/"home";home.mkdir()
        write_files(root,files)
        env={"HOME":str(home),"PATH":os.defpath,"LANG":"C.UTF-8"}
        results=[]
        for name,script,args,expected in STEPS:
            actual_args=[str(root/a) if a=="historical" else a for a in args]
            proc=subprocess.run([sys.executable,"-I","-B","-S",str(root/script),*actual_args],
                                cwd=root,env=env,capture_output=True,timeout=60,check=False)
            require(proc.returncode==0,"REPLAY_STEP_FAILED",
                    name+" exit="+str(proc.returncode)+" "+proc.stderr.decode(errors="replace").replace(t,"<scratch>")[:500])
            require(proc.stdout==files[expected],"REPLAY_OUTPUT_MISMATCH",name)
            require(not proc.stderr,"REPLAY_UNEXPECTED_STDERR",name)
            results.append({"step":name,"exit_code":0,"expected_path":expected,
                            "output_sha256":sha(proc.stdout),"byte_identical":True})
        # Verify the scratch payload was not modified and no extra files were generated.
        for n,b in files.items():
            require(read_path(root,n)==b,"REPLAY_CHANGED_INPUT",n)
        extras=[p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.relative_to(root).as_posix() not in files]
        require(not extras,"REPLAY_UNEXPECTED_FILES",str(extras))
        return results

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    b=sub.add_parser("build");b.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[2]);b.add_argument("--output-dir",type=Path,required=True)
    b.add_argument("--manifest-sha256",required=True)
    q=sub.add_parser("pack");q.add_argument("--root",type=Path,required=True)
    q.add_argument("--output",type=Path,required=True);q.add_argument("--manifest-sha256",required=True)
    for action in ("verify","replay"):
        q=sub.add_parser(action);q.add_argument("--root",type=Path,default=Path.cwd());q.add_argument("--manifest-sha256",required=True)
    a=parser.parse_args()
    try:
        if a.action=="build":
            raw=read_path(a.repo,DELIVERY+"manifest.json")
            result=build(a.repo,a.output_dir,raw,a.manifest_sha256)
        elif a.action=="pack":
            result=pack(a.root,a.output,a.manifest_sha256)
        else:
            files=verify(a.root,a.manifest_sha256)
            result={"disposition":"VERIFIED_INVENTORY","files":len(files)+1,"manifest_sha256":a.manifest_sha256,"git_required_for_replay":False}
            if a.action=="replay":
                result["steps"]=replay(files);result["disposition"]="VERIFIED_REPLAY"
        result.update({"schema":"sentinel-reviewer-delivery-receipt-v1","historical_reconstruction":"NOT_RUN_GIT_DEPENDENT",
                       "closed_claim_study":"REFERENCE_ONLY_NOT_REPLAYED","live_paths":"NOT_RUN",
                       "independent_review_established":False,"training_authorized":False})
        print(encode(result).decode(),end="")
        return 0
    except (Refusal,OSError,ValueError,TypeError,KeyError,subprocess.TimeoutExpired) as exc:
        result={"schema":"sentinel-reviewer-delivery-receipt-v1","disposition":"WITHHELD",
                "reason":exc.reason if isinstance(exc,Refusal) else "DELIVERY_UNAVAILABLE",
                "detail":exc.detail if isinstance(exc,Refusal) else str(exc),"training_authorized":False}
        print(encode(result).decode(),end="")
        return 2
if __name__=="__main__":raise SystemExit(main())
