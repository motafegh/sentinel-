"""Scratch tracked archive, explicit hash-bound worktree overlay, isolated child process."""
import argparse, hashlib,json,os,shutil,subprocess,tempfile
from pathlib import Path
E=Path(__file__).resolve().parent
ROOT=Path.cwd()
OVERLAY=['agents/configs/runtime_default.yaml', 'agents/configs/runtime_slither_deep.yaml', 'agents/src/config/runtime.py', 'agents/src/orchestration/static_profile.py', 'agents/src/orchestration/nodes/quick_screen.py', 'agents/src/orchestration/nodes/static_analysis.py', 'agents/src/orchestration/routing.py', 'agents/src/orchestration/verdict/adequacy.py']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--python",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--omit-aderyn",action="store_true");p.add_argument("--profile",choices=["legacy-dual-screen-v1","slither-deep-v1"],required=True);a=p.parse_args()
    head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    compiler=Path.home()/".solc-select/artifacts/solc-0.8.22/solc-0.8.22"
    aderyn=Path.home()/".cargo/bin/aderyn"
    results=[]
    with tempfile.TemporaryDirectory(prefix="sentinel-task-utility-") as tmp:
        root=Path(tmp);snap=root/"source";snap.mkdir()
        with subprocess.Popen(["git","archive",head,"agents/src","agents/configs","agents/tests","agents/pyproject.toml","schemas"],stdout=subprocess.PIPE) as archive:
            subprocess.run(["tar","-xf","-","-C",str(snap)],stdin=archive.stdout,check=True);archive.stdout.close();assert archive.wait()==0
        for path in OVERLAY:shutil.copyfile(ROOT/path,snap/path)
        bin_dir=root/"bin";bin_dir.mkdir();(bin_dir/"solc").symlink_to(compiler)
        # No retired binary: install a harmless invocation sentinel in scratch PATH.
        # If invoked, it logs an attempt and exits nonzero; never masquerades as an analyzer.
        marker=root/"aderyn-attempts"
        sentinel=bin_dir/"aderyn"
        sentinel.write_text("#!/bin/sh\nprintf 'attempt\\n' >> "+str(marker)+"\nexit 97\n")
        sentinel.chmod(0o700)
        home=root/"home";home.mkdir()
        env={"HOME":str(home),"PATH":str(bin_dir)+":/usr/bin:/bin","LANG":"C.UTF-8","PYTHONPATH":str(snap/"agents")+":"+str(snap),"PYTHONNOUSERSITE":"1","PYTHONDONTWRITEBYTECODE":"1","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","CUDA_VISIBLE_DEVICES":"","AGENTS_DISABLE_LLM":"1","SENTINEL_DETERMINISTIC":"1","SENTINEL_ENV":"production","SEPOLIA_RPC_URL":"","ETHERSCAN_API_KEY":"","OMP_NUM_THREADS":"1","ADERYN_TIMEOUT_S":"8","TMPDIR":tmp,"SENTINEL_RUNTIME_PROFILE":"development","SENTINEL_RUNTIME_STATIC_PROFILE":a.profile}
        for case in json.loads((E/"cases.json").read_text())["cases"]:
            cmd=["unshare","-Urn","--",str(a.python.absolute()),str(E/"run_case.py"),"--cases",str(E/"cases.json"),"--case",case["id"]]
            try:
                r=subprocess.run(cmd,cwd=snap/"agents",env=env,text=True,capture_output=True,timeout=55)
                row={"case":case["id"],"exit_code":r.returncode,"stderr":r.stderr.replace(tmp,"<scratch>")}
                if r.returncode==0:row["result"]=json.loads(r.stdout.splitlines()[-1])
                else:row["stdout"]=r.stdout.replace(tmp,"<scratch>")
            except subprocess.TimeoutExpired as e:
                row={"case":case["id"],"exit_code":124,"status":"TIMEOUT","stderr":(e.stderr or b"").decode(errors="replace").replace(tmp,"<scratch>")}
            results.append(row)
            print(row["case"],row["exit_code"],row.get("result",{}).get("checks"),row.get("stderr","")[-450:],flush=True)
        # Remove scratch path references from public evidence, retain all observations.
        result={"source_sha":head,"overlay":{p:sha(ROOT/p) for p in OVERLAY},"case_sha256":sha(E/"cases.json"),"compiler_sha256":sha(compiler),"static_profile":a.profile,"aderyn_execution":"synthetic invocation sentinel (no real analyzer)","aderyn_attempts":marker.read_text().splitlines() if marker.exists() else [],"network_isolated":True,"external_services":"absent","llm_disabled":True,"results":results}
        text=json.dumps(result,indent=2,default=str).replace(tmp,"<scratch>")
        with a.output.open("x") as f:f.write(text+"\n")
if __name__=="__main__":main()
