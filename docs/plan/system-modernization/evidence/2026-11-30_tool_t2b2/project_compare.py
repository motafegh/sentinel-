"""Contained local project runs with hash-bound closure and compiler settings."""
import hashlib,json,os,shutil,subprocess,sys,tempfile,time
from pathlib import Path
E=Path(__file__).resolve().parent
R=Path.cwd()
sys.path.insert(0,str(R/"agents"))
from src.orchestration.tool_adapters.wake import run_wake,COMPILER_SHA256
ROOT=R/"data_module/data/s4-tool-static-v1"
SOLC=Path.home()/".solc-select/artifacts/solc-0.8.22/solc-0.8.22"
LAUNCHER=R/"agents/src/orchestration/tool_adapters/containment.py"
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 inv=json.loads((E/"project_inventory.json").read_text())
 identity=json.loads((E/"dependency_identity.json").read_text())
 assert identity["matched"]==identity["count"]==22 and all(x["match"] for x in identity["licenses"])
 sources={n:(R/"contracts"/n).read_bytes().decode() for n in inv["files"]}
 assert all(sha(s.encode())==inv["files"][n]["sha256"] for n,s in sources.items())
 assert sha(SOLC.read_bytes())==COMPILER_SHA256
 rows=[]
 start=time.monotonic()
 wake=run_wake(sources,python=ROOT/"wake/.venv/bin/python",compiler_cache=ROOT/"compiler-cache",
               trusted_fixture=True,project_profile="sentinel-contracts-0.8.22-v1",timeout=60)
 rows.append({"tool":"wake-4.22.1","seconds":round(time.monotonic()-start,3),"receipt":wake})
 print("wake",wake.get("completed"),wake.get("reason"),str(wake.get("worker_receipt",{}).get("detail",""))[:300],len(wake.get("observations",[])),flush=True)
 for name,python in [("slither-0.11.5",R/"data_module/data/s4-agents-environment-v1/optional-scheduler-candidate/.venv/bin/python"),("slither-0.11.6",ROOT/"agents-slither-candidate/.venv/bin/python")]:
  with tempfile.TemporaryDirectory(prefix="sentinel-project-compare-") as t:
   scratch=Path(t);project=scratch/"project";project.mkdir();home=scratch/"home";home.mkdir()
   for n,s in sources.items():
    path=project/n;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(s.encode())
   solc=scratch/"solc";shutil.copy2(SOLC,solc)
   launcher=scratch/"launcher.py";shutil.copyfile(LAUNCHER,launcher)
   output=scratch/"slither.json"
   env={"HOME":str(home),"PATH":"/usr/bin:/bin","LANG":"C.UTF-8","TMPDIR":t,"PYTHONNOUSERSITE":"1","PYTHONDONTWRITEBYTECODE":"1"}
   cmd=["unshare","-Urn","--",str(python),"-I",str(launcher),t,str(python.parent.parent),str(python.parent/"slither"),"src/AuditRegistry.sol","--solc",str(solc),"--solc-remaps"," ".join(k+"="+v for k,v in inv["remappings"].items()),"--solc-args","--optimize --optimize-runs 200","--fail-none","--json",str(output)]
   start=time.monotonic()
   try:
    with subprocess.Popen(cmd,cwd=project,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True) as p:
     try:stdout,stderr=p.communicate(timeout=45);code=p.returncode
     except subprocess.TimeoutExpired:
      import signal
      os.killpg(p.pid,signal.SIGKILL);stdout,stderr=p.communicate();code=124
    raw=json.loads(output.read_text()) if output.is_file() and output.stat().st_size<=8_000_000 else None
    row={"tool":name,"seconds":round(time.monotonic()-start,3),"exit_code":code,"raw":raw,"stdout":stdout[-12000:],"stderr":stderr[-12000:],"completed":code==0 and isinstance(raw,dict) and raw.get("success") is True}
   except Exception as exc:row={"tool":name,"completed":False,"error":type(exc).__name__,"detail":str(exc)[:500]}
   rows.append(json.loads(json.dumps(row).replace(t,"<scratch>")))
   print(name,row.get("completed"),row.get("exit_code"),len(((row.get("raw") or {}).get("results") or {}).get("detectors",[])),str(row.get("stderr",""))[-500:],flush=True)
 (E/"project_comparison.json").write_text(json.dumps({"compiler_sha256":COMPILER_SHA256,"inventory_sha256":sha((E/"project_inventory.json").read_bytes()),"network_isolation":True,"landlock_launcher_sha256":sha(LAUNCHER.read_bytes()),"results":rows},indent=2)+"\n")
if __name__=="__main__":main()
