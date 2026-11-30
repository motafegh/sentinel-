"""Actual contained Slither/Wake screen receipts; ML absent, no fast route credit."""
import hashlib,json,os,shutil,signal,subprocess,sys,tempfile
from pathlib import Path
E=Path(__file__).resolve().parent
R=Path.cwd()
sys.path.insert(0,str(R/"agents"))
from src.orchestration.alternate_screen import evaluate_shadow_screen
from src.orchestration.tool_adapters.wake import run_wake,COMPILER_SHA256
ROOT=R/"data_module/data/s4-tool-static-v1"
ADAPTER=R/"agents/src/orchestration/tool_adapters"
PY=ROOT/"agents-slither-candidate/.venv/bin/python"
SOLC=Path.home()/".solc-select/artifacts/solc-0.8.22/solc-0.8.22"
def slither(source):
 with tempfile.TemporaryDirectory(prefix="sentinel-shadow-") as t:
    s=Path(t);project=s/"project";project.mkdir();home=s/"home";home.mkdir()
    target=project/"Main.sol";target.write_bytes(source.encode())
    solc=s/"solc";shutil.copy2(SOLC,solc);assert hashlib.sha256(solc.read_bytes()).hexdigest()==COMPILER_SHA256
    for name in ("containment.py","slither_screen_worker.py"):shutil.copyfile(ADAPTER/name,s/name)
    output=s/"receipt.json"
    env={"HOME":str(home),"PATH":"/usr/bin:/bin","LANG":"C.UTF-8","TMPDIR":t,"PYTHONDONTWRITEBYTECODE":"1"}
    cmd=["unshare","-Urn","--",str(PY),"-I",str(s/"containment.py"),t,str(PY.parent.parent),str(s/"slither_screen_worker.py"),str(target),str(solc),str(output)]
    with subprocess.Popen(cmd,cwd=project,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True) as p:
        try:code=p.wait(timeout=25)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL);p.wait();code=124
    return json.loads(output.read_text()) if code==0 and output.is_file() and not output.is_symlink() and output.stat().st_size<=8_000_000 else {"completed":False,"reason":"worker_unavailable","exit_code":code}
def main():
 cases=json.loads((E.parent/"2026-11-30_tool_static_pilot/cases.json").read_text())["cases"]
 rows=[]
 for c in cases:
    if len(c["files"])!=1:continue
    source=c["files"]["Main.sol"];s=slither(source)
    w=run_wake({"Main.sol":source},python=ROOT/"wake/.venv/bin/python",compiler_cache=ROOT/"compiler-cache",trusted_fixture=True)
    decision=evaluate_shadow_screen({"contract_code":source},slither=s,wake=w)
    rows.append({"case":c["id"],"slither":s,"wake":w,"decision":decision})
    print(c["id"],s.get("completed"),s.get("reason"),len(s.get("executed_detectors",[])),w.get("completed"),decision["reasons"],flush=True)
 (E/"shadow_results.json").write_text(json.dumps(rows,indent=2)+"\n")
if __name__=="__main__":main()
