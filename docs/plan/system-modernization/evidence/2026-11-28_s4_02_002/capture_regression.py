"""Current-runtime baseline, not a clean-install candidate test."""
import argparse, hashlib, json, shutil, subprocess, tempfile, time
from pathlib import Path

ROOT = Path.cwd()
EV = Path(__file__).resolve().parent
TESTS = ["test_report_adequacy.py","test_graph_routing.py","test_gateway.py",
         "test_routing_phase0.py","test_verdict_fuse.py","test_rag_query.py",
         "test_audit_mcp_readonly.py","test_routing_isolation.py"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-overlay", action="store_true")
    args = parser.parse_args()
    head = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    with tempfile.TemporaryDirectory(prefix="sentinel-s402002-regression-") as tmp:
        scratch=Path(tmp)
        with subprocess.Popen(["git","archive",head,"agents/src","agents/tests","agents/configs","agents/pyproject.toml"],stdout=subprocess.PIPE) as archive:
            subprocess.run(["tar","-xf","-","-C",tmp],stdin=archive.stdout,check=True)
            archive.stdout.close()
            if archive.wait()!=0: raise RuntimeError("archive failed")
        overlay = None
        if args.test_overlay:
            relative = Path("agents/tests/test_graph_routing.py")
            source = ROOT/relative
            shutil.copyfile(source, scratch/relative)
            overlay = {"path":str(relative),"sha256":hashlib.sha256(source.read_bytes()).hexdigest()}
        home=scratch/"home";home.mkdir()
        env={"HOME":str(home),"PATH":"/usr/bin:/bin","LANG":"C.UTF-8",
             "TMPDIR":tmp,"TMP":tmp,"TEMP":tmp,"PYTHONDONTWRITEBYTECODE":"1",
             "PYTHONNOUSERSITE":"1","AGENTS_DISABLE_LLM":"1","PYTEST_DISABLE_PLUGIN_AUTOLOAD":"1",
             "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","CUDA_VISIBLE_DEVICES":"",
             "OMP_NUM_THREADS":"1"}
        cmd=["unshare","-Urn","--",str(ROOT/"agents/.venv/bin/python"),"-m","pytest","-q","-p","no:cacheprovider","-p","pytest_asyncio.plugin","-o","asyncio_mode=auto","--basetemp",str(scratch/"pytest"),*[f"tests/{n}" for n in TESTS]]
        start=time.monotonic()
        try:
            r=subprocess.run(cmd,cwd=scratch/"agents",env=env,text=True,capture_output=True,timeout=100)
            result={"exit_code":r.returncode,"stdout":r.stdout.replace(tmp,"<scratch>"),"stderr":r.stderr.replace(tmp,"<scratch>")}
        except subprocess.TimeoutExpired as e:
            result={"exit_code":124,"stdout":(e.stdout or b"").decode(errors="replace").replace(tmp,"<scratch>"),"stderr":(e.stderr or b"").decode(errors="replace").replace(tmp,"<scratch>")}
        result.update({"source_sha":head,"tests":TESTS,"network_namespace":True,"current_runtime_only":True,"clean_install":False,"test_overlay":overlay,"seconds":round(time.monotonic()-start,3)})
    with (EV/("regression_after_test_reconciliation.json" if args.test_overlay else "regression_current.json")).open("x") as f:json.dump(result,f,indent=2);f.write("\n")
    print(result["exit_code"],result["seconds"]);print(result["stdout"][-3500:]);print(result["stderr"][-1000:])

if __name__=="__main__":
    main()
