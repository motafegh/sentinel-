"""Run locked CPU candidate against committed AGENTS source in isolation."""
import argparse, json, os, subprocess, tempfile, time, shutil, hashlib
from pathlib import Path

ROOT = Path.cwd()
EV = Path(__file__).resolve().parent
TESTS = ["test_report_adequacy.py","test_graph_routing.py","test_gateway.py",
         "test_routing_phase0.py","test_verdict_fuse.py","test_rag_query.py",
         "test_audit_mcp_readonly.py","test_routing_isolation.py"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--outer-netns", help="Verify parent network namespace differs when CI isolates this harness externally")
    parser.add_argument("--worktree-overlay", action="store_true")
    args = parser.parse_args()
    if args.outer_netns:
        if os.readlink("/proc/self/ns/net")==args.outer_netns or {line.split(":")[0].strip() for line in Path("/proc/net/dev").read_text().splitlines()[2:]}-{"lo"}:
            raise RuntimeError("outer network isolation not established")
    tests = TESTS + (["test_p10_gateway.py","test_persistence_paths.py","test_persistence_report_writer.py","test_runtime_config.py","test_config.py","test_prompt_sanitize.py","test_adversarial_corpus.py","test_policy_signer_v3.py","test_submission_truth.py","test_submission_v3.py","test_feedback_v3_runtime.py","test_verdict_integrity.py","test_execution_status.py","test_retriever_filters.py"] if args.extended else [])
    tests += ["test_task_utility.py", "test_p2_evidence_integration.py", "test_tool_adapter_truth.py", "test_detector_semantics.py", "test_consensus_voting.py"]
    overlay = {}
    head = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    with tempfile.TemporaryDirectory(prefix="sentinel-s402002-regression-") as tmp:
        scratch=Path(tmp)
        with subprocess.Popen(["git","archive",head,"agents/src","agents/tests","agents/configs","agents/pyproject.toml","ml/__init__.py","ml/src/__init__.py","ml/src/inference/__init__.py","ml/src/inference/execution_status.py"],stdout=subprocess.PIPE) as archive:
            subprocess.run(["tar","-xf","-","-C",tmp],stdin=archive.stdout,check=True)
            archive.stdout.close()
            if archive.wait()!=0: raise RuntimeError("archive failed")
        if args.worktree_overlay:
            OVERLAY = ['agents/src/orchestration/detector_semantics.py', 'agents/src/orchestration/nodes/_helpers.py', 'agents/src/orchestration/verdict/emit.py', 'agents/src/orchestration/nodes/cross_validator.py', 'agents/src/orchestration/nodes/reflection.py', 'agents/src/orchestration/routing.py', 'agents/src/orchestration/verdict/adequacy.py', 'agents/src/mcp/servers/graph_inspector_server.py', 'agents/tests/test_detector_semantics.py', 'agents/tests/test_consensus_voting.py']
            for path in OVERLAY:
                (scratch/path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT/path, scratch/path)
                overlay[path]=hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
        home=scratch/"home";home.mkdir()
        env={"HOME":str(home),"PATH":"/usr/bin:/bin","LANG":"C.UTF-8",
             "TMPDIR":tmp,"TMP":tmp,"TEMP":tmp,"PYTHONDONTWRITEBYTECODE":"1",
             "PYTHONNOUSERSITE":"1","AGENTS_DISABLE_LLM":"1","PYTEST_DISABLE_PLUGIN_AUTOLOAD":"1",
             "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","CUDA_VISIBLE_DEVICES":"",
             "OMP_NUM_THREADS":"1","PYTHONPATH":str(scratch)}
        cmd=([] if args.outer_netns else ["unshare","-Urn","--"])+[str(args.python.absolute()),"-m","pytest","-q","-p","no:cacheprovider","-p","pytest_asyncio.plugin","-o","asyncio_mode=auto","--basetemp",str(scratch/"pytest"),*[f"tests/{n}" for n in tests]]
        start=time.monotonic()
        try:
            r=subprocess.run(cmd,cwd=scratch/"agents",env=env,text=True,capture_output=True,timeout=100)
            result={"exit_code":r.returncode,"stdout":r.stdout.replace(tmp,"<scratch>"),"stderr":r.stderr.replace(tmp,"<scratch>")}
        except subprocess.TimeoutExpired as e:
            result={"exit_code":124,"stdout":(e.stdout or b"").decode(errors="replace").replace(tmp,"<scratch>"),"stderr":(e.stderr or b"").decode(errors="replace").replace(tmp,"<scratch>")}
        result.update({"source_sha":head,"overlay":overlay,"tests":tests,"network_namespace":True,"current_runtime_only":False,"clean_install":True,"seconds":round(time.monotonic()-start,3)})
    with args.output.open("x") as f:json.dump(result,f,indent=2);f.write("\n")
    print(result["exit_code"],result["seconds"]);print(result["stdout"][-3500:]);print(result["stderr"][-1000:])
    raise SystemExit(result["exit_code"])

if __name__=="__main__":
    main()
