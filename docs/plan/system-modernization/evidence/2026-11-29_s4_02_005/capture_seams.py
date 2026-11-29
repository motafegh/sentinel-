"""Execute synthetic seam tests against a committed source snapshot and hash-bound test overlay."""
import argparse, hashlib,json,os,subprocess,tempfile
from pathlib import Path
E=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser();p.add_argument("--python",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--outer-netns");args=p.parse_args()
    if args.outer_netns:
        interfaces={l.split(":")[0].strip() for l in Path("/proc/net/dev").read_text().splitlines()[2:]}
        if os.readlink("/proc/self/ns/net")==args.outer_netns or interfaces-{"lo"}:raise RuntimeError("network isolation not established")
    head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    test=E/"test_framework_seams.py"
    with tempfile.TemporaryDirectory(prefix="sentinel-framework-seams-") as t:
        s=Path(t)
        with subprocess.Popen(["git","archive",head,"agents/src","agents/configs","agents/pyproject.toml"],stdout=subprocess.PIPE) as a:
            subprocess.run(["tar","-xf","-","-C",t],stdin=a.stdout,check=True);a.stdout.close()
            if a.wait():raise RuntimeError("archive failure")
        dest=s/"agents/test_framework_seams.py";dest.write_bytes(test.read_bytes())
        home=s/"home";home.mkdir()
        env={"HOME":str(home),"PATH":"/usr/bin:/bin","LANG":"C.UTF-8","TMPDIR":t,"PYTHONNOUSERSITE":"1","PYTHONDONTWRITEBYTECODE":"1","PYTEST_DISABLE_PLUGIN_AUTOLOAD":"1","AGENTS_DISABLE_LLM":"1","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":"1"}
        cmd=([] if args.outer_netns else ["unshare","-Urn","--"])+[str(args.python.absolute()),"-m","pytest","-q","-p","no:cacheprovider","--basetemp",str(s/"pytest"),str(dest)]
        r=subprocess.run(cmd,cwd=s/"agents",env=env,text=True,capture_output=True,timeout=75)
        result={"source_sha":head,"test_sha256":hashlib.sha256(test.read_bytes()).hexdigest(),"network_isolation":True,"exit_code":r.returncode,"stdout":r.stdout.replace(t,"<scratch>"),"stderr":r.stderr.replace(t,"<scratch>"),"scope":"in-process HTTP route and mocked provider transport; no live MCP session or LLM inference"}
    with args.output.open("x") as f:json.dump(result,f,indent=2);f.write("\n")
    print(result["stdout"][-4000:]);print(result["stderr"][-1000:])
    raise SystemExit(result["exit_code"])
if __name__=="__main__":main()
