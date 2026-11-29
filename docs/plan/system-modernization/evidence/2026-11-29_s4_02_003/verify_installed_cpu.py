"""Verify exact installed version population, CPU tensor smoke, and pip compatibility."""
import argparse,hashlib,json,subprocess,os,tempfile
from pathlib import Path
EV=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    a=argparse.ArgumentParser();a.add_argument("--python",required=True,type=Path);a.add_argument("--uv",required=True);a.add_argument("--output",required=True,type=Path);a.add_argument("--outer-netns");a.add_argument("--profile", choices=["cpu","security-tranche-v2"], default="cpu");args=a.parse_args()
    if args.outer_netns:
        interfaces={line.split(":")[0].strip() for line in Path("/proc/net/dev").read_text().splitlines()[2:]}
        if os.readlink("/proc/self/ns/net")==args.outer_netns or interfaces-{"lo"}:
            raise RuntimeError("outer network isolation not established")
    plan=json.loads((EV/"profile_verification.json").read_text())["cpu"] if args.profile=="cpu" else json.loads((EV/"security_tranche_verification.json").read_text())
    assert sha(EV/args.profile/"uv.lock")==plan["lock_sha256"]
    program="""import importlib.metadata as m,json,sys,re
import torch
p={}
for d in m.distributions():
 n=re.sub(r'[-_.]+','-',d.metadata['Name']).lower()
 if n in p: raise ValueError('duplicate distribution')
 p[n]=d.version
assert sys.prefix != sys.base_prefix
assert torch.version.cuda is None
assert torch.tensor([1,2]).sum().item()==3
print(json.dumps({'python':sys.version.split()[0],'packages':p,'torch':torch.__version__,'torch_cuda_build':torch.version.cuda,'cpu_tensor_smoke':'PASS'}))"""
    with tempfile.TemporaryDirectory(prefix="sentinel-cpu-smoke-") as home:
        env={"PATH":"/usr/bin:/bin","LANG":"C.UTF-8","HOME":home,"PYTHONNOUSERSITE":"1","PYTHONDONTWRITEBYTECODE":"1","CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":"1"}
        r=subprocess.run(([] if args.outer_netns else ["unshare","-Urn","--"])+[str(args.python.absolute()),"-c",program],env=env,text=True,capture_output=True,check=True,timeout=30)
    result=json.loads(r.stdout)
    expected=plan["installation_plan"]
    assert result["packages"]==expected
    check=subprocess.run([args.uv,"--no-config","pip","check","--python",str(args.python.absolute())],text=True,capture_output=True,check=True,timeout=30)
    result.update({"lock_sha256":plan["lock_sha256"],"expected_package_count":len(expected),"exact_population":"PASS","pip_check":"PASS","pip_check_output":check.stderr.strip(),"network_isolated_smoke":True,"production_accepted":False,"profile":args.profile})
    with args.output.open("x") as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print("exact population",len(expected),"torch",result["torch"],"pip check PASS")
if __name__=="__main__":
    if not __debug__:raise RuntimeError("assertions required")
    main()
