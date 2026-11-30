"""Harmless synthetic controls for actual Landlock enforcement/inheritance."""
import hashlib,json,os,subprocess,tempfile,shutil
from pathlib import Path
E=Path(__file__).resolve().parent
R=Path.cwd()
LAUNCH=R/"agents/src/orchestration/tool_adapters/containment.py"
PYTHON=R/"data_module/data/s4-tool-static-v1/wake/.venv/bin/python"
PROBE=r'''
import errno,json,os,resource,subprocess,sys
from pathlib import Path
scratch, outside = map(Path, sys.argv[1:3])
def denied(fn):
    try:
        fn()
        return False
    except OSError as exc:
        return exc.errno in (errno.EACCES,errno.EPERM,errno.EXDEV)
p=outside/"canary.txt"
(scratch/"written.txt").write_text("permitted")
child=subprocess.run([sys.executable,"-I","-c","from pathlib import Path; import sys; Path(sys.argv[1]).read_bytes()",str(p)],capture_output=True,text=True,timeout=5)
row={"outside_read_denied":denied(p.read_bytes),
     "outside_write_denied":denied(lambda:p.write_text("changed")),
     "outside_create_denied":denied(lambda:(outside/"created.txt").write_text("new")),
     "outside_exec_denied":denied(lambda:subprocess.run([str(outside/"canary.sh")],check=True)),
     "child_read_denied":child.returncode!=0 and "PermissionError" in child.stderr,
     "scratch_read_write":(scratch/"inside.txt").read_text()=="inside" and (scratch/"written.txt").read_text()=="permitted",
     "runtime_import":__import__("wake") is not None,
     "limits":{n:list(resource.getrlimit(getattr(resource,n))) for n in ("RLIMIT_AS","RLIMIT_CPU","RLIMIT_FSIZE","RLIMIT_NOFILE","RLIMIT_CORE")},
     "network_namespace":os.readlink("/proc/self/ns/net"),
     "landlock_abi":int(os.environ["SENTINEL_WAKE_LANDLOCK_ABI"])}
try:
    (scratch/"oversized").touch()
    os.truncate(scratch/"oversized",8_000_001)
    row["file_size_denied"]=False
except OSError as exc:
    row["file_size_denied"]=exc.errno==errno.EFBIG
print(json.dumps(row))
'''
def main():
 with tempfile.TemporaryDirectory(prefix="sentinel-ll-test-") as t:
    root=Path(t);scratch=root/"scratch";outside=root/"outside";scratch.mkdir();outside.mkdir()
    (outside/"canary.txt").write_text("synthetic canary")
    (outside/"canary.sh").write_text("#!/bin/sh\nexit 0\n");(outside/"canary.sh").chmod(0o700)
    (scratch/"inside.txt").write_text("inside")
    p=scratch/"probe.py";p.write_text(PROBE)
    launch=scratch/"launcher.py";shutil.copyfile(LAUNCH,launch)
    env={"HOME":str(scratch),"PATH":"/usr/bin:/bin","LANG":"C.UTF-8","TMPDIR":str(scratch),"PYTHONDONTWRITEBYTECODE":"1"}
    r=subprocess.run(["unshare","-Urn","--",str(PYTHON),"-I",str(launch),str(scratch),str(PYTHON.parent.parent),str(p),str(scratch),str(outside)],cwd=scratch,env=env,text=True,capture_output=True,timeout=15)
    out={"exit_code":r.returncode,"stderr":r.stderr.replace(t,"<scratch>"),"launcher_sha256":hashlib.sha256(LAUNCH.read_bytes()).hexdigest()}
    if r.returncode==0:
     row=json.loads(r.stdout.splitlines()[-1]);row["network_namespace_distinct"]=row.pop("network_namespace")!=os.readlink("/proc/self/ns/net")
     row["outside_canary_intact"]=(outside/"canary.txt").read_text()=="synthetic canary" and not (outside/"created.txt").exists()
     out["checks"]=row
    print(json.dumps(out,indent=2));(E/"containment_controls.json").write_text(json.dumps(out,indent=2)+"\n")
    assert r.returncode==0 and all(v for k,v in out["checks"].items() if isinstance(v,bool))
if __name__=="__main__":main()
