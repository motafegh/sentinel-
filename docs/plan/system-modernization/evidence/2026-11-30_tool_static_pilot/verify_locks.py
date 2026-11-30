"""Verify frozen artifact origin, exact upstream wheel hash and host plans."""
import argparse,hashlib,json,re,subprocess,tempfile,tomllib
from pathlib import Path
E=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser();p.add_argument("--uv",required=True);a=p.parse_args()
 metadata=json.loads((E/"release_metadata.json").read_text())
 rows={}
 for profile,meta in zip(("wake","slither"),metadata):
    lock=E/profile/"uv.lock";digest=hashlib.sha256(lock.read_bytes()).hexdigest()
    entries=tomllib.loads(lock.read_text())["package"]
    for x in entries:
        if x["name"]==f"sentinel-{profile}-research":assert x["source"]=={"virtual":"."};continue
        assert x["source"]=={"registry":"https://pypi.org/simple"}
        for f in [*x.get("wheels",[]),*([x["sdist"]] if "sdist" in x else [])]:
            assert f["url"].startswith("https://files.pythonhosted.org/") and re.fullmatch(r"sha256:[0-9a-f]{64}",f["hash"])
    direct=next(x for x in entries if x["name"]==meta["name"])
    assert direct["version"]==meta["version"]
    expected={f["filename"]:f["sha256"] for f in meta["files"] if not f["yanked"]}
    assert direct.get("wheels") and all(expected[f["url"].rsplit("/",1)[1]]==f["hash"].split(":")[1] for f in direct["wheels"])
    with tempfile.TemporaryDirectory() as cache:
        cmd=[a.uv,"--no-config","--cache-dir",cache]
        subprocess.run(cmd+["lock","--check","--offline","--python","/usr/bin/python3.12"],cwd=lock.parent,check=True,timeout=30)
        r=subprocess.run(cmd+["sync","--locked","--offline","--no-build","--dry-run","--python","/usr/bin/python3.12"],cwd=lock.parent,capture_output=True,text=True,timeout=30)
    text=r.stdout+"\n"+r.stderr
    source_only={x["name"]:x["version"] for x in entries if "registry" in x["source"] and not x.get("wheels")}
    if profile=="wake":
        assert source_only=={"lazy-import":"0.2.2","parsimonious":"0.9.0"} and r.returncode!=0 and "--no-build" in text
        plan={x["name"]:x["version"] for x in entries if "registry" in x["source"]}
        disposition="SOURCE_BUILD_EXCEPTION_REQUIRED"
    else:
        assert r.returncode==0 and not source_only
        pairs=re.findall(r"^\s*\+ ([\w.-]+)==(\S+)\s*$",text,re.M);plan=dict(pairs)
        assert len(plan)==len(pairs)==int(re.search(r"Would install (\d+) packages",text)[1])
        disposition="WHEEL_ONLY_PLAN_PASS"
    rows[profile]={"lock_sha256":digest,"host_plan":plan,"direct_wheel_hash_verified_against_pypi_metadata":True,"source_only":source_only,"disposition":disposition,"dry_run_exit":r.returncode}
    print(profile,len(plan),disposition)
 (E/"lock_verification.json").write_text(json.dumps(rows,indent=2)+"\n")
if __name__=="__main__":main()
