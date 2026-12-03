"""Fresh separate text/JSON campaigns for one benign two-property fixture."""
import argparse, hashlib, importlib.util, json, os, subprocess, tempfile
from pathlib import Path
E=Path(__file__).resolve().parent
R=E.parents[4]
spec=importlib.util.spec_from_file_location("prior", E.parent/"2026-12-03_t3_property_control/probe.py")
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    binaries={"echidna":Path.home()/".local/bin/echidna","solc":Path.home()/".solc-select/artifacts/solc-0.8.22/solc-0.8.22","crytic-compile":R/"agents/.venv/bin/crytic-compile"}
    identity={}
    for name,path in binaries.items():
        v,h=prior.PINNED[name];assert prior.sha(path)==h
        observed=subprocess.check_output([str(path),"--version"],text=True,timeout=5).strip();assert v in observed
        identity[name]={"version":observed,"sha256":h}
    # Echidna invokes these local launchers as well; record, not full closure attestation.
    slither=R/"agents/.venv/bin/slither"
    identity["slither"]={"version":subprocess.check_output([str(slither),"--version"],text=True,timeout=5).strip(),"sha256":prior.sha(slither)}
    previous=json.loads((E.parent/"2026-12-03_t3_receipt_qualification/raw_results.json").read_text())["identity"]
    assert identity==previous, "tool identity differs from T3-B"
    rows=[]
    for case,filename in (("mixed_properties","Control.sol"),):
        for fmt in ("json","text"):
            with tempfile.TemporaryDirectory(prefix="sentinel-t3-qualification-") as t:
                s=Path(t);home=s/"home";home.mkdir();b=s/"bin";b.mkdir();(b/"solc").symlink_to(binaries["solc"])
                source=s/"Control.sol";source.write_bytes((E/filename).read_bytes())
                env={"HOME":str(home),"PATH":str(b)+":"+str(binaries["crytic-compile"].parent)+":/usr/bin:/bin","LANG":"C.UTF-8","TMPDIR":t,"PYTHONNOUSERSITE":"1","PYTHONDONTWRITEBYTECODE":"1"}
                prefix=["unshare","-Urn","--"]
                ns=subprocess.check_output(prefix+["readlink","/proc/self/ns/net"],env=env,text=True).strip();assert ns!=os.readlink("/proc/self/ns/net")
                comp=prior.capture(prefix+[str(binaries["solc"]),"--combined-json","abi,hashes","Control.sol"],s,env)
                args=["Control.sol","--contract","Control","--workers","1","--test-limit","40","--seq-len","4","--seed","123","--format",fmt]
                campaign=prior.capture(prefix+[str(binaries["echidna"]),*args],s,env)
                row={"case":case,"format":fmt,"source_file":filename,"source_sha256":prior.sha(source),"compiler_args":["--combined-json","abi,hashes","Control.sol"],"campaign_args":args,"compile":comp,"campaign":campaign}
                rows.append(json.loads(json.dumps(row).replace(t,"<scratch>")))
                print(case,fmt,comp["exit_code"],campaign["exit_code"],flush=True)
    with a.output.open("x") as f:json.dump({"schema":"t3-receipt-capture-v1","baseline":"2de009b1120cc198898a982e4d28f7f8276c6dcd","identity":identity,"network_isolated":True,"wall_seconds_per_process":25,"rows":rows},f,indent=2);f.write("\n")
if __name__=="__main__":main()
