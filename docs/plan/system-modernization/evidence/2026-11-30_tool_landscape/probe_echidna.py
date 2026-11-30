"""Existing local Echidna, bounded authored property controls, no new install."""
import hashlib,json,os,subprocess,tempfile
from pathlib import Path
E=Path(__file__).resolve().parent
R=Path.cwd()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    binary=Path.home()/".local/bin/echidna"
    solc=Path.home()/".solc-select/artifacts/solc-0.8.22/solc-0.8.22"
    venv=R/"agents/.venv/bin"
    cases={"holds":"pragma solidity 0.8.22; contract Control { function echidna_property() public pure returns (bool) { return true; } }\n",
           "violated":"pragma solidity 0.8.22; contract Control { function echidna_property() public pure returns (bool) { return false; } }\n"}
    rows=[]
    for name,source in cases.items():
        with tempfile.TemporaryDirectory(prefix="sentinel-echidna-control-") as t:
            root=Path(t);home=root/"home";home.mkdir();b=root/"bin";b.mkdir();(b/"solc").symlink_to(solc)
            src=root/"Control.sol";src.write_text(source)
            env={"PATH":str(b)+":"+str(venv)+":/usr/bin:/bin","HOME":str(home),"LANG":"C.UTF-8","TMPDIR":t,"PYTHONNOUSERSITE":"1","PYTHONDONTWRITEBYTECODE":"1"}
            cmd=["unshare","-Urn","--",str(binary),str(src),"--contract","Control","--test-limit","20","--seq-len","1","--seed","123","--format","json"]
            try:
                p=subprocess.run(cmd,cwd=root,env=env,capture_output=True,text=True,timeout=25)
                row={"case":name,"source":source,"source_sha256":sha(src),"exit_code":p.returncode,"stdout":p.stdout.replace(t,"<scratch>"),"stderr":p.stderr.replace(t,"<scratch>")}
                try:
                    lines=[line for line in p.stdout.splitlines() if line.startswith("{")]
                    if len(lines)!=1:raise ValueError("expected one final JSON record")
                    result=json.loads(lines[0]);row["tests"]=result.get("tests");row["campaign_success"]=result.get("success");row["campaign_error"]=result.get("error")
                except ValueError:row["tests"]=None
            except subprocess.TimeoutExpired:row={"case":name,"source":source,"source_sha256":sha(src),"status":"TIMEOUT"}
            rows.append(row)
            print(name,row.get("exit_code"),str(row.get("tests"))[:600],row.get("stderr","")[-500:],flush=True)
    (E/"echidna_controls.json").write_text(json.dumps({"binary_sha256":sha(binary),"compiler_sha256":sha(solc),"network_isolated":True,"test_limit":20,"seed":123,"rows":rows,"scope":"authored constant property controls; no real-contract assurance"},indent=2)+"\n")
if __name__=="__main__":main()
