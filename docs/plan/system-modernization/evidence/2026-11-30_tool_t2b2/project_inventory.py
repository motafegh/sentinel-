"""Local project closure for tracked non-ZK verifier entrypoints.

Import scanner only stages known Solidity imports. Compiler actual population
is the downstream check; it is not a general import parser.
"""
import hashlib,json,posixpath,re,subprocess
from pathlib import Path
E=Path(__file__).resolve().parent
R=Path.cwd()
ROOT=R/"contracts"
REMAPPINGS={"@openzeppelin/contracts/":"lib/openzeppelin-contracts/contracts/",
            "@openzeppelin/contracts-upgradeable/":"lib/openzeppelin-contracts-upgradeable/contracts/"}
ENTRIES=["src/AuditRegistry.sol","src/SentinelToken.sol","src/IZKMLVerifier.sol"]
def digest(b):return hashlib.sha256(b).hexdigest()
def blob(b):return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\x00"+b).hexdigest()
def collect():
 todo=list(ENTRIES);found={}
 while todo:
    name=todo.pop()
    if name in found:continue
    path=ROOT/name
    assert path.resolve().is_relative_to(ROOT.resolve()) and path.is_file()
    b=path.read_bytes();s=b.decode("utf-8")
    imports=[]
    for statement in re.findall(r"(?m)^\s*import\s+([^;]+);",s):
      m=re.search(r'["\']([^"\']+)["\']',statement)
      assert m,(name,statement)
      ref=m[1]
      target=next((v+ref[len(k):] for k,v in REMAPPINGS.items() if ref.startswith(k)),None)
      if target is None:
        assert ref.startswith("."),(name,ref)
        target=posixpath.normpath(posixpath.join(posixpath.dirname(name),ref))
      assert target.startswith(("src/","lib/openzeppelin-contracts/contracts/","lib/openzeppelin-contracts-upgradeable/contracts/")) and target.endswith(".sol")
      imports.append(target);todo.append(target)
    found[name]={"sha256":digest(b),"git_blob_sha1":blob(b),"size":len(b),"imports":sorted(imports),"pragma":re.findall(r"pragma solidity ([^;]+);",s),"spdx":re.findall(r"SPDX-License-Identifier:\s*([^\r\n]+)",s)[:1]}
    if name.startswith("src/"):
      assert b==subprocess.check_output(["git","show","HEAD:contracts/"+name])
 return dict(sorted(found.items()))
def main():
 found=collect()
 locks=json.loads((ROOT/"foundry.lock").read_text())
 out={"entries":ENTRIES,"excluded":["src/ZKMLVerifier.sol (separate compiler lineage)"],"remappings":REMAPPINGS,"compiler":"0.8.22","optimizer":{"enabled":True,"runs":200},"foundry_lock_sha256":digest((ROOT/"foundry.lock").read_bytes()),"expected_releases":locks,"files":found,"source_count":len(found),"bytes":sum(v["size"] for v in found.values()),"license_receipts":{n:{"sha256":digest((ROOT/n).read_bytes()),"first_line":(ROOT/n).read_text().splitlines()[0]} for n in ["lib/openzeppelin-contracts/LICENSE","lib/openzeppelin-contracts-upgradeable/LICENSE"]},"dependency_local_git_identity":"unavailable_broken_git_metadata"}
 (E/"project_inventory.json").write_text(json.dumps(out,indent=2)+"\n")
 print("count",len(found),"bytes",out["bytes"])
 for n,x in found.items():print(n,x["git_blob_sha1"],x["pragma"],x["spdx"])
if __name__=="__main__":main()
