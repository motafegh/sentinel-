"""Reconstruct the reference only from the fixed historical Git object (offline)."""
import argparse
import subprocess
from pathlib import Path
from integrity import BASE, FILES, E, bindings, encode, make_manifest, sha

def main():
    p=argparse.ArgumentParser();p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    root=E.parents[4]
    prefix="docs/plan/system-modernization/evidence/"
    files={}
    for name in FILES:
        data=subprocess.check_output(["git","show",BASE+":"+prefix+name],cwd=root)
        if data!=(E.parent/name).read_bytes():
            raise ValueError("historical worktree mismatch:"+name)
        files[name]=data
    receipts={fmt:encode(v) for fmt,v in bindings(files).items()}
    manifest=encode(make_manifest(files,receipts))
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for fmt,b in receipts.items():
        with (a.output_dir/("receipt_"+fmt+".json")).open("xb") as f:f.write(b)
    with (a.output_dir/"manifest.json").open("xb") as f:f.write(manifest)
    print(sha(manifest))
if __name__=="__main__":main()
