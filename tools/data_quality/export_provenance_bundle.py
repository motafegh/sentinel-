"""Export an exact, small, portable synthetic-evidence review directory.

Uses only the fixed Git paths and verifier trust anchor; no real corpus files.
Destination must not exist. This is packaging, not admission or attestation.
"""
from pathlib import Path
import argparse
from provenance import (ROOT,EVIDENCE,CAPTURE,FILES,git_inputs,load_reference,verify)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,required=True)
    a=parser.parse_args()
    m,i,c=load_reference()
    files=git_inputs(ROOT)
    verify(files,m,i,c,run_replay=False)
    dest=a.output_dir
    dest.mkdir(parents=True,exist_ok=False)
    for name in FILES:
        path=dest/"historical"/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(files[name])
    # Mirror the verifier's own relative layout; no Git history needed.
    for name,data in (("tools/data_quality/provenance.py",(ROOT/"tools/data_quality/provenance.py").read_bytes()),
                      (CAPTURE,c),(EVIDENCE+"reference_manifest.json",m),(EVIDENCE+"replay_inventory.json",i)):
        path=dest/"reviewer"/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(data)
    (dest/"START_HERE.txt").write_text(
        "Fabricated synthetic DATA provenance review; no actual datasets.\n"
        "Trust the verifier and pinned manifest from the published commit.\n"
        "From this directory run:\n"
        "  python3 -I -B -S reviewer/tools/data_quality/provenance.py --bundle historical\n"
        "Add --retained-only to check bytes without replay.\n"
        "No Git history or package installation needed in bundle mode.\n"
        "No execution authentication, independent review or actual label truth.\n",
        encoding="utf-8")
    print("EXPORTED",len(FILES),"historical files plus verifier/reference/guide")
if __name__=="__main__":main()
