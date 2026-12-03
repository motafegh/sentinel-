"""Synthetic receipt corruption controls; no additional campaigns."""
import argparse, copy, json
from pathlib import Path
from qualify import qualify, NAME

def main():
    p=argparse.ArgumentParser();p.add_argument("--raw",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    rows=json.loads(a.raw.read_text())["rows"]
    good=next(r for r in rows if r["case"]=="passing" and r["format"]=="text")
    bad=next(r for r in rows if r["case"]=="false_property" and r["format"]=="text")
    checks={}
    def test(name,base,mutate):
        r=copy.deepcopy(base);mutate(r);assert r!=base
        checks[name]=qualify(r)["qualified"] is False
    def output(old,new):
        return lambda r:r["campaign"].update(stdout=r["campaign"]["stdout"].replace(old,new))
    test("wrong_name",good,output(NAME+": passing","echidna_other: passing"))
    test("placeholder_name",good,output(NAME+": passing","name: passing"))
    test("duplicate_summary",good,output(NAME+": passing",NAME+": passing\n"+NAME+": passing"))
    test("wrong_contract",good,output("Control.sol:Control","Control.sol:Other"))
    test("wrong_seed",good,output("Seed: 123","Seed: 124"))
    test("short_count",good,output("fuzzing: 44/40","fuzzing: 39/40"))
    test("unobserved_count",good,output("44","43"))
    test("wrong_source_digest",good,lambda r:r.update(source_sha256="0"*64))
    test("wrong_invocation",good,lambda r:r["campaign_args"].__setitem__(2,"Other"))
    test("abi_selector_mismatch",good,lambda r:r["compile"].update(stdout=r["compile"]["stdout"].replace("6027c402","00000000")))
    test("timeout",good,lambda r:r["campaign"].update(timed_out=True))
    test("nonzero_pass_exit",good,lambda r:r["campaign"].update(exit_code=1))
    test("false_without_falsification",bad,output("Test "+NAME+" falsified!","No named event"))
    test("false_zero_exit",bad,lambda r:r["campaign"].update(exit_code=0))
    test("compiler_failure",good,lambda r:r["compile"].update(exit_code=1))
    for r in rows:
        if r["format"]=="json" or r["case"]=="compilation_failure":
            checks[r["case"]+"_"+r["format"]+"_unqualified"]=not qualify(r)["qualified"]
    assert all(checks.values()),checks
    with a.output.open("x") as f:json.dump({"scope":"15 synthetic mutations and four actual unqualified receipts","checks":checks},f,indent=2);f.write("\n")
    print(checks)
if __name__=="__main__":main()
