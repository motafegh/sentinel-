"""Replay actual receipts and synthetic identity mutations (not new campaigns)."""
import argparse, copy, json
from pathlib import Path
from qualify import qualify

def main():
    p=argparse.ArgumentParser();p.add_argument("--raw",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    raw=json.loads(a.raw.read_text())
    text=next(r for r in raw["rows"] if r["format"]=="text")
    js=next(r for r in raw["rows"] if r["format"]=="json")
    good=qualify(raw,text)
    checks={"actual_named_mixed":good["qualified"] and len(good["properties"])==2,
            "actual_json_unqualified":not qualify(raw,js)["qualified"]}
    def test(name,mutate):
        r=copy.deepcopy(text);mutate(r);assert r!=text
        got=qualify(raw,r)
        checks[name]=not got["qualified"] and got["properties"]==[]
    def out(old,new):
        return lambda r:r["campaign"].update(stdout=r["campaign"]["stdout"].replace(old,new))
    def swap(s):
        return s.replace("echidna_always_true","TEMP").replace("echidna_always_false","echidna_always_true").replace("TEMP","echidna_always_false")
    test("swapped_final_names",lambda r:r["campaign"].update(stdout="\n".join(swap(l) if l.startswith("echidna_") else l for l in r["campaign"]["stdout"].split("\n"))))
    test("coordinated_name_event_swap",lambda r:r["campaign"].update(stdout=swap(r["campaign"]["stdout"])))
    test("duplicate_name",out("echidna_always_true: passing","echidna_always_false: passing"))
    test("missing_name",out("echidna_always_true: passing",""))
    test("placeholder",out("echidna_always_true: passing","name: passing"))
    test("unknown_name",out("echidna_always_true: passing","echidna_other: passing"))
    test("wrong_event",out("Test echidna_always_false falsified!","Test echidna_always_true falsified!"))
    test("missing_event",out("Test echidna_always_false falsified!","no event"))
    test("wrong_contract",out("Control.sol:Control","Control.sol:Other"))
    test("wrong_source_digest",lambda r:r.update(source_sha256="0"*64))
    test("wrong_selector",lambda r:r["compile"].update(stdout=r["compile"]["stdout"].replace("4d4279c5","e1771232")))
    def swap_selectors(r):
        r["compile"]["stdout"]=r["compile"]["stdout"].replace("4d4279c5","TEMP").replace("e1771232","4d4279c5").replace("TEMP","e1771232")
    test("swapped_selectors",swap_selectors)
    def duplicate_abi(r):
        j=json.loads(r["compile"]["stdout"]);abi=j["contracts"]["Control.sol:Control"]["abi"];abi[1]=abi[0];r["compile"]["stdout"]=json.dumps(j)
    test("duplicate_abi",duplicate_abi)
    test("wrong_exit",lambda r:r["campaign"].update(exit_code=0))
    test("wrong_failed_count",out("tests: 1/2","tests: 0/2"))
    test("different_count",out("44","43"))
    test("timeout",lambda r:r["campaign"].update(timed_out=True))
    test("compilation_failure",lambda r:r["compile"].update(exit_code=1))
    # Order is not identity: reordering summaries or ABI entries preserves qualification.
    r=copy.deepcopy(text);s=r["campaign"]["stdout"];ls=s.splitlines(keepends=True)
    inds=[i for i,l in enumerate(ls) if l.startswith("echidna_")];assert len(inds)==2
    i,j=inds;ls[i],ls[j]=ls[j],ls[i];r["campaign"]["stdout"]="".join(ls)
    checks["reordered_summaries_same_binding"]=qualify(raw,r)==good
    r=copy.deepcopy(text);j=json.loads(r["compile"]["stdout"]);j["contracts"]["Control.sol:Control"]["abi"].reverse();r["compile"]["stdout"]=json.dumps(j)
    checks["reordered_abi_same_binding"]=qualify(raw,r)==good
    envelope=copy.deepcopy(raw);envelope["identity"]["echidna"]["sha256"]="0"*64
    checks["wrong_tool_identity_rejected"]=not qualify(envelope,text)["qualified"]
    assert all(checks.values()),checks
    with a.output.open("x") as f:json.dump({"scope":"two actual receipts, 19 synthetic rejection checks, two order-invariance checks","checks":checks},f,indent=2);f.write("\n")
    print(checks)
if __name__=="__main__":main()
