"""Version-bound, authored-fixture-only receipt qualification, not a runtime adapter."""
import argparse
import hashlib
import json
import re
from pathlib import Path

E = Path(__file__).resolve().parent
NAME = "echidna_value_bounded"
SIGNATURE = NAME + "()"
SELECTOR = "6027c402"
ARGS = ["Control.sol", "--contract", "Control", "--workers", "1",
        "--test-limit", "40", "--seq-len", "4", "--seed", "123", "--format"]
FIXTURES = {"passing": "Control.sol", "false_property": "FalseControl.sol",
            "compilation_failure": "CompileFailure.sol"}

def unqualified(reason):
    return {"qualified": False, "outcome": "NOT_ESTABLISHED", "reason": reason}

def qualify(row):
    try:
        # The capture owns source and invocation binding; no arbitrary external receipt admission.
        filename = FIXTURES[row["case"]]
        source = (E/filename).read_bytes()
        if (row["source_file"] != filename or row["source_sha256"] != hashlib.sha256(source).hexdigest()
                or row["format"] not in ("json", "text")
                or row["campaign_args"] != ARGS + [row["format"]]
                or row["compiler_args"] != ["--combined-json", "abi,hashes", "Control.sol"]):
            return unqualified("source_or_invocation_mismatch")
        comp, run = row["compile"], row["campaign"]
        if comp["timed_out"] or run["timed_out"]:
            return unqualified("timeout")
        if comp["exit_code"] != 0:
            return unqualified("compiler_preflight_failed")
        build = json.loads(comp["stdout"])
        if (build["version"] != "0.8.22+commit.4fc1097e.Linux.g++"
                or set(build["contracts"]) != {"Control.sol:Control"}):
            return unqualified("compiler_identity_or_contract_mismatch")
        contract = build["contracts"]["Control.sol:Control"]
        abi = contract["abi"]
        props = [f for f in abi if f.get("type") == "function" and f.get("name", "").startswith("echidna_")]
        if (len(props) != 1 or props[0]["name"] != NAME or props[0]["inputs"] != []
                or [x["type"] for x in props[0]["outputs"]] != ["bool"]
                or contract["hashes"].get(SIGNATURE) != SELECTOR
                or [k for k in contract["hashes"] if k.startswith("echidna_")] != [SIGNATURE]):
            return unqualified("abi_property_binding_not_established")
        binding = {"contract": "Control.sol:Control", "signature": SIGNATURE,
                   "selector": SELECTOR, "source_sha256": row["source_sha256"]}
        text = run["stdout"]
        if row["format"] == "json":
            records = [json.loads(l) for l in text.splitlines() if l.startswith("{")]
            if len(records) != 1:
                return unqualified("missing_json_record")
            result = records[0]
            tests = result["tests"]
            # Even the named falsification progress line is not a named final JSON record.
            # Do not borrow identity from a separate text-mode campaign.
            return {**unqualified("json_property_identity_unqualified"), "expected_binding": binding,
                    "raw_test_records": tests, "raw_campaign_success": result["success"]}
        if run["stderr"].strip():
            return unqualified("unexpected_campaign_stderr")
        if re.findall(r"(?m)^Analyzing contract: (.+)$", text) != ["<scratch>/Control.sol:Control"]:
            return unqualified("campaign_contract_identity_mismatch")
        names = re.findall(r"(?m)^(echidna_[A-Za-z0-9_]+): ([^\r\n]+)$", text)
        seeds = re.findall(r"(?m)^Seed: (\d+)$", text)
        totals = re.findall(r"(?m)^Total calls: (\d+)$", text)
        status = re.findall(r"\[status\] tests: (\d+)/(\d+), fuzzing: (\d+)/(\d+)", text)
        if len(names) != 1 or names[0][0] != NAME or seeds != ["123"] or len(totals) != 1 or len(status) != 1:
            return unqualified("named_final_receipt_missing_or_ambiguous")
        failed, count, actual, budget = map(int, status[0])
        if count != 1 or budget != 40 or int(totals[0]) != actual:
            return unqualified("incoherent_accounting")
        # Only the observed fixed configuration; no general overshoot rule.
        if (names[0][1] == "passing" and run["exit_code"] == 0 and failed == 0
                and actual == 44 and "Test limit reached. Stopping." in text
                and "falsified!" not in text):
            outcome = "PASS_BOUNDED"
        elif (names[0][1].startswith("failed with no transactions made")
              and run["exit_code"] == 1 and failed == 1 and 0 < actual <= 44
              and re.findall(r"Test (echidna_[A-Za-z0-9_]+) falsified!", text) == [NAME]):
            outcome = "FALSE_PROPERTY_OBSERVED"
        else:
            return unqualified("incoherent_or_unrecognized_property_result")
        return {"qualified": True, "outcome": outcome, "binding": binding,
                "named_summary": names[0][1], "reported_total_calls": actual,
                "reported_fuzzing_count": actual, "reported_limit": budget,
                "scope": "exact authored fixture and captured configuration only"}
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        return unqualified("malformed_receipt")

def main():
    p=argparse.ArgumentParser();p.add_argument("--raw",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    raw=json.loads(a.raw.read_text())
    rows=[{"case":r["case"],"format":r["format"],"result":qualify(r)} for r in raw["rows"]]
    expected={("passing","text"):"PASS_BOUNDED",("false_property","text"):"FALSE_PROPERTY_OBSERVED"}
    assert len(rows)==6 and len({(r["case"],r["format"]) for r in rows})==6
    for r in rows:
        wanted=expected.get((r["case"],r["format"]),"NOT_ESTABLISHED")
        assert r["result"]["outcome"]==wanted and r["result"]["qualified"]==(wanted!="NOT_ESTABLISHED"),r
    with a.output.open("x") as f:json.dump(rows,f,indent=2);f.write("\n")
    for r in rows:print(r["case"],r["format"],r["result"]["outcome"],r["result"].get("reason","qualified"))
if __name__=="__main__":main()
