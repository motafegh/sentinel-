"""Two-property authored-control qualifier, not a general or authenticated parser."""
import argparse
import hashlib
import json
import re
from pathlib import Path

E = Path(__file__).resolve().parent
BASE = "2de009b1120cc198898a982e4d28f7f8276c6dcd"
EXPECTED = {"echidna_always_true": ("e1771232", "PASS_BOUNDED"),
            "echidna_always_false": ("4d4279c5", "FALSE_PROPERTY_OBSERVED")}
ARGS = ["Control.sol", "--contract", "Control", "--workers", "1",
        "--test-limit", "40", "--seq-len", "4", "--seed", "123", "--format"]

def reject(reason, **details):
    return {"qualified": False, "outcome": "NOT_ESTABLISHED", "reason": reason,
            "properties": [], **details}

def qualify(envelope, row):
    try:
        prior = json.loads((E.parent/"2026-12-03_t3_receipt_qualification/raw_results.json").read_text())
        if (envelope["schema"] != "t3-receipt-capture-v1" or envelope["baseline"] != BASE
                or envelope["identity"] != prior["identity"] or envelope["network_isolated"] is not True
                or envelope["wall_seconds_per_process"] != 25):
            return reject("capture_identity_mismatch")
        digest = hashlib.sha256((E/"Control.sol").read_bytes()).hexdigest()
        if (row["case"] != "mixed_properties" or row["source_file"] != "Control.sol"
                or row["source_sha256"] != digest or row["format"] not in ("text", "json")
                or row["campaign_args"] != ARGS + [row["format"]]
                or row["compiler_args"] != ["--combined-json", "abi,hashes", "Control.sol"]):
            return reject("source_or_invocation_mismatch")
        comp, run = row["compile"], row["campaign"]
        if comp["timed_out"] is not False or run["timed_out"] is not False:
            return reject("timeout")
        if comp["exit_code"] != 0:
            return reject("compiler_preflight_failed")
        build = json.loads(comp["stdout"])
        if build["version"] != "0.8.22+commit.4fc1097e.Linux.g++" or set(build["contracts"]) != {"Control.sol:Control"}:
            return reject("compiler_or_contract_mismatch")
        contract = build["contracts"]["Control.sol:Control"]
        abi = contract["abi"]
        names = [f["name"] for f in abi if f["type"] == "function"]
        if len(abi) != 2 or len(names) != 2 or set(names) != set(EXPECTED):
            return reject("ambiguous_abi_population")
        if any(f["inputs"] != [] or [o["type"] for o in f["outputs"]] != ["bool"]
               or f["stateMutability"] != "pure" for f in abi):
            return reject("abi_signature_mismatch")
        if contract["hashes"] != {n+"()": v[0] for n,v in EXPECTED.items()}:
            return reject("abi_selector_mismatch")
        text = run["stdout"]
        if row["format"] == "json":
            records = [json.loads(l) for l in text.splitlines() if l.startswith("{")]
            return reject("json_named_binding_not_established", raw_tests=records[0]["tests"] if len(records)==1 else None)
        if run["stderr"].strip() or re.findall(r"(?m)^Analyzing contract: (.+)$", text) != ["<scratch>/Control.sol:Control"]:
            return reject("campaign_contract_or_error")
        summaries = re.findall(r"(?m)^(echidna_[A-Za-z0-9_]+): ([^\r\n]+)$", text)
        if len(summaries) != 2 or set(n for n,_ in summaries) != set(EXPECTED):
            return reject("missing_duplicate_or_unknown_property")
        if re.findall(r"(?m)^Seed: (\d+)$", text) != ["123"]:
            return reject("seed_mismatch")
        status = re.findall(r"\[status\] tests: (\d+)/(\d+), fuzzing: (\d+)/(\d+)", text)
        totals = re.findall(r"(?m)^Total calls: (\d+)$", text)
        # Match only this observed mixed campaign, not an accounting formula.
        if status != [("1","2","44","40")] or totals != ["44"] or "Test limit reached. Stopping." not in text or run["exit_code"] != 1:
            return reject("mixed_campaign_status_not_established")
        outcomes = {}
        for name, summary in summaries:
            if summary == "passing":
                outcomes[name] = "PASS_BOUNDED"
            elif summary.strip() == "failed with no transactions made ⁉️":
                outcomes[name] = "FALSE_PROPERTY_OBSERVED"
            else:
                return reject("unknown_summary")
        events = re.findall(r"Test (echidna_[A-Za-z0-9_]+) falsified!", text)
        if events != [n for n,v in outcomes.items() if v == "FALSE_PROPERTY_OBSERVED"]:
            return reject("falsification_event_mismatch")
        # Independent oracle is the authored constant expressions, not result order.
        # This catches a coordinated name/event swap for this fixture only.
        if outcomes != {n:v[1] for n,v in EXPECTED.items()}:
            return reject("authored_oracle_mismatch")
        return {"qualified": True, "outcome": "MIXED_PROPERTY_RESULTS", "properties": [
            {"contract": "Control.sol:Control", "signature": n+"()", "selector": EXPECTED[n][0],
             "source_sha256": digest, "outcome": outcomes[n]} for n in sorted(outcomes)],
            "reported_fuzzing_count": 44, "reported_limit": 40, "reported_total_calls": 44,
            "scope": "exact authored mixed campaign; no per-property evaluation count or general accounting"}
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        return reject("malformed_receipt")

def main():
    p=argparse.ArgumentParser();p.add_argument("--raw",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    raw=json.loads(a.raw.read_text())
    assert len(raw["rows"])==2 and {r["format"] for r in raw["rows"]}=={"json","text"}
    rows=[{"format":r["format"],"result":qualify(raw,r)} for r in raw["rows"]]
    with a.output.open("x") as f:json.dump(rows,f,indent=2);f.write("\n")
    for row in rows:print(row)
    assert next(r for r in rows if r["format"]=="text")["result"]["qualified"] is True
    assert next(r for r in rows if r["format"]=="json")["result"]["qualified"] is False
if __name__=="__main__":main()
