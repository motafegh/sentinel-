"""Recheck the captured actual cases and synthetic receipt mutations."""
import argparse
import json
from pathlib import Path
from probe import classify, LIMIT, SEQUENCE_LENGTH, SEED

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    a, b = json.loads(args.results.read_text())["rows"]
    assert a["case"] == "passing" and b["case"] == "compilation_failure"
    checks = {
        "actual_pass": classify(a["compile"], a["campaign"])["outcome"] == "PASS_BOUNDED",
        "actual_compile_failure": classify(b["compile"], b["campaign"])["outcome"] == "NOT_ESTABLISHED",
    }
    text = a["campaign"]["stdout"]
    actual = a["result"]["reported_fuzzing_count"]
    count = f"fuzzing: {actual}/{LIMIT}"
    for name, changes in {
        "empty_output": {"stdout": ""},
        "nonzero_exit": {"exit_code": 1},
        "timeout": {"timed_out": True},
        "short_budget": {"stdout": text.replace(count, f"fuzzing: {LIMIT-1}/{LIMIT}")},
        "over_budget": {"stdout": text.replace(count, f"fuzzing: {LIMIT+SEQUENCE_LENGTH+1}/{LIMIT}")},
        "missing_stop": {"stdout": text.replace("Test limit reached. Stopping.", "Stopped")},
        "wrong_seed": {"stdout": text.replace(f'"seed":{SEED}', f'"seed":{SEED+1}')},
        "missing_property": {"stdout": text.replace('"type":"property"', '"type":"unknown"')},
    }.items():
        assert all(a["campaign"].get(k) != v for k, v in changes.items()), name
        checks[name] = classify(a["compile"], {**a["campaign"], **changes})["outcome"] == "NOT_ESTABLISHED"
    assert all(checks.values()), checks
    with args.output.open("x") as f:
        json.dump({"scope": "two actual captured cases and eight synthetic receipt mutations; not additional campaigns", "checks": checks}, f, indent=2)
        f.write("\n")
    print(checks)

if __name__ == "__main__":
    main()
