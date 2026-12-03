#!/usr/bin/env python3
"""Offline reviewer walkthrough: retained evidence and invented label metadata only."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICY = "docs/plan/ml-R4/specs/data_vnext_policy_v1.json"
POLICY_CODE = "data_module/sentinel_data/vnext/policy.py"
FIXTURE = "tools/reviewer_label_controls.json"
T3D = "docs/plan/system-modernization/evidence/2026-12-03_t3_retained_integrity"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def label_checks(root):
    """Call the actual pure policy module, not a copied implementation or dataset builder."""
    policy = json.loads((root/POLICY).read_text())
    cases = json.loads((root/FIXTURE).read_text())
    if cases["scope"] != "fabricated metadata only; not dataset rows or vulnerability truth":
        raise ValueError("fixture scope mismatch")
    expected_ids = {"historical_zero","missing_assertion","unsupported_class","ambiguous_mapping",
                    "weak_positive","strong_positive_train","strong_positive_selection"}
    if len(cases["cases"]) != len(expected_ids) or {c["id"] for c in cases["cases"]} != expected_ids:
        raise ValueError("fixture population mismatch")
    expected_fields = {"outcome_state","target_value","training_strength","effective_loss_mask",
                       "outcome_metric_eligible","source_claim_state"}
    api = runpy.run_path(str(root/POLICY_CODE))
    results = []
    ids = set()
    for case in cases["cases"]:
        row = case["row"]
        if (case["id"] in ids or row["contract_id"] != "synthetic-metadata-only-"+case["id"]
                or type(row["class_index"]) is not int or not 0 <= row["class_index"] < len(api["CLASS_NAMES"])
                or api["CLASS_NAMES"][row["class_index"]] != row["class_name"]
                or set(case["expected"]) != expected_fields
                or case["role"] not in {"TRAIN_STRONG","TRAIN_WEAK","TRAIN_UNLABELED","MODEL_SELECTION"}):
            raise ValueError("fixture identity mismatch")
        ids.add(case["id"])
        decision = api["semantic_decision"](row, policy, case["role"])
        result = dataclasses.asdict(decision)
        result["effective_loss_mask"] = api["effective_loss_mask"](decision, case["role"])
        result["source_claim_state"] = api["source_claim_state"](row)
        actual = {k: result[k] for k in case["expected"]}
        results.append({"id":case["id"], "input":row, "role":case["role"],
                        "expected":case["expected"], "observed":result,
                        "check":"PASS" if actual == case["expected"] else "FAIL"})
    return results


def retained_checks(root):
    """Replay only the fixed retained-file verifier; no capture/compile/campaign."""
    api = runpy.run_path(str(root/T3D/"integrity.py"))
    files, manifest, receipts = api["load"](root/T3D/"..")
    observed = api["verify"](files, manifest, receipts)
    text = next(r["result"] for r in observed["qualification_replay"] if r["format"]=="text")
    js = next(r["result"] for r in observed["qualification_replay"] if r["format"]=="json")
    # Change a byte in memory only. Do not re-seal or alter the historical files.
    altered = dict(files)
    source = api["C"]+"Control.sol"
    altered[source] += b" "
    try:
        api["verify"](altered, manifest, receipts)
    except ValueError as exc:
        rejection = str(exc)
    else:
        rejection = "unexpected_acceptance"
    expected_props = {"echidna_always_true()":"PASS_BOUNDED",
                      "echidna_always_false()":"FALSE_PROPERTY_OBSERVED"}
    positive = (observed["integrity"] == "VERIFIED_RETAINED_FILES" and
                text["qualified"] is True and text["outcome"] == "MIXED_PROPERTY_RESULTS" and
                {p["signature"]:p["outcome"] for p in text["properties"]} == expected_props)
    withheld = js["qualified"] is False and js["outcome"] == "NOT_ESTABLISHED" and js["properties"] == []
    return {"reference_commit": observed["reference_commit"], "manifest_sha256":observed["manifest_sha256"],
            "file_count":observed["file_count"],"receipt_count":observed["receipt_count"],
            "execution_authenticated": observed["execution_authenticated"],
            "general_parser_accepted":observed["general_parser_accepted"],
            "cases":[
                {"id":"positive_integrity","disposition":"ACCEPTED_RETAINED_EVIDENCE" if positive else "UNEXPECTED",
                 "check":"PASS" if positive else "FAIL","observed":text},
                {"id":"inconclusive_identity","disposition":"INCONCLUSIVE" if withheld else "UNEXPECTED",
                 "check":"PASS" if withheld else "FAIL","observed":js},
                {"id":"tampered_artifact","disposition":"REJECTED_INTEGRITY" if rejection=="file_digest_mismatch:"+source else "UNEXPECTED",
                 "check":"PASS" if rejection=="file_digest_mismatch:"+source else "FAIL","observed":rejection}
            ]}


def build_report(root=ROOT):
    labels = label_checks(root)
    retained = retained_checks(root)
    passed = all(r["check"] == "PASS" for r in labels+retained["cases"])
    passed = passed and retained["execution_authenticated"] is False and retained["general_parser_accepted"] is False
    return {"schema":"sentinel-offline-reviewer-v1","overall":"PASS" if passed else "FAIL",
            "scope":"research-only retained evidence and fabricated label metadata",
            "input_sha256":{p:digest(root/p) for p in (POLICY,POLICY_CODE,FIXTURE,T3D+"/integrity.py",T3D+"/manifest.json")},
            "label_controls":labels,"retained_evidence":retained,
            "not_run":["dataset population validation","training","live inference","Solidity compilation",
                       "analyzer or property campaign","live audit","proof generation","chain operations"],
            "claim_boundary":"No labels admitted; synthetic loss masks are policy outputs, not training authorization. "
                             "No vulnerability reproduction, authenticated execution or general parser acceptance."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        report = build_report()
    except (OSError, ValueError, KeyError, TypeError, IndexError, AssertionError, SyntaxError) as exc:
        print(f"WALKTHROUGH_ERROR: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report,indent=2,sort_keys=True,ensure_ascii=False))
    else:
        print("SENTINEL offline reviewer walkthrough")
        for r in report["label_controls"]:
            d=r["observed"]
            print(f"[{r['check']}] {r['id']}: {d['outcome_state']} target={d['target_value']} strength={d['training_strength']} loss={d['effective_loss_mask']} metric={d['outcome_metric_eligible']}")
        for r in report["retained_evidence"]["cases"]:
            print(f"[{r['check']}] {r['id']}: {r['disposition']}")
        print("Overall:",report["overall"])
        print(report["claim_boundary"])
    return 0 if report["overall"]=="PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
