"""Task-scoped detector observation evaluation, distinct from class accuracy.

A completed detector with no observation is not a class negative. Missing or
mismatched receipts are not credited as successful scope. Findings without
a valid source-bound receipt are retained as unverified, not silently dropped.
"""
from __future__ import annotations

import hashlib
from typing import Any


def evaluate_static_task(source: str, detector: str, findings: list[dict[str, Any]],
                         status: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a single Slither deep-scan detector task on exact input."""
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    receipt = status.get("deep_scope")
    matches = [f for f in findings if f.get("tool") == "slither" and f.get("detector") == detector]
    reasons = []
    if not isinstance(receipt, dict) or receipt.get("schema") != "slither-execution-scope-v1":
        reasons.append("missing_or_invalid_receipt")
    else:
        if receipt.get("source_sha256") != digest:
            reasons.append("source_identity_mismatch")
        if receipt.get("completed") is not True or status.get("ran") is not True:
            reasons.append("execution_not_completed")
        roster = receipt.get("registered_detectors")
        if not isinstance(roster, list) or detector not in roster:
            reasons.append("detector_not_registered")
    lines = sorted({n for f in matches for n in f.get("lines", [])
                    if type(n) is int and 1 <= n <= len(source.splitlines())})
    outcome = "NOT_ESTABLISHED" if reasons else "OBSERVED" if matches else "NO_OBSERVATION_IN_SCOPE"
    return {
        "policy": "task-scoped-utility-v1", "source_sha256": digest, "detector": detector,
        "outcome": outcome, "reasons": reasons, "observation_count": len(matches),
        "in_bounds_lines": lines, "class_negative_established": False,
        "safety_assurance": "NOT_ESTABLISHED",
    }


def assess_report(source: str, detector: str, direct: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    """Compare exact task observation against the report without crediting verdict labels as truth."""
    findings = report.get("static_findings", [])
    status = report.get("tool_status", {}).get("slither", {})
    observed = evaluate_static_task(source, detector, findings, status)
    assessment = report.get("assessment", {})
    # Require explicit assurance boundary and no legacy blanket-safe verdict.
    safe_boundary = (assessment.get("assurance") == "NOT_ESTABLISHED"
                     and report.get("overall_verdict") not in (None, "SAFE"))
    return {
        "report_task": observed,
        "outcome_preserved": direct["outcome"] == observed["outcome"],
        "count_preserved": direct["observation_count"] == observed["observation_count"],
        "lines_preserved": direct["in_bounds_lines"] == observed["in_bounds_lines"],
        "explicit_no_safety_assurance": safe_boundary,
        "overall_verdict": report.get("overall_verdict"),
        "abstained": assessment.get("abstained"),
    }
