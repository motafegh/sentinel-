"""Offline presentation acceptance with invented text and metadata only."""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.orchestration.visualizer import generate_hotspot_html, _status_display


def canonical(status, *, ran, attempted, provenance="live", **updates):
    return {
        "schema_version": "1", "status": status, "ran": ran,
        "attempted": attempted, "provenance": provenance,
        "reason_code": "fabricated", "detail": "not an actual execution",
        "dependency": "fabricated-check", "input_digest": "a" * 64,
        "output_digest": "b" * 64 if ran else None,
        "duration_ms": 0, "attempt": 1, **updates,
    }


@pytest.mark.parametrize("entry,label", [
    (canonical("CLEAN", ran=True, attempted=True), "CLEAN"),
    (canonical("SUCCEEDED", ran=True, attempted=True), "SUCCEEDED"),
    (canonical("FAILED", ran=False, attempted=True), "FAILED"),
    (canonical("UNAVAILABLE", ran=False, attempted=False), "UNAVAILABLE"),
    (canonical("SKIPPED_POLICY", ran=False, attempted=False, provenance="policy"), "SKIPPED_POLICY"),
    (canonical("MOCK", ran=True, attempted=False, provenance="mock"), "MOCK"),
    (canonical("DEGRADED", ran=True, attempted=True), "DEGRADED"),
    (canonical("CLEAN", ran=False, attempted=True), "UNKNOWN"),
    (canonical("CLEAN", ran=True, attempted=True, output_digest=None), "UNKNOWN"),
    (canonical("CLEAN", ran=True, attempted=True, provenance="mock"), "UNKNOWN"),
    ({"ran": True, "n_findings": 0}, "COMPLETED"),
    ({"ran": True}, "COMPLETED"),
    ({"ran": True, "n_findings": True}, "COMPLETED"),
    ({"ran": False, "reason": "not_started"}, "NOT_RUN"),
    ({"ran": False, "reason": "not_installed"}, "UNAVAILABLE"),
    ({"ran": False, "reason": "binary_not_found"}, "UNAVAILABLE"),
    ({"ran": False, "reason": "slither_error"}, "FAILED"),
    ({"ran": False, "reason": "run_error"}, "FAILED"),
    ({"ran": False, "reason": "screen_skipped_static_profile"}, "SKIPPED_POLICY"),
    ({"ran": False, "attempted": False, "reason": "skipped_static_profile", "status": "SKIPPED_POLICY", "n_findings": 0}, "SKIPPED_POLICY"),
    ({"ran": False, "reason": "unknown_cause"}, "NOT_COMPLETED"),
    ({"ran": True, "reason": "binary_not_found", "n_findings": 0}, "UNKNOWN"),
    ({"ran": False, "attempted": True, "reason": "not_started"}, "UNKNOWN"),
    ({"ran": "true", "n_findings": 0}, "UNKNOWN"),
    (None, "UNKNOWN"),
])
def test_recorded_states(entry, label):
    assert _status_display(entry)[0] == label


def test_report_snapshot_breakdown_and_scope():
    report = {
        "contract_address": "fabricated-example", "overall_verdict": "INCONCLUSIVE",
        "assessment": {"coverage": "INCOMPLETE", "coverage_reasons": ["reason <one>", "reason two"], "scope": "Fabricated scope only"},
        "tool_status": {
            "slither": {"ran": True, "n_findings": 0, "screen_scope": {"completed": True, "selection": "explicit", "requested_detectors": ["one", "two"], "registered_detectors": ["one"], "missing_requested_detectors": ["two"]}, "deep_scope": {"completed": False, "reason": "not_started"}},
            "aderyn": {"ran": False, "reason": "binary_not_found"},
            "audit_registry": canonical("CLEAN", ran=True, attempted=True),
            "sample_skipped": canonical("SKIPPED_POLICY", ran=False, attempted=False, provenance="policy"),
            "sample_failed": {"ran": False, "reason": "run_error"},
            "sample_not_run": {"ran": False, "reason": "not_started"},
            "static_profile": {"profile": "example"},
            "<sample>": {"ran": False, "reason": "<reason>"},
        },
    }
    state = {"final_report": report, "tool_status": {"ml": canonical("CLEAN", ran=True, attempted=True)}, "contract_code": "ordinary text"}
    before = copy.deepcopy(state)
    rendered = generate_hotspot_html(state)
    assert state == before
    assert "Evidence availability and coverage" in rendered
    assert "Coverage: <b>INCOMPLETE</b>" in rendered
    assert "reason &lt;one&gt;" in rendered and "reason two" in rendered
    assert "Fabricated scope only" in rendered
    assert "<td>ml</td><td><b>MISSING</b>" in rendered
    assert "<td>slither</td><td><b>COMPLETED</b>" in rendered
    assert "0 recorded findings" in rendered
    assert "Screen scope: completed · explicit · 2 requested · 1 registered · 1 missing requested" in rendered
    assert "Deep scope: not completed · not_started" in rendered
    assert "<td>audit_registry</td><td><b>CLEAN</b>" in rendered
    assert "Recorded clean for this check only" in rendered
    assert "<td>aderyn</td><td><b>UNAVAILABLE</b>" in rendered
    assert "<td>sample_skipped</td><td><b>SKIPPED_POLICY</b>" in rendered
    assert "<td>sample_failed</td><td><b>FAILED</b>" in rendered
    assert "<td>sample_not_run</td><td><b>NOT_RUN</b>" in rendered
    assert "&lt;sample&gt;" in rendered and "&lt;reason&gt;" in rendered
    assert "<td>static_profile</td>" not in rendered
    assert "No safety assurance established" in rendered
    assert "Absence of cards is not a clean result" in rendered
    assert "fabricated-example" in rendered and "ordinary text" in rendered


def test_legacy_and_malformed_report_are_not_clean():
    for report in ({}, {"assessment": {"coverage_reasons": [None]}, "tool_status": []}):
        result = generate_hotspot_html({"final_report": report})
        assert "Coverage: <b>UNKNOWN</b>" in result
        assert "Coverage reasons not recorded or unrecognized" in result
        assert "<b>CLEAN</b>" not in result
        assert "<b>COMPLETED</b>" not in result
        assert "Absence of cards is not a clean result" in result
    assert _status_display({"ran": True, "n_findings": True})[1] == "Finding count not established"


def test_existing_verdict_presentation_unchanged():
    result = generate_hotspot_html({"contract_code": "harmless text\nsecond line", "ml_hotspots": [{"class": "Sample", "fn_name": "example", "lines": [2]}], "final_report": {"vulnerability_verdicts": [{"vulnerability_class": "Sample", "probability": 0.4, "verdict": "WATCH", "severity": "example"}], "confidence_by_class": {"Sample": 0.3}, "metric_attribution": {"Sample": {"ml_pct": 10.0, "slither_pct": 20.0, "rag_pct": 70.0}}}})
    assert 'class="ln hot"' in result and 'data-fn="example"' in result
    assert "WATCH" in result and "Confidence: <b>30%</b>" in result
    assert "ML 10.0%" in result and "Slither 20.0%" in result
    assert "second line" in result


def test_validator_absent_preserves_unknown(monkeypatch):
    import builtins
    original_import = builtins.__import__

    def without_validator(name, *args, **kwargs):
        if name == "src.contracts.execution":
            raise ImportError("fabricated missing validator")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_validator)
    rendered = generate_hotspot_html({"final_report": {"tool_status": {
        "ml": canonical("CLEAN", ran=True, attempted=True),
        "slither": {"ran": True, "n_findings": 0},
    }}})
    assert "<td>ml</td><td><b>UNKNOWN</b>" in rendered
    assert "Canonical status validator unavailable" in rendered
    assert "<td>slither</td><td><b>COMPLETED</b>" in rendered
    assert "<b>CLEAN</b>" not in rendered
