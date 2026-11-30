"""The investigation roster is intentionally broader than class support."""
import pytest
from src.orchestration.detector_semantics import supported_classes, POLICY
from src.orchestration.routing import CLASS_TO_DETECTORS, compute_verdict
from src.orchestration.nodes._helpers import _signals_for_class
from src.orchestration.verdict.emit import emit_static_evidence, emit_quick_screen_evidence

@pytest.mark.parametrize("detector,expected", [
    ("tx-origin", ("ExternalBug",)),
    ("controlled-delegatecall", ("CallToUnknown", "ExternalBug")),
    ("low-level-calls", ()), ("delegatecall-loop", ()),
    ("msg-value-loop", ()), ("costly-loop", ()), ("calls-loop", ()),
    ("incorrect-exp", ()), ("return-bomb", ()),
    ("reentrancy-events", ()), ("reentrancy-benign", ()),
    ("unchecked-send", ("MishandledException",)),
    ("unchecked-lowlevel", ("MishandledException",)),
    ("unchecked-transfer", ("MishandledException",)),
    ("unused-return", ("UnusedReturn",)), ("timestamp", ("Timestamp",)),
    ("reentrancy-eth", ("Reentrancy",)), ("reentrancy-no-eth", ("Reentrancy",)),
    ("arbitrary-send-eth", ("ExternalBug",)),
])
def test_reviewed_association_consistent(detector, expected):
    finding = {"tool": "slither", "detector": detector, "impact": "High"}
    assert supported_classes("slither", detector) == expected
    assert {e.vuln_class for e in emit_static_evidence([finding])} == set(expected)
    assert {e.vuln_class for e in emit_quick_screen_evidence({"slither": [detector]})} == set(expected)
    for cls in CLASS_TO_DETECTORS:
        assert _signals_for_class(cls, [finding]) == (cls in expected, False)

@pytest.mark.parametrize("tool,detector", [("aderyn","reentrancy-state-change"), ("wake","reentrancy"), ("aderyn","unchecked-return"), ("unknown","timestamp"), ("slither","timestamp-in-name")])
def test_unreviewed_or_substring_no_class_support(tool, detector):
    finding = {"tool": tool, "detector": detector, "impact": "High"}
    assert not supported_classes(tool, detector)
    assert not emit_static_evidence([finding])
    assert not emit_quick_screen_evidence({tool:[detector]})

def test_scope_not_reduced_and_context_not_corroboration():
    assert "low-level-calls" in CLASS_TO_DETECTORS["CallToUnknown"]
    assert "tx-origin" in CLASS_TO_DETECTORS["TransactionOrderDependence"]
    assert "tx-origin" in CLASS_TO_DETECTORS["ExternalBug"]
    assert compute_verdict("TransactionOrderDependence", .87, [{"tool":"slither","detector":"tx-origin","impact":"High"}], [], "deep")[0] == "DISPUTED"
    assert POLICY == "static-class-support-v2"
