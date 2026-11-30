"""Research adapter validation and graph-inspector truth boundaries."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from src.orchestration.tool_adapters.wake import (
    COMPILER_SHA256, EXPECTED_ROSTER, run_wake, validate_receipt,
)
from src.orchestration.nodes.graph_explain import graph_explain
from src.mcp.servers import graph_inspector_server as inspector

SOURCE = {"Main.sol": "a" * 64}
REQUESTED = ["unchecked-return-value"]


def receipt():
    return {"schema": "wake-execution-v1", "version": "4.22.1",
            "compiler_sha256": COMPILER_SHA256, "expected_sources": SOURCE,
            "compiled_sources": SOURCE, "available_detectors": sorted(EXPECTED_ROSTER),
            "requested_detectors": REQUESTED, "executed_detectors": REQUESTED,
            "detector_errors": {}, "observations": [], "completed": True, "reason": None}


def test_complete_scoped_silence():
    assert validate_receipt(receipt(), SOURCE, REQUESTED)["completed"] is True


@pytest.mark.parametrize("key,value", [
    ("compiled_sources", {}), ("expected_sources", {}), ("compiler_sha256", "bad"),
    ("version", "4.22.2"), ("available_detectors", REQUESTED), ("executed_detectors", []),
    ("requested_detectors", ["reentrancy"]), ("detector_errors", {"x": "error"}),
    ("observations", [{"detector": "unknown"}]), ("reason", "failed"),
    ("completed", 1), ("available_detectors", [["bad"]]),
])
def test_bad_receipt_never_counts_as_complete(key, value):
    data = receipt()
    data[key] = value
    assert validate_receipt(data, SOURCE, REQUESTED)["completed"] is False


def test_suppression_preserved():
    data = receipt()
    data["observations"] = [{"detector": REQUESTED[0], "suppressed": True,
        "impact": "medium", "confidence": "medium", "location": {
            "path": "Main.sol", "source_sha256": SOURCE["Main.sol"], "start_offset": 0,
            "end_offset": 1, "start_line": 1, "end_line": 1, "subdetections": []}}]
    assert validate_receipt(data, SOURCE, REQUESTED)["observations"][0]["suppressed"] is True
    bad = deepcopy(data)
    bad["observations"][0]["location"]["path"] = "elsewhere.sol"
    assert not validate_receipt(bad, SOURCE, REQUESTED)["completed"]


@pytest.mark.parametrize("name", ["../Outside.sol", "/tmp/Outside.sol", "test/../../Outside.sol", "wake.toml"])
def test_source_path_rejected(name):
    x = run_wake({name: "contract A {}"}, python=Path("/not-used"), compiler_cache=Path("/not-used"), trusted_fixture=True)
    assert x["reason"] == "invalid_source_path_or_content"


def test_research_guard_default():
    x = run_wake({"Main.sol": "contract A {}"}, python=Path("/not-used"), compiler_cache=Path("/not-used"))
    assert x["reason"] == "trusted_fixture_required"


@pytest.mark.asyncio
@pytest.mark.parametrize("response,reason", [
    ({"analysis_mode": "mock", "hotspots": [], "graph_stats": {}}, "mock_or_unknown_backend"),
    ({"analysis_mode": "unknown", "hotspots": [], "graph_stats": {}}, "mock_or_unknown_backend"),
    ({"error": "failed"}, "inspector_error"),
    ({"analysis_mode": "unavailable"}, "inspector_error"),
    ({"analysis_mode": "slither"}, "invalid_response"),
    ([], "invalid_response"),
    ({"analysis_mode": "slither", "hotspots": [{"function": "f"}], "graph_stats": {}}, "invalid_hotspot"),
])
async def test_graph_invalid_results_are_explicit(response, reason):
    with patch("src.orchestration.nodes._helpers._call_mcp_tool", new=AsyncMock(return_value=response)):
        result = await graph_explain({"contract_code": "contract A {}"})
    assert result["ml_hotspots"] == []
    assert result["tool_status"]["graph_inspector"]["ran"] is False
    assert result["tool_status"]["graph_inspector"]["reason"] == reason


@pytest.mark.asyncio
async def test_graph_completed_empty_not_proof():
    with patch("src.orchestration.nodes._helpers._call_mcp_tool", new=AsyncMock(return_value={
        "analysis_mode": "slither", "hotspots": [], "graph_stats": {}})):
        result = await graph_explain({"contract_code": "contract A {}"})
    status = result["tool_status"]["graph_inspector"]
    assert status["ran"] is True and status["n_hotspots"] == 0
    assert status["source_identity_verified"] is False


@pytest.mark.asyncio
async def test_graph_transport_failure():
    with patch("src.orchestration.nodes._helpers._call_mcp_tool", new=AsyncMock(side_effect=ConnectionError)):
        result = await graph_explain({"contract_code": "contract A {}"})
    assert result["tool_status"]["graph_inspector"]["reason"] == "transport_or_processing_error"


def test_slither_fallback_never_invents_hotspots(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    with patch("slither.Slither", side_effect=RuntimeError("compile error")):
        result = inspector._analyze_hotspots_slither("broken", [])
    assert result["analysis_mode"] == "unavailable"
    assert result["hotspots"] == []
    assert not list(tmp_path.iterdir())
