"""Deployment-owned static profile; simulated node/tool cases are not live evidence."""
from importlib.metadata import version
from unittest.mock import patch, MagicMock

import pytest
from pydantic import ValidationError

from src.config.runtime import StaticProfile, load_runtime_config
from src.contracts.execution import bind_status
from src.orchestration.routing import CLASS_TO_DETECTORS, choose_analysis_route
from src.orchestration.nodes.quick_screen import quick_screen
from src.orchestration.nodes.static_analysis import static_analysis
from src.orchestration.static_profile import require_full_roster
from src.orchestration.verdict.adequacy import project_assessment
from src.orchestration.verdict.evidence import Evidence

SOURCE = "pragma solidity 0.8.22; contract Example {}"

@pytest.fixture
def config(monkeypatch):
    def set_profile(profile):
        cfg = load_runtime_config(env={"SENTINEL_RUNTIME_STATIC_PROFILE": profile})
        monkeypatch.setattr("src.config.runtime._RUNTIME_CONFIG", cfg)
        return cfg
    return set_profile

def clean_state():
    ml = bind_status({"label":"safe","probabilities":dict.fromkeys(CLASS_TO_DETECTORS,.01),
                      "confirmed":[],"suspicious":[],"truncated":False,"model_hash":"a"*64},
                     dependency="module1-inference",input_payload={"source_code":SOURCE},duration_ms=1)
    return {"contract_code":SOURCE,"ml_result":ml,"analysis_path":"fast",
            "quick_screen_hits":{"slither":[],"aderyn":[]},
            "tool_status":{"slither":{"ran":True},"aderyn":{"ran":True}}}

def test_default_and_explicit_config():
    assert load_runtime_config(env={}).static_profile is StaticProfile.LEGACY
    assert load_runtime_config(env={"SENTINEL_RUNTIME_STATIC_PROFILE":"slither-deep-v1"}).static_profile is StaticProfile.SLITHER_DEEP

@pytest.mark.parametrize("env",[
    {"SENTINEL_RUNTIME_STATIC_PROFILE":""},
    {"SENTINEL_RUNTIME_STATIC_PROFILE":"wake"},
    {"SENTINEL_RUNTIME_PROFILE":"production","SENTINEL_RUNTIME_STATIC_PROFILE":"slither-deep-v1"},
])
def test_unaccepted_profile_rejected(env):
    with pytest.raises(ValidationError):
        load_runtime_config(env=env)

def test_candidate_and_legacy_rollback(config):
    config("slither-deep-v1")
    state=clean_state()
    assert "static_analysis" in choose_analysis_route(state)[0]
    assert choose_analysis_route(state)[0]!="synthesizer"
    projected,overall,assessment=project_assessment(state,ml_result=state["ml_result"],ml_eligible=True,
            evidence=[],raw_verdicts={},classes=set())
    assert overall=="INCONCLUSIVE"
    assert "static_profile_disallows_fast_clearance" in assessment["coverage_reasons"]
    assert assessment["static_profile"]=="slither-deep-v1"
    config("legacy-dual-screen-v1")
    assert choose_analysis_route(state)[0]=="synthesizer"
    assert project_assessment(state,ml_result=state["ml_result"],ml_eligible=True,evidence=[],raw_verdicts={},classes=set())[1]=="NO_FINDINGS_IN_SCREEN_SCOPE"

@pytest.mark.parametrize("profile,marker",[
    ("legacy-dual-screen-v1","slither-deep-v1"),("slither-deep-v1","legacy-dual-screen-v1"),
    ("legacy-dual-screen-v1","unknown"),
])
def test_checkpoint_mismatch_rejected(config,profile,marker):
    config(profile);state=clean_state();state["tool_status"]["static_profile"]={"profile":marker}
    with pytest.raises(ValueError,match="new job"):
        choose_analysis_route(state)
    with pytest.raises(ValueError,match="new job"):
        project_assessment(state,ml_result=state["ml_result"],ml_eligible=True,evidence=[],raw_verdicts={},classes=set())

@pytest.mark.asyncio
async def test_quick_screen_policy_skip(config):
    config("slither-deep-v1")
    with patch("src.orchestration.nodes.quick_screen._run_aderyn_on_file") as aderyn, patch("slither.Slither") as slither:
        r=await quick_screen(clean_state())
    aderyn.assert_not_called();slither.assert_not_called()
    assert r["tool_status"]["aderyn"]["status"]=="SKIPPED_POLICY"
    assert r["tool_status"]["slither"]["screen_scope"]["completed"] is False
    assert r["tool_status"]["static_profile"]["fast_clearance_allowed"] is False

@pytest.mark.asyncio
@pytest.mark.parametrize("source",[SOURCE,""])
async def test_failure_retains_aderyn_skip(config,source):
    config("slither-deep-v1")
    with patch("slither.Slither",side_effect=RuntimeError("compile error")),patch("src.orchestration.nodes.static_analysis._run_aderyn_on_file") as aderyn:
        r=await static_analysis({"contract_code":source})
    aderyn.assert_not_called()
    assert r["tool_status"]["slither"]["ran"] is False
    assert r["tool_status"]["slither"]["deep_scope"]["completed"] is False
    assert r["tool_status"]["aderyn"]["status"]=="SKIPPED_POLICY"

@pytest.mark.asyncio
@pytest.mark.parametrize("missing", [False, True])
async def test_full_scope_even_with_flagged_ml(config,missing):
    from slither.detectors import all_detectors
    from slither.detectors.abstract_detector import AbstractDetector
    import inspect
    config("slither-deep-v1")
    classes=[d for _,d in inspect.getmembers(all_detectors,inspect.isclass) if d is not AbstractDetector and issubclass(d,AbstractDetector)]
    names={d.ARGUMENT for d in classes}
    state=clean_state()
    payload={k:v for k,v in state["ml_result"].items() if k!="execution_status"}
    payload["probabilities"]["Reentrancy"]=.95
    state["ml_result"]=bind_status(payload,dependency="module1-inference",input_payload={"source_code":SOURCE},duration_ms=1)
    mock=MagicMock()
    mock._detectors=[]
    mock.register_detector.side_effect=lambda cls:mock._detectors.append(cls) if cls in classes and cls not in mock._detectors else None
    mock.run_detectors.side_effect=lambda:[[] for _ in range(len(mock._detectors)-int(missing))]
    with patch("slither.Slither",return_value=mock),patch("src.orchestration.nodes.static_analysis._run_aderyn_on_file") as aderyn:
        r=await static_analysis(state)
    aderyn.assert_not_called()
    assert set(r["tool_status"]["slither"]["deep_scope"]["registered_detectors"])==names
    assert r["tool_status"]["slither"]["deep_scope"]["requested_detectors"]==[]
    assert r["tool_status"]["slither"]["ran"] is not missing
    if not missing:
        assert set(r["tool_status"]["slither"]["executed_detectors"])==names

def test_roster_rejects_unexpected_version_and_duplicates():
    with pytest.raises(ValueError):require_full_roster("0.0.0",["timestamp"])
    with pytest.raises(ValueError):require_full_roster(version("slither-analyzer"),["timestamp","timestamp"])

def test_candidate_rejects_stale_aderyn_support(config):
    config("slither-deep-v1")
    state=clean_state()
    e=Evidence.aderyn("Reentrancy","High","synthetic legacy evidence",reliability=1.,detector="legacy")
    _,overall,a=project_assessment(state,ml_result=state["ml_result"],ml_eligible=True,evidence=[e],raw_verdicts={},classes={"Reentrancy"})
    assert overall=="INCONCLUSIVE" and a["direct_signal_classes"]==[]
