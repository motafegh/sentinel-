"""Synthetic gate inputs only: never certify an actual ML or tool execution."""
import hashlib
import inspect
from copy import deepcopy
from pathlib import Path

import pytest
from slither.detectors import all_detectors
from slither.detectors.abstract_detector import AbstractDetector
from src.contracts.execution import bind_status
from src.orchestration.alternate_screen import evaluate_shadow_screen
from src.orchestration.routing import CLASS_TO_DETECTORS
from src.orchestration.tool_adapters.wake import COMPILER_SHA256, EXPECTED_ROSTER, run_wake

SOURCE = "pragma solidity 0.8.22; contract A {}"

def inputs(source=SOURCE):
    expected={"Main.sol":hashlib.sha256(source.encode()).hexdigest()}
    names=sorted({d.ARGUMENT for _,d in inspect.getmembers(all_detectors, inspect.isclass)
                  if d is not AbstractDetector and issubclass(d,AbstractDetector)}
                  | {"msg-value-in-nonpayable"})
    common={"compiler_sha256":COMPILER_SHA256,"expected_sources":expected,"compiled_sources":expected,
            "containment":"wake-landlock-v1","landlock_abi":7,"completed":True,"reason":None,"observations":[]}
    slither={**common,"schema":"slither-research-screen-v1","version":"0.11.6","crytic_version":"0.4.2",
             "parsed_sources":expected,"registered_detectors":names,"executed_detectors":names,
             "suppression_markers":False}
    wake={**common,"schema":"wake-execution-v1","version":"4.22.1","project_profile":None,
          "available_detectors":sorted(EXPECTED_ROSTER),"requested_detectors":sorted(EXPECTED_ROSTER),
          "executed_detectors":sorted(EXPECTED_ROSTER),"detector_errors":{}}
    ml=bind_status({"label":"safe","probabilities":dict.fromkeys(CLASS_TO_DETECTORS,.01),
                    "confirmed":[],"suspicious":[],"truncated":False,"model_hash":"a"*64},
                    dependency="module1-inference",input_payload={"source_code":source},duration_ms=1)
    return {"contract_code":source,"ml_result":ml},deepcopy(slither),deepcopy(wake)

def test_shadow_candidate_is_not_route_authority():
    state,s,w=inputs()
    result=evaluate_shadow_screen(state,slither=s,wake=w)
    assert result["decision"]=="SCOPED_SCREEN_CANDIDATE"
    assert result["route_authorized"] is False and result["assurance"]=="NOT_ESTABLISHED"

@pytest.mark.parametrize("target,key,value",[
    ("s","completed",False),("s","compiler_sha256","bad"),("s","parsed_sources",{}),
    ("s","compiled_sources",{}),("s","registered_detectors",[]),("s","executed_detectors",[]),
    ("s","containment",None),("s","landlock_abi",2),("s","suppression_markers",True),
    ("s","observations",[{"detector":"reentrancy-eth","impact":"High"}]),
    ("s","observations",[{"detector":"reentrancy-eth","impact":"Unknown"}]),
    ("w","completed",False),("w","compiled_sources",{}),("w","executed_detectors",[]),
    ("w","project_profile","sentinel-contracts-0.8.22-v1"),("w","containment",None),
    ("state","ml_result",{}),("state","contract_code","different"),("state","error","failed"),
])
def test_failure_never_enables_candidate(target,key,value):
    state,s,w=inputs()
    {"s":s,"w":w,"state":state}[target][key]=value
    result=evaluate_shadow_screen(state,slither=s,wake=w)
    assert result["decision"]=="DEEP_REQUIRED" and result["route_authorized"] is False

@pytest.mark.parametrize("marker",["// slither-disable-next-line reentrancy-eth","// wake-disable-next-line unchecked-return-value"])
def test_suppression_marker_requires_deep(marker):
    state,s,w=inputs(SOURCE+"\n"+marker)
    assert evaluate_shadow_screen(state,slither=s,wake=w)["decision"]=="DEEP_REQUIRED"

@pytest.mark.parametrize("change",[
    {"truncated":True},{"probabilities":{"Reentrancy":.01}},{"confirmed":[{"vulnerability_class":"Reentrancy"}]},
    {"probabilities":dict.fromkeys(CLASS_TO_DETECTORS,.99)},
])
def test_ml_payload_constraints(change):
    state,s,w=inputs()
    ml={k:v for k,v in state["ml_result"].items() if k!="execution_status"}
    ml.update(change)
    state["ml_result"]=bind_status(ml,dependency="module1-inference",input_payload={"source_code":SOURCE},duration_ms=1)
    assert evaluate_shadow_screen(state,slither=s,wake=w)["decision"]=="DEEP_REQUIRED"

def test_wake_profile_not_caller_configurable():
    x=run_wake({"Main.sol":SOURCE},python=Path("/not-used"),compiler_cache=Path("/not-used"),trusted_fixture=True,project_profile="arbitrary")
    assert x["reason"]=="unsupported_project_profile"
