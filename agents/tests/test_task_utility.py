from src.eval.task_utility import assess_report, evaluate_static_task
from src.orchestration.static_scope import slither_scope
from src.orchestration.state import _merge_tool_status

SOURCE = "contract A {}\n"

def status(source=SOURCE, completed=True, detectors=("timestamp",)):
    return {"ran": completed, "deep_scope": slither_scope(source, requested=["timestamp"], registered=detectors, completed=completed)}

def finding():
    return {"tool":"slither","detector":"timestamp","lines":[1,0,2,True]}

def test_observation_and_location():
    x=evaluate_static_task(SOURCE,"timestamp",[finding()],status())
    assert x["outcome"]=="OBSERVED" and x["in_bounds_lines"]==[1]

def test_completed_silence_is_not_negative():
    x=evaluate_static_task(SOURCE,"timestamp",[],status())
    assert x["outcome"]=="NO_OBSERVATION_IN_SCOPE" and not x["class_negative_established"]

def test_incomplete_receipt_never_credits_silence():
    for s in ({},status(completed=False),status(detectors=()),status(source="different")):
        assert evaluate_static_task(SOURCE,"timestamp",[],s)["outcome"]=="NOT_ESTABLISHED"

def test_unverified_finding_is_retained_not_credited():
    x=evaluate_static_task(SOURCE,"timestamp",[finding()],{})
    assert x["outcome"]=="NOT_ESTABLISHED" and x["observation_count"]==1

def test_screen_receipt_cannot_substitute_for_deep_receipt():
    s={"ran":True,"screen_scope":status()["deep_scope"]}
    assert evaluate_static_task(SOURCE,"timestamp",[],s)["outcome"]=="NOT_ESTABLISHED"

def test_deep_failure_preserves_screen_receipt_without_crediting_deep():
    screen={"slither":{"ran":True,"screen_scope":status()["deep_scope"]}}
    deep={"slither":status(completed=False)}
    merged=_merge_tool_status(screen,deep)["slither"]
    assert merged["screen_scope"]["completed"] is True
    assert evaluate_static_task(SOURCE,"timestamp",[],merged)["outcome"]=="NOT_ESTABLISHED"

def test_report_preservation_and_no_assurance():
    direct=evaluate_static_task(SOURCE,"timestamp",[finding()],status())
    report={"static_findings":[finding()],"tool_status":{"slither":status()},"assessment":{"assurance":"NOT_ESTABLISHED","abstained":False},"overall_verdict":"WATCH"}
    x=assess_report(SOURCE,"timestamp",direct,report)
    assert all(x[k] for k in ("outcome_preserved","count_preserved","lines_preserved","explicit_no_safety_assurance"))
    report["overall_verdict"]="SAFE"
    assert not assess_report(SOURCE,"timestamp",direct,report)["explicit_no_safety_assurance"]

def test_discarded_low_level_return_is_not_arithmetic_evidence():
    from src.orchestration.verdict.emit import emit_static_evidence
    from src.orchestration.nodes._helpers import _signals_for_class
    raw=[{"tool":"slither","detector":"unchecked-lowlevel","impact":"Medium","lines":[1]}]
    classes={e.vuln_class for e in emit_static_evidence(raw)}
    assert "MishandledException" in classes
    assert "IntegerUO" not in classes
    assert _signals_for_class("IntegerUO",raw)==(False,False)
