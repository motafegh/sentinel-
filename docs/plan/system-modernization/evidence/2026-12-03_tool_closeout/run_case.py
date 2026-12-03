"""Run actual static node and actual graph; external services intentionally absent."""
import argparse, asyncio, json, time, hashlib
from pathlib import Path
from src.eval.task_utility import evaluate_static_task, assess_report
from src.orchestration.nodes.static_analysis import static_analysis
from src.orchestration.graph import build_graph

async def main():
    p=argparse.ArgumentParser();p.add_argument("--cases",type=Path,required=True);p.add_argument("--case",required=True);a=p.parse_args()
    case=next(x for x in json.loads(a.cases.read_text())["cases"] if x["id"]==a.case)
    source=case["source"];assert hashlib.sha256(source.encode()).hexdigest()==case["source_sha256"]
    state={"contract_code":source,"contract_address":"","disable_llm":True,"job_id":"synthetic-"+a.case}
    start=time.monotonic()
    static=await static_analysis(state)
    direct_seconds=round(time.monotonic()-start,3)
    direct=evaluate_static_task(source,case["detector"],static.get("static_findings",[]),static.get("tool_status",{}).get("slither",{}))
    start=time.monotonic()
    graph=build_graph(use_checkpointer=False)
    result=await graph.ainvoke(state)
    graph_seconds=round(time.monotonic()-start,3)
    report=result["final_report"]
    evaluated=assess_report(source,case["detector"],direct,report)
    expected=case["expected_outcome"]
    checks={"direct_expected_outcome":direct["outcome"]==expected,
            "graph_expected_outcome":evaluated["report_task"]["outcome"]==expected,
            **{k:evaluated[k] for k in ("outcome_preserved","count_preserved","lines_preserved","explicit_no_safety_assurance")},
            "deep_route":report.get("path_taken")=="deep"}
    if case["expected_line"] is not None:checks["expected_line_retained"]=case["expected_line"] in evaluated["report_task"]["in_bounds_lines"]
    if a.case=="unchecked-01":
        checks["no_arithmetic_signal_from_low_level_return"]="IntegerUO" not in report.get("assessment",{}).get("direct_signal_classes",[])
    from src.config.runtime import get_runtime_config, StaticProfile
    profile=get_runtime_config().static_profile
    checks["profile_recorded"]=report["assessment"]["static_profile"]==profile.value
    if profile is StaticProfile.SLITHER_DEEP:
        statuses=result["tool_status"]
        checks["aderyn_policy_skipped"]=statuses["aderyn"]["status"]=="SKIPPED_POLICY" and not statuses["aderyn"]["attempted"]
        checks["quick_screen_skipped"]=statuses["slither"]["screen_scope"]["completed"] is False
        checks["no_fast_clearance"]=report["overall_verdict"]!="NO_FINDINGS_IN_SCREEN_SCOPE"
        if case["id"]!="compile-01":
            checks["full_roster_completed"]=len(statuses["slither"]["executed_detectors"])==102 and statuses["slither"]["deep_scope"]["completed"] is True
        else:
            checks["compile_failure_explicit"]=statuses["slither"]["ran"] is False
    classes=set(report.get("assessment",{}).get("direct_signal_classes",[]))
    if "required_classes" in case:
        checks["required_class_signals"]=set(case["required_classes"])<=classes
        checks["unsupported_classes_absent"]=not set(case["forbidden_classes"]) & classes
    print(json.dumps({"case":a.case,"direct":direct,"comparison":evaluated,"checks":checks,
                      "direct_seconds":direct_seconds,"graph_seconds":graph_seconds,
                      "direct_tool_status":static.get("tool_status"),"graph_tool_status":result.get("tool_status"),
                      "routing_decisions":report.get("routing_decisions"),"report":report},default=str))
if __name__=="__main__":asyncio.run(main())
