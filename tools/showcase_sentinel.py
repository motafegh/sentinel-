#!/usr/bin/env python3
"""Fresh-clone SENTINEL portfolio showcase.

This script is intentionally dependency-light. It inspects committed source and
configuration to demonstrate a few high-value SENTINEL boundaries without
pretending that local ML artifacts, analyzers, proving material, or transaction
signing are available.

It exits non-zero if a checked repository invariant no longer matches the
current portfolio contract. Live/runtime capabilities that are not exercised
are emitted explicitly as NOT_RUN rather than being reported as clean.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_GRAPH_NODES = [
    "ml_assessment",
    "quick_screen",
    "evidence_router",
    "rag_research",
    "static_analysis",
    "graph_explain",
    "formal_verification",
    "audit_check",
    "consensus_engine",
    "cross_validator",
    "synthesizer",
    "reflection",
    "explainer",
    "visualizer",
]
EXPECTED_AUDIT_TOOLS = {
    "check_audit_exists",
    "get_audit_history",
    "get_latest_audit",
}
EXPECTED_PROXY_DIMS = [128, 64, 32, 10]
EXPECTED_PUBLIC_SIGNALS = 138


def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def _record(name: str, status: str, detail: str, evidence: str) -> dict[str, str]:
    return {
        "name": name,
        "status": status,
        "detail": detail,
        "evidence": evidence,
    }


def _function(tree: ast.AST, name: str) -> ast.AST:
    matches = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {name} definition")
    return matches[0]


def _graph_observation() -> dict[str, str]:
    path = "agents/src/orchestration/graph.py"
    tree = ast.parse(_read(path))
    builder = _function(tree, "build_graph")
    calls = [n.value for n in builder.body if isinstance(n, ast.Expr)
             and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute)
             and isinstance(n.value.func.value, ast.Name) and n.value.func.value.id == "graph"]
    def first(call):
        return call.args[0].value if call.args and isinstance(call.args[0], ast.Constant) else None
    nodes = [first(n) for n in calls if n.func.attr == "add_node"]
    entries = [first(n) for n in calls if n.func.attr == "set_entry_point"]
    exits = [first(n) for n in calls if n.func.attr == "add_edge" and len(n.args) == 2
             and isinstance(n.args[1], ast.Name) and n.args[1].id == "END"]
    passed = nodes == EXPECTED_GRAPH_NODES and entries == ["ml_assessment"] and exits == ["visualizer"]
    return _record("orchestration_topology", "PASS" if passed else "FAIL",
                   f"nodes={len(nodes)} entry={','.join(map(str,entries))} exit={','.join(map(str,exits))}", path)


def _audit_mcp_observation() -> dict[str, str]:
    path = "agents/src/mcp/servers/audit/_readonly_handlers.py"
    tree = ast.parse(_read(path))
    assignments = [n.value for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "READ_ONLY_TOOLS" for t in n.targets)]
    tools = []
    if len(assignments) == 1:
        node = assignments[0]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "frozenset" and len(node.args) == 1:
            tools = list(ast.literal_eval(node.args[0]))
    listing = _function(tree, "list_tools")
    advertised = []
    returns = [n for n in listing.body if isinstance(n, ast.Return)]
    if len(returns) == 1 and isinstance(returns[0].value, ast.List):
        for call in returns[0].value.elts:
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "Tool":
                names = [kw.value.value for kw in call.keywords if kw.arg == "name" and isinstance(kw.value, ast.Constant)]
                advertised.extend(names if len(names) == 1 else [None])
            else:
                advertised.append(None)
    dispatch = _function(tree, "call_tool")
    expected = ast.parse("if name not in READ_ONLY_TOOLS:\n    logger.warning('ignored')\n    return _rejected_tool(name)").body[0]
    # Check the first conditional and its actual rejection return, not a string or comment.
    guards = [n for n in dispatch.body if isinstance(n, ast.If)]
    gate = bool(guards and ast.dump(guards[0].test) == ast.dump(expected.test)
                and guards[0].body and ast.dump(guards[0].body[-1]) == ast.dump(expected.body[-1]))
    passed = (len(tools) == len(advertised) == 3 and set(tools) == set(advertised) == EXPECTED_AUDIT_TOOLS and gate)
    return _record("audit_mcp_surface", "PASS" if passed else "FAIL",
                   f"declared_read_only_boundary={'matched' if passed else 'not_established'} "
                   f"allowlist={sorted(map(str,tools))} advertised={advertised} rejection_gate={gate}", path)


def _proxy_observation() -> dict[str, str]:
    model_path = "zkml/src/distillation/proxy_model.py"
    settings_path = "zkml/ezkl/settings.json"
    model_source = _read(model_path)
    settings = json.loads(_read(settings_path))

    def const(name: str) -> int | None:
        assignments = [n.value for n in ast.walk(ast.parse(model_source))
                       if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
        return assignments[0].value if len(assignments) == 1 and isinstance(assignments[0], ast.Constant) and type(assignments[0].value) is int else None

    dims = [
        const("FROZEN_INPUT_DIM"),
        const("FROZEN_HIDDEN1"),
        const("FROZEN_HIDDEN2"),
        const("FROZEN_NUM_CLASSES"),
    ]
    shapes = settings.get("model_instance_shapes")
    public_signals = 138 if shapes == [[1, 128], [1, 10]] else None
    args = settings.get("run_args", {})
    check_mode = args.get("check_mode")
    passed = (dims == EXPECTED_PROXY_DIMS and public_signals == EXPECTED_PUBLIC_SIGNALS
              and check_mode == settings.get("check_mode") == "UNSAFE"
              and args.get("input_visibility") == args.get("output_visibility") == "Public")
    status = "PASS_WITH_LIMITATION" if passed else "FAIL"
    return _record(
        "zkml_proxy_boundary",
        status,
        f"proxy={'→'.join(map(str, dims))} public_signals={public_signals} check_mode={check_mode}",
        f"{model_path}; {settings_path}",
    )


def _r4_observation() -> dict[str, str]:
    path = "docs/plan/ml-R4/PLAN_STATUS_MATRIX.md"
    source = _read(path)
    physical_path = "docs/plan/ml-R4/evidence/2026-09-02_v10_v26_physical_acceptance/acceptance.json"
    guarded_path = "docs/plan/ml-R4/evidence/2026-09-29_guarded_token_physical_acceptance/acceptance.json"
    logical_path = "docs/plan/ml-R4/evidence/2026-08-15_phase8_logical_v3/logical_v3_acceptance.json"
    meta_path = "docs/handbook/_meta/current_r4.json"
    physical, guarded, logical, meta = (json.loads(_read(p)) for p in (physical_path, guarded_path, logical_path, meta_path))
    digest = physical["accepted_lineage"]["binding_digest_sha256"]
    successor = guarded["accepted_lineage"]["binding_digest_sha256"]
    phase = meta["phase8"]
    phase_row = bool(re.search(r"^\|\s*8\s*\|[^\n]*\|\s*IN_PROGRESS\s*\|", source, re.MULTILINE))
    held = bool(re.search(r"^\| Full training / G8 \| HOLD \|", source, re.MULTILINE))
    zero = logical.get("checks", {}).get("confirmed_negative_rows_zero") is True
    passed = (phase_row and held and "confirmed negatives remain zero" in source.lower()
              and phase == {"status":"IN_PROGRESS","g8_passed":False,"full_training_authorized":False,"confirmed_negatives":0}
              and type(phase["confirmed_negatives"]) is int and phase["full_training_authorized"] is False
              and phase["g8_passed"] is False and zero
              and physical.get("decision_id") == "R4-D-011" and guarded.get("decision_id") == "R4-D-013"
              and digest == meta["physical_v10_v26"]["binding_digest_sha256"]
              == "d9f925588913e66476cfbc097bace7daa7e673295fe2a243760313d0bef5ebdd"
              and successor == meta["guarded_token_physical"]["binding_digest_sha256"]
              == "9885d7b88a46aff4102741d63eeaa0bd6968f0857f7bca6a389662bfaa158881"
              and guarded["accepted_lineage"]["graph_parent_binding_digest_sha256"] == digest
              and digest in source and successor in source
              and all(r.get("status") == "PASS" and r.get("training_authorized") is False for r in (logical, physical, guarded)))
    detail = (f"phase8=IN_PROGRESS d011_digest={digest[:12]}… full_training_authorized=false confirmed_negatives=0"
              if passed else "recorded R4 authority mismatch; training/negative status not established by showcase")
    return _record("r4_authority", "PASS" if passed else "FAIL", detail,
                   "; ".join((path, physical_path, guarded_path, logical_path, meta_path)))


def _not_run_boundaries() -> list[dict[str, str]]:
    return [
        _record(
            "live_ml_inference",
            "NOT_RUN",
            "Run12 checkpoint/service availability is local and not guaranteed in a fresh clone.",
            "ml runtime",
        ),
        _record(
            "external_analyzers_and_formal_tools",
            "NOT_RUN",
            "Slither/Aderyn/Halmos-style live execution requires module/toolchain prerequisites.",
            "agents runtime",
        ),
        _record(
            "live_langgraph_audit",
            "NOT_RUN",
            "The showcase inspects committed orchestration topology; it does not claim a live audit completed.",
            "agents runtime",
        ),
        _record(
            "zk_proof_generation",
            "NOT_RUN",
            "Tracked proof metadata is inspected, but witness/proving prerequisites are not assumed.",
            "zkml runtime",
        ),
        _record(
            "v3_signing_and_broadcast",
            "NOT_RUN",
            "No production signer/broadcaster is claimed by the current analysis service.",
            "V3 transaction authority",
        ),
    ]


def build_report() -> dict[str, Any]:
    checked = [
        _graph_observation(),
        _audit_mcp_observation(),
        _proxy_observation(),
        _r4_observation(),
    ]
    failures = [item for item in checked if item["status"] == "FAIL"]
    return {
        "showcase": "SENTINEL fresh-clone boundary showcase",
        "overall": "PASS" if not failures else "FAIL",
        "checked": checked,
        "not_run": _not_run_boundaries(),
        "claim_boundary": (
            "PASS means selected static source/config and recorded governance checks matched; no runtime behavior was exercised. "
            "It does not establish live-service availability, model quality, vulnerability correctness, "
            "proof generation, or transaction submission."
        ),
    }


def _print_human(report: dict[str, Any]) -> None:
    print("SENTINEL fresh-clone boundary showcase")
    print("=" * 42)
    for item in report["checked"]:
        print(f"[{item['status']}] {item['name']}: {item['detail']}")
    print("\nExplicitly not exercised:")
    for item in report["not_run"]:
        print(f"[{item['status']}] {item['name']}: {item['detail']}")
    print(f"\nOverall: {report['overall']}")
    print(report["claim_boundary"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    args = parser.parse_args()

    try:
        report = build_report()
    except (OSError, ValueError, SyntaxError, KeyError, TypeError) as exc:
        print(f"SHOWCASE_ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_human(report)
    return 0 if report["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
