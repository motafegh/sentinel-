from __future__ import annotations

import os
import hashlib
import math
import sys
from pathlib import Path
from typing import Any

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import src.orchestration.nodes._helpers as _h
from src.orchestration.provenance import eligible_ml_result
from src.orchestration.state import AuditState

_GRAPH_INSPECTOR_URL: str = os.getenv("MCP_GRAPH_INSPECTOR_URL", "http://localhost:8013/sse")


async def graph_explain(state: AuditState) -> dict[str, Any]:
    """
    Call sentinel-graph-inspector to get function-level hotspot attribution.

    WHY THIS EXISTS
    ───────────────
    The ML model returns per-class probabilities but no indication of WHERE
    in the contract the suspicious pattern lives. graph_explain bridges this gap
    by combining Slither structural analysis with the ML probability signal to
    produce ranked function-level hotspots — directing auditor attention to the
    most suspicious code regions.

    Phase 1 (current): Slither structural proxy for attention — detector hits,
        external calls, state writes, complexity, cross-contract dependencies.
    Phase 2 (future): true GNN attention weights via forward-pass hooking.

    State updates:
        ml_hotspots       → ranked list of suspicious functions per vuln class
        graph_explanations → per-class hotspot breakdown + graph topology stats
    """
    contract_code = state.get("contract_code", "")
    source_sha = hashlib.sha256(contract_code.encode("utf-8")).hexdigest()

    def unavailable(reason: str, mode: str | None = None) -> dict[str, Any]:
        return {"ml_hotspots": [], "graph_explanations": {},
                "tool_status": {"graph_inspector": {"ran": False, "reason": reason,
                   "analysis_mode": mode, "requested_source_sha256": source_sha,
                   "source_identity_verified": False, "n_hotspots": 0}}}

    if not contract_code or not contract_code.strip():
        logger.info("graph_explain | contract_code empty — skipping")
        return unavailable("empty_contract_code")

    ml_result = eligible_ml_result(state, purpose="graph explanation")
    confirmed = ml_result.get("confirmed", [])
    suspicious = ml_result.get("suspicious", [])
    flagged = confirmed + suspicious or ml_result.get("vulnerabilities", [])
    flagged_classes = [
        v.get("vulnerability_class", "") for v in flagged if v.get("vulnerability_class")
    ]

    logger.info("graph_explain | classes={}", flagged_classes or ["all"])

    try:
        result = await _h._call_mcp_tool(
            server_url=_GRAPH_INSPECTOR_URL,
            tool_name="get_graph_hotspots",
            arguments={
                "contract_code": contract_code,
                "flagged_classes": flagged_classes,
            },
        )

        if not isinstance(result, dict):
            return unavailable("invalid_response")
        if "error" in result or result.get("analysis_mode") == "unavailable":
            logger.warning("graph_explain | inspector unavailable")
            return unavailable("inspector_error", result.get("analysis_mode"))

        mode = result.get("analysis_mode")
        if mode not in ("slither", "gnn_attention"):
            return unavailable("mock_or_unknown_backend", mode if isinstance(mode, str) else None)
        hotspots = result.get("hotspots")
        graph_stats = result.get("graph_stats")
        if not isinstance(hotspots, list) or not isinstance(graph_stats, dict):
            return unavailable("invalid_response", mode)
        for h in hotspots:
            if (not isinstance(h, dict) or not isinstance(h.get("function"), str)
                    or not isinstance(h.get("vulnerability_classes"), list)
                    or not all(isinstance(cls, str) for cls in h["vulnerability_classes"])
                    or not isinstance(h.get("lines"), list)
                    or not all(type(line) is int and line > 0 for line in h["lines"])
                    or type(h.get("score")) not in (int, float)
                    or not math.isfinite(h["score"])
                    or h.get("source", mode) != mode):
                return unavailable("invalid_hotspot", mode)

        # Build per-class breakdown for state.graph_explanations
        hotspots_by_class: dict[str, list[dict]] = {}
        for cls in flagged_classes:
            hotspots_by_class[cls] = [
                h for h in hotspots if cls in h.get("vulnerability_classes", [])
            ]

        graph_explanations: dict[str, Any] = {
            "graph_stats": graph_stats,
            "analysis_mode": mode,
            "hotspots_by_class": hotspots_by_class,
        }

        # ml_hotspots: flat list matching AuditState schema
        ml_hotspots = [
            {
                "class": h["vulnerability_classes"][0] if h["vulnerability_classes"] else "?",
                "fn_name": h["function"],
                "lines": h["lines"],
                "node_ids": [],  # Phase 2: populated from GNN attention
                "score": h["score"],
                "signals": h.get("signals", []),
            }
            for h in hotspots
        ]

        logger.info(
            "graph_explain complete | mode={} | hotspots={} | contracts={}",
            mode,
            len(hotspots),
            graph_stats.get("num_contracts", 0),
        )
        return {"ml_hotspots": ml_hotspots, "graph_explanations": graph_explanations,
                "tool_status": {"graph_inspector": {"ran": True,
                   "reason": None, "analysis_mode": mode,
                   "requested_source_sha256": source_sha,
                   "source_identity_verified": False, "n_hotspots": len(hotspots),
                   "scope": "contextual_hotspots_not_vulnerability_proof"}}}

    except Exception as exc:
        logger.error("graph_explain failed: {}", exc)
        return unavailable("transport_or_processing_error")
