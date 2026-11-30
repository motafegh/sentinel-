"""Shadow-only replacement-screen policy; never changes active graph routing.

Receipts are trusted local adapter outputs, not externally authenticated claims.
Profile is fixed by code, not selected by a job, model, or tool failure.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

from src.config import get_config
from src.orchestration.provenance import eligible_ml_result
from src.orchestration.routing import CLASS_TO_DETECTORS
from src.orchestration.tool_adapters.wake import COMPILER_SHA256, validate_receipt

PROFILE = "slither-0.11.6-wake-4.22.1-shadow-v1"
SLITHER_ROSTER_SHA = "c846ff38c9d6e0290eabbd42c6d20f741fc446065c1b58db839a781495c0ea75"


def _contained(receipt: dict) -> bool:
    return (receipt.get("containment") == "wake-landlock-v1"
            and type(receipt.get("landlock_abi")) is int and receipt["landlock_abi"] >= 3)


def _slither_clear(receipt: Any, expected: dict, source: str) -> bool:
    if not isinstance(receipt, dict) or not _contained(receipt):
        return False
    if (receipt.get("schema") != "slither-research-screen-v1"
            or receipt.get("version") != "0.11.6" or receipt.get("crytic_version") != "0.4.2"
            or receipt.get("compiler_sha256") != COMPILER_SHA256
            or receipt.get("completed") is not True or receipt.get("reason") is not None
            or any(receipt.get(k) != expected for k in ("expected_sources", "compiled_sources", "parsed_sources"))
            or receipt.get("suppression_markers") is not False or "slither-disable" in source.lower()):
        return False
    roster = receipt.get("registered_detectors")
    if (not isinstance(roster, list) or len(roster) != 102
            or not all(isinstance(d, str) for d in roster) or len(set(roster)) != 102
            or hashlib.sha256("\n".join(sorted(roster)).encode()).hexdigest() != SLITHER_ROSTER_SHA
            or receipt.get("executed_detectors") != sorted(roster)):
        return False
    observations = receipt.get("observations")
    return isinstance(observations, list) and all(
        isinstance(o, dict) and o.get("detector") in roster
        and o.get("impact") in ("Low", "Informational", "Optimization")
        for o in observations)


def _wake_clear(receipt: Any, expected: dict, source: str) -> bool:
    if (not isinstance(receipt, dict) or not _contained(receipt)
            or receipt.get("project_profile") is not None or "wake-disable" in source.lower()):
        return False
    checked = validate_receipt(receipt, expected, None)
    if checked.get("completed") is not True:
        return False
    # Warning-level findings and any suppression require review.
    return all(not o["suppressed"] and o["impact"] in ("info", "low")
               and o["location"]["end_offset"] <= len(source.encode())
               for o in checked["observations"])


def evaluate_shadow_screen(state: dict, *, slither: Any, wake: Any) -> dict:
    """Evaluate the fixed profile on a single source. Never authorize a route."""
    source = state.get("contract_code")
    reasons = []
    if not isinstance(source, str) or not source.strip():
        reasons.append("source_unavailable")
    else:
        expected = {"Main.sol": hashlib.sha256(source.encode()).hexdigest()}
        if not _slither_clear(slither, expected, source):
            reasons.append("slither_scope_or_observations_require_review")
        if not _wake_clear(wake, expected, source):
            reasons.append("wake_scope_or_observations_require_review")
    ml = eligible_ml_result(state, purpose="alternate screen shadow")
    probs = ml.get("probabilities")
    complete = isinstance(probs, dict) and set(probs) == set(CLASS_TO_DETECTORS) and all(
        type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in probs.values())
    if (not ml or not complete or ml.get("truncated") is not False or ml.get("label") != "safe"
            or ml.get("confirmed") != [] or ml.get("suspicious") != []
            or ml.get("vulnerabilities", []) != []):
        reasons.append("ml_scope_or_eligibility_not_established")
    elif any(v >= get_config().routing.deep_thresholds.get(c, .40) for c, v in probs.items()):
        reasons.append("ml_threshold_reached")
    if state.get("error"):
        reasons.append("state_error")
    return {"profile": PROFILE, "decision": "DEEP_REQUIRED" if reasons else "SCOPED_SCREEN_CANDIDATE",
            "reasons": reasons, "route_authorized": False, "assurance": "NOT_ESTABLISHED"}
