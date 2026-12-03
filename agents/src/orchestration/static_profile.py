"""Deployment-owned static policy and cross-profile checkpoint guard."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
from typing import Any

from src.config.runtime import StaticProfile, get_runtime_config


def selected_profile(state: Mapping[str, Any]) -> StaticProfile:
    """State can verify a prior binding but cannot select a process policy."""
    profile = get_runtime_config().static_profile
    statuses = state.get("tool_status")
    if isinstance(statuses, dict) and "static_profile" in statuses:
        marker = statuses["static_profile"]
        if not isinstance(marker, dict) or marker.get("profile") != profile.value:
            raise ValueError("static profile mismatch; restart investigation as a new job")
    return profile


def profile_status(profile: StaticProfile) -> dict[str, Any]:
    return {"profile": profile.value, "fast_clearance_allowed": profile is StaticProfile.LEGACY}


def skipped_aderyn() -> dict[str, Any]:
    return {"ran": False, "reason": "skipped_static_profile", "attempted": False,
            "status": "SKIPPED_POLICY", "n_findings": 0}

# Exact installed roster identities observed in T1/T2-B1.
SLITHER_ROSTERS = {
    "0.11.5": "203e4c9985f60d9939f66315d1cea0dbdf32d741034d49dd87a00d690c3c5fad",
    "0.11.6": "c846ff38c9d6e0290eabbd42c6d20f741fc446065c1b58db839a781495c0ea75",
}


def require_full_roster(version: str, registered: list[str]) -> None:
    digest = hashlib.sha256("\n".join(sorted(registered)).encode()).hexdigest()
    if not registered or len(set(registered)) != len(registered) or SLITHER_ROSTERS.get(version) != digest:
        raise ValueError("unaccepted Slither detector roster")
