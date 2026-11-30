"""Execution receipts for a Slither invocation, not vulnerability truth."""
from __future__ import annotations

import hashlib
from typing import Iterable


def slither_scope(source: str, *, requested: Iterable[str], registered: Iterable[str],
                  completed: bool, reason: str | None = None) -> dict:
    requested_names = sorted(set(requested))
    registered_names = sorted(set(registered))
    return {
        "schema": "slither-execution-scope-v1",
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "selection": "explicit" if requested_names else "all_registered",
        "requested_detectors": requested_names,
        "registered_detectors": registered_names,
        "missing_requested_detectors": sorted(set(requested_names) - set(registered_names)),
        "completed": completed,
        "reason": reason,
    }
