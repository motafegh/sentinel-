"""Reviewed class-support signals, separate from broad investigation scope.

A mapped observation is a relevant signal, not independently established class
truth. Unknown or contextual detectors remain in raw reports and routing.
Version: static-class-support-v2; taxonomy/order unchanged.
"""
from __future__ import annotations

POLICY = "static-class-support-v2"

# Exact identifiers from the Slither 0.11.5/0.11.6 detector families.
# No Aderyn name-fragment matching: exact legacy semantics not yet established.
SLITHER_SUPPORT: dict[str, tuple[str, ...]] = {
    "reentrancy-eth": ("Reentrancy",),
    "reentrancy-no-eth": ("Reentrancy",),
    "timestamp": ("Timestamp",),
    "controlled-delegatecall": ("CallToUnknown", "ExternalBug"),
    "arbitrary-send-eth": ("ExternalBug",),
    "tx-origin": ("ExternalBug",),
    "unchecked-send": ("MishandledException",),
    "unchecked-lowlevel": ("MishandledException",),
    "unchecked-transfer": ("MishandledException",),
    "unused-return": ("UnusedReturn",),
}


def supported_classes(tool: str, detector: str) -> tuple[str, ...]:
    """Only explicit reviewed associations qualify for class corroboration."""
    if tool != "slither" or not isinstance(detector, str):
        return ()
    return SLITHER_SUPPORT.get(detector, ())
