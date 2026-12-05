#!/usr/bin/env python3
"""Review authored coverage expectations for the fixed fabricated comparison pair."""

from __future__ import annotations

import argparse
import sys

# Moved from test_fabricated_comparison_and_unchanged_new_report_handoff.
# None means no authored side-state expectation, not UNKNOWN or a zero.
PAIR = "fabricated-coverage-comparison"
FIELDS = ("group", "old_state", "new_state")
EXPECTED = {
    "example_changed": ("changed", "FAILED", "SUCCEEDED"),
    "example_policy": ("changed", "SKIPPED_POLICY", "FAILED"),
    "example_unchanged": ("unchanged", "CLEAN", "CLEAN"),
    "example_disappeared": ("old-only", "FAILED", "NOT_RECORDED"),
    "example_appeared": ("new-only", "NOT_RECORDED", "SUCCEEDED"),
    "example_scope_mismatch": ("withheld", None, None),
    "example_missing_scope": ("withheld", None, None),
    "example_legacy": ("withheld", None, None),
    "example_unknown": ("withheld", "UNKNOWN", "UNKNOWN"),
    "example_alias_a": ("withheld", None, None),
    "example_alias_b": ("withheld", None, None),
    "example_mock": ("withheld", None, None),
}
ORIGIN = "comparison acceptance test (authored)"
# Deliberate teaching proposals, not amendments to EXPECTED. A proposal that
# agrees with the observed value is still only a proposal.
PROPOSALS = {
    ("example_scope_mismatch", "old_state"): "FAILED",
    ("example_changed", "group"): "unchanged",
    ("example_missing_scope", "old_state"): "CLEAN",
}


def observed():
    # Use precisely the same bounded fixture loader as the starter and the
    # same grouping and side-state functions as all reporting presentations.
    from prepare_reporting_starter import FIXTURES, _fixture
    import render_report as renderer

    old, new = (_fixture(FIXTURES / f"fabricated-{side}.json", renderer)
                for side in ("old", "new"))
    sys.path.insert(0, str(FIXTURES.parents[2]))
    from src.contracts.execution import parse_status  # noqa: F401
    from src.orchestration.coverage_comparison import _compare
    from src.orchestration.visualizer import _status_display

    return {row.key: (row.group, row.old_state, row.new_state)
            for row in _compare(old, new, status_display=_status_display).rows}


def review(actual, *, exercise=False):
    """Return deterministic lines and outcome totals; never modify claims."""
    lines = [
        f"Fixture pair: {PAIR} (fabricated-old.json -> fabricated-new.json)",
        "Authored expectations and canonical observed states; neither is accepted ground truth.",
        "Expectation provenance: agents/tests/test_coverage_comparison.py, test_fabricated_comparison_and_unchanged_new_report_handoff; moved to EXPECTED in this tool.",
        "Observation provenance: canonical fixture loader, comparison grouping and status display.",
        "Scenario: " + ("authored-proposals" if exercise else "current"),
    ]
    totals = dict.fromkeys(("agreement", "missing", "conflict", "disagreement", "missing-row", "unlisted-row"), 0)
    for key in sorted(EXPECTED.keys() | actual.keys()):
        # The inputs are fixed owned fixtures. Fail closed on unexpected
        # identities rather than echoing unreviewed keys from a modified file.
        if key not in EXPECTED:
            totals["unlisted-row"] += 1
            lines.append("Unlisted fixture row: no authored identity or expectations; review required.")
            continue
        lines.append(f"{PAIR}/{key}")
        for index, field in enumerate(FIELDS):
            expected = EXPECTED[key][index]
            seen = actual[key][index] if key in actual else None
            claims = [] if expected is None else [(ORIGIN, expected)]
            if exercise and (key, field) in PROPOSALS:
                claims.append(("authored teaching proposal (unaccepted)", PROPOSALS[key, field]))
            values = {value for _, value in claims}
            if seen is None:
                outcome = "missing-row"
            elif not claims:
                outcome = "missing"
            elif len(values) > 1:
                outcome = "conflict"
            elif seen not in values:
                outcome = "disagreement"
            else:
                outcome = "agreement"
            totals[outcome] += 1
            provenance = "; ".join(f"{origin}: {value}" for origin, value in claims) or "no authored label"
            lines.append(f"  {field}: {outcome}; expected [{provenance}]; observed [{seen if seen is not None else 'row absent'}]")
    lines.append("Review totals: " + ", ".join(f"{label}={count}" for label, count in totals.items()))
    lines.append("Agreement is not acceptance. Missing/conflicting/disagreeing labels need human review; no labels changed.")
    return "\n".join(lines) + "\n", totals


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "ERROR: select one built-in review scenario; external inputs are not supported.\n")


def main(argv=None):
    parser = _Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--scenario", required=True, choices=("current", "authored-proposals"), action="append")
    args = parser.parse_args(argv)
    if len(args.scenario) != 1 or not (sys.flags.isolated and sys.flags.dont_write_bytecode):
        print("ERROR: select exactly one scenario and use Python -I -B.", file=sys.stderr)
        return 2
    try:
        # -I deliberately omits the script directory from sys.path.
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).absolute().parent))
        text, totals = review(observed(), exercise=args.scenario[0] == "authored-proposals")
    except (OSError, ValueError, ImportError, TypeError, KeyError, AttributeError):
        print("ERROR: fabricated fixture review refused; check the intact checkout and renderer prerequisites.", file=sys.stderr)
        return 2
    print(text, end="")
    return 1 if any(count for label, count in totals.items() if label != "agreement") else 0


if __name__ == "__main__":
    raise SystemExit(main())
