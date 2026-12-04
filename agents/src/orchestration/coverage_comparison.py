"""Offline comparison section for recorded dependency status, not audit outcomes."""

from __future__ import annotations

import html
import re
from collections import Counter
from typing import Any, Callable

# Only exact, recorded canonical input identities can establish a comparison
# scope. A matching digest does not authenticate execution or tool configuration.
Identity = tuple[str, str]
StatusDisplay = Callable[[Any], tuple[str, str]]
_GROUPS = (
    ("changed", "Changed recorded state"),
    ("unchanged", "Unchanged recorded state"),
    ("old-only", "Old only — no new row"),
    ("new-only", "New only — no old row"),
    ("withheld", "Comparison withheld"),
)

COMPARISON_CSS = """
.panel.compare-panel{width:min(65vw,850px)}
.comparison table th:first-child{width:26%}
.comparison table th:nth-child(2),.comparison table th:nth-child(3){width:21%}
.comparison h3{margin-top:16px}.comparison td,.comparison th{overflow-wrap:anywhere}
.comparison nav{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}
@media(max-width:700px){.panel.compare-panel{width:auto}}
"""


def _status_map(report: dict[str, Any]) -> dict[str, Any] | None:
    value = report.get("tool_status")
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        return None
    return {key: entry for key, entry in value.items() if key != "static_profile"}


def _recorded_identity(entry: Any) -> Identity | None:
    """An identity candidate; malformed statuses can still make aliases ambiguous."""
    if not isinstance(entry, dict):
        return None
    dependency, digest = entry.get("dependency"), entry.get("input_digest")
    if not isinstance(dependency, str) or not dependency.strip():
        return None
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        return None
    return dependency, digest


def _identity_counts(statuses: dict[str, Any] | None) -> Counter[Identity]:
    return Counter(identity for entry in (statuses or {}).values()
                   if (identity := _recorded_identity(entry)) is not None)


def _qualified_identity(entry: Any) -> Identity | None:
    from src.contracts.execution import parse_status

    identity = _recorded_identity(entry)
    if identity is None or entry.get("schema_version") != "1":
        return None
    try:
        parsed = parse_status(entry)
    except (TypeError, ValueError):
        return None
    # Mock is not a recorded live/policy coverage transition; do not conflate it
    # with execution. Only the canonical policy-skip state may use policy provenance.
    if parsed.status.value == "MOCK":
        return None
    expected = "policy" if parsed.status.value == "SKIPPED_POLICY" else "live"
    if parsed.provenance != expected:
        return None
    return identity


def _recorded_context_conflict(old: dict, new: dict, key: str) -> bool:
    """Explicit context disagreements veto a pair; equality is not scope proof."""
    def fields(report: dict) -> tuple:
        assessment = report.get("assessment")
        assessment = assessment if isinstance(assessment, dict) else {}
        values = (report.get("contract_address"), assessment.get("policy"), assessment.get("static_profile"))
        if key == "ml":
            model = report.get("model_provenance")
            values += (model.get("model_hash") if isinstance(model, dict) else None,)
        return values
    return any(isinstance(a, str) and a.strip() and isinstance(b, str) and b.strip() and a != b
               for a, b in zip(fields(old), fields(new)))


def _pair_disposition(key: str, old: dict | None, new: dict | None,
                      old_counts: Counter, new_counts: Counter,
                      old_label: str, new_label: str, context_conflict: bool) -> tuple[str, str]:
    if old is None or new is None:
        return "withheld", "One or both status maps are missing or malformed."
    if key not in new:
        return "old-only", "No corresponding new record; transition withheld."
    if key not in old:
        return "new-only", "No corresponding old record; transition withheld."
    if not key.strip() or old_label == "UNKNOWN" or new_label == "UNKNOWN":
        return "withheld", "Check identity or recorded status is unknown."
    old_candidate, new_candidate = _recorded_identity(old[key]), _recorded_identity(new[key])
    if ((old_candidate is not None and old_counts[old_candidate] != 1)
            or (new_candidate is not None and new_counts[new_candidate] != 1)):
        return "withheld", "Ambiguous duplicate recorded input identity within a snapshot."
    old_identity, new_identity = _qualified_identity(old[key]), _qualified_identity(new[key])
    if old_identity is None or new_identity is None:
        return "withheld", "Canonical recorded dependency input scope not established on both sides."
    if old_identity != new_identity:
        return "withheld", "Recorded dependency or input scope differs."
    if context_conflict:
        return "withheld", "Explicit recorded report context differs."
    group = "unchanged" if old_label == new_label else "changed"
    return group, "Matching unambiguous recorded dependency input scope."


def _side_label(statuses: dict | None, key: str, status_display: StatusDisplay) -> str:
    if statuses is None:
        return "UNKNOWN (status map unavailable)"
    if key not in statuses:
        return "NOT_RECORDED"
    return status_display(statuses[key])[0]


def _coverage(report: dict[str, Any], allowed: frozenset[str]) -> str:
    assessment = report.get("assessment")
    value = assessment.get("coverage") if isinstance(assessment, dict) else None
    return value if isinstance(value, str) and value in allowed else "UNKNOWN"


def comparison_panel(old_report: dict[str, Any], new_report: dict[str, Any], *,
                     status_display: StatusDisplay, coverage_labels: frozenset[str]) -> str:
    """Build a section in the existing standalone document; no state mutation."""
    old, new = _status_map(old_report), _status_map(new_report)
    old_counts, new_counts = _identity_counts(old), _identity_counts(new)
    rows: dict[str, list[str]] = {group: [] for group, _ in _GROUPS}
    for key in sorted(set(old or {}) | set(new or {})):
        before, after = _side_label(old, key, status_display), _side_label(new, key, status_display)
        group, reason = _pair_disposition(key, old, new, old_counts, new_counts, before, after,
                                          _recorded_context_conflict(old_report, new_report, key))
        rows[group].append(
            f'<tr><th scope="row">{html.escape(key)}</th><td>{html.escape(before)}</td>'
            f'<td>{html.escape(after)}</td><td>{html.escape(reason)}</td></tr>'
        )
    changed, unchanged = len(rows["changed"]), len(rows["unchanged"])
    paired = changed + unchanged
    transition_summary = (
        f'<p id="comparison-count">Comparable pairs: {paired} · Changed: {changed} · Unchanged: {unchanged}</p>'
        if paired else '<p id="comparison-count">No comparable recorded state pairs. Transition counts withheld.</p>'
    )
    links = ''.join(f'<a class="section-return" href="#compare-{group}">{label} ({len(rows[group])})</a>'
                    for group, label in _GROUPS)
    sections = []
    for group, label in _GROUPS:
        table = ('<table><thead><tr><th scope="col">Check key</th><th scope="col">Old recorded state</th>'
                 '<th scope="col">New recorded state</th><th scope="col">Comparison basis / limitation</th></tr></thead>'
                 '<tbody>' + ''.join(rows[group]) + '</tbody></table>') if rows[group] else '<p>No rows in this group.</p>'
        sections.append(f'<section aria-labelledby="compare-{group}"><h3 id="compare-{group}" tabindex="-1">'
                        f'{label} ({len(rows[group])})</h3>{table}'
                        '<a class="section-return" href="#coverage-comparison">Back to comparison overview</a></section>')
    def population(value: dict | None) -> str:
        return "status map unavailable" if value is None else f"{len(value)} recorded check rows"
    return (
        '<section class="evidence comparison" aria-labelledby="coverage-comparison">'
        '<h2 id="coverage-comparison" tabindex="-1">Coverage snapshot comparison</h2>'
        f'<p>Old snapshot: {_coverage(old_report, coverage_labels)} · {population(old)}</p>'
        f'<p>New snapshot: {_coverage(new_report, coverage_labels)} · {population(new)}</p>'
        '<p class="note">Coverage labels are displayed separately, not compared as scores. Only the same exact check key '
        'with matching canonical dependency and input digest, no ambiguous aliases and no explicit recorded context disagreement can be paired. '
        'This establishes matching recorded input identity only, not authenticated execution or equivalent tool configuration. '
        'Legacy or unknown scopes are withheld. NOT_RECORDED is absence from a snapshot, not a skipped or clean check.</p>'
        + transition_summary +
        f'<p>Unpaired or withheld rows (not transitions): old only {len(rows["old-only"])} · new only {len(rows["new-only"])} · '
        f'withheld {len(rows["withheld"])}</p>'
        '<p class="note">No finding, score, assurance or gate conclusion. The existing report and limited handoff below '
        'describe the new snapshot only; they do not merge comparison results. Full HTML may contain sensitive metadata.</p>'
        f'<nav aria-label="Comparison groups">{links}</nav>' + ''.join(sections) +
        '<p><a class="section-return" href="#report-overview">Go to new report overview</a></p></section>'
    )
