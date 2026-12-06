"""Offline comparison section for recorded dependency status, not audit outcomes."""

from __future__ import annotations

import html
import re
from collections import Counter
from dataclasses import dataclass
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


@dataclass(frozen=True)
class _ComparisonRow:
    key: str
    old_state: str
    new_state: str
    group: str
    reason: str


@dataclass(frozen=True)
class _ComparisonResult:
    old_population: int | None
    new_population: int | None
    rows: tuple[_ComparisonRow, ...]

    def counts(self) -> dict[str, int]:
        totals = Counter(row.group for row in self.rows)
        return {group: totals[group] for group, _ in _GROUPS}


def _compare(old_report: dict[str, Any], new_report: dict[str, Any], *,
             status_display: StatusDisplay) -> _ComparisonResult:
    """One grouping authority for all offline comparison presentations."""
    old, new = _status_map(old_report), _status_map(new_report)
    old_counts, new_counts = _identity_counts(old), _identity_counts(new)
    rows = []
    for key in sorted(set(old or {}) | set(new or {})):
        before, after = _side_label(old, key, status_display), _side_label(new, key, status_display)
        group, reason = _pair_disposition(key, old, new, old_counts, new_counts, before, after,
                                          _recorded_context_conflict(old_report, new_report, key))
        rows.append(_ComparisonRow(key, before, after, group, reason))
    return _ComparisonResult(None if old is None else len(old), None if new is None else len(new), tuple(rows))


# Stable public vocabulary; no input strings are serialized by this projection.
_AGGREGATE_SCOPE = "Recorded dependency input scope only; counts are not findings, assurance or permission to share."
_AGGREGATE_MAX_ROWS = 1024  # union of the CLI's two bounded 512-entry maps


def comparison_aggregate(old_report: dict[str, Any], new_report: dict[str, Any], *,
                         status_display: StatusDisplay) -> dict[str, Any]:
    """Versioned aggregate only; unavailable counts are null, never invented zeros."""
    result = _compare(old_report, new_report, status_display=status_display)
    counts = result.counts()
    if len(result.rows) > _AGGREGATE_MAX_ROWS:
        raise ValueError("comparison exceeds aggregate row limit")
    available = result.old_population is not None and result.new_population is not None
    comparable = available and bool(counts["changed"] + counts["unchanged"])
    return {
        "schema_version": "1",
        "comparison_state": "COMPARABLE" if comparable else "NOT_COMPARABLE" if available else "UNAVAILABLE",
        "scope_limitation": _AGGREGATE_SCOPE,
        "counts": {
            "changed": counts["changed"] if comparable else None,
            "unchanged": counts["unchanged"] if comparable else None,
            "old_only": counts["old-only"] if available else None,
            "new_only": counts["new-only"] if available else None,
            "withheld": counts["withheld"] if available else None,
        },
    }


# Standalone summary accepts the restricted aggregate only, never raw snapshots.
_SUMMARY_LABELS = (
    ("changed", "Changed recorded state"),
    ("unchanged", "Unchanged recorded state"),
    ("old_only", "Old only"),
    ("new_only", "New only"),
    ("withheld", "Comparison withheld"),
)
_SUMMARY_STATES = {
    "COMPARABLE": "At least one recorded-state pair is comparable; other rows may be withheld.",
    "NOT_COMPARABLE": "Both status maps are available, but no recorded-state pair is comparable.",
    "UNAVAILABLE": "One or both status maps are unavailable; counts are not established.",
}


_SUMMARY_TITLE = "Coverage-only comparison summary"
_SUMMARY_PRESENCE_NOTE = ("Old only and new only mean absence from one selected snapshot, not an execution outcome. "
                          "Not established is not zero.")
_SUMMARY_DISCLAIMER = ("This is not a findings report, assurance assessment or sharing approval. "
                       "Counts may themselves be sensitive. No execution is authenticated here.")


def _summary_counts(aggregate: dict[str, Any]) -> tuple[str, dict[str, int | None]]:
    """One closed-schema validation; preserve integer zero and null counts."""
    if (type(aggregate) is not dict
            or set(aggregate) != {"schema_version", "comparison_state", "scope_limitation", "counts"}
            or aggregate["schema_version"] != "1"
            or aggregate["scope_limitation"] != _AGGREGATE_SCOPE):
        raise ValueError("unsupported coverage aggregate")
    state, counts = aggregate["comparison_state"], aggregate["counts"]
    if (type(state) is not str or state not in _SUMMARY_STATES
            or type(counts) is not dict or set(counts) != {key for key, _ in _SUMMARY_LABELS}
            or any(value is not None and (type(value) is not int or not 0 <= value <= _AGGREGATE_MAX_ROWS)
                   for value in counts.values())
            or sum(value for value in counts.values() if value is not None) > _AGGREGATE_MAX_ROWS):
        raise ValueError("invalid coverage aggregate")
    if state == "UNAVAILABLE":
        consistent = all(value is None for value in counts.values())
    elif state == "NOT_COMPARABLE":
        consistent = (counts["changed"] is None and counts["unchanged"] is None
                      and all(counts[key] is not None for key in ("old_only", "new_only", "withheld")))
    else:
        consistent = (all(value is not None for value in counts.values())
                      and counts["changed"] + counts["unchanged"] > 0)
    if not consistent:
        raise ValueError("inconsistent coverage aggregate")
    return state, counts


def _count_text(value: int | None) -> str:
    return "Not established" if value is None else str(value)


def _summary_values(aggregate: dict[str, Any]) -> tuple[str, tuple[tuple[str, str], ...]]:
    state, counts = _summary_counts(aggregate)
    return state, tuple((label, _count_text(counts[key])) for key, label in _SUMMARY_LABELS)


def coverage_summary_text(aggregate: dict[str, Any]) -> str:
    """Restricted terminal view; no raw metadata or path strings."""
    state, values = _summary_values(aggregate)
    return "\n".join((_SUMMARY_TITLE, "Aggregate schema version: 1",
                       f"Comparison state: {state}", _SUMMARY_STATES[state], "",
                       *(f"{label}: {value}" for label, value in values), "",
                       _SUMMARY_PRESENCE_NOTE, _AGGREGATE_SCOPE, _SUMMARY_DISCLAIMER)) + "\n"


def coverage_summary_html(aggregate: dict[str, Any]) -> str:
    """Fixed vocabulary and bounded numeric projection of aggregate schema v1."""
    state, values = _summary_values(aggregate)
    rows = "".join(f'<tr><th scope="row">{label}</th><td>{value}</td></tr>' for label, value in values)
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<title>{_SUMMARY_TITLE}</title>'
        '<style>body{font:1rem/1.6 system-ui,sans-serif;color:#202124;background:#fff;margin:0;padding:1.5rem}'
        'main{max-width:42rem;margin:auto}h1{font-size:1.7rem;line-height:1.3}table{border-collapse:collapse;width:100%}'
        'th,td{text-align:left;padding:.65rem;border-bottom:1px solid #b6b6b6}thead th{background:#eee}'
        'td{font-variant-numeric:tabular-nums}caption{text-align:left;font-weight:bold;margin-bottom:.5rem}'
        f'</style></head><body><main><h1>{_SUMMARY_TITLE}</h1>'
        '<p>Aggregate schema version: 1</p>'
        f'<h2>Comparison state: {state}</h2><p>{_SUMMARY_STATES[state]}</p>'
        '<table><caption>Recorded-state comparison counts</caption><thead><tr>'
        '<th scope="col">Group</th><th scope="col">Count</th></tr></thead><tbody>'
        + rows + '</tbody></table>'
        f'<p>{_SUMMARY_PRESENCE_NOTE}</p>'
        f'<p>{_AGGREGATE_SCOPE}</p>'
        f'<p>{_SUMMARY_DISCLAIMER}</p>'
        '</main></body></html>\n'
    )


_PAIR_TITLE = "Restricted aggregate count comparison"
_PAIR_SELECTION = "Aggregate schema version: 1. First and second are selected summaries, not authenticated times or sources."
_PAIR_LIMITATION = ("Aggregate summaries contain no row identities or population equivalence evidence. "
                    "A count difference is not a per-item transition; zero difference is not proof of the same items. "
                    "COMPARABLE describes each internal comparison, not comparability between these summaries.")
_PAIR_POPULATION = "Population equivalence and per-item transitions cannot be established from these counts."


_PAIR_ROW_SELECTIONS = {
    "changed": "Established nonzero arithmetic difference.",
    "missing": "Nonzero old-only/new-only presence count, or counts unavailable in a selected summary.",
    "not-comparable": "Nonzero withheld count, or arithmetic withheld by a NOT_COMPARABLE summary.",
}


@dataclass(frozen=True)
class _AggregatePairRow:
    key: str
    label: str
    before: int | None
    after: int | None
    delta: int | None

    def values(self) -> tuple[str, str, str, str]:
        return (self.label, _count_text(self.before), _count_text(self.after),
                f"{self.delta:+d}" if self.delta else _count_text(self.delta))

    def matches(self, selection: str, states: tuple[str, str]) -> bool:
        if selection == "changed":
            return self.delta is not None and self.delta != 0
        if selection == "missing":
            return ("UNAVAILABLE" in states or
                    (self.key in {"old_only", "new_only"} and any(
                        value is not None and value > 0 for value in (self.before, self.after))))
        if selection == "not-comparable":
            return ("NOT_COMPARABLE" in states or
                    (self.key == "withheld" and any(
                        value is not None and value > 0 for value in (self.before, self.after))))
        raise ValueError("unsupported row selection")


def _summary_pair_rows(first: dict[str, Any], second: dict[str, Any]) -> tuple[
    str, str, str, tuple[_AggregatePairRow, ...]
]:
    """One validated, typed count comparison for all recipient presentations."""
    left_state, left = _summary_counts(first)
    right_state, right = _summary_counts(second)
    differences = left_state == right_state == "COMPARABLE"
    rows = tuple(_AggregatePairRow(key, label, left[key], right[key],
                                   right[key] - left[key] if differences else None)
                 for key, label in _SUMMARY_LABELS)
    note = (
        "Both summaries are COMPARABLE internally. Differences are arithmetic only (second minus first)."
        if differences else
        "Count differences are withheld because at least one summary is UNAVAILABLE or NOT_COMPARABLE."
    )
    return left_state, right_state, note, rows


def _summary_pair_values(first: dict[str, Any], second: dict[str, Any]) -> tuple[
    str, str, str, tuple[tuple[str, str, str, str], ...]
]:
    """Keep the existing fixed display projection for HTML and teaching views."""
    left_state, right_state, note, rows = _summary_pair_rows(first, second)
    return left_state, right_state, note, tuple(row.values() for row in rows)


def coverage_summary_pair_text(first: dict[str, Any], second: dict[str, Any], *,
                               selections: tuple[str, ...] = ()) -> str:
    """Copyable ASCII-only summary; optional triage of count groups, not items."""
    left_state, right_state, note, rows = _summary_pair_rows(first, second)
    selection_note = ()
    if selections:
        if (len(set(selections)) != len(selections)
                or any(selection not in _PAIR_ROW_SELECTIONS for selection in selections)):
            raise ValueError("unsupported or repeated row selection")
        # Stable order, OR semantics, and no duplicate rows for overlapping facts.
        chosen = tuple(selection for selection in _PAIR_ROW_SELECTIONS if selection in selections)
        total = len(rows)
        selected = tuple(row for row in rows if any(
            row.matches(selection, (left_state, right_state)) for selection in chosen))
        selection_note = (
            f"Selected count groups: {', '.join(chosen)} (showing {len(selected)} of {total}; any selection may match).",
            *(_PAIR_ROW_SELECTIONS[selection] for selection in chosen),
            "Hidden groups are not asserted to be zero or unchanged.",
        )
        rows = selected
    return "\n".join((_PAIR_TITLE, _PAIR_SELECTION,
                      f"First comparison state: {left_state}", _SUMMARY_STATES[left_state],
                      f"Second comparison state: {right_state}", _SUMMARY_STATES[right_state],
                      "", note, *selection_note, "Group: First | Second | Difference (second minus first)",
                      *(f"{label}: {before} | {after} | {delta}" for label, before, after, delta in
                        (row.values() for row in rows)),
                      *(("No count groups match the selection.",) if selections and not rows else ()),
                      "", _PAIR_LIMITATION, _SUMMARY_PRESENCE_NOTE, _PAIR_POPULATION,
                      _AGGREGATE_SCOPE, _SUMMARY_DISCLAIMER)) + "\n"


def _pair_table(rows: tuple[_AggregatePairRow, ...]) -> str:
    cells = "".join(f'<tr><th scope="row">{label}</th><td>{before}</td>'
                    f'<td>{after}</td><td>{difference}</td></tr>'
                    for label, before, after, difference in (row.values() for row in rows))
    return (
        '<table><caption>Recorded-state comparison counts in each selected summary</caption><thead><tr>'
        '<th scope="col">Group</th><th scope="col">First</th><th scope="col">Second</th>'
        '<th scope="col">Count difference (second − first)</th></tr></thead><tbody>'
        + cells + '</tbody></table>'
    )


def _pair_triage(rows: tuple[_AggregatePairRow, ...], states: tuple[str, str]) -> tuple[str, str]:
    navigation = ('<nav aria-label="Count group triage"><p>Jump to count groups:</p><ul>'
                  + "".join(f'<li><a href="#triage-{key}">{key}</a></li>' for key in _PAIR_ROW_SELECTIONS)
                  + '</ul></nav><p>0 is an established count or arithmetic difference, not missing evidence. '
                  'Not established means a count is unavailable or a difference is withheld; it is not zero. '
                  'Groups may appear in multiple selections. Hidden groups are not asserted to be zero or unchanged.</p>')
    sections = []
    for key, description in _PAIR_ROW_SELECTIONS.items():
        selected = tuple(row for row in rows if row.matches(key, states))
        sections.append(
            f'<section><h2 id="triage-{key}" tabindex="-1">{key}</h2><p>{description}</p>'
            f'<p>Showing {len(selected)} of {len(rows)} count groups.</p>'
            + (_pair_table(selected) if selected else '<p>No count groups match the selection.</p>')
            + '<p><a href="#counts">Return to count comparison</a></p></section>'
        )
    return navigation, "".join(sections)


_PAIR_STYLE = (
    '<style>body{font:1rem/1.6 system-ui,sans-serif;color:#202124;background:#fff;margin:0;padding:1rem}'
    'main{max-width:52rem;margin:auto}h1{font-size:1.7rem;line-height:1.3}h2{font-size:1.25rem}'
    'a{color:#164d83}a:focus-visible,summary:focus-visible,[tabindex]:focus{outline:3px solid #164d83;outline-offset:3px}'
    'table{border-collapse:collapse;width:100%;table-layout:fixed}th,td{text-align:left;padding:.5rem;'
    'border-bottom:1px solid #b6b6b6;overflow-wrap:anywhere;vertical-align:top}thead th{background:#eee}'
    'td{font-variant-numeric:tabular-nums}caption{text-align:left;font-weight:bold;margin-bottom:.5rem}'
    '@media(max-width:480px){body{padding:.65rem}th,td{padding:.3rem;font-size:.9rem}}'
)


def coverage_summary_pair_html(first: dict[str, Any], second: dict[str, Any], *, triage: bool = False) -> str:
    """Compare two restricted v1 count displays, never their underlying rows."""
    left_state, right_state, note, rows = _summary_pair_rows(first, second)
    navigation, sections = _pair_triage(rows, (left_state, right_state)) if triage else ("", "")
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">"""
        f'<title>{_PAIR_TITLE}</title>'
        + _PAIR_STYLE +
        '</style></head><body><main><a href="#counts">Skip to count comparison</a>'
        f'<h1 id="top" tabindex="-1">{_PAIR_TITLE}</h1>'
        f'<p>{_PAIR_SELECTION}</p>'
        f'<h2>First comparison state: {left_state}</h2><p>{_SUMMARY_STATES[left_state]}</p>'
        f'<h2>Second comparison state: {right_state}</h2><p>{_SUMMARY_STATES[right_state]}</p>'
        '<h2 id="counts" tabindex="-1">Side-by-side counts</h2>'
        f'<p>{note}</p>'
        + navigation + _pair_table(rows) + sections +
        '<details><summary>What these differences do not establish</summary>'
        f'<p>{_PAIR_LIMITATION}</p>'
        f'<p>{_SUMMARY_PRESENCE_NOTE}</p></details>'
        f'<p>{_PAIR_POPULATION}</p>'
        f'<p>{_AGGREGATE_SCOPE}</p><p>{_SUMMARY_DISCLAIMER}</p>'
        '<p><a href="#top">Return to beginning</a></p></main></body></html>\n'
    )


_THREE_PRINT_STYLE = (
    '.print-limitations{display:none}.judgment-lines{border-bottom:1px solid #555;height:1.6rem;margin:0}'
    '@page{margin:14mm}'
    '@media print{body{font:10pt/1.35 system-ui,sans-serif;color:#000;background:#fff;padding:0;margin:0}'
    'main{max-width:none}h1{font-size:16pt}h2{font-size:13pt}h3{font-size:11pt}'
    'p{margin:.4em 0}h2,h3{margin:.65em 0 .25em}nav,main>a,section>a,section p:has(>a),main>p:has(>a),'
    'main>details,.screen-limitations{display:none}'
    'thead{display:table-header-group}tr{break-inside:avoid}th,td{padding:.25rem;border-bottom:1px solid #777}'
    'thead th{background:#fff}caption{margin-bottom:.2rem}'
    'section[aria-labelledby="pair-2"]{break-before:page}'
    '.judgment{break-inside:avoid}.judgment-lines{height:8mm}'
    '.print-limitations{display:block;font-size:9pt;break-inside:avoid}}'
)


def coverage_summary_three_html(first: dict[str, Any], second: dict[str, Any], third: dict[str, Any]) -> str:
    """One static review of two independently validated adjacent count pairs."""
    pairs = (_summary_pair_rows(first, second), _summary_pair_rows(second, third))
    sections = []
    for index, (left, right, note, rows) in enumerate(pairs, 1):
        # Describe the existing typed result, not a new comparison decision.
        if all(row.delta is not None for row in rows):
            takeaway = ("Arithmetic differences are available because both summaries contain internally comparable counts. "
                        "They describe counts only, not changes to individual items.")
        else:
            reasons = []
            if "UNAVAILABLE" in (left, right):
                reasons.append("at least one summary lacks established counts")
            if "NOT_COMPARABLE" in (left, right):
                reasons.append("at least one summary has no internally comparable recorded-state pairs")
            takeaway = ("Differences are withheld because " + " and ".join(reasons) +
                        ". A withheld difference is not zero and does not establish individual changes.")
        sections.append(
            f'<section aria-labelledby="pair-{index}"><h2 id="pair-{index}" tabindex="-1">'
            f'Snapshot {index} to snapshot {index + 1}</h2>'
            f'<p><strong>Takeaway:</strong> {takeaway}</p>'
            f'<h3>First comparison state: {left}</h3><p>{_SUMMARY_STATES[left]}</p>'
            f'<h3>Second comparison state: {right}</h3><p>{_SUMMARY_STATES[right]}</p>'
            f'<p>{note}</p>' + _pair_table(rows) +
            '<div class="judgment"><h3>Your judgment (write on the printed sheet)</h3>'
            '<p>What is established, what is withheld, and what cannot be inferred?</p>'
            + '<p class="judgment-lines" aria-hidden="true"></p>' * 3 +
            '</div><div class="print-limitations"><h3>Interpretation limits</h3>'
            f'<p>{_PAIR_LIMITATION}</p><p>{_SUMMARY_PRESENCE_NOTE}</p>'
            f'<p>{_PAIR_POPULATION}</p><p>{_AGGREGATE_SCOPE}</p><p>{_SUMMARY_DISCLAIMER}</p>'
            '<p>Selection order is not authenticated chronology. Do not combine differences.</p></div>'
            '<p><a href="#top">Return to beginning</a></p></section>'
        )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">"""
        '<title>Ordered aggregate review</title>' + _PAIR_STYLE + _THREE_PRINT_STYLE +
        '</style></head><body><main><a href="#pair-1">Skip to first comparison</a>'
        '<h1 id="top" tabindex="-1">Ordered aggregate review: adjacent comparisons only</h1>'
        '<p>Selection order is not authenticated chronology. Do not combine differences.</p>'
        f'<p>{_PAIR_SELECTION}</p>'
        '<nav aria-label="Adjacent comparisons"><ul><li><a href="#pair-1">Snapshot 1 to snapshot 2</a></li>'
        '<li><a href="#pair-2">Snapshot 2 to snapshot 3</a></li></ul></nav>'
        + "".join(sections) +
        '<details><summary>What these differences do not establish</summary>'
        f'<p>{_PAIR_LIMITATION}</p><p>{_SUMMARY_PRESENCE_NOTE}</p></details>'
        f'<div class="screen-limitations"><p>{_PAIR_POPULATION}</p><p>{_AGGREGATE_SCOPE}</p><p>{_SUMMARY_DISCLAIMER}</p></div>'
        '<p><a href="#top">Return to beginning</a></p></main></body></html>\n'
    )


def comparison_panel(old_report: dict[str, Any], new_report: dict[str, Any], *,
                     status_display: StatusDisplay, coverage_labels: frozenset[str]) -> str:
    """Build a section in the existing standalone document; no state mutation."""
    result = _compare(old_report, new_report, status_display=status_display)
    rows: dict[str, list[str]] = {group: [] for group, _ in _GROUPS}
    for row in result.rows:
        rows[row.group].append(
            f'<tr><th scope="row">{html.escape(row.key)}</th><td>{html.escape(row.old_state)}</td>'
            f'<td>{html.escape(row.new_state)}</td><td>{html.escape(row.reason)}</td></tr>'
        )
    counts = result.counts()
    changed, unchanged = counts["changed"], counts["unchanged"]
    paired = changed + unchanged
    transition_summary = (
        f'<p id="comparison-count">Comparable pairs: {paired} · Changed: {changed} · Unchanged: {unchanged}</p>'
        if paired else '<p id="comparison-count">No comparable recorded state pairs. Transition counts withheld.</p>'
    )
    links = ''.join(f'<a class="section-return" href="#compare-{group}">{label} ({counts[group]})</a>'
                    for group, label in _GROUPS)
    sections = []
    for group, label in _GROUPS:
        table = ('<table><thead><tr><th scope="col">Check key</th><th scope="col">Old recorded state</th>'
                 '<th scope="col">New recorded state</th><th scope="col">Comparison basis / limitation</th></tr></thead>'
                 '<tbody>' + ''.join(rows[group]) + '</tbody></table>') if rows[group] else '<p>No rows in this group.</p>'
        sections.append(f'<section aria-labelledby="compare-{group}"><h3 id="compare-{group}" tabindex="-1">'
                        f'{label} ({counts[group]})</h3>{table}'
                        '<a class="section-return" href="#coverage-comparison">Back to comparison overview</a></section>')
    def population(value: int | None) -> str:
        return "status map unavailable" if value is None else f"{value} recorded check rows"
    return (
        '<section class="evidence comparison" aria-labelledby="coverage-comparison">'
        '<h2 id="coverage-comparison" tabindex="-1">Coverage snapshot comparison</h2>'
        f'<p>Old snapshot: {_coverage(old_report, coverage_labels)} · {population(result.old_population)}</p>'
        f'<p>New snapshot: {_coverage(new_report, coverage_labels)} · {population(result.new_population)}</p>'
        '<p class="note">Coverage labels are displayed separately, not compared as scores. Only the same exact check key '
        'with matching canonical dependency and input digest, no ambiguous aliases and no explicit recorded context disagreement can be paired. '
        'This establishes matching recorded input identity only, not authenticated execution or equivalent tool configuration. '
        'Legacy or unknown scopes are withheld. NOT_RECORDED is absence from a snapshot, not a skipped or clean check.</p>'
        + transition_summary +
        f'<p>Unpaired or withheld rows (not transitions): old only {counts["old-only"]} · new only {counts["new-only"]} · '
        f'withheld {counts["withheld"]}</p>'
        '<p class="note">No finding, score, assurance or gate conclusion. The existing report and limited handoff below '
        'describe the new snapshot only; they do not merge comparison results. Full HTML may contain sensitive metadata.</p>'
        f'<nav aria-label="Comparison groups">{links}</nav>' + ''.join(sections) +
        '<p><a class="section-return" href="#report-overview">Go to new report overview</a></p></section>'
    )
