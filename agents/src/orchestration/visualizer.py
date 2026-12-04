"""
visualizer.py — Hotspot attribution visualization (Phase A, A.9).

Renders a self-contained HTML report that puts the audit's evidence in front of
a human: the contract source on the left with vulnerable lines highlighted, and
a per-class verdict panel on the right showing verdict, confidence, and the
metric-attribution breakdown (ML / Slither / RAG). ML hotspots (function-level
GNN attention) drive the line highlighting.

Dependency-light: pure Python string building with inlined CSS and
inline vanilla-JS navigation and hotspot handlers. No D3/Graphviz/Jinja — so it renders in any
browser, needs no build step, and supports offline markup and browser tests. Canonical status validation uses the existing AGENTS
execution schema when available; without it, structured status is unverified.

The `visualizer` node calls `generate_hotspot_html(state)` and both stores the
string in state["hotspot_visualization"] and writes it to
data/reports/{address}_hotspot.html.
"""

from __future__ import annotations

import base64
import html
import hashlib
from collections import Counter
from typing import Any

_VERDICT_COLORS = {
    "CONFIRMED": "#c0392b",
    "LIKELY":    "#e67e22",
    "DISPUTED":  "#f1c40f",
    "WATCH":     "#7f8c8d",
    "SAFE":      "#27ae60",  # historical report only
    "INCONCLUSIVE": "#7f8c8d",
    "NO_FINDINGS_IN_SCREEN_SCOPE": "#7f8c8d",
}

_CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#1e1e1e;color:#ddd}
header{background:#111;padding:14px 20px;border-bottom:2px solid #333}
header h1{margin:0;font-size:18px;color:#fff}
header .meta{font-size:12px;color:#888;margin-top:4px}
.wrap{display:flex;gap:0;height:calc(100vh - 60px)}
.code{flex:1;overflow:auto;background:#1e1e1e;border-right:1px solid #333}
.panel{width:380px;overflow:auto;background:#252526;padding:12px;scroll-padding-top:76px}
.panel [id]{scroll-margin-top:76px}
.report-nav{position:sticky;top:0;z-index:2;background:#252526;padding:8px 0;border-bottom:1px solid #555;display:flex;flex-wrap:wrap;gap:8px;margin-bottom:12px}
.report-nav a,.row-return,.section-return,.handoff-save{color:#a9d2ff;text-decoration:underline;font-size:12px}
.panel :focus-visible{outline:2px solid #a9d2ff;outline-offset:3px}
.panel tr:focus{outline:2px solid #a9d2ff;outline-offset:-2px}
.filter-controls{margin:8px 0}.filter-controls label{display:block;font-weight:600}
.filter-controls select{max-width:100%;width:100%;margin:4px 0 8px}
.filter-controls button,.filter-controls select{font:inherit;color:#eee;background:#333;border:1px solid #999;border-radius:4px;padding:5px}
.filter-controls button{margin-right:5px}.filter-controls button:disabled{opacity:.6}
.handoff-preview{display:block;width:100%;box-sizing:border-box;resize:vertical;min-height:180px;background:#1e1e1e;color:#eee;border:1px solid #999;border-radius:4px;padding:8px;font:12px/1.5 monospace}
.handoff-save{display:inline-block;margin:8px 0}
.evidence [hidden]{display:none!important}.row-return{display:inline-block;margin-top:3px}
@media(max-width:700px){.wrap{display:block;height:auto}.code{max-height:35vh}.panel{width:auto;overflow:visible}.report-nav{top:0}}
pre{margin:0;font-family:SFMono-Regular,Consolas,monospace;font-size:12.5px;line-height:1.5}
.ln{display:block;padding:0 12px;white-space:pre-wrap}
.ln .num{display:inline-block;width:38px;color:#555;user-select:none;text-align:right;margin-right:12px}
.hot{background:rgba(192,57,43,.22);border-left:3px solid #c0392b}
.card{background:#2d2d30;border-radius:6px;padding:10px 12px;margin-bottom:10px;border-left:4px solid #444}
.card h3{margin:0 0 6px;font-size:14px}
.badge{display:inline-block;padding:1px 8px;border-radius:10px;font-size:11px;color:#fff;font-weight:600}
.bar{height:8px;border-radius:4px;background:#444;overflow:hidden;display:flex;margin:6px 0}
.bar span{display:block;height:100%}
.bml{background:#3498db}.bsl{background:#9b59b6}.brag{background:#1abc9c}
.legend{font-size:11px;color:#aaa;margin-top:4px}
.conf{font-size:12px;color:#bbb;margin-top:4px}
.empty{color:#aaa;font-style:italic;padding:12px}
.evidence{background:#2d2d30;border-radius:6px;padding:12px;margin-bottom:12px;font-size:12px;line-height:1.5}
.evidence h2{font-size:15px;margin:0 0 6px}.evidence h3{font-size:13px;margin:10px 0 4px}
.evidence p{margin:4px 0}.evidence ul{padding-left:18px;margin:4px 0;overflow-wrap:anywhere}
.evidence table{width:100%;border-collapse:collapse;table-layout:fixed;margin:8px 0}
.evidence th,.evidence td{text-align:left;vertical-align:top;padding:6px 4px;border-bottom:1px solid #444;overflow-wrap:anywhere}
.evidence th:first-child{width:34%}.evidence small{display:block;color:#bbb}.evidence .note{color:#bbb}
"""

_JS = """
<script>
document.querySelectorAll('.card[data-fn]').forEach(function(c){
  c.style.cursor='pointer';
  c.addEventListener('click',function(){
    var fn=c.getAttribute('data-fn');
    document.querySelectorAll('.ln').forEach(function(l){l.classList.remove('hot')});
    document.querySelectorAll('.ln[data-fn="'+fn+'"]').forEach(function(l){
      l.classList.add('hot'); l.scrollIntoView({block:'center',behavior:'smooth'});
    });
  });
});
(function(){
  var controls=document.getElementById('check-controls');
  var filter=document.getElementById('check-filter');
  var clear=document.getElementById('check-clear');
  var first=document.getElementById('check-first');
  var count=document.getElementById('check-count');
  var empty=document.getElementById('check-empty');
  var rows=Array.from(document.querySelectorAll('#check-rows > tr'));
  if(!controls || !filter || !clear || !first || !count || !empty) return;
  function update(){
    var value=filter.value;
    var visible=rows.filter(function(row){
      var match=value==='all' || (value==='review' && row.dataset.review==='yes') ||
        (value==='observed' && row.dataset.observed==='yes') || value==='state:'+row.dataset.state;
      row.hidden=!match;
      return match;
    });
    count.textContent='Showing '+visible.length+' of '+rows.length+' check rows.';
    empty.hidden=visible.length!==0;
    first.disabled=visible.length===0;
    return visible;
  }
  filter.addEventListener('change',update);
  clear.addEventListener('click',function(){filter.value='all';update();filter.focus();});
  first.addEventListener('click',function(){
    var row=rows.find(function(row){return !row.hidden;});
    if(row){row.focus();row.scrollIntoView({block:'nearest'});}
  });
  // Native links still navigate when JS is disabled. Enhance focus for all
  // known section targets; no selectors or IDs from untrusted report strings.
  document.querySelectorAll('.report-nav a,.row-return,.section-return').forEach(function(link){
    link.addEventListener('click',function(){
      var target=document.getElementById(link.hash.slice(1));
      if(target) target.focus({preventScroll:true});
    });
  });
  filter.value='all';update();controls.hidden=false;
})();
</script>
"""


def _line_to_fn(hotspots: list[dict[str, Any]]) -> dict[int, str]:
    """Map each source line number to the function name of the hotspot on it."""
    mapping: dict[int, str] = {}
    for hs in hotspots:
        fn = hs.get("fn_name", "?")
        for ln in hs.get("lines", []) or []:
            try:
                mapping[int(ln)] = fn
            except (TypeError, ValueError):
                continue
    return mapping


# Known report/screen references, not an asserted execution plan. Other recorded
# entries are rendered too; absence from the report never implies a skip.
_CORE_STATUS_KEYS = ("ml", "slither", "aderyn", "audit_registry")
_LEGACY_NONCOMPLETION = {
    "not_started": "NOT_RUN",
    "not_run": "NOT_RUN",
    "screen_skipped_static_profile": "SKIPPED_POLICY",
    "skipped_static_profile": "SKIPPED_POLICY",
    "not_installed": "UNAVAILABLE",
    "binary_not_found": "UNAVAILABLE",
    "empty_contract_code": "UNAVAILABLE",
    "inspector_error": "UNAVAILABLE",
    "mock_or_unknown_backend": "UNAVAILABLE",
    "invalid_response": "UNAVAILABLE",
    "slither_error": "FAILED",
    "run_error": "FAILED",
    "error": "FAILED",
    "write_failure": "FAILED",
}


def _status_display(entry: Any) -> tuple[str, str]:
    """Describe recorded metadata, without authenticating an execution payload."""
    if not isinstance(entry, dict):
        return "UNKNOWN", "Malformed status entry"
    reason = entry.get("reason_code") or entry.get("reason")
    reason_text = reason if isinstance(reason, str) else "No reason recorded"
    # The static-profile skip marker predates the strict dependency schema.
    legacy_skip = (entry.get("status") == "SKIPPED_POLICY"
                   and entry.get("reason") == "skipped_static_profile"
                   and entry.get("attempted") is False and entry.get("ran") is False
                   and not any(k in entry for k in ("schema_version", "provenance", "input_digest", "output_digest")))
    if legacy_skip:
        return "SKIPPED_POLICY", reason_text
    if any(k in entry for k in ("status", "schema_version", "provenance", "input_digest", "output_digest")):
        try:
            from src.contracts.execution import parse_status
        except ImportError:
            return "UNKNOWN", "Canonical status validator unavailable; recorded status not qualified"
        try:
            parsed = parse_status(entry)
        except (TypeError, ValueError):
            return "UNKNOWN", "Malformed or contradictory canonical status"
        state = parsed.status.value
        detail = parsed.reason_code
        if state == "CLEAN":
            detail += " · Recorded clean for this check only"
        return state, detail
    ran = entry.get("ran")
    known_reason = _LEGACY_NONCOMPLETION.get(reason) if isinstance(reason, str) else None
    if ran is True:
        if known_reason or entry.get("attempted") is False:
            return "UNKNOWN", "Contradictory legacy completion metadata"
        count = entry.get("n_findings")
        if type(count) is int and count >= 0:
            return "COMPLETED", f"{count} recorded findings (reported count, not safety assurance)"
        return "COMPLETED", "Finding count not established"
    if ran is False:
        if known_reason in {"SKIPPED_POLICY", "NOT_RUN"} and entry.get("attempted") is True:
            return "UNKNOWN", "Contradictory legacy noncompletion metadata"
        if known_reason:
            return known_reason, reason_text
        return "NOT_COMPLETED", reason_text + " · Cause not classified"
    return "UNKNOWN", reason_text + " · Execution not established"


def _scope_display(entry: Any) -> list[str]:
    """Show existing phase receipts separately; do not merge coverage or counts."""
    if not isinstance(entry, dict):
        return []
    parts = []
    for key, label in (("screen_scope", "Screen"), ("deep_scope", "Deep")):
        if key not in entry:
            continue
        scope = entry[key]
        if not isinstance(scope, dict):
            parts.append(f"{label} scope: unknown")
            continue
        completed = scope.get("completed")
        state = "completed" if completed is True else "not completed" if completed is False else "unknown"
        fields = [f"{label} scope: {state}"]
        if scope.get("selection") in ("explicit", "all_registered"):
            fields.append(scope["selection"])
        for field, name in (("requested_detectors", "requested"), ("registered_detectors", "registered"),
                            ("missing_requested_detectors", "missing requested")):
            value = scope.get(field)
            if isinstance(value, list) and all(isinstance(item, str) for item in value):
                fields.append(f"{len(value)} {name}")
        if isinstance(scope.get("reason"), str):
            fields.append(scope["reason"])
        parts.append(" · ".join(fields))
    return parts


_OBSERVED_STATES = frozenset({"CLEAN", "SUCCEEDED", "COMPLETED"})
_FILTER_STATES = ("CLEAN", "SUCCEEDED", "COMPLETED", "DEGRADED", "MOCK", "FAILED",
                  "UNAVAILABLE", "SKIPPED_POLICY", "NOT_RUN", "NOT_COMPLETED", "MISSING", "UNKNOWN")


def _has_scope_gap(entry: Any) -> bool:
    """Reading aid for explicitly present incomplete or unrecognized scope metadata."""
    if not isinstance(entry, dict):
        return False
    for key in ("screen_scope", "deep_scope"):
        if key not in entry:
            continue
        scope = entry[key]
        if not isinstance(scope, dict) or scope.get("completed") is not True:
            return True
        missing = scope.get("missing_requested_detectors")
        if not isinstance(missing, list) or missing:
            return True
    return False


def _check_controls(counts: Counter[str], observed: int, review: int) -> str:
    total = sum(counts.values())
    options = [("all", f"All checks ({total})"), ("review", f"Needs review ({review})"),
               ("observed", f"Recorded completion ({observed})")]
    options += [("state:" + label, f"{label} ({counts[label]})") for label in _FILTER_STATES]
    option_html = "".join(f'<option value="{value}">{html.escape(label)}</option>' for value, label in options)
    return (
        '<div id="check-controls" class="filter-controls" hidden>'
        '<label for="check-filter">Filter check rows</label>'
        f'<select id="check-filter">{option_html}</select>'
        '<button type="button" id="check-clear">Clear filter</button>'
        '<button type="button" id="check-first">First matching check</button>'
        f'<p id="check-count" role="status" aria-live="polite" aria-atomic="true">Showing {total} of {total} check rows.</p>'
        '</div><noscript><p>Filters require JavaScript. All check rows and section links remain available.</p></noscript>'
        '<p id="check-empty" hidden>No check rows match this filter. Clear filter to show all checks.</p>'
        '<p class="note">Needs review includes non-completion states and recorded scope gaps, '
        'including incomplete or unrecognized phase metadata. Recorded completion can overlap with needs review. '
        'These are navigation groups, not evidence eligibility or overall coverage decisions.</p>'
    )


_HANDOFF_COVERAGE = {
    "INCOMPLETE": "The recorded assessment reports incomplete coverage.",
    "SCREEN_SCOPE_COMPLETED": "The recorded assessment reports completion of the screen scope only.",
    "UNKNOWN": "Coverage is not established by a recognized recorded assessment label.",
}
_HANDOFF_LIMITS = (
    "Recorded completion is a row status, not complete coverage or safety assurance.",
    "Needs review and recorded completion may overlap; row counts are not a planned check roster.",
    "Recorded metadata is not independently authenticated here.",
    "This limited summary is not permission to share.",
)


def _handoff_text(coverage: str, counts: Counter[str], observed: int, review: int,
                  *, expected_rows: int, population_known: bool) -> tuple[str, bool]:
    """Project only fixed labels and reconciled counts from the existing view."""
    title = "SENTINEL limited coverage handoff"
    withheld = (title + "\nSummary: WITHHELD\n"
                "A reliable check-row population is not established.\n"
                "No aggregate counts provided.\n" + "\n".join(_HANDOFF_LIMITS) + "\n", False)
    if not population_known or any(label not in _FILTER_STATES or type(n) is not int or n < 0
                                   for label, n in counts.items()):
        return withheld
    total = sum(counts.values())
    if (total <= 0 or total != expected_rows or type(observed) is not int or type(review) is not int
            or observed != sum(counts[label] for label in _OBSERVED_STATES)
            or not total - observed <= review <= total):
        return withheld
    # Do not echo arbitrary assessment strings, even if they look like labels.
    label = coverage if coverage in _HANDOFF_COVERAGE else "UNKNOWN"
    lines = [title, "Summary: LIMITED", f"Coverage: {label}", _HANDOFF_COVERAGE[label],
             f"Check rows: {total}", f"Recorded completion rows: {observed}",
             f"Needs review rows: {review}"]
    lines.extend(f"{state}: {counts[state]}" for state in _FILTER_STATES)
    return "\n".join([*lines, *_HANDOFF_LIMITS]) + "\n", True


def _handoff_panel(coverage: str, counts: Counter[str], observed: int, review: int,
                   *, expected_rows: int, population_known: bool) -> str:
    preview, available = _handoff_text(coverage, counts, observed, review,
                                       expected_rows=expected_rows, population_known=population_known)
    # Native local download and manual text selection work even without JS.
    # The URI contains only the exact preview bytes, never report HTML or JSON.
    save = ""
    if available:
        payload = base64.b64encode(preview.encode("utf-8")).decode("ascii")
        save = (f'<a class="handoff-save" download="sentinel-coverage-summary.txt" '
                f'href="data:text/plain;charset=utf-8;base64,{payload}">Save summary text locally</a>')
    return (
        '<section aria-labelledby="coverage-handoff">'
        '<h3 id="coverage-handoff" tabindex="-1">Limited coverage handoff</h3>'
        '<p class="note">Preview only. This contains all displayed check rows, independent of filters. '
        'It excludes check names and detailed report content. Review before copying or saving; '
        'aggregate counts can still be sensitive. This is not permission to share.</p>'
        '<label for="handoff-preview">Summary text (read only)</label>'
        f'<textarea id="handoff-preview" class="handoff-preview" rows="12" readonly '
        f'spellcheck="false">{html.escape(preview)}</textarea>'
        + ('<p class="note">Focus the preview, select all and copy manually, or save only this text.</p>'
           if available else '<p class="note">Summary withheld; local save is not available.</p>')
        + save + '<p><a class="section-return" href="#report-overview">Back to overview</a></p></section>'
    )


def _coverage_panel(report: dict[str, Any]) -> str:
    assessment = report.get("assessment")
    assessment = assessment if isinstance(assessment, dict) else {}
    coverage = assessment.get("coverage")
    coverage = coverage if isinstance(coverage, str) and coverage else "UNKNOWN"
    profile = assessment.get("static_profile")
    profile_html = (f'<p>Recorded static profile: {html.escape(profile)}</p>'
                    if isinstance(profile, str) else "")
    scope_note = assessment.get("scope")
    scope_html = (f'<p class="note">{html.escape(scope_note)}</p>'
                  if isinstance(scope_note, str) else "")
    reasons = assessment.get("coverage_reasons")
    if isinstance(reasons, list) and reasons and all(isinstance(r, str) for r in reasons):
        reasons_html = "<ul>" + "".join(f"<li>{html.escape(r)}</li>" for r in reasons) + "</ul>"
    elif reasons == []:
        reasons_html = "<p>No coverage limitations listed in the assessment.</p>"
    else:
        reasons_html = "<p>Coverage reasons not recorded or unrecognized.</p>"
    statuses = report.get("tool_status")
    malformed = "tool_status" in report and not isinstance(statuses, dict)
    population_known = (isinstance(statuses, dict) and all(isinstance(k, str) for k in statuses)
                        and any(k != "static_profile" for k in statuses))
    statuses = statuses if isinstance(statuses, dict) else {}
    keys = [*_CORE_STATUS_KEYS, *sorted(k for k in statuses if isinstance(k, str)
            and k not in _CORE_STATUS_KEYS and k != "static_profile")]
    counts: Counter[str] = Counter()
    observed = review = 0
    rows = []
    for key in keys:
        entry = statuses.get(key)
        if key not in statuses:
            label, detail = (("UNKNOWN", "Status map malformed") if malformed else
                             ("MISSING", "No status recorded; execution not established"))
        else:
            label, detail = _status_display(entry)
        counts[label] += 1
        is_observed = label in _OBSERVED_STATES
        scope_gap = _has_scope_gap(entry)
        needs_review = not is_observed or scope_gap
        observed += int(is_observed)
        review += int(needs_review)
        # Stable across row order and filtering; no raw metadata in the ID.
        row_id = "check-" + hashlib.sha256(key.encode("utf-8", errors="surrogatepass")).hexdigest()
        scope = "".join(f"<small>{html.escape(item)}</small>" for item in _scope_display(entry))
        gap = "<small>Recorded scope needs review.</small>" if scope_gap else ""
        rows.append(f'<tr id="{row_id}" tabindex="-1" data-state="{html.escape(label)}" '
                    f'data-observed="{"yes" if is_observed else "no"}" data-review="{"yes" if needs_review else "no"}">'
                    f'<td>{html.escape(key)}</td><td><b>{html.escape(label)}</b>'
                    f'<small>{html.escape(detail)}</small>{scope}{gap}'
                    '<a class="row-return" href="#report-overview">Back to overview</a></td></tr>')
    summary = " · ".join(f"{label}: {count}" for label, count in sorted(counts.items()))
    return (
        '<section class="evidence" aria-labelledby="report-overview">'
        '<h2 id="report-overview" tabindex="-1">Evidence availability and coverage</h2>'
        f'<p>Coverage: <b>{html.escape(coverage)}</b>. No safety assurance established.</p>' + profile_html + scope_html +
        '<h3 id="coverage-reasons" tabindex="-1">Recorded coverage reasons</h3>' + reasons_html +
        '<h3 id="check-status" tabindex="-1">Check status</h3>'
        f'<p>{html.escape(summary)}</p>'
        '<p class="note">Counts describe displayed status rows, not coverage of a planned tool roster. '
        'The four core report references are shown for navigation, not as required checks. '
        'Missing is not skipped. Recorded status and counts are not independently authenticated here.</p>'
        + _check_controls(counts, observed, review) +
        '<table aria-labelledby="check-status"><thead><tr><th scope="col">Check</th><th scope="col">Recorded state</th></tr></thead>'
        '<tbody id="check-rows">' + "".join(rows) + '</tbody></table>'
        '<a class="section-return" href="#report-overview">Back to overview</a>'
        '<p class="note">Read from the report snapshot only; no checks are executed by this view.</p>'
        + _handoff_panel(coverage, counts, observed, review, expected_rows=len(keys),
                         population_known=population_known) + '</section>'
    )


def generate_hotspot_html(state: dict[str, Any], *, previous_report: dict[str, Any] | None = None) -> str:
    """
    Build a self-contained HTML hotspot report from audit state.

    Reads: contract_code, contract_address, ml_hotspots, final_report
    (vulnerability_verdicts, confidence_by_class, metric_attribution,
    assessment and tool_status).

    Returns an HTML document string. Never raises on missing fields — absent
    data degrades gracefully to an "(no data)" placeholder.
    """
    code = state.get("contract_code", "") or ""
    hotspots = state.get("ml_hotspots", []) or []
    report = state.get("final_report", {}) or {}
    address = state.get("contract_address") or report.get("contract_address") or "unknown"
    verdicts = report.get("vulnerability_verdicts", []) or []
    confidence = report.get("confidence_by_class", {}) or state.get("confidence_by_class", {}) or {}
    attribution = report.get("metric_attribution", {}) or state.get("metric_attribution", {}) or {}

    line_fn = _line_to_fn(hotspots)

    # ── Code column: number every line, tag hotspot lines + their function ──
    code_lines = code.splitlines() or ["(no source provided)"]
    rows = []
    for i, raw in enumerate(code_lines, start=1):
        fn = line_fn.get(i)
        cls = "ln hot" if fn else "ln"
        fn_attr = f' data-fn="{html.escape(fn)}"' if fn else ""
        rows.append(
            f'<span class="{cls}"{fn_attr}>'
            f'<span class="num">{i}</span>{html.escape(raw)}</span>'
        )
    code_html = f'<pre>{"".join(rows)}</pre>'

    # ── Panel: one card per verdict ──────────────────────────────────────────
    cards = []
    for v in verdicts:
        cls = v.get("vulnerability_class", "?")
        verdict = v.get("verdict", "?")
        color = _VERDICT_COLORS.get(verdict, "#444")
        conf = confidence.get(cls)
        conf_txt = f"{conf:.0%}" if isinstance(conf, (int, float)) else "n/a"
        attr = attribution.get(cls, {})
        ml_pct = attr.get("ml_pct", 0.0)
        sl_pct = attr.get("slither_pct", 0.0)
        rag_pct = attr.get("rag_pct", 0.0)
        # find a function name to make the card clickable → highlights its lines
        fn = next((h.get("fn_name") for h in hotspots if h.get("class") == cls), None)
        fn_attr = f' data-fn="{html.escape(fn)}"' if fn else ""
        cards.append(
            f'<div class="card"{fn_attr} style="border-left-color:{color}">'
            f'<h3>{html.escape(cls)} '
            f'<span class="badge" style="background:{color}">{html.escape(verdict)}</span></h3>'
            f'<div class="conf">Confidence: <b>{conf_txt}</b> · '
            f'{"ML probability unavailable" if v.get("ml_probability_available") is False else "ML probability " + format(v.get("probability", 0.0), ".1%")} · {html.escape(str(v.get("severity", "")))}</div>'
            f'<div class="bar">'
            f'<span class="bml" style="width:{ml_pct}%"></span>'
            f'<span class="bsl" style="width:{sl_pct}%"></span>'
            f'<span class="brag" style="width:{rag_pct}%"></span></div>'
            f'<div class="legend">ML {ml_pct}% · Slither {sl_pct}% · RAG {rag_pct}%</div>'
            f"</div>"
        )
    panel_html = "".join(cards) if cards else (
        '<div class="empty">No flagged vulnerabilities recorded in verdict cards. '
        'Absence of cards is not a clean result.</div>'
    )
    comparison_html = comparison_link = comparison_css = panel_class = ""
    if previous_report is not None:
        from src.orchestration.coverage_comparison import COMPARISON_CSS, comparison_panel
        comparison_html = comparison_panel(previous_report, report, status_display=_status_display,
                                           coverage_labels=frozenset(_HANDOFF_COVERAGE))
        comparison_link = '<a href="#coverage-comparison">Compare</a>'
        comparison_css = COMPARISON_CSS
        panel_class = " compare-panel"
    panel_html = (
        '<nav class="report-nav" aria-label="Report sections">'
        '<a href="#report-overview">Overview</a><a href="#coverage-reasons">Coverage reasons</a>'
        '<a href="#check-status">Checks</a><a href="#report-verdicts">Verdicts</a>'
        '<a href="#coverage-handoff">Handoff</a>' + comparison_link + '</nav>'
        + comparison_html + _coverage_panel(report) +
        '<section aria-labelledby="report-verdicts"><h2 id="report-verdicts" tabindex="-1">Verdict cards</h2>'
        + panel_html + '<a class="section-return" href="#report-overview">Back to overview</a></section>'
    )

    overall = report.get("overall_verdict", "n/a")
    top = report.get("top_vulnerability", "n/a")

    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>SENTINEL Hotspots — {html.escape(address)}</title>"
        f"<style>{_CSS}{comparison_css}</style></head><body>"
        f"<header><h1>SENTINEL Audit Hotspots</h1>"
        f"<div class='meta'>Contract: {html.escape(address)} · "
        f"Overall: <b>{html.escape(str(overall))}</b> · "
        f"Top: {html.escape(str(top))} · "
        f"Click a verdict card to highlight its code.</div></header>"
        f"<div class='wrap'><div class='code'>{code_html}</div>"
        f"<div class='panel{panel_class}'>{panel_html}</div></div>"
        f"{_JS}</body></html>"
    )
