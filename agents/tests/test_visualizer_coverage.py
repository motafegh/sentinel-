"""Offline presentation acceptance with invented text and metadata only."""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.orchestration.visualizer import generate_hotspot_html, _status_display


def canonical(status, *, ran, attempted, provenance="live", **updates):
    return {
        "schema_version": "1", "status": status, "ran": ran,
        "attempted": attempted, "provenance": provenance,
        "reason_code": "fabricated", "detail": "not an actual execution",
        "dependency": "fabricated-check", "input_digest": "a" * 64,
        "output_digest": "b" * 64 if ran else None,
        "duration_ms": 0, "attempt": 1, **updates,
    }


@pytest.mark.parametrize("entry,label", [
    (canonical("CLEAN", ran=True, attempted=True), "CLEAN"),
    (canonical("SUCCEEDED", ran=True, attempted=True), "SUCCEEDED"),
    (canonical("FAILED", ran=False, attempted=True), "FAILED"),
    (canonical("UNAVAILABLE", ran=False, attempted=False), "UNAVAILABLE"),
    (canonical("SKIPPED_POLICY", ran=False, attempted=False, provenance="policy"), "SKIPPED_POLICY"),
    (canonical("MOCK", ran=True, attempted=False, provenance="mock"), "MOCK"),
    (canonical("DEGRADED", ran=True, attempted=True), "DEGRADED"),
    (canonical("CLEAN", ran=False, attempted=True), "UNKNOWN"),
    (canonical("CLEAN", ran=True, attempted=True, output_digest=None), "UNKNOWN"),
    (canonical("CLEAN", ran=True, attempted=True, provenance="mock"), "UNKNOWN"),
    ({"ran": True, "n_findings": 0}, "COMPLETED"),
    ({"ran": True}, "COMPLETED"),
    ({"ran": True, "n_findings": True}, "COMPLETED"),
    ({"ran": False, "reason": "not_started"}, "NOT_RUN"),
    ({"ran": False, "reason": "not_installed"}, "UNAVAILABLE"),
    ({"ran": False, "reason": "binary_not_found"}, "UNAVAILABLE"),
    ({"ran": False, "reason": "slither_error"}, "FAILED"),
    ({"ran": False, "reason": "run_error"}, "FAILED"),
    ({"ran": False, "reason": "screen_skipped_static_profile"}, "SKIPPED_POLICY"),
    ({"ran": False, "attempted": False, "reason": "skipped_static_profile", "status": "SKIPPED_POLICY", "n_findings": 0}, "SKIPPED_POLICY"),
    ({"ran": False, "reason": "unknown_cause"}, "NOT_COMPLETED"),
    ({"ran": True, "reason": "binary_not_found", "n_findings": 0}, "UNKNOWN"),
    ({"ran": False, "attempted": True, "reason": "not_started"}, "UNKNOWN"),
    ({"ran": "true", "n_findings": 0}, "UNKNOWN"),
    (None, "UNKNOWN"),
])
def test_recorded_states(entry, label):
    assert _status_display(entry)[0] == label


def test_report_snapshot_breakdown_and_scope():
    report = {
        "contract_address": "fabricated-example", "overall_verdict": "INCONCLUSIVE",
        "assessment": {"coverage": "INCOMPLETE", "coverage_reasons": ["reason <one>", "reason two"], "scope": "Fabricated scope only"},
        "tool_status": {
            "slither": {"ran": True, "n_findings": 0, "screen_scope": {"completed": True, "selection": "explicit", "requested_detectors": ["one", "two"], "registered_detectors": ["one"], "missing_requested_detectors": ["two"]}, "deep_scope": {"completed": False, "reason": "not_started"}},
            "aderyn": {"ran": False, "reason": "binary_not_found"},
            "audit_registry": canonical("CLEAN", ran=True, attempted=True),
            "sample_skipped": canonical("SKIPPED_POLICY", ran=False, attempted=False, provenance="policy"),
            "sample_failed": {"ran": False, "reason": "run_error"},
            "sample_not_run": {"ran": False, "reason": "not_started"},
            "static_profile": {"profile": "example"},
            "<sample>": {"ran": False, "reason": "<reason>"},
        },
    }
    state = {"final_report": report, "tool_status": {"ml": canonical("CLEAN", ran=True, attempted=True)}, "contract_code": "ordinary text"}
    before = copy.deepcopy(state)
    rendered = generate_hotspot_html(state)
    assert state == before
    assert "Evidence availability and coverage" in rendered
    assert "Coverage: <b>INCOMPLETE</b>" in rendered
    assert "reason &lt;one&gt;" in rendered and "reason two" in rendered
    assert "Fabricated scope only" in rendered
    assert "<td>ml</td><td><b>MISSING</b>" in rendered
    assert "<td>slither</td><td><b>COMPLETED</b>" in rendered
    assert "0 recorded findings" in rendered
    assert "Screen scope: completed · explicit · 2 requested · 1 registered · 1 missing requested" in rendered
    assert "Deep scope: not completed · not_started" in rendered
    assert "<td>audit_registry</td><td><b>CLEAN</b>" in rendered
    assert "Recorded clean for this check only" in rendered
    assert "<td>aderyn</td><td><b>UNAVAILABLE</b>" in rendered
    assert "<td>sample_skipped</td><td><b>SKIPPED_POLICY</b>" in rendered
    assert "<td>sample_failed</td><td><b>FAILED</b>" in rendered
    assert "<td>sample_not_run</td><td><b>NOT_RUN</b>" in rendered
    assert "&lt;sample&gt;" in rendered and "&lt;reason&gt;" in rendered
    assert "<td>static_profile</td>" not in rendered
    assert "No safety assurance established" in rendered
    assert "Absence of cards is not a clean result" in rendered
    assert "fabricated-example" in rendered and "ordinary text" in rendered


def test_legacy_and_malformed_report_are_not_clean():
    for report in ({}, {"assessment": {"coverage_reasons": [None]}, "tool_status": []}):
        result = generate_hotspot_html({"final_report": report})
        assert "Coverage: <b>UNKNOWN</b>" in result
        assert "Coverage reasons not recorded or unrecognized" in result
        assert "<b>CLEAN</b>" not in result
        assert "<b>COMPLETED</b>" not in result
        assert "Absence of cards is not a clean result" in result
    assert _status_display({"ran": True, "n_findings": True})[1] == "Finding count not established"


def test_existing_verdict_presentation_unchanged():
    result = generate_hotspot_html({"contract_code": "harmless text\nsecond line", "ml_hotspots": [{"class": "Sample", "fn_name": "example", "lines": [2]}], "final_report": {"vulnerability_verdicts": [{"vulnerability_class": "Sample", "probability": 0.4, "verdict": "WATCH", "severity": "example"}], "confidence_by_class": {"Sample": 0.3}, "metric_attribution": {"Sample": {"ml_pct": 10.0, "slither_pct": 20.0, "rag_pct": 70.0}}}})
    assert 'class="ln hot"' in result and 'data-fn="example"' in result
    assert "WATCH" in result and "Confidence: <b>30%</b>" in result
    assert "ML 10.0%" in result and "Slither 20.0%" in result
    assert "second line" in result


def test_validator_absent_preserves_unknown(monkeypatch):
    import builtins
    original_import = builtins.__import__

    def without_validator(name, *args, **kwargs):
        if name == "src.contracts.execution":
            raise ImportError("fabricated missing validator")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_validator)
    rendered = generate_hotspot_html({"final_report": {"tool_status": {
        "ml": canonical("CLEAN", ran=True, attempted=True),
        "slither": {"ran": True, "n_findings": 0},
    }}})
    assert "<td>ml</td><td><b>UNKNOWN</b>" in rendered
    assert "Canonical status validator unavailable" in rendered
    assert "<td>slither</td><td><b>COMPLETED</b>" in rendered
    assert "<b>CLEAN</b>" not in rendered


def test_navigator_markup_preserves_states_and_counts():
    import hashlib
    from html.parser import HTMLParser

    class Inspection(HTMLParser):
        def __init__(self):
            super().__init__()
            self.ids = {}
            self.links = []
            self.rows = []
            self.options = []

        def handle_starttag(self, tag, attrs):
            a = dict(attrs)
            if 'id' in a:
                assert a['id'] not in self.ids
                self.ids[a['id']] = a
            if tag == 'a' and a.get('href', '').startswith('#'):
                self.links.append(a['href'][1:])
            if tag == 'tr' and 'data-state' in a:
                self.rows.append(a)
            if tag == 'option':
                self.options.append(a['value'])

    report = {'assessment': {'coverage': 'INCOMPLETE', 'coverage_reasons': ['ordinary reason']},
              'tool_status': {'slither': {'ran': True, 'n_findings': 0,
                                          'screen_scope': {'completed': True, 'missing_requested_detectors': ['one']}},
                              'aderyn': {'ran': False, 'reason': 'binary_not_found'},
                              'audit_registry': canonical('CLEAN', ran=True, attempted=True),
                              '<example>': {'ran': False, 'reason': 'not_started'}}}
    state = {'final_report': report}
    before = copy.deepcopy(state)
    rendered = generate_hotspot_html(state)
    parsed = Inspection(); parsed.feed(rendered)
    assert state == before
    assert set(parsed.links) <= parsed.ids.keys()
    assert {'report-overview', 'coverage-reasons', 'check-status', 'report-verdicts'} <= parsed.ids.keys()
    assert all(parsed.ids[key]['tabindex'] == '-1' for key in ('report-overview', 'coverage-reasons', 'check-status', 'report-verdicts'))
    assert 'hidden' in parsed.ids['check-controls'] and 'hidden' in parsed.ids['check-empty']
    assert parsed.ids['check-count']['role'] == 'status'
    assert parsed.ids['check-count']['aria-live'] == 'polite'
    assert len(parsed.rows) == 5
    assert all('hidden' not in row and row['tabindex'] == '-1' for row in parsed.rows)
    by_state = {row['data-state']: row for row in parsed.rows}
    assert by_state['COMPLETED']['data-observed'] == by_state['COMPLETED']['data-review'] == 'yes'
    assert by_state['CLEAN']['data-observed'] == 'yes' and by_state['CLEAN']['data-review'] == 'no'
    for label in ('MISSING', 'UNAVAILABLE', 'NOT_RUN'):
        assert by_state[label]['data-observed'] == 'no' and by_state[label]['data-review'] == 'yes'
    assert 'All checks (5)' in rendered and 'Needs review (4)' in rendered and 'Recorded completion (2)' in rendered
    assert 'state:FAILED' in parsed.options and 'FAILED (0)' in rendered
    assert 'No check rows match this filter' in rendered
    assert 'All check rows and section links remain available' in rendered
    assert 'Coverage: <b>INCOMPLETE</b>' in rendered and '0 recorded findings' in rendered
    expected = 'check-' + hashlib.sha256(b'<example>').hexdigest()
    assert by_state['NOT_RUN']['id'] == expected
    # Adding a lexically earlier row does not change existing anchors.
    report['tool_status']['aaa'] = {'ran': True, 'n_findings': 0}
    second = Inspection(); second.feed(generate_hotspot_html(state))
    assert expected in second.ids


@pytest.mark.parametrize('scope,expected', [
    ({'completed': True, 'missing_requested_detectors': []}, False),
    ({'completed': True, 'missing_requested_detectors': ['one']}, True),
    ({'completed': True}, True),
    ({'completed': False, 'missing_requested_detectors': []}, True),
    ({'completed': 'true', 'missing_requested_detectors': []}, True),
    (None, True),
])
def test_scope_review_is_navigation_not_state(scope, expected):
    from src.orchestration.visualizer import _has_scope_gap
    entry = {'ran': True, 'n_findings': 0, 'deep_scope': scope}
    assert _has_scope_gap(entry) is expected
    assert _status_display(entry)[0] == 'COMPLETED'
    assert not _has_scope_gap({'ran': True})


def _handoff_preview_and_save(rendered):
    from html.parser import HTMLParser
    import base64

    class Handoff(HTMLParser):
        def __init__(self):
            super().__init__()
            self.preview = ''
            self.reading = False
            self.links = []

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == 'textarea' and attrs.get('id') == 'handoff-preview':
                assert 'readonly' in attrs
                self.reading = True
            if tag == 'a' and attrs.get('class') == 'handoff-save':
                self.links.append(attrs)

        def handle_data(self, data):
            if self.reading:
                self.preview += data

        def handle_endtag(self, tag):
            if tag == 'textarea':
                self.reading = False

    result = Handoff(); result.feed(rendered)
    assert result.preview
    assert len(result.links) <= 1
    if not result.links:
        return result.preview, None
    link = result.links[0]
    assert link['download'] == 'sentinel-coverage-summary.txt'
    prefix = 'data:text/plain;charset=utf-8;base64,'
    assert link['href'].startswith(prefix)
    return result.preview, base64.b64decode(link['href'][len(prefix):], validate=True).decode('utf-8')


def test_limited_handoff_excludes_raw_fields_and_matches_unfiltered_counts():
    report = {
        'contract_address': 'PRIVATE_TARGET_SENTINEL', 'overall_verdict': 'PRIVATE_VERDICT_SENTINEL',
        'top_vulnerability': 'PRIVATE_FINDING_SENTINEL',
        'assessment': {'coverage': 'INCOMPLETE', 'coverage_reasons': ['PRIVATE_REASON_SENTINEL'],
                       'static_profile': 'PRIVATE_PROFILE_SENTINEL', 'scope': 'PRIVATE_SCOPE_SENTINEL'},
        'tool_status': {
            'slither': {'ran': True, 'n_findings': 987654, 'screen_scope': {'completed': True,
                       'missing_requested_detectors': ['PRIVATE_DETECTOR_SENTINEL'],
                       'reason': 'PRIVATE_PHASE_SENTINEL'}},
            'aderyn': {'ran': False, 'reason': 'binary_not_found', 'detail': 'PRIVATE_LOG_SENTINEL'},
            'audit_registry': canonical('CLEAN', ran=True, attempted=True, detail='PRIVATE_PAYLOAD_SENTINEL'),
            'PRIVATE_CHECK_SENTINEL': {'ran': False, 'reason': 'PRIVATE_REASON2_SENTINEL', 'path': 'PRIVATE_PATH_SENTINEL', 'id': 'PRIVATE_ID_SENTINEL'},
            'mock_example': canonical('MOCK', ran=True, attempted=False, provenance='mock'),
            'invalid_example': {'status': 'PRIVATE_STATUS_SENTINEL'},
        },
    }
    state = {'final_report': report, 'contract_code': 'PRIVATE_CODE_SENTINEL'}
    before = copy.deepcopy(state)
    rendered = generate_hotspot_html(state)
    preview, saved = _handoff_preview_and_save(rendered)
    assert state == before
    assert preview == saved
    assert 'Summary: LIMITED' in preview and 'Coverage: INCOMPLETE' in preview
    assert 'Check rows: 7\nRecorded completion rows: 2\nNeeds review rows: 6\n' in preview
    assert 'CLEAN: 1\n' in preview and 'COMPLETED: 1\n' in preview
    assert 'UNAVAILABLE: 1\n' in preview and 'MISSING: 1\n' in preview
    assert 'NOT_COMPLETED: 1\n' in preview and 'MOCK: 1\n' in preview and 'UNKNOWN: 1\n' in preview
    assert 'not complete coverage or safety assurance' in preview
    assert 'not permission to share' in preview
    assert 'PRIVATE_' not in preview and '987654' not in preview
    assert all(value not in preview for value in ('binary_not_found', 'slither', 'aderyn', 'audit_registry', 'mock_example', 'invalid_example', 'a' * 64, 'b' * 64))
    assert 'PRIVATE_CODE_SENTINEL' in rendered and 'PRIVATE_TARGET_SENTINEL' in rendered
    assert 'PRIVATE_REASON_SENTINEL' in rendered and 'PRIVATE_CHECK_SENTINEL' in rendered
    assert 'All checks (7)' in rendered and 'Needs review (6)' in rendered and 'Recorded completion (2)' in rendered
    assert 'href="#coverage-handoff"' in rendered


@pytest.mark.parametrize('assessment,expected', [
    ({'coverage': 'SCREEN_SCOPE_COMPLETED'}, 'SCREEN_SCOPE_COMPLETED'),
    ({'coverage': 'UNKNOWN'}, 'UNKNOWN'),
    ({'coverage': 'PRIVATE_COVERAGE_SENTINEL'}, 'UNKNOWN'),
    ({'coverage': ['PRIVATE_COVERAGE_SENTINEL']}, 'UNKNOWN'),
    (None, 'UNKNOWN'),
])
def test_handoff_coverage_allowlist(assessment, expected):
    text, saved = _handoff_preview_and_save(generate_hotspot_html({'final_report': {
        'assessment': assessment, 'tool_status': {'ml': {'ran': True}}}}))
    assert text == saved and f'Coverage: {expected}\n' in text
    assert 'PRIVATE_' not in text
    assert 'Recorded completion rows: 1' in text


@pytest.mark.parametrize('report', [{}, {'tool_status': None}, {'tool_status': []}, {'tool_status': {}},
                                   {'tool_status': {'static_profile': {'profile': 'PRIVATE_SENTINEL'}}},
                                   {'tool_status': {1: {'ran': True}, 'ml': {'ran': True}}}])
def test_handoff_withheld_without_reliable_population(report):
    preview, saved = _handoff_preview_and_save(generate_hotspot_html({'final_report': report}))
    assert 'Summary: WITHHELD' in preview and 'No aggregate counts provided.' in preview
    assert 'Check rows:' not in preview and 'Coverage:' not in preview
    assert 'PRIVATE_' not in preview and saved is None


@pytest.mark.parametrize('counts,observed,review,expected_rows', [
    ({'PRIVATE_LABEL_SENTINEL': 1}, 0, 1, 1),
    ({'CLEAN': True}, 1, 0, 1),
    ({'CLEAN': -1}, 0, 1, 1),
    ({'CLEAN': 1}, 1, 0, 2),
    ({'CLEAN': 1}, 0, 1, 1),
    ({'MISSING': 1}, 0, 0, 1),
    ({'CLEAN': 1}, 1, 2, 1),
])
def test_handoff_withheld_on_inconsistent_aggregate(counts, observed, review, expected_rows):
    from collections import Counter
    from src.orchestration.visualizer import _handoff_text
    text, available = _handoff_text('INCOMPLETE', Counter(counts), observed, review,
                                    expected_rows=expected_rows, population_known=True)
    assert not available and 'Summary: WITHHELD' in text
    assert 'PRIVATE_' not in text and 'Check rows:' not in text
