"""Offline entry-point acceptance with fabricated metadata only."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'agents/scripts/render_report.py'


def run_cli(tmp_path, *args, no_site=False, cwd=None):
    flags = ['-I', '-B'] + (['-S'] if no_site else [])
    return subprocess.run([sys.executable, *flags, str(SCRIPT), *map(str, args)],
                          cwd=cwd or tmp_path, capture_output=True, text=True, timeout=15)


def assert_error(result, message, output):
    assert result.returncode == 2, result.stderr
    assert message in result.stderr
    assert 'Traceback' not in result.stderr
    assert not os.path.lexists(output)


def test_demo_from_outside_and_root(tmp_path):
    outside = tmp_path / 'outside'; outside.mkdir()
    first = tmp_path / 'demo.html'; second = tmp_path / 'root-demo.html'
    for cwd, output in ((outside, first), (ROOT, second)):
        result = run_cli(tmp_path, '--demo', '--output', output, cwd=cwd)
        assert result.returncode == 0, result.stderr
        assert 'fabricated demo' in result.stdout
        html = output.read_text()
        assert 'FABRICATED DEMO' in html and 'no checks were performed' in html
        assert 'id="check-filter"' in html and 'id="handoff-preview"' in html
        assert 'Summary: LIMITED' in html and 'Coverage: INCOMPLETE' in html
        assert 'All checks (9)' in html and 'Needs review (8)' in html
        assert 'Recorded completion (2)' in html and '(no source provided)' in html
    assert first.read_bytes() == second.read_bytes()
    assert not list(outside.iterdir())


def test_explicit_report_uses_existing_renderer_and_no_source_load(tmp_path):
    # File paths inside report metadata are never opened; the source field is ignored.
    decoy = tmp_path / 'ordinary-text.txt'; decoy.write_text('DECOY_CONTENT_SENTINEL')
    report = {'contract_address': 'FABRICATED_INPUT', 'assessment': {'coverage': 'INCOMPLETE'},
              'tool_status': {'ml': {'ran': True, 'n_findings': 0}, 'example': {'ran': 'unknown'}},
              'contract_code': 'IGNORED_SOURCE_SENTINEL', 'source_path': str(decoy),
              'vulnerability_verdicts': [{'vulnerability_class': 'Example', 'verdict': 'WATCH', 'probability': 0.4}],
              'confidence_by_class': {'Example': 0.3},
              'metric_attribution': {'Example': {'ml_pct': 10, 'slither_pct': 20, 'rag_pct': 70}}}
    source = tmp_path / 'input.json'; source.write_text(json.dumps(report), encoding='utf-8')
    before = source.read_bytes(); output = tmp_path / 'selected.html'
    result = run_cli(tmp_path, '--input', 'input.json', '--output', 'selected.html')
    assert result.returncode == 0, result.stderr
    sys.path.insert(0, str(ROOT / 'agents'))
    from src.orchestration.visualizer import generate_hotspot_html
    assert output.read_bytes() == generate_hotspot_html({'final_report': report}).encode('utf-8')
    html = output.read_text()
    assert 'FABRICATED_INPUT' in html and 'WATCH' in html and 'Summary: LIMITED' in html
    assert 'DECOY_CONTENT_SENTINEL' not in html and 'IGNORED_SOURCE_SENTINEL' not in html
    assert source.read_bytes() == before and decoy.read_text() == 'DECOY_CONTENT_SENTINEL'
    assert set(p.name for p in tmp_path.iterdir()) == {'input.json', 'selected.html', 'ordinary-text.txt'}


@pytest.mark.parametrize('args', [[], ['--demo'], ['--output', 'new.html'], ['--demo', '--input', 'missing.json', '--output', 'new.html']])
def test_no_default_or_ambiguous_source(tmp_path, args):
    result = run_cli(tmp_path, *args)
    assert result.returncode == 2 and 'usage:' in result.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('raw,message', [
    (b'{invalid', 'invalid UTF-8 JSON'), (b'\xff', 'invalid UTF-8 JSON'),
    (b'[]', 'expected a saved report JSON object'), (b'null', 'expected a saved report JSON object'),
    (b'{"a":1,"a":2}', 'duplicate object keys'), (b'{"a":NaN}', 'non-finite number'),
    (b'{"a":1e999}', 'non-finite number'), (b'{"a":"\\ud800"}', 'invalid Unicode'),
    (b'{"contract_address":5}', 'contract_address must be text'),
    (b'{"vulnerability_verdicts":[null]}', 'each verdict row must be an object'),
    (b'{"vulnerability_verdicts":[{"probability":"bad"}]}', 'verdict probability must be a finite number'),
    (b'{"metric_attribution":{"Example":{"ml_pct":"PRIVATE_SENTINEL"}}}', 'metric_attribution ml_pct must be a finite number'),
    (b'{"confidence_by_class":{"Example":true}}', 'confidence must be a finite number'),
    (b'{"metric_attribution":{"Example":null}}', 'each metric_attribution entry must be an object'),
    (b'{"vulnerability_verdicts":{}}', 'vulnerability_verdicts must be a list'),
])
def test_bad_json_or_presentation_shape(tmp_path, raw, message):
    source = tmp_path / 'input.json'; source.write_bytes(raw); output = tmp_path / 'out.html'
    assert_error(run_cli(tmp_path, '--input', source, '--output', output), message, output)
    assert source.read_bytes() == raw


@pytest.mark.parametrize('kind,message', [('bytes', '4 MiB limit'), ('depth', 'nesting or item limit'),
                                          ('nodes', 'nesting or item limit'), ('rows', '512 entry limit')])
def test_bounded_input(tmp_path, kind, message):
    source = tmp_path / 'input.json'; output = tmp_path / 'out.html'
    if kind == 'bytes':
        with source.open('wb') as f: f.truncate(4 * 1024 * 1024 + 1)
    elif kind == 'depth': source.write_text('{"nested":' + '[' * 40 + '0' + ']' * 40 + '}')
    elif kind == 'nodes': source.write_text(json.dumps({'items': [0] * 100001}))
    else: source.write_text(json.dumps({'tool_status': {str(i): {} for i in range(513)}}))
    digest = hashlib.sha256(source.read_bytes()).digest()
    assert_error(run_cli(tmp_path, '--input', source, '--output', output), message, output)
    assert hashlib.sha256(source.read_bytes()).digest() == digest


def test_missing_or_special_input(tmp_path):
    output = tmp_path / 'out.html'
    assert_error(run_cli(tmp_path, '--input', tmp_path / 'missing.json', '--output', output), 'cannot open/read selected input', output)
    assert_error(run_cli(tmp_path, '--input', tmp_path, '--output', output), 'regular JSON file', output)
    if hasattr(os, 'mkfifo'):
        fifo = tmp_path / 'pipe.json'; os.mkfifo(fifo)
        assert_error(run_cli(tmp_path, '--input', fifo, '--output', output), 'regular JSON file', output)
    source = tmp_path / 'actual.json'; source.write_text('{}')
    link = tmp_path / 'link.json'; link.symlink_to(source)
    assert_error(run_cli(tmp_path, '--input', link, '--output', output), 'regular JSON file', output)
    assert source.read_text() == '{}'


def test_existing_output_collision_and_aliases(tmp_path):
    source = tmp_path / 'input.json'; source.write_text('{}')
    existing = tmp_path / 'existing.html'; existing.write_text('KEEP_SENTINEL')
    alias = tmp_path / 'alias.html'; os.link(source, alias)
    dangling = tmp_path / 'dangling.html'; dangling.symlink_to(tmp_path / 'absent.html')
    for output in (source, existing, alias, dangling):
        result = run_cli(tmp_path, '--input', source, '--output', output)
        assert result.returncode == 2 and 'output already exists' in result.stderr
    assert source.read_text() == '{}' and alias.read_text() == '{}'
    assert existing.read_text() == 'KEEP_SENTINEL'
    assert dangling.is_symlink() and not (tmp_path / 'absent.html').exists()


def test_output_parent_suffix_and_missing_prerequisite(tmp_path):
    missing = tmp_path / 'not-created' / 'out.html'
    assert_error(run_cli(tmp_path, '--demo', '--output', missing), 'parent directory must already exist', missing)
    assert not missing.parent.exists()
    wrong = tmp_path / 'out.txt'
    assert_error(run_cli(tmp_path, '--demo', '--output', wrong), '.html suffix', wrong)
    output = tmp_path / 'out.html'
    assert_error(run_cli(tmp_path, '--demo', '--output', output, no_site=True), 'renderer prerequisites unavailable', output)


def test_unknown_status_and_empty_report_remain_withheld(tmp_path):
    source = tmp_path / 'input.json'; source.write_text('{"assessment":{"coverage":"unexpected"},"tool_status":[]}')
    output = tmp_path / 'out.html'
    result = run_cli(tmp_path, '--input', source, '--output', output)
    assert result.returncode == 0, result.stderr
    html = output.read_text()
    assert 'Summary: WITHHELD' in html and 'Status map malformed' in html
    assert 'download="sentinel-coverage-summary.txt"' not in html


def test_rendered_output_size_limit(tmp_path):
    source = tmp_path / 'input.json'; output = tmp_path / 'out.html'
    source.write_text(json.dumps({'assessment': {'coverage_reasons': ['&' * (7 * 1024 * 1024 // 2)]}}))
    assert source.stat().st_size < 4 * 1024 * 1024
    digest = hashlib.sha256(source.read_bytes()).digest()
    assert_error(run_cli(tmp_path, '--input', source, '--output', output), '16 MiB limit', output)
    assert hashlib.sha256(source.read_bytes()).digest() == digest


def test_canonical_recorded_status_keeps_existing_semantics(tmp_path):
    source = tmp_path / 'input.json'; output = tmp_path / 'out.html'
    source.write_text(json.dumps({'assessment': {'coverage': 'INCOMPLETE'}, 'tool_status': {
        'ml': {'schema_version': '1', 'status': 'CLEAN', 'ran': True, 'attempted': True,
               'provenance': 'live', 'reason_code': 'fabricated', 'detail': '', 'dependency': 'example',
               'input_digest': 'a' * 64, 'output_digest': 'b' * 64, 'duration_ms': 0, 'attempt': 1},
        'example_invalid': {'status': 'CLEAN'}}}))
    result = run_cli(tmp_path, '--input', source, '--output', output)
    assert result.returncode == 0, result.stderr
    html = output.read_text()
    assert '<td>ml</td><td><b>CLEAN</b>' in html
    assert '<td>example_invalid</td><td><b>UNKNOWN</b>' in html
    assert 'Coverage: INCOMPLETE' in html and 'not independently authenticated' in html
