"""Offline comparison acceptance using explicitly fabricated metadata only."""

import copy
import json
import os
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / 'agents/tests/fixtures/report_comparison'
SCRIPT = ROOT / 'agents/scripts/render_report.py'
sys.path.insert(0, str(ROOT / 'agents'))
from src.orchestration.visualizer import generate_hotspot_html


def load(side):
    return json.loads((FIXTURES / f'fabricated-{side}.json').read_text())


def render(old, new):
    return generate_hotspot_html({'final_report': new}, previous_report=old)


class Comparison(HTMLParser):
    def __init__(self, document):
        super().__init__()
        self.group = None
        self.row = None
        self.cell = None
        self.groups = {}
        self.ids = set()
        self.links = []
        self.feed(document)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if 'id' in a:
            assert a['id'] not in self.ids
            self.ids.add(a['id'])
        if tag == 'a' and a.get('href', '').startswith('#'):
            self.links.append(a['href'][1:])
        if tag == 'h3' and a.get('id', '').startswith('compare-'):
            self.group = a['id'].removeprefix('compare-')
            self.groups[self.group] = []
        elif tag == 'section' and a.get('aria-labelledby') == 'report-verdicts':
            self.group = None
        elif tag == 'tr' and self.group is not None:
            self.row = []
        elif tag in ('td', 'th') and self.row is not None:
            self.cell = ''

    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data

    def handle_endtag(self, tag):
        if tag in ('td', 'th') and self.cell is not None:
            self.row.append(self.cell)
            self.cell = None
        elif tag == 'tr' and self.row is not None:
            if self.row and self.row[0] != 'Check key':
                self.groups[self.group].append(self.row)
            self.row = None
        elif tag == 'section':
            self.group = None

    def rows(self, group):
        return {row[0]: tuple(row[1:]) for row in self.groups[group]}


def test_fabricated_comparison_and_unchanged_new_report_handoff():
    old, new = load('old'), load('new')
    before = copy.deepcopy((old, new))
    html = render(old, new)
    assert (old, new) == before
    view = Comparison(html)
    assert set(view.links) <= view.ids
    assert 'Comparable pairs: 3 · Changed: 2 · Unchanged: 1' in html
    assert 'old only 1 · new only 1 · withheld 7' in html
    assert view.rows('changed')['example_changed'][:2] == ('FAILED', 'SUCCEEDED')
    assert view.rows('changed')['example_policy'][:2] == ('SKIPPED_POLICY', 'FAILED')
    assert view.rows('unchanged')['example_unchanged'][:2] == ('CLEAN', 'CLEAN')
    assert view.rows('old-only')['example_disappeared'][:2] == ('FAILED', 'NOT_RECORDED')
    assert view.rows('new-only')['example_appeared'][:2] == ('NOT_RECORDED', 'SUCCEEDED')
    withheld = view.rows('withheld')
    assert set(withheld) == {'example_scope_mismatch', 'example_missing_scope', 'example_legacy',
                              'example_unknown', 'example_alias_a', 'example_alias_b', 'example_mock'}
    assert 'duplicate' in withheld['example_alias_a'][2]
    assert 'scope differs' in withheld['example_scope_mismatch'][2]
    assert 'scope not established' in withheld['example_legacy'][2]
    assert withheld['example_unknown'][:2] == ('UNKNOWN', 'UNKNOWN')
    assert 'No finding, score, assurance or gate conclusion' in html
    assert 'Old snapshot: INCOMPLETE' in html and 'New snapshot: INCOMPLETE' in html
    # The new-side evidence panel and handoff are identical to default output.
    single = generate_hotspot_html({'final_report': new})
    start = '<section class="evidence" aria-labelledby="report-overview">'
    assert html[html.index(start):] == single[single.index(start):]
    assert 'id="coverage-comparison"' not in single and '>Compare</a>' not in single


@pytest.mark.parametrize('bad_map', [None, [], 'invalid'])
def test_absent_or_malformed_map_is_not_disappearance(bad_map):
    old = {'tool_status': bad_map}; new = load('new')
    html = render(old, new); view = Comparison(html)
    assert 'Transition counts withheld' in html
    assert not view.rows('new-only') and not view.rows('old-only')
    assert len(view.rows('withheld')) == len(new['tool_status'])
    assert view.rows('withheld')['example_changed'][0] == 'UNKNOWN (status map unavailable)'


def test_empty_map_and_unknown_coverage_are_not_clean():
    html = render({'tool_status': {}}, {'assessment': {'coverage': 'unrecognized'}, 'tool_status': {}})
    assert 'Old snapshot: UNKNOWN · 0 recorded check rows' in html
    assert 'New snapshot: UNKNOWN · 0 recorded check rows' in html
    assert 'Transition counts withheld' in html
    assert 'Comparable pairs:' not in html


@pytest.mark.parametrize('field,value', [('contract_address','Different fabricated context'),
                                         ('assessment',{'policy':'new policy'}),
                                         ('assessment',{'static_profile':'different profile'})])
def test_explicit_context_conflict_withholds_pair(field, value):
    old, new = load('old'), load('new')
    if field == 'assessment':
        old['assessment'].update({k:'old value' for k in value})
        new['assessment'].update(value)
    else:
        new[field] = value
    html = render(old, new); view = Comparison(html)
    assert 'Transition counts withheld' in html
    assert 'context differs' in view.rows('withheld')['example_changed'][2]


def test_no_pair_by_order_dependency_alone_or_inexact_schema():
    old, new = load('old'), load('new')
    entry = old['tool_status']['example_changed']
    new_entry = new['tool_status']['example_changed']
    old['tool_status'] = {'alpha': entry, 'beta': copy.deepcopy(old['tool_status']['example_unchanged'])}
    old['tool_status']['beta'].pop('schema_version')
    new['tool_status'] = {'gamma': new_entry, 'beta': copy.deepcopy(new['tool_status']['example_unchanged'])}
    html = render(old, new); view = Comparison(html)
    assert 'Transition counts withheld' in html
    assert set(view.rows('old-only')) == {'alpha'} and set(view.rows('new-only')) == {'gamma'}
    assert 'scope not established' in view.rows('withheld')['beta'][2]


def test_malformed_alias_also_blocks_pair_and_escapes_keys():
    old, new = load('old'), load('new')
    entry = copy.deepcopy(old['tool_status']['example_changed']); entry['status'] = 'INVALID'; entry.pop('schema_version')
    old['tool_status']['<fabricated alias>'] = entry
    html = render(old, new); view = Comparison(html)
    assert 'duplicate' in view.rows('withheld')['example_changed'][2]
    assert '&lt;fabricated alias&gt;' in html
    assert '<fabricated alias>' not in html


def test_model_context_conflict_for_ml_is_not_a_comparison():
    old, new = load('old'), load('new')
    old['tool_status'] = {'ml': old['tool_status']['example_changed']}
    new['tool_status'] = {'ml': new['tool_status']['example_changed']}
    old['model_provenance'] = {'model_hash':'fabricated-old'}
    new['model_provenance'] = {'model_hash':'fabricated-new'}
    view = Comparison(render(old, new))
    assert 'context differs' in view.rows('withheld')['ml'][2]


def cli(cwd, *args):
    return subprocess.run([sys.executable, '-I', '-B', str(SCRIPT), *map(str,args)], cwd=cwd,
                          capture_output=True, text=True, timeout=15)


def test_cli_from_outside_and_default(tmp_path):
    old, new = tmp_path/'old.json', tmp_path/'new.json'
    old.write_bytes((FIXTURES/'fabricated-old.json').read_bytes())
    new.write_bytes((FIXTURES/'fabricated-new.json').read_bytes())
    before = (old.read_bytes(), new.read_bytes())
    out = tmp_path/'compare.html'; single = tmp_path/'single.html'
    r = cli(tmp_path, '--compare-old', old.name, '--input', new.name, '--output', out.name)
    assert r.returncode == 0, r.stderr
    assert 'separate old/new' in r.stdout
    assert out.read_text() == render(load('old'),load('new'))
    r = cli(tmp_path, '--input', new.name, '--output', single.name)
    assert r.returncode == 0, r.stderr
    assert single.read_text() == generate_hotspot_html({'final_report': load('new')})
    assert (old.read_bytes(), new.read_bytes()) == before
    assert {p.name for p in tmp_path.iterdir()} == {'old.json','new.json','compare.html','single.html'}


@pytest.mark.parametrize('kind,expected', [('missing','cannot open/read selected input'),
    ('duplicate','duplicate object keys'),('large','4 MiB limit'),('same','distinct files'),
    ('alias','distinct files'),('symlink','regular JSON file'),('demo','requires an explicitly selected --input')])
def test_cli_comparison_refuses_invalid_old_input(tmp_path, kind, expected):
    new = tmp_path/'new.json'; new.write_bytes((FIXTURES/'fabricated-new.json').read_bytes())
    before = new.read_bytes(); old = tmp_path/'old.json'; output = tmp_path/'out.html'
    if kind == 'duplicate': old.write_text('{"tool_status":{"example":{},"example":{}}}')
    elif kind == 'large':
        with old.open('wb') as f: f.truncate(4*1024*1024+1)
    elif kind == 'same': old = new
    elif kind == 'alias': os.link(new, old)
    elif kind == 'symlink': old.symlink_to(new)
    args = ['--demo'] if kind == 'demo' else ['--input',new]
    r = cli(tmp_path, *args, '--compare-old',old,'--output',output)
    assert r.returncode == 2 and expected in r.stderr and 'Traceback' not in r.stderr
    assert not output.exists() and new.read_bytes() == before


def test_cli_refuses_existing_output_and_both_input_collisions(tmp_path):
    old, new = tmp_path/'old.json', tmp_path/'new.json'
    old.write_text('{}'); new.write_text('{}')
    existing = tmp_path/'existing.html'; existing.write_text('KEEP')
    for output in (old,new,existing):
        r = cli(tmp_path,'--input',new,'--compare-old',old,'--output',output)
        assert r.returncode == 2 and 'output already exists' in r.stderr
    assert old.read_text() == new.read_text() == '{}' and existing.read_text() == 'KEEP'
