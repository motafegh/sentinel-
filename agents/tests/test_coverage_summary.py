"""Restricted coverage summary: fixed presentation of the existing aggregate only."""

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
from src.orchestration.coverage_comparison import comparison_aggregate, coverage_summary_html
from src.orchestration.visualizer import _status_display

LABELS = {'Changed recorded state': 'changed', 'Unchanged recorded state': 'unchanged',
          'Old only': 'old_only', 'New only': 'new_only', 'Comparison withheld': 'withheld'}


def load(side):
    return json.loads((FIXTURES / f'fabricated-{side}.json').read_text())


def project(old, new):
    return comparison_aggregate(old, new, status_display=_status_display)


class Summary(HTMLParser):
    """Check the complete tag/attribute vocabulary, not merely visible text."""
    allowed = {'html': {'lang': 'en'}, 'head': {}, 'meta': {'charset': 'utf-8'},
               'title': {}, 'style': {}, 'body': {}, 'main': {}, 'h1': {}, 'h2': {}, 'p': {},
               'table': {}, 'caption': {}, 'thead': {}, 'tbody': {}, 'tr': {}, 'td': {}}

    def __init__(self, html):
        super().__init__()
        self.row = None
        self.cell = None
        self.rows = {}
        self.text = []
        self.style = []
        self.in_style = False
        self.feed(html)
        self.close()

    def handle_decl(self, decl):
        assert decl.lower() == 'doctype html'

    def handle_comment(self, data):
        raise AssertionError('comments are not part of the summary')

    def handle_starttag(self, tag, attrs):
        if tag == 'th':
            assert attrs in [[('scope','row')],[('scope','col')]]
        else:
            assert tag in self.allowed and dict(attrs) == self.allowed[tag], (tag, attrs)
            assert len(attrs) == len(dict(attrs))
        if tag == 'style': self.in_style = True
        if tag == 'tr': self.row = []
        if tag in ('td','th'): self.cell = ''

    def handle_data(self, data):
        if self.in_style: self.style.append(data)
        else: self.text.append(data)
        if self.cell is not None: self.cell += data

    def handle_endtag(self, tag):
        if tag == 'style': self.in_style = False
        if tag in ('td','th'):
            self.row.append(self.cell)
            self.cell = None
        if tag == 'tr':
            if self.row[0] != 'Group':
                assert self.row[0] in LABELS and self.row[0] not in self.rows
                self.rows[self.row[0]] = self.row[1]
            self.row = None

    def counts(self):
        return {LABELS[key]: None if value == 'Not established' else int(value)
                for key,value in self.rows.items()}


def check_parity(document, aggregate):
    view = Summary(document)
    assert view.counts() == aggregate['counts']
    text = ' '.join(view.text)
    assert f'Aggregate schema version: {aggregate["schema_version"]}' in text
    assert f'Comparison state: {aggregate["comparison_state"]}' in text
    assert aggregate['scope_limitation'] in text
    assert 'This is not a findings report, assurance assessment or sharing approval.' in text
    assert 'Not established is not zero.' in text
    assert 'url(' not in ''.join(view.style).lower() and '@import' not in ''.join(view.style).lower()
    return view


@pytest.mark.parametrize('case,expected', [('original','COMPARABLE'),('unknown','NOT_COMPARABLE'),
    ('incompatible','NOT_COMPARABLE'),('empty','NOT_COMPARABLE'),('unavailable','UNAVAILABLE'),
    ('malformed_map','UNAVAILABLE'),('true_zero','COMPARABLE')])
def test_exact_aggregate_parity_and_no_mutation(case,expected):
    old,new=load('old'),load('new')
    if case=='unknown':
        old['tool_status']={'fabricated':{'status':'PRIVATE_UNKNOWN_SENTINEL'}}
        new['tool_status']={'fabricated':{'status':'PRIVATE_OTHER_SENTINEL'}}
    elif case=='incompatible': new['contract_address']='FABRICATED alternate context'
    elif case=='empty': old['tool_status']={};new['tool_status']={}
    elif case=='unavailable': old.pop('tool_status')
    elif case=='malformed_map': new['tool_status']=[]
    elif case=='true_zero':
        entry=old['tool_status']['example_unchanged']
        old['tool_status']={'one':entry};new['tool_status']={'one':copy.deepcopy(entry)}
    before=copy.deepcopy((old,new)); aggregate=project(old,new); snapshot=copy.deepcopy(aggregate)
    assert aggregate['comparison_state']==expected
    doc=coverage_summary_html(aggregate);view=check_parity(doc,aggregate)
    assert (old,new)==before and aggregate==snapshot
    assert 'PRIVATE_' not in doc and 'example_' not in doc and 'FABRICATED' not in doc
    assert coverage_summary_html(aggregate)==doc
    if case=='unknown': assert view.counts()=={'changed':None,'unchanged':None,'old_only':0,'new_only':0,'withheld':1}
    elif case=='unavailable' or case=='malformed_map': assert all(v is None for v in view.counts().values())
    elif case=='true_zero': assert view.counts()['changed']==0 and view.counts()['unchanged']==1


@pytest.mark.parametrize('case', ['extra','schema','scope','state','count_key','negative','boolean','string',
    'huge','sum','inconsistent_unavailable','inconsistent_not_comparable','inconsistent_comparable','null_pair'])
def test_presenter_refuses_noncanonical_aggregate(case):
    aggregate=project(load('old'),load('new')); counts=aggregate['counts']
    if case=='extra': aggregate['PRIVATE_EXTRA_SENTINEL']='not allowed'
    elif case=='schema': aggregate['schema_version']='2'
    elif case=='scope': aggregate['scope_limitation']='PRIVATE_SCOPE_SENTINEL'
    elif case=='state': aggregate['comparison_state']='PRIVATE_STATE_SENTINEL'
    elif case=='count_key': counts['PRIVATE_COUNT_SENTINEL']=1
    elif case=='negative': counts['changed']=-1
    elif case=='boolean': counts['changed']=True
    elif case=='string': counts['changed']='PRIVATE_TEXT_SENTINEL'
    elif case=='huge': counts['changed']=1025
    elif case=='sum': counts['changed']=1024
    elif case=='inconsistent_unavailable': aggregate['comparison_state']='UNAVAILABLE'
    elif case=='inconsistent_not_comparable': aggregate['comparison_state']='NOT_COMPARABLE'
    elif case=='inconsistent_comparable': counts['changed']=counts['unchanged']=0
    elif case=='null_pair': counts['changed']=None
    with pytest.raises(ValueError,match='coverage aggregate'):
        coverage_summary_html(aggregate)


def cli(cwd,*args,no_site=False):
    flags=['-I','-B']+(['-S'] if no_site else [])
    return subprocess.run([sys.executable,*flags,str(SCRIPT),*map(str,args)],cwd=cwd,
                          capture_output=True,text=True,timeout=15)


def test_cli_summary_exact_parity_sentinel_exclusion_and_no_sidecar(tmp_path):
    old,new=load('old'),load('new')
    original=project(old,new)
    for report in (old,new):
        report['contract_address']='PRIVATE_TARGET_SENTINEL'
        report['assessment']['coverage_reasons']=['PRIVATE_REASON_SENTINEL']
        report['contract_code']='PRIVATE_CODE_SENTINEL'
        report['source_path']='PRIVATE_PATH_SENTINEL'
        report['top_vulnerability']='PRIVATE_FINDING_SENTINEL'
        report['overall_verdict']='PRIVATE_STATUS_SENTINEL'
        report['tool_status']={'PRIVATE_KEY_SENTINEL_'+k:v for k,v in report['tool_status'].items()}
        for entry in report['tool_status'].values():
            if 'dependency' in entry:
                entry['dependency']='PRIVATE_DEP_SENTINEL_'+entry['dependency'];entry['detail']='PRIVATE_LOG_SENTINEL'
    old_path,new_path=tmp_path/'PRIVATE_OLD_FILENAME.json',tmp_path/'PRIVATE_NEW_FILENAME.json'
    old_path.write_text(json.dumps(old));new_path.write_text(json.dumps(new));before=old_path.read_bytes(),new_path.read_bytes()
    args=['--input',new_path.name,'--compare-old',old_path.name]
    for dest in ('summary.html','repeat.html'):
        result=cli(tmp_path,*args,'--coverage-summary',dest)
        assert result.returncode==0,result.stderr
        assert 'coverage-only HTML summary' in result.stdout
    assert set(p.name for p in tmp_path.iterdir())=={old_path.name,new_path.name,'summary.html','repeat.html'}
    result=cli(tmp_path,*args,'--aggregate-json','aggregate.json');assert result.returncode==0,result.stderr
    doc=(tmp_path/'summary.html').read_text();aggregate=json.loads((tmp_path/'aggregate.json').read_text())
    assert aggregate==original
    check_parity(doc,aggregate)
    assert doc==coverage_summary_html(original)==(tmp_path/'repeat.html').read_text()
    for report in (old,new):
        for entry in report['tool_status'].values():
            for field in ('input_digest','output_digest'):
                if entry.get(field): assert entry[field] not in doc
    assert 'PRIVATE_' not in doc and 'example_' not in doc and 'FABRICATED' not in doc
    assert before==(old_path.read_bytes(),new_path.read_bytes())
    assert not list(tmp_path.glob('.sentinel-render-*'))


@pytest.mark.parametrize('case,expected', [('single','requires --input and --compare-old'),
    ('demo','requires --input and --compare-old'),('both_html','not allowed with argument'),
    ('both_json','not allowed with argument'),('no_output','one of the arguments'),
    ('suffix','.html suffix'),('parent','parent directory must already exist'),('existing','output already exists'),
    ('alias','output already exists'),('dangling','output already exists'),('old_collision','output already exists'),
    ('same','distinct files'),('duplicate','duplicate object keys'),('large','4 MiB limit'),
    ('missing','cannot open/read selected input'),('prerequisite','renderer prerequisites unavailable')])
def test_cli_summary_refusals(tmp_path,case,expected):
    old,new=tmp_path/'old.json',tmp_path/'new.json';old.write_text(json.dumps(load('old')));new.write_text(json.dumps(load('new')))
    output=tmp_path/'summary.html'
    if case=='suffix':output=tmp_path/'summary.json'
    elif case=='parent':output=tmp_path/'absent'/'summary.html'
    elif case=='existing':output.write_text('KEEP_SENTINEL')
    elif case=='alias':os.link(old,output)
    elif case=='dangling':output.symlink_to(tmp_path/'absent.html')
    elif case=='old_collision':output=old
    elif case=='same':old=new
    elif case=='duplicate':old.write_text('{"tool_status":{"example":{},"example":{}}}')
    elif case=='large':
        with old.open('wb') as f:f.truncate(4*1024*1024+1)
    elif case=='missing':old=tmp_path/'absent.json'
    args=['--input',new,'--compare-old',old,'--coverage-summary',output]
    if case=='single':args=['--input',new,'--coverage-summary',output]
    elif case=='demo':args=['--demo','--coverage-summary',output]
    elif case=='both_html':args+=['--output',tmp_path/'other.html']
    elif case=='both_json':args+=['--aggregate-json',tmp_path/'other.json']
    elif case=='no_output':args=['--input',new,'--compare-old',old]
    before={p.name:(os.readlink(p) if p.is_symlink() else p.read_bytes()) for p in tmp_path.iterdir()}
    result=cli(tmp_path,*args,no_site=case=='prerequisite')
    assert result.returncode==2 and expected in result.stderr and 'Traceback' not in result.stderr
    assert before=={p.name:(os.readlink(p) if p.is_symlink() else p.read_bytes()) for p in tmp_path.iterdir()}
