"""Recipient-only aggregate handoff; fabricated metadata and stdlib subprocesses."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'agents/scripts/render_report.py'
FIXTURES = ROOT / 'agents/tests/fixtures/report_comparison'
sys.path.insert(0, str(ROOT / 'agents'))
from src.orchestration.coverage_comparison import comparison_aggregate, coverage_summary_html
from src.orchestration.visualizer import _status_display


def canonical(case='comparable'):
    old, new = (json.loads((FIXTURES/f'fabricated-{side}.json').read_text()) for side in ('old','new'))
    if case == 'unavailable':
        old.pop('tool_status')
    elif case == 'not_comparable':
        old['tool_status'] = {'fabricated': {'status': 'PRIVATE_UNKNOWN'}}
        new['tool_status'] = {'fabricated': {'status': 'PRIVATE_OTHER'}}
    elif case == 'zero':
        entry = old['tool_status']['example_unchanged']
        old['tool_status'] = {'one': entry}
        new['tool_status'] = {'one': copy.deepcopy(entry)}
    return comparison_aggregate(old, new, status_display=_status_display)


def receive(cwd, *args, flags=('-I','-S','-B')):
    return subprocess.run([sys.executable,*flags,str(SCRIPT),'--receive-aggregate',*map(str,args)],
                          cwd=cwd,text=True,capture_output=True,timeout=15)


@pytest.mark.parametrize('case', ['comparable','not_comparable','unavailable','zero'])
def test_receipt_parity_and_explicit_publication(tmp_path,case):
    aggregate=canonical(case); source=tmp_path/'received.json'
    source.write_text(json.dumps(aggregate)); original=source.read_bytes()
    result=receive(tmp_path,source.name)
    assert result.returncode==0 and 'Accepted aggregate schema only' in result.stdout
    assert 'No output created' in result.stdout and not result.stderr
    assert set(p.name for p in tmp_path.iterdir())=={source.name}
    result=receive(tmp_path,source.name,'--output','summary.html')
    assert result.returncode==0 and 'no authenticity' in result.stdout
    output=tmp_path/'summary.html'
    assert output.read_bytes()==coverage_summary_html(aggregate).encode()
    assert source.read_bytes()==original
    assert set(p.name for p in tmp_path.iterdir())=={source.name,output.name}
    assert output.stat().st_nlink==1
    assert output.stat().st_mode & 0o777==0o600


@pytest.mark.parametrize('case', ['report','extra','missing','version','scope','state','key','negative',
    'boolean','float','text','huge','sum','unavailable_counts','not_comparable_counts','no_pairs',
    'null_pair','array','scalar','duplicate','nested_duplicate','nan','invalid_utf8','bad_json',
    'deep','oversize','invalid_unicode'])
def test_recipient_refuses_invalid_artifact_without_data_echo(tmp_path,case):
    aggregate=canonical(); counts=aggregate['counts']; source=tmp_path/'received.json'
    if case=='report': aggregate=json.loads((FIXTURES/'fabricated-new.json').read_text());aggregate['source_path']='PRIVATE_PATH_SENTINEL'
    elif case=='extra': aggregate['PRIVATE_EXTRA_SENTINEL']='/PRIVATE_PATH_SENTINEL'
    elif case=='missing': aggregate.pop('scope_limitation')
    elif case=='version': aggregate['schema_version']='PRIVATE_VERSION_SENTINEL'
    elif case=='scope': aggregate['scope_limitation']='PRIVATE_SCOPE_SENTINEL'
    elif case=='state': aggregate['comparison_state']='PRIVATE_STATE_SENTINEL'
    elif case=='key': counts['PRIVATE_COUNT_SENTINEL']=1
    elif case=='negative': counts['changed']=-1
    elif case=='boolean': counts['changed']=True
    elif case=='float': counts['changed']=1.0
    elif case=='text': counts['changed']='PRIVATE_TEXT_SENTINEL'
    elif case=='huge': counts['changed']=1025
    elif case=='sum': counts['changed']=1024
    elif case=='unavailable_counts': aggregate['comparison_state']='UNAVAILABLE'
    elif case=='not_comparable_counts': aggregate['comparison_state']='NOT_COMPARABLE'
    elif case=='no_pairs': counts['changed']=counts['unchanged']=0
    elif case=='null_pair': counts['changed']=None
    elif case=='array': aggregate=[]
    elif case=='scalar': aggregate='PRIVATE_SCALAR_SENTINEL'
    raw=json.dumps(aggregate).encode()
    if case=='duplicate': raw=b'{"schema_version":"1","schema_version":"PRIVATE_DUP_SENTINEL"}'
    elif case=='nested_duplicate': raw=b'{"counts":{"changed":1,"changed":2}}'
    elif case=='nan': raw=b'{"counts":{"changed":NaN}}'
    elif case=='invalid_utf8': raw=b'\xffPRIVATE_UTF8_SENTINEL'
    elif case=='bad_json': raw=b'{PRIVATE_BAD_SENTINEL'
    elif case=='deep': raw=b'{"nested":'+b'['*40+b'0'+b']'*40+b'}'
    elif case=='oversize': raw+=b' '*4096
    elif case=='invalid_unicode': raw=b'{"state":"\\ud800"}'
    source.write_bytes(raw)
    for args in ([],['--output','rejected.html']):
        result=receive(tmp_path,source.name,*args)
        assert result.returncode==2 and not result.stdout
        assert ('invalid or unreadable aggregate JSON' in result.stderr or
                'unsupported or inconsistent coverage aggregate schema' in result.stderr)
        assert 'PRIVATE_' not in result.stderr and 'Traceback' not in result.stderr
        assert source.read_bytes()==raw and set(p.name for p in tmp_path.iterdir())=={source.name}


@pytest.mark.parametrize('case', ['missing','symlink','fifo','directory','existing','hardlink','dangling',
    'same','suffix','parent','multiple_inputs','multiple_outputs','other_mode','no_site'])
def test_recipient_local_path_and_mode_refusals(tmp_path,case):
    source=tmp_path/'received.json';source.write_text(json.dumps(canonical())); output=tmp_path/'summary.html'
    if case=='missing': source=tmp_path/'absent.json'
    elif case=='symlink': source=tmp_path/'alias.json';source.symlink_to(tmp_path/'received.json')
    elif case=='fifo': source=tmp_path/'fifo.json';os.mkfifo(source)
    elif case=='directory': source=tmp_path/'directory.json';source.mkdir()
    elif case=='existing': output.write_bytes(b'KEEP_SENTINEL')
    elif case=='hardlink': os.link(source,output)
    elif case=='dangling': output.symlink_to(tmp_path/'absent.html')
    elif case=='same': output=source
    elif case=='suffix': output=tmp_path/'summary.json'
    elif case=='parent': output=tmp_path/'absent'/'summary.html'
    args=[source,'--output',output]
    if case=='multiple_inputs':args.insert(1,source)
    elif case=='multiple_outputs':args+=['--output',tmp_path/'other.html']
    elif case=='other_mode':args+=['--compare-old',source]
    def snapshot():
        return {p.name:(os.readlink(p) if p.is_symlink() else p.read_bytes() if p.is_file() else p.lstat().st_mode) for p in tmp_path.iterdir()}
    before=snapshot(); result=receive(tmp_path,*args,flags=('-I','-B') if case=='no_site' else ('-I','-S','-B'))
    assert result.returncode==2 and not result.stdout and 'Traceback' not in result.stderr
    assert before==snapshot()


def test_recipient_only_opens_selected_data_and_imports_no_analysis(tmp_path):
    source=tmp_path/'received.json'; decoy=tmp_path/'PRIVATE_DECOY_SENTINEL';decoy.write_text('PRIVATE_CONTENT_SENTINEL')
    aggregate=canonical();aggregate['source_path']=str(decoy);source.write_text(json.dumps(aggregate))
    code='''import sys,runpy,os
script,source,decoy=sys.argv[1:]
def audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        assert os.path.abspath(os.fsdecode(args[0])) != decoy, 'unexpected decoy read'
sys.addaudithook(audit)
sys.argv=[script,'--receive-aggregate',source]
try:runpy.run_path(script,run_name='__main__')
except SystemExit as exc:assert exc.code==2
assert not any(n.split('.')[0] in {'pydantic','pydantic_core','annotated_types','typing_extensions','typing_inspection','langgraph','torch'} for n in sys.modules)
assert 'src.orchestration.visualizer' not in sys.modules and 'src.contracts.execution' not in sys.modules
'''
    result=subprocess.run([sys.executable,'-I','-S','-B','-c',code,str(SCRIPT),str(source),str(decoy)],cwd=tmp_path,capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stderr
    assert 'PRIVATE_' not in result.stdout+result.stderr and decoy.read_text()=='PRIVATE_CONTENT_SENTINEL'
