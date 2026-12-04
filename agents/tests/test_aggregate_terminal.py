"""Dependency-free terminal recipient: shared vocabulary and closed schema."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT/'agents/scripts/render_report.py'
sys.path.insert(0,str(ROOT/'agents'))
from src.orchestration.coverage_comparison import coverage_summary_html, coverage_summary_text


def aggregate(state='COMPARABLE'):
    counts = dict(changed=2, unchanged=1, old_only=1, new_only=1, withheld=7)
    if state=='NOT_COMPARABLE': counts.update(changed=None,unchanged=None,old_only=0,new_only=0,withheld=1)
    elif state=='UNAVAILABLE': counts=dict.fromkeys(counts)
    return dict(schema_version='1', comparison_state=state,
                scope_limitation='Recorded dependency input scope only; counts are not findings, assurance or permission to share.', counts=counts)


def cli(cwd,*args):
    return subprocess.run([sys.executable,'-I','-S','-B',str(SCRIPT),'--receive-aggregate',*map(str,args)],cwd=cwd,capture_output=True,text=True,timeout=15)


@pytest.mark.parametrize('state',['COMPARABLE','NOT_COMPARABLE','UNAVAILABLE'])
def test_terminal_parity_and_no_output(tmp_path,state):
    value=aggregate(state);source=tmp_path/'received.json';source.write_text(json.dumps(value));before=source.read_bytes()
    result=cli(tmp_path,source.name,'--terminal');assert result.returncode==0 and not result.stderr
    assert result.stdout==coverage_summary_text(value)
    html=coverage_summary_html(value)
    labels=('Changed recorded state','Unchanged recorded state','Old only','New only','Comparison withheld')
    for label,count in zip(labels,value['counts'].values()):
        display='Not established' if count is None else str(count)
        assert f'{label}: {display}\n' in result.stdout
        assert f'{label}</th><td>{display}</td>' in html
    assert f'Comparison state: {state}' in result.stdout
    assert value['scope_limitation'] in result.stdout
    assert 'not a findings report, assurance assessment or sharing approval' in result.stdout
    assert 'Not established is not zero.' in result.stdout
    assert source.read_bytes()==before and set(p.name for p in tmp_path.iterdir())=={source.name}


@pytest.mark.parametrize('kind',['extra','version','bad_state','bool','float','negative','oversize','malformed','duplicate','inconsistent','raw_report','nonfinite','invalid_unicode'])
def test_terminal_invalid_input_never_echoed(tmp_path,kind):
    value=aggregate();source=tmp_path/'received.json'
    if kind=='extra':value['PRIVATE_SENTINEL']='PRIVATE_PATH_SENTINEL'
    elif kind=='version':value['schema_version']='PRIVATE_VERSION_SENTINEL'
    elif kind=='bad_state':value['comparison_state']='PRIVATE_STATE_SENTINEL'
    elif kind=='bool':value['counts']['changed']=True
    elif kind=='float':value['counts']['changed']=1.0
    elif kind=='negative':value['counts']['changed']=-1
    elif kind=='inconsistent':value['comparison_state']='UNAVAILABLE'
    elif kind=='raw_report':value={'contract_address':'PRIVATE_SENTINEL','tool_status':{}}
    raw=json.dumps(value).encode()
    if kind=='oversize':raw+=b' '*4096
    elif kind=='malformed':raw=b'{PRIVATE_SENTINEL'
    elif kind=='duplicate':raw=b'{"schema_version":"1","schema_version":"PRIVATE_SENTINEL"}'
    elif kind=='nonfinite':raw=b'{"counts":{"changed":NaN}}'
    elif kind=='invalid_unicode':raw=b'{"state":"\\ud800"}'
    source.write_bytes(raw);result=cli(tmp_path,source.name,'--terminal')
    assert result.returncode==2 and not result.stdout
    assert 'PRIVATE_' not in result.stderr and 'Traceback' not in result.stderr
    assert source.read_bytes()==raw and set(p.name for p in tmp_path.iterdir())=={source.name}


@pytest.mark.parametrize('args',[['--terminal','--output','PRIVATE_PATH.html'],['--terminal','PRIVATE_PATH.json'],['--terminal','--PRIVATE_OPTION']])
def test_terminal_argument_conflicts_fixed_refusal(tmp_path,args):
    source=tmp_path/'received.json';source.write_text(json.dumps(aggregate()))
    result=cli(tmp_path,source.name,*args)
    assert result.returncode==2 and not result.stdout
    assert result.stderr=='ERROR: invalid recipient arguments; use --receive-aggregate --help\n'
    assert set(p.name for p in tmp_path.iterdir())=={source.name}


def test_terminal_no_package_imports_or_network_or_writes(tmp_path):
    source=tmp_path/'received.json';source.write_text(json.dumps(aggregate()))
    code='''import os,runpy,sys
script,source=sys.argv[1:]; reads=[]
def audit(event,args):
    assert not event.startswith('socket.'), 'network operation'
    if event=='open':
        assert not args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND), 'write operation'
        if isinstance(args[0],str) and args[0].endswith('.json'): reads.append(os.path.abspath(args[0]))
sys.addaudithook(audit);sys.argv=[script,'--receive-aggregate',source,'--terminal']
try:runpy.run_path(script,run_name='__main__')
except SystemExit as exc:assert exc.code==0
assert reads==[os.path.abspath(source)]
assert {n for n in sys.modules if n.startswith('src.')}=={'src.orchestration','src.orchestration.coverage_comparison'}
assert not any(n.split('.')[0] in {'pydantic','pydantic_core','annotated_types','typing_extensions','typing_inspection','torch','langgraph'} for n in sys.modules)
'''
    result=subprocess.run([sys.executable,'-I','-S','-B','-c',code,str(SCRIPT),str(source)],cwd=tmp_path,capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stderr
    assert result.stdout==coverage_summary_text(aggregate())
