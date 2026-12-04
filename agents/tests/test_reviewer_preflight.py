"""Read-only reviewer diagnostics; no fake wheel is imported or installed."""

import hashlib
import importlib.util
import os
import subprocess
import sys
import venv
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts/render_report.py'
SPEC = importlib.util.spec_from_file_location('reviewer_preflight', ROOT/'scripts/reviewer_preflight.py')
preflight = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = preflight
SPEC.loader.exec_module(preflight)
pytestmark = pytest.mark.skipif(not preflight._supported_platform(), reason='qualified CPython 3.12 Linux reviewer scope')


def metadata(site, pin, version=None, *, header_version=None):
    version = version or pin.version
    directory = site/f'{pin.name.replace("-", "_")}-{version}.dist-info'
    directory.mkdir()
    (directory/'METADATA').write_text(f'Metadata-Version: 2.1\nName: {pin.name}\nVersion: {header_version or version}\n\n')
    return directory


def cli(python, cwd, *args, flags=('-I','-S','-B')):
    return subprocess.run([str(python), *flags, str(SCRIPT), '--preflight', *map(str,args)], cwd=cwd,
                          capture_output=True,text=True,timeout=20)


@pytest.fixture
def selected(tmp_path):
    root=tmp_path/'reviewer';venv.EnvBuilder(with_pip=False,system_site_packages=False).create(root)
    return root/'bin/python', root/'lib/python3.12/site-packages'


def test_pins_derived_from_published_lock():
    pins=preflight._pins()
    assert len(pins)==5 and {p.name for p in pins}==preflight._REQUIRED
    assert all(len(p.digest)==64 and p.wheel.endswith('.whl') for p in pins)


def test_empty_environment_then_metadata_ready_without_package_execution(selected,tmp_path):
    python,site=selected
    result=cli(python,tmp_path)
    assert result.returncode==2 and 'Runtime: RUNTIME_BLOCKED' in result.stdout
    assert result.stdout.count(': MISSING')==5 and 'NOT_CHECKED' in result.stdout
    assert result.stdout.count('Next action:')==1
    for pin in preflight._pins():metadata(site,pin)
    # Metadata alone cannot prove imports; this canary would write only in this
    # disposable directory if site startup ran. -S prevents it.
    marker=tmp_path/'must-not-exist'
    (site/'diagnostic_canary.pth').write_text(f'import pathlib; pathlib.Path({str(marker)!r}).touch()\n')
    result=cli(python,tmp_path)
    assert result.returncode==0 and 'RUNTIME_READY (metadata only)' in result.stdout
    assert result.stdout.count('MATCHED_METADATA')==5 and 'not wheel provenance, import validation or a verified installation' in result.stdout
    assert not marker.exists() and not result.stderr
    assert result.stdout.count('Next action:')==1
    assert not list(site.rglob('__pycache__'))


@pytest.mark.parametrize('case', ['wrong_version','wrong_header','duplicate','missing_metadata','symlink_metadata','symlink_folder','oversize','duplicate_header'])
def test_metadata_mismatch_is_not_ready(selected,tmp_path,case):
    python,site=selected; pins=preflight._pins(); pin=pins[0]
    for other in pins[1:]:metadata(site,other)
    if case=='wrong_version':metadata(site,pin,'0.0.0')
    elif case=='wrong_header':metadata(site,pin,header_version='0.0.0')
    elif case=='duplicate':metadata(site,pin);metadata(site,pin,'0.0.0')
    else:
        folder=metadata(site,pin); path=folder/'METADATA'
        if case=='missing_metadata':path.unlink()
        elif case=='symlink_metadata':path.unlink();decoy=tmp_path/'decoy';decoy.write_text('PRIVATE_SENTINEL');path.symlink_to(decoy)
        elif case=='symlink_folder':path.unlink();folder.rmdir();decoy=tmp_path/'decoy';decoy.mkdir();folder.symlink_to(decoy,target_is_directory=True)
        elif case=='oversize':path.write_bytes(b'x'*(preflight._MAX_METADATA+1))
        elif case=='duplicate_header':path.write_text(f'Name: {pin.name}\nVersion: {pin.version}\nVersion: 0.0.0\n')
    result=cli(python,tmp_path)
    assert result.returncode==2 and f'{pin.name}: MISMATCHED' in result.stdout
    assert 'RUNTIME_READY' not in result.stdout and 'PRIVATE_SENTINEL' not in result.stdout
    assert result.stdout.count('Next action:')==1


def test_explicit_incomplete_and_fake_wheelhouse_is_never_executed(selected,tmp_path):
    python,site=selected; wheelhouse=tmp_path/'wheels';wheelhouse.mkdir();pins=preflight._pins()
    result=cli(python,tmp_path,'--wheelhouse',wheelhouse)
    assert result.returncode==2 and 'WHEEL_SET_INCOMPLETE' in result.stdout
    assert result.stdout.count(': MISSING')==10
    fake=wheelhouse/pins[0].wheel;fake.write_bytes(b'FABRICATED NOT A WHEEL')
    unrelated=wheelhouse/'unrelated.txt';unrelated.write_bytes(b'PRIVATE_SENTINEL')
    before={p.name:p.read_bytes() for p in wheelhouse.iterdir()}
    result=cli(python,tmp_path,'--wheelhouse',wheelhouse)
    assert result.returncode==2 and 'WHEEL_SET_MISMATCHED' in result.stdout
    assert result.stdout.count('MISMATCHED')==2 # aggregate and one file
    assert 'PRIVATE_SENTINEL' not in result.stdout and 'FABRICATED NOT A WHEEL' not in result.stdout
    assert before=={p.name:p.read_bytes() for p in wheelhouse.iterdir()}
    assert not list(site.iterdir())
    for pin in pins:metadata(site,pin)
    result=cli(python,tmp_path,'--wheelhouse',wheelhouse)
    assert result.returncode==2 and 'RUNTIME_READY (metadata only)' in result.stdout and 'WHEEL_SET_MISMATCHED' in result.stdout
    assert result.stdout.count('Next action:')==1


def test_bounded_hash_control_with_explicit_synthetic_pin(tmp_path):
    # Unit control for hash equality only; never claims this file is an approved wheel.
    data=b'benign synthetic hash control';file=tmp_path/'synthetic.whl';file.write_bytes(data)
    pin=preflight.Pin('synthetic','0','synthetic.whl',hashlib.sha256(data).hexdigest())
    assert preflight._wheel_states(tmp_path,(pin,))=={'synthetic':'MATCHED_LOCK_HASH'}
    file.write_bytes(data+b'changed');assert preflight._wheel_states(tmp_path,(pin,))=={'synthetic':'MISMATCHED'}
    file.unlink();assert preflight._wheel_states(tmp_path,(pin,))=={'synthetic':'MISSING'}
    file.symlink_to(tmp_path/'absent');assert preflight._wheel_states(tmp_path,(pin,))=={'synthetic':'MISMATCHED'}
    file.unlink();os.mkfifo(file);assert preflight._wheel_states(tmp_path,(pin,))=={'synthetic':'MISMATCHED'}
    file.unlink()
    with file.open('wb') as out:out.truncate(preflight._MAX_WHEEL+1)
    assert preflight._wheel_states(tmp_path,(pin,))=={'synthetic':'MISMATCHED'}


def test_explicit_wheelhouse_unavailable(selected,tmp_path):
    python,_=selected
    result=cli(python,tmp_path,'--wheelhouse',tmp_path/'missing')
    assert result.returncode==2 and 'WHEELHOUSE_UNAVAILABLE' in result.stdout
    assert result.stdout.count('Next action:')==1


def test_requires_no_site_mode_and_rejects_render_args(selected,tmp_path):
    python,_=selected
    result=cli(python,tmp_path,flags=('-I','-B'))
    assert result.returncode==2 and 'INSPECTION_MODE_REQUIRED' in result.stdout
    result=cli(python,tmp_path,'--demo','--output','not-created.html')
    assert result.returncode==2 and not (tmp_path/'not-created.html').exists()


def test_refuses_system_site_packages(selected,tmp_path):
    python,_=selected;cfg=python.parent.parent/'pyvenv.cfg'
    cfg.write_text(cfg.read_text().replace('include-system-site-packages = false','include-system-site-packages = true'))
    result=cli(python,tmp_path)
    assert result.returncode==2 and 'ISOLATED_ENVIRONMENT_REQUIRED' in result.stdout


@pytest.mark.parametrize('condition', ['interpreter','platform','architecture','libc','bits'])
def test_platform_scope_controls(monkeypatch,condition):
    if condition=='interpreter':monkeypatch.setattr(sys,'version_info',(3,13,0))
    elif condition=='platform':monkeypatch.setattr(sys,'platform','win32')
    elif condition=='architecture':monkeypatch.setattr(os,'uname',lambda: type('U',(),{'machine':'aarch64'})())
    elif condition=='libc':monkeypatch.setattr(os,'confstr',lambda _: 'glibc 2.16')
    elif condition=='bits':monkeypatch.setattr(sys,'maxsize',2**31-1)
    assert not preflight._supported_platform()


def test_lock_mismatch_refused_without_loading_packages(tmp_path):
    (tmp_path/'poetry.lock').write_bytes((ROOT/'poetry.lock').read_bytes())
    pins=(ROOT/'requirements-report-reviewer.txt').read_text();(tmp_path/'requirements-report-reviewer.txt').write_text(pins.replace('pydantic==2.12.5','pydantic==0.0.0'))
    with pytest.raises(preflight.DiagnosticError):preflight._pins(tmp_path)
