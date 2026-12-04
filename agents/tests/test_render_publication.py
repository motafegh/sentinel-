"""Complete local publication controls using fabricated report metadata only."""

import errno
import importlib.util
import os
import signal
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'agents/scripts/render_report.py'
FIXTURES = ROOT / 'agents/tests/fixtures/report_comparison'
pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX local publication controls')


def load_script():
    spec = importlib.util.spec_from_file_location('offline_render_publication', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def arguments(kind, destination):
    if kind == 'html':
        return ['--demo', '--output', str(destination)]
    return ['--input', str(FIXTURES/'fabricated-new.json'), '--compare-old',
            str(FIXTURES/'fabricated-old.json'), '--aggregate-json', str(destination)]


def expected_bytes(module, kind):
    if kind == 'html':
        return module._render(module._demo_report())
    old = module._load_report(FIXTURES/'fabricated-old.json')
    new = module._load_report(FIXTURES/'fabricated-new.json')
    return module._render(new, previous_report=old, aggregate_json=True)


def assert_clean(parent, expected):
    assert {p.name for p in parent.iterdir()} == set(expected)


@pytest.mark.parametrize('kind', ['html', 'json'])
def test_actual_cli_success_and_no_clobber(tmp_path, kind):
    dest = tmp_path/f'output.{kind}'
    before = {p: p.read_bytes() for p in FIXTURES.glob('fabricated-*.json')}
    args = [sys.executable, '-I', '-B', str(SCRIPT), *arguments(kind,dest)]
    result = subprocess.run(args,cwd=tmp_path,text=True,capture_output=True,timeout=15)
    assert result.returncode == 0, result.stderr
    original = dest.read_bytes()
    assert original == expected_bytes(load_script(),kind)
    assert stat.S_IMODE(dest.stat().st_mode) == 0o600
    assert dest.stat().st_nlink == 1
    assert_clean(tmp_path,[dest.name])
    result = subprocess.run(args,cwd=tmp_path,text=True,capture_output=True,timeout=15)
    assert result.returncode == 2 and 'output already exists' in result.stderr
    assert dest.read_bytes() == original
    assert_clean(tmp_path,[dest.name])
    assert before == {p:p.read_bytes() for p in before}


@pytest.mark.parametrize('kind', ['html', 'json'])
@pytest.mark.parametrize('failure', ['write', 'interrupt', 'sync', 'close', 'no_progress'])
def test_main_staged_failures_then_rerun(tmp_path, monkeypatch, capsys, kind, failure):
    module = load_script(); dest = tmp_path/f'output.{kind}'
    expected = expected_bytes(module,kind)
    real_write, real_sync, real_close = os.write, os.fsync, os.close
    calls = []
    def injected_write(fd, data):
        stages = list(tmp_path.glob('.sentinel-render-*'))
        assert len(stages) == 1 and not dest.exists()
        assert stat.S_IMODE(stages[0].stat().st_mode) == 0o700
        assert stat.S_IMODE((stages[0]/'payload').stat().st_mode) == 0o600
        if failure == 'no_progress':
            return 0
        if not calls:
            calls.append(real_write(fd,data[:7]))
            return calls[0]
        if failure == 'write':
            raise OSError(errno.ENOSPC,'fabricated staging failure')
        if failure == 'interrupt':
            signal.raise_signal(signal.SIGINT)
        return real_write(fd,data)
    def injected_sync(fd):
        raise OSError(errno.EIO,'fabricated sync failure')
    def injected_close(fd):
        real_close(fd)
        raise OSError(errno.EIO,'fabricated close failure')
    # Patch only within the staging operation, not input loading or renderer.
    real_stage = module._write_staged
    def stage(path,data):
        with monkeypatch.context() as patch:
            patch.setattr(os,'write',injected_write)
            if failure == 'sync': patch.setattr(os,'fsync',injected_sync)
            if failure == 'close': patch.setattr(os,'close',injected_close)
            return real_stage(path,data)
    with monkeypatch.context() as patch:
        patch.setattr(module,'_write_staged',stage)
        assert module.main(arguments(kind,dest)) == (130 if failure=='interrupt' else 2)
    assert not dest.exists()
    assert_clean(tmp_path,[])
    assert 'interrupted' in capsys.readouterr().err if failure=='interrupt' else True
    assert module.main(arguments(kind,dest)) == 0
    assert dest.read_bytes() == expected
    assert_clean(tmp_path,[dest.name])


@pytest.mark.parametrize('kind', ['html', 'json'])
@pytest.mark.parametrize('conflict', ['file', 'symlink', 'directory', 'hardlink'])
def test_competing_creation_before_real_link(tmp_path,monkeypatch,kind,conflict):
    module = load_script(); dest = tmp_path/f'output.{kind}'
    expected = expected_bytes(module,kind)
    sentinel = tmp_path/'keep'; sentinel.write_bytes(b'fabricated sentinel')
    real_link = os.link
    def racing_link(source,target,**kwargs):
        assert Path(source).read_bytes() == expected
        assert not os.path.lexists(target)
        code = {'file': 'with open(sys.argv[1],"xb") as f: f.write(b"competitor")',
                'symlink': 'os.symlink("missing",sys.argv[1])',
                'directory': 'os.mkdir(sys.argv[1])',
                'hardlink': 'os.link(sys.argv[2],sys.argv[1])'}[conflict]
        subprocess.run([sys.executable,'-I','-B','-c','import os,sys\n'+code,str(target),str(sentinel)],check=True,timeout=15)
        return real_link(source,target,**kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(os,'link',racing_link)
        assert module.main(arguments(kind,dest)) == 2
    assert_clean(tmp_path,[dest.name,sentinel.name])
    assert sentinel.read_bytes() == b'fabricated sentinel'
    if conflict == 'file': assert dest.read_bytes() == b'competitor'
    elif conflict == 'symlink': assert dest.is_symlink() and os.readlink(dest)=='missing'
    elif conflict == 'directory': assert dest.is_dir()
    else: assert dest.samefile(sentinel)
    retry = tmp_path/f'retry.{kind}'
    assert module.main(arguments(kind,retry)) == 0
    assert retry.read_bytes() == expected
    assert_clean(tmp_path,[dest.name,sentinel.name,retry.name])


@pytest.mark.parametrize('error', [errno.EPERM, errno.EXDEV, errno.ENOSPC, errno.EOPNOTSUPP])
def test_unsupported_publication_no_fallback(tmp_path,monkeypatch,error):
    module = load_script(); dest = tmp_path/'output.html'
    def refuse(*args,**kwargs): raise OSError(error,'fabricated link refusal')
    monkeypatch.setattr(os,'link',refuse)
    assert module.main(arguments('html',dest)) == 2
    assert_clean(tmp_path,[])


def test_cleanup_failure_does_not_remove_complete_destination(tmp_path,monkeypatch,capsys):
    module = load_script(); dest = tmp_path/'output.html'
    original_unlink = Path.unlink
    def refuse_payload(path,*args,**kwargs):
        if path.name=='payload': raise PermissionError('fabricated cleanup failure')
        return original_unlink(path,*args,**kwargs)
    expected = expected_bytes(module,'html')
    with monkeypatch.context() as patch:
        patch.setattr(Path,'unlink',refuse_payload)
        assert module.main(arguments('html',dest)) == 0
    assert dest.read_bytes()==expected
    stages=list(tmp_path.glob('.sentinel-render-*')); assert len(stages)==1
    assert (stages[0]/'payload').samefile(dest)
    assert 'cleanup incomplete' in capsys.readouterr().err
    # Test owns this directory and payload; no cleanup of final name.
    (stages[0]/'payload').unlink(); stages[0].rmdir()
    assert dest.read_bytes()==expected and dest.stat().st_nlink==1
    assert_clean(tmp_path,[dest.name])
