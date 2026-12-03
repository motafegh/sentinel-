"""Offline test-harness regression: real pytest, no AGENTS runtime imports."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


FLAG = "AGENTS_DISABLE_LLM"
CONFTEST = Path(__file__).with_name("conftest.py")
CANARY = '''import os

assert os.environ.get("AGENTS_DISABLE_LLM") == "1", "collection default"


def test_default():
    assert os.environ["AGENTS_DISABLE_LLM"] == "1"


def test_explicit_local_override(monkeypatch):
    monkeypatch.setenv("AGENTS_DISABLE_LLM", "0")
    assert os.environ["AGENTS_DISABLE_LLM"] == "0"


def test_default_restored_after_override():
    assert os.environ["AGENTS_DISABLE_LLM"] == "1"
'''
DRIVER = '''import os
import sys
import pytest

flag = "AGENTS_DISABLE_LLM"
previous = os.environ.get(flag)
code = pytest.main(sys.argv[1:])
assert os.environ.get(flag) == previous, "caller environment not restored"
raise SystemExit(code)
'''


@pytest.mark.parametrize("inherited", [None, "", "0", "false", "1", "yes"])
@pytest.mark.parametrize("collection_error", [False, True])
def test_offline_session_default_and_cleanup(tmp_path, inherited, collection_error):
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "conftest.py").write_bytes(CONFTEST.read_bytes())
    config = suite / "pytest.ini"
    config.write_text("[pytest]\n", encoding="utf-8")
    canary = suite / "test_canary.py"
    canary.write_text(
        CANARY + ('\nraise RuntimeError("intentional collection error")\n' if collection_error else ""),
        encoding="utf-8",
    )
    home = tmp_path / "home"
    home.mkdir()
    # The child has no runtime paths, credentials, dotenv or third-party plugins.
    # Invoke from outside the suite to avoid ambient working-directory reliance.
    env = {
        "HOME": str(home),
        "PATH": os.defpath,
        "LANG": "C.UTF-8",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    }
    if inherited is not None:
        env[FLAG] = inherited
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", DRIVER, "-q", "-c", str(config),
         "-p", "no:cacheprovider", "--confcutdir", str(suite),
         "--basetemp", str(tmp_path / "pytest"), str(canary)],
        cwd=home, env=env, capture_output=True, text=True, timeout=30,
        check=False,
    )
    expected = pytest.ExitCode.INTERRUPTED if collection_error else pytest.ExitCode.OK
    assert result.returncode == expected, result.stdout + result.stderr
    assert "caller environment not restored" not in result.stderr
    if collection_error:
        assert "intentional collection error" in result.stdout
        assert "collection default" not in result.stdout
    else:
        assert "3 passed" in result.stdout
