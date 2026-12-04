"""Exercise the owned prerequisite expressions without importing integration code."""

import ast
import os
from pathlib import Path
import subprocess
import sys

import pytest


INTEGRATION = Path(__file__).with_name("test_e2e_integration.py")
MARKS = {"requires_teacher", "requires_ezkl_artifacts"}
TEACHER = "ml/checkpoints/GCB-P1-Run12-v3dospatched-20260613_FINAL.pt"
COMPILED = "zkml/ezkl/model.compiled"
KEY = "zkml/ezkl/proving_key.pk"


def marker_source():
    source = INTEGRATION.read_text(encoding="utf-8")
    assignments = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in MARKS | {"REPO_ROOT"}:
                assignments[target.id] = ast.get_source_segment(source, node)
    assert MARKS <= assignments.keys()
    return "\n".join(assignments.values())


def markers(root, paths):
    for relative in paths:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("harmless presence marker\n", encoding="utf-8")


@pytest.mark.parametrize("outside", [False, True], ids=["root", "outside"])
@pytest.mark.parametrize("layout, expected", [
    ("present", 2), ("absent", 0), ("partial", 1), ("decoy", 0),
])
def test_prerequisite_markers(tmp_path, outside, layout, expected):
    root = tmp_path / "checkout"
    suite = root / "zkml/tests"
    suite.mkdir(parents=True)
    other = tmp_path / "outside"
    other.mkdir()
    if layout == "present":
        markers(root, [TEACHER, COMPILED, KEY])
    elif layout == "partial":
        markers(root, [TEACHER, COMPILED])
    elif layout == "decoy":
        markers(other, [TEACHER, COMPILED, KEY])
    config = suite / "pytest.ini"
    config.write_text("[pytest]\n", encoding="utf-8")
    canary = suite / "test_canary.py"
    canary.write_text(
        "from pathlib import Path\nimport pytest\n" + marker_source() + '''
@requires_teacher
def test_teacher():
    assert True

@requires_ezkl_artifacts
def test_artifacts():
    assert True

@pytest.mark.skip(reason="policy: integration withheld")
def test_policy():
    pytest.fail("policy-excluded body ran")
''', encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-m", "pytest", "-q", "-rs", "-c", str(config),
         "-p", "no:cacheprovider", "--confcutdir", str(suite),
         "--basetemp", str(tmp_path / "inner"), str(canary)],
        cwd=other if outside else root,
        env={"HOME": str(other), "PATH": os.defpath, "LANG": "C.UTF-8",
             "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True, text=True, timeout=30, check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "policy: integration withheld" in output, output
    assert f"{3 - expected} skipped" in output, output
    if expected:
        assert f"{expected} passed" in output, output
    assert ("Teacher checkpoint not available" in output) == (expected == 0), output
    assert ("EZKL artifacts not generated" in output) == (expected < 2), output
