"""Keep the optional reviewer wheel set aligned with the existing AGENTS lock."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_WHEELS = {
    'annotated-types': 'annotated_types-0.7.0-py3-none-any.whl',
    'pydantic': 'pydantic-2.12.5-py3-none-any.whl',
    'pydantic-core': 'pydantic_core-2.41.5-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl',
    'typing-extensions': 'typing_extensions-4.15.0-py3-none-any.whl',
    'typing-inspection': 'typing_inspection-0.4.2-py3-none-any.whl',
}


def test_reviewer_exact_lock_wheels_and_dependency_closure():
    lock = tomllib.loads((ROOT / 'poetry.lock').read_text())
    packages = {p['name']: p for p in lock['package'] if p['name'] in EXPECTED_WHEELS}
    seen = set()
    for line in (ROOT / 'requirements-report-reviewer.txt').read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        match = re.fullmatch(r'([a-z-]+)==([0-9.]+) --hash=(sha256:[0-9a-f]{64})', line)
        assert match is not None, 'Only exact locked wheel pins permitted'
        name, version, digest = match.groups()
        assert name in EXPECTED_WHEELS and name not in seen
        seen.add(name)
        package = packages[name]
        assert version == package['version']
        assert {'file': EXPECTED_WHEELS[name], 'hash': digest} in package['files']
    assert seen == set(EXPECTED_WHEELS)
    closure = {'pydantic'}
    while True:
        expanded = closure | {dep for name in closure for dep in packages[name].get('dependencies', {})}
        if expanded == closure:
            break
        closure = expanded
    assert closure == seen
