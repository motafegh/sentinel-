"""Offline review of authored labels for the built-in fictional comparison only."""

import copy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "agents/scripts/review_fixture_expectations.py"
FIXTURES = ROOT / "agents/tests/fixtures/report_comparison"
sys.path.insert(0, str(SCRIPT.parent))
import review_fixture_expectations as tool

AUDIT = """
import os, runpy, sys
script, scenario, old, new = sys.argv[1:]
reads = []
def audit(event, args):
    assert not event.startswith('socket.'), 'unexpected network operation'
    if event == 'open':
        assert not args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND), 'unexpected write'
        if isinstance(args[0], str) and args[0].endswith('.json'):
            reads.append(os.path.abspath(args[0]))
sys.addaudithook(audit)
sys.argv = [script, '--scenario', scenario]
try:
    runpy.run_path(script, run_name='__main__')
except SystemExit as exc:
    code = exc.code
assert sorted(reads) == sorted([old, new])
raise SystemExit(code)
"""


class Review(unittest.TestCase):
    def test_offline_walkthrough(self):
        paths = [FIXTURES / f"fabricated-{side}.json" for side in ("old", "new")]
        before = [p.read_bytes() for p in paths]
        results = {}
        with tempfile.TemporaryDirectory(prefix="fabricated label review ") as scratch:
            for scenario in ("current", "authored-proposals"):
                args = [sys.executable, "-I", "-B", str(SCRIPT), "--scenario", scenario]
                direct = subprocess.run(args, cwd=scratch, capture_output=True, timeout=30)
                audited = subprocess.run([sys.executable, "-I", "-B", "-c", AUDIT,
                                          str(SCRIPT), scenario, *map(str, paths)],
                                         cwd=scratch, capture_output=True, timeout=30)
                self.assertEqual(direct.returncode, 1, direct.stderr)
                self.assertEqual(audited.returncode, 1, audited.stderr)
                self.assertEqual(direct.stderr, b"")
                self.assertEqual(audited.stderr, b"")
                self.assertEqual(direct.stdout, audited.stdout)
                self.assertEqual(list(Path(scratch).iterdir()), [])
                results[scenario] = direct.stdout.decode()
            for args in ([], ["--scenario", "other"], ["--scenario", "current", "--scenario", "current"],
                         ["--scenario", "current", "--input", "FABRICATED_EXTERNAL"]):
                refused = subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), *args],
                                         cwd=scratch, capture_output=True, timeout=30)
                self.assertEqual(refused.returncode, 2)
                self.assertEqual(refused.stdout, b"")
                self.assertNotIn(b"FABRICATED_EXTERNAL", refused.stderr)
                self.assertEqual(list(Path(scratch).iterdir()), [])
        current, proposed = results["current"], results["authored-proposals"]
        self.assertIn("agreement=24, missing=12, conflict=0, disagreement=0, missing-row=0, unlisted-row=0", current)
        self.assertIn("agreement=24, missing=10, conflict=1, disagreement=1, missing-row=0, unlisted-row=0", proposed)
        self.assertIn("group: conflict; expected [comparison acceptance test (authored): changed; authored teaching proposal (unaccepted): unchanged]; observed [changed]", proposed)
        self.assertIn("old_state: disagreement; expected [authored teaching proposal (unaccepted): CLEAN]; observed [UNAVAILABLE]", proposed)
        self.assertIn("old_state: agreement; expected [authored teaching proposal (unaccepted): FAILED]; observed [FAILED]", proposed)
        for output in results.values():
            for key in tool.EXPECTED:
                self.assertEqual(output.count(f"{tool.PAIR}/{key}\n"), 1)
            for forbidden in ("input_digest", "output_digest", "contract_address", "Invented metadata", str(ROOT)):
                self.assertNotIn(forbidden, output)
            self.assertIn("Agreement is not acceptance.", output)
        self.assertEqual([p.read_bytes() for p in paths], before)

    def test_absent_and_unlisted_rows_do_not_gain_expectations(self):
        expected = copy.deepcopy(tool.EXPECTED)
        actual = tool.observed()
        actual.pop("example_changed")
        actual["FABRICATED_UNLISTED"] = ("changed", "FAILED", "SUCCEEDED")
        output, totals = tool.review(actual, exercise=True)
        self.assertEqual(totals["missing-row"], 3)
        self.assertEqual(totals["unlisted-row"], 1)
        self.assertNotIn("FABRICATED_UNLISTED", output)
        self.assertIn("observed [row absent]", output)
        self.assertEqual(tool.EXPECTED, expected)
        self.assertEqual(tool.review(tool.observed())[1]["missing"], 12)


if __name__ == "__main__":
    unittest.main()
