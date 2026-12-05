"""Author-only preview checks in a disposable, aggregate-only checkout."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = Path("agents/examples/reporting-starter")
FILES = (
    "tools/preview_reviewer_case.py",
    "tools/build_reviewer_independent_exercise.py",
    "tools/build_reviewer_first_look.py",
    "agents/scripts/render_report.py",
    "agents/scripts/review_fixture_expectations.py",
    "agents/scripts/AGGREGATE_PAIR_REVIEW.md",
    "agents/src/orchestration/coverage_comparison.py",
    *(str(SAMPLES / f"{name}.json") for name in ("before", "aggregate", "unavailable", "not-comparable")),
)
AUDIT = r"""
import json, os, runpy, sys
script, arguments, expected_reads = sys.argv[1:]
reads = []
def audit(event, args):
    assert not event.startswith("socket."), "unexpected network operation"
    assert event not in {"os.mkdir", "os.remove", "os.rmdir", "os.rename", "os.link", "os.symlink", "subprocess.Popen"}
    if event == "open":
        assert not args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND), "unexpected write"
        if isinstance(args[0], str) and args[0].endswith(".json"):
            reads.append(os.path.normcase(os.path.realpath(args[0])))
sys.addaudithook(audit)
sys.argv = [script, *json.loads(arguments)]
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit as exc:
    code = exc.code
assert reads == [os.path.normcase(os.path.realpath(p)) for p in json.loads(expected_reads)]
assert not any(n.split(".")[0] in {"pydantic", "pydantic_core", "torch", "langgraph"} for n in sys.modules)
raise SystemExit(code)
"""


class DraftTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="sentinel draft ")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.mini = root / "minimal review checkout"
        self.cwd = root / "contributor scratch"
        self.cwd.mkdir()
        self.script = self.mini / FILES[0]
        for name in FILES:
            dest = self.mini / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((ROOT / name).read_bytes())
        (self.cwd / "decoy.json").write_bytes(b"FABRICATED_DECOY")

    def snapshot(self):
        return {str(p): p.read_bytes() for root in (self.mini, self.cwd)
                for p in root.rglob("*") if p.is_file()}

    def run_draft(self, args, reads):
        before = self.snapshot()
        direct = subprocess.run([sys.executable, "-I", "-S", "-B", str(self.script), *args],
                                cwd=self.cwd, capture_output=True, timeout=20)
        audited = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", AUDIT, str(self.script),
                                  json.dumps(args), json.dumps([str(self.mini / SAMPLES / f"{n}.json") for n in reads])],
                                 cwd=self.cwd, capture_output=True, timeout=20)
        self.assertEqual((audited.returncode, audited.stdout, audited.stderr),
                         (direct.returncode, direct.stdout, direct.stderr))
        self.assertEqual(self.snapshot(), before)
        return direct

    @staticmethod
    def args(second, state, mode, explanation=None, first="aggregate"):
        return ["--first", first, "--second", second, "--expected-state", state,
                "--expected-differences", mode, "--explanation-state", explanation or state]

    def test_worked_case_change_and_repair(self):
        first = self.run_draft(self.args("before", "COMPARABLE", "arithmetic"), ["aggregate", "before"])
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertIn(b"Changed recorded state: 2 | 0 | -2", first.stdout)
        draft = self.run_draft(self.args("not-comparable", "COMPARABLE", "arithmetic"), ["aggregate", "not-comparable"])
        self.assertEqual(draft.returncode, 1)
        self.assertEqual(draft.stdout, b"")
        for fragment in (b"Expected second state", b"Expected difference mode", b"Selected explanation state"):
            self.assertIn(fragment, draft.stderr)
        repaired = self.run_draft(self.args("not-comparable", "NOT_COMPARABLE", "withheld"), ["aggregate", "not-comparable"])
        self.assertEqual(repaired.returncode, 0, repaired.stderr)
        self.assertIn(b"Changed recorded state: 2 | Not established | Not established", repaired.stdout)
        self.assertIn(b"Old only: 1 | 0 | Not established", repaired.stdout)
        self.assertIn(b"Comparison withheld: 7 | 1 | Not established", repaired.stdout)
        self.assertIn(b"Authored explanation excerpt", repaired.stdout)
        unavailable = self.run_draft(self.args("unavailable", "UNAVAILABLE", "withheld"), ["aggregate", "unavailable"])
        self.assertEqual(unavailable.returncode, 0, unavailable.stderr)
        self.assertIn(b"Old only: 1 | Not established | Not established", unavailable.stdout)
        # Complete output parity on native Windows and POSIX, excluding only
        # the platform's text-stream newline encoding.
        for result, digest in zip((first, repaired, unavailable), (
            "0ea2cb25c5676d11038ac4dfae5e317ffdd1495e4573877b3a607690c9c481a4",
            "56fadf0748c8a37310f57c53be9f2005b14d3c8d8325dd215ac6c0827a6b8a7a",
            "e315a81acb9963686b7df67ada611f2b40ded0bb406475c18104a7a79c1c683c",
        )):
            self.assertEqual(hashlib.sha256(result.stdout.replace(os.linesep.encode(), b"\n")).hexdigest(), digest)
            self.assertEqual(result.stderr, b"")
            self.assertNotIn(b"example_", result.stdout)
            self.assertNotIn(b"input_digest", result.stdout)
            self.assertNotIn(b"FABRICATED_DECOY", result.stdout)

    def test_single_stale_explanation_and_invalid_selection(self):
        result = self.run_draft(self.args("not-comparable", "NOT_COMPARABLE", "withheld", "UNAVAILABLE"),
                                ["aggregate", "not-comparable"])
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, b"")
        self.assertIn(b"Selected explanation state", result.stderr)
        for args in (self.args("aggregate", "COMPARABLE", "arithmetic"),
                     self.args("FABRICATED_DECOY", "COMPARABLE", "arithmetic"),
                     self.args("before", "COMPARABLE", "arithmetic") + ["--second", "before"]):
            with self.subTest(args=args):
                result = self.run_draft(args, [])
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, b"")
                self.assertNotIn(b"FABRICATED_DECOY", result.stderr)

    def test_malformed_and_valid_but_contradictory_summary(self):
        sample = self.mini / SAMPLES / "not-comparable.json"
        raw = sample.read_bytes()
        sample.write_bytes(b"{FABRICATED_INVALID")
        result = self.run_draft(self.args("not-comparable", "NOT_COMPARABLE", "withheld"),
                                ["aggregate", "not-comparable"])
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, b"")
        self.assertNotIn(b"FABRICATED_INVALID", result.stderr)
        value = json.loads(raw)
        value["counts"]["old_only"] = 1  # Valid v1, contradicts the authored single-row case.
        sample.write_text(json.dumps(value), encoding="utf-8")
        result = self.run_draft(self.args("not-comparable", "NOT_COMPARABLE", "withheld"),
                                ["aggregate", "not-comparable"])
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, b"")
        self.assertIn(b"Authored scope-mismatch expectation", result.stderr)

    def test_conflicting_authored_expectation(self):
        authority = self.mini / "agents/scripts/review_fixture_expectations.py"
        text = authority.read_text(encoding="utf-8")
        authority.write_text(text.replace('"example_scope_mismatch": ("withheld", None, None)',
                                         '"example_scope_mismatch": ("changed", None, None)'), encoding="utf-8")
        result = self.run_draft(self.args("not-comparable", "NOT_COMPARABLE", "withheld"),
                                ["aggregate", "not-comparable"])
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, b"")
        self.assertIn(b"Authored full-pair group totals", result.stderr)


if __name__ == "__main__":
    unittest.main()
