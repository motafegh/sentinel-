"""Portable fabricated-note pairing, without fixtures, guide or explanation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
CODE = "20BA6163-03B4B29D-20ED4CFB-335E1AE4"
WRONG = "DB4C5D62-130CA47D-6581C3CC-807EDE39"
HEADER = f"Sentinel fabricated reviewer note v1\nHandoff code: {CODE}\nPre-reveal judgment:\n"
JUDGMENT = "Fabricated count note: zero presence counts.\nیادداشت ساختگی"
AUDIT = r"""
import json, os, runpy, sys
script, arguments, expected_reads = sys.argv[1:]
reads = []
def audit(event, args):
    assert not event.startswith("socket."), "unexpected network"
    assert event not in {"os.mkdir", "os.remove", "os.rename", "os.rmdir", "os.link", "os.symlink", "subprocess.Popen"}
    if event == "open":
        assert not args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND), "unexpected write"
        if isinstance(args[0], str) and args[0].lower().endswith((".txt", ".html", ".md", ".json")):
            reads.append(os.path.normcase(os.path.realpath(args[0])))
sys.addaudithook(audit)
sys.argv = [script, *json.loads(arguments)]
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit as exc:
    code = exc.code
assert reads == [os.path.normcase(os.path.realpath(p)) for p in json.loads(expected_reads)]
assert not any(n in sys.modules for n in ("preview_reviewer_case", "build_reviewer_independent_exercise", "review_fixture_expectations"))
raise SystemExit(code)
"""


class NoteTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="sentinel note ")
        self.addCleanup(temp.cleanup)
        self.scratch = Path(temp.name)
        self.script = self.scratch / "reviewer_note.py"
        self.script.write_bytes((ROOT / "tools/reviewer_note.py").read_bytes())
        self.note = self.scratch / "reviewer's note.txt"

    def run_check(self, arguments, expected, reads):
        result = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", AUDIT,
                                 str(self.script), json.dumps(arguments), json.dumps([str(p) for p in reads])],
                                cwd=self.scratch, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, expected, result.stderr)
        direct = subprocess.run([sys.executable, "-I", "-S", "-B", str(self.script), *arguments],
                                cwd=self.scratch, capture_output=True, timeout=20)
        self.assertEqual((result.returncode, result.stdout, result.stderr),
                         (direct.returncode, direct.stdout, direct.stderr))
        self.assertNotIn(b"Fabricated count note", result.stdout + result.stderr)
        self.assertNotIn(CODE.encode(), result.stdout + result.stderr)
        self.assertNotIn(WRONG.encode(), result.stdout + result.stderr)
        if expected:
            self.assertEqual(result.stdout, b"")
        else:
            self.assertIn(b"judgment, timing, authorship and independence are not verified", result.stdout)
            self.assertEqual(result.stderr, b"")
        return result

    def check(self, expected, code=CODE, path=None, reads=None):
        selected = self.note if path is None else path
        before = self.note.read_bytes() if self.note.exists() else None
        result = self.run_check(["--check", str(selected), "--handoff-code", code], expected,
                                [selected] if reads is None else reads)
        if before is not None:
            self.assertEqual(self.note.read_bytes(), before)
        return result

    def test_round_trip_and_mismatch_without_answer(self):
        for bom in (b"", b"\xef\xbb\xbf"):
            for newline in ("\n", "\r\n"):
                self.note.write_bytes(bom + (HEADER + JUDGMENT + "\n").replace("\n", newline).encode("utf-8"))
                self.check(0)
                result = self.check(1, WRONG)
                self.assertIn(b"do not associate this note", result.stderr)
        self.assertEqual(set(self.scratch.iterdir()), {self.script, self.note})

    def test_malformed_and_size_limits(self):
        for raw in (HEADER.encode(), (HEADER + " \t\n").encode(),
                    (HEADER.replace("v1", "v2") + JUDGMENT).encode(),
                    (HEADER.replace(CODE, "INVALID") + JUDGMENT).encode(),
                    (HEADER.replace("Pre-reveal judgment:", "Post-reveal judgment:") + JUDGMENT).encode(),
                    (HEADER + JUDGMENT + "\x00").encode(),
                    (HEADER + JUDGMENT + "\r").encode(), HEADER.encode() + b"\xff",
                    (HEADER + "x" * (8193 - len(HEADER))).encode()):
            with self.subTest(length=len(raw)):
                self.note.write_bytes(raw)
                self.check(2)
        self.note.write_bytes((HEADER + "x" * (8192 - len(HEADER))).encode())
        self.check(0)

    def test_selection_refusal(self):
        self.check(2, reads=[])
        self.note.write_bytes((HEADER + JUDGMENT).encode())
        self.check(2, "INVALID", reads=[])
        self.run_check(["--check", str(self.note), "--handoff-code", CODE, "extra"], 2, [])
        self.check(2, path=self.script, reads=[])
        directory = self.scratch / "directory.txt"
        directory.mkdir()
        self.check(2, path=directory, reads=[])
        if os.name == "posix":
            alias = self.scratch / "alias.txt"
            alias.symlink_to(self.note)
            self.check(2, path=alias, reads=[])
            fifo = self.scratch / "fifo.txt"
            os.mkfifo(fifo)
            self.check(2, path=fifo, reads=[])
        self.assertFalse((self.scratch / "absent.txt").exists())


if __name__ == "__main__":
    unittest.main()
