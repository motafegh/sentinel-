"""Read-only replay of the committed fabricated starter on native Python."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "agents/examples/reporting-starter"
RENDERER = ROOT / "agents/scripts/render_report.py"
STARTER = ROOT / "agents/scripts/prepare_reporting_starter.py"

# The wrapper exercises the same CLI while preventing Python socket operations
# and file writes; it runs only in a fresh subprocess, never in the contributor.
AUDIT = """
import os, runpy, sys
script, source = sys.argv[1:]
reads = []
def audit(event, args):
    assert not event.startswith('socket.'), 'unexpected network operation'
    if event == 'open':
        assert not args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND), 'unexpected write'
        if isinstance(args[0], str) and args[0].endswith('.json'):
            reads.append(os.path.abspath(args[0]))
sys.addaudithook(audit)
sys.argv = [script, '--receive-aggregate', source, '--terminal']
try:
    runpy.run_path(script, run_name='__main__')
except SystemExit as exc:
    code = exc.code
assert reads == [os.path.abspath(source)]
assert {n for n in sys.modules if n.startswith('src.')} == ({
    'src.orchestration', 'src.orchestration.coverage_comparison'} if code == 0 else set())
assert not any(n.split('.')[0] in {'pydantic','pydantic_core','torch','langgraph'} for n in sys.modules)
raise SystemExit(code)
"""


class StarterSamples(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="sentinel starter ")
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.source = self.folder / "sample aggregate.json"
        self.source.write_bytes((SAMPLES / "aggregate.json").read_bytes())

    def run_python(self, *args):
        return subprocess.run([sys.executable, "-I", "-S", "-B", *map(str, args)],
                              cwd=self.folder, capture_output=True, timeout=30)

    def test_native_terminal_exact_content(self):
        expected = (SAMPLES / "summary.txt").read_bytes()
        self.assertNotIn(b"\r", expected)
        original = self.source.read_bytes()
        self.assertNotIn(b"\r", original)
        for args in ((RENDERER, "--receive-aggregate", self.source, "--terminal"),
                     ("-c", AUDIT, RENDERER, self.source)):
            result = self.run_python(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, b"")
            # Python on Windows writes CRLF to a redirected text stream.
            # No content normalization beyond native newline encoding.
            self.assertEqual(result.stdout, expected.replace(b"\n", os.linesep.encode()))
            self.assertEqual(self.source.read_bytes(), original)
            self.assertEqual(list(self.folder.iterdir()), [self.source])

    def test_malformed_refusal_has_no_side_effects(self):
        raw = b"{FABRICATED_PRIVATE_VALUE"
        self.source.write_bytes(raw)
        for args in ((RENDERER, "--receive-aggregate", self.source, "--terminal"),
                     ("-c", AUDIT, RENDERER, self.source)):
            result = self.run_python(*args)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, b"")
            self.assertEqual(result.stderr, b"ERROR: invalid or unreadable aggregate JSON (regular file, at most 4 KiB)" + os.linesep.encode())
            self.assertEqual(self.source.read_bytes(), raw)
            self.assertEqual(list(self.folder.iterdir()), [self.source])

    @unittest.skipUnless(os.name == "nt", "native Windows creation refusal")
    def test_windows_creation_stays_refused(self):
        output = self.folder / "new.html"
        result = self.run_python(RENDERER, "--receive-aggregate", self.source, "--output", output)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, b"")
        self.assertIn(b"POSIX", result.stderr)
        result = self.run_python(STARTER, "--scenario", "fabricated-coverage-comparison",
                                 "--output-dir", self.folder / "new starter")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(list(self.folder.iterdir()), [self.source])
        self.assertEqual(self.source.read_bytes(), (SAMPLES / "aggregate.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
