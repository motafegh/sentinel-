"""Read-only replay of the committed fabricated starter on native Python."""

import hashlib
import json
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


# Both successful and refused pair journeys are audited, not just positive output.
PAIR_AUDIT = """
import json, os, runpy, sys
script, arguments, expected_reads = sys.argv[1:]
reads = []
def audit(event, args):
    assert not event.startswith('socket.'), 'unexpected network operation'
    assert event not in {'os.mkdir', 'os.remove', 'os.rmdir', 'os.rename', 'os.link', 'os.symlink', 'subprocess.Popen'}, 'unexpected mutation'
    if event == 'open':
        assert not args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND), 'unexpected write'
        if isinstance(args[0], str) and args[0].endswith('.json'):
            reads.append(os.path.abspath(args[0]))
sys.addaudithook(audit)
sys.argv = [script, '--receive-aggregate', *json.loads(arguments)]
try:
    runpy.run_path(script, run_name='__main__')
except SystemExit as exc:
    code = exc.code
assert reads == [os.path.abspath(path) for path in json.loads(expected_reads)]
modules = {n for n in sys.modules if n.startswith('src.')}
allowed = {'src.orchestration', 'src.orchestration.coverage_comparison'}
assert modules <= allowed and (code != 0 or modules == allowed)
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


    def pair_inputs(self):
        names = {}
        for sample in ("before", "aggregate", "unavailable", "not-comparable"):
            path = self.folder / f"received {sample}.json"
            path.write_bytes((SAMPLES / f"{sample}.json").read_bytes())
            names[sample] = path.name
        return names

    def pair_run(self, args, reads):
        before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        direct = self.run_python(RENDERER, "--receive-aggregate", *args)
        audited = self.run_python("-c", PAIR_AUDIT, RENDERER, json.dumps(args), json.dumps(reads))
        self.assertEqual((audited.returncode, audited.stdout, audited.stderr),
                         (direct.returncode, direct.stdout, direct.stderr))
        self.assertEqual({p.name: p.read_bytes() for p in self.folder.iterdir()}, before)
        return direct

    def test_native_pair_terminal_exact_content(self):
        samples = self.pair_inputs()
        # Golden ASCII LF digests fix the complete output across OSes;
        # only the platform's standard text-stream newline is normalized.
        cases = (
            ("aggregate", "COMPARABLE", "0 | 2 | +2", "0 | 1 | +1",
             "6bb56d9c887a1a58777b3781dcd22492717dffbbf7a89a15d20cc4be42f2a7bf"),
            ("unavailable", "UNAVAILABLE", "0 | Not established | Not established",
             "0 | Not established | Not established",
             "4906018bd4fd4046951b8f1a7944cbbe990dd94e3d8e34e2d77eee6ca78e6836"),
            ("not-comparable", "NOT_COMPARABLE", "0 | Not established | Not established",
             "0 | 0 | Not established",
             "1730108f82462e19d2832a6c61e3778c309bc620fb4f38f1f127930ad4f05e60"),
        )
        for sample, state, changed, presence, digest in cases:
            with self.subTest(sample=sample):
                first, second = samples["before"], samples[sample]
                result = self.pair_run([first, "--compare-with", second, "--terminal"], [first, second])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, b"")
                normalized = result.stdout.replace(os.linesep.encode(), b"\n")
                self.assertEqual(result.stdout, normalized.replace(b"\n", os.linesep.encode()))
                self.assertEqual(hashlib.sha256(normalized).hexdigest(), digest)
                text = normalized.decode("ascii")
                self.assertIn(f"Second comparison state: {state}\n", text)
                self.assertIn(f"Changed recorded state: {changed}\n", text)
                self.assertIn(f"Old only: {presence}\n", text)
                self.assertIn("Population equivalence and per-item transitions cannot be established", text)
                self.assertNotIn("received ", text)
        first, second = samples["aggregate"], samples["before"]
        reverse = self.pair_run([first, "--compare-with", second, "--terminal"], [first, second])
        self.assertEqual(reverse.returncode, 0, reverse.stderr)
        self.assertIn(b"Changed recorded state: 2 | 0 | -2", reverse.stdout)
        equal = self.pair_run([first, "--compare-with", self.source.name, "--terminal"], [first, self.source.name])
        self.assertEqual(equal.returncode, 0, equal.stderr)
        self.assertIn(b"Changed recorded state: 2 | 2 | 0", equal.stdout)

    def test_pair_terminal_refusals_no_side_effects(self):
        samples = self.pair_inputs()
        first, second = samples["before"], samples["aggregate"]
        malformed, unsupported, extra, oversize = ("bad sample.json", "unsupported sample.json",
                                                   "extra sample.json", "oversize sample.json")
        (self.folder / malformed).write_bytes(b"{FABRICATED_PRIVATE_VALUE")
        version = json.loads((self.folder / second).read_bytes())
        version["schema_version"] = "FABRICATED_UNSUPPORTED"
        (self.folder / unsupported).write_text(json.dumps(version), encoding="ascii")
        version["schema_version"] = "1"
        version["FABRICATED_PRIVATE_FIELD"] = "FABRICATED_PRIVATE_VALUE"
        (self.folder / extra).write_text(json.dumps(version), encoding="ascii")
        (self.folder / oversize).write_bytes(b" " * 4097)
        for a, b, reads in ((first, "missing sample.json", [first]),
                            ("missing sample.json", second, []),
                            (first, malformed, [first, malformed]),
                            (malformed, second, [malformed]),
                            (first, unsupported, [first, unsupported]),
                            (unsupported, second, [unsupported, second]),
                            (first, extra, [first, extra]),
                            (first, oversize, [first, oversize]),
                            (first, first, [first, first])):
            with self.subTest(first=a, second=b):
                result = self.pair_run([a, "--compare-with", b, "--terminal"], reads)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(result.stdout, b"")
                self.assertNotIn(b"FABRICATED_", result.stderr)
                self.assertNotIn(b"sample.json", result.stderr)
                self.assertNotIn(b"Traceback", result.stderr)
        for args in ([first, "--compare-with", second],
                     [first, "--compare-with", second, "--terminal", "--output", "new.html"],
                     [first, "--compare-with", second, "--compare-with", samples["unavailable"], "--terminal"]):
            result = self.pair_run(args, [])
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, b"")

    @unittest.skipUnless(os.name == "nt", "native Windows pair publication refusal")
    def test_windows_pair_html_creation_stays_refused(self):
        samples = self.pair_inputs()
        first, second = samples["before"], samples["aggregate"]
        result = self.pair_run([first, "--compare-with", second, "--output", "new.html"], [first, second])
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, b"")
        self.assertIn(b"POSIX", result.stderr)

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
