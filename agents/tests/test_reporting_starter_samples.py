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

    def test_ordered_three_aggregate_terminal(self):
        samples = self.pair_inputs()
        for names in (("before", "aggregate", "unavailable"),
                      ("aggregate", "before", "not-comparable"),
                      ("unavailable", "aggregate", "before")):
            first, second, third = [samples[name] for name in names]
            result = self.pair_run([first, "--compare-with", second, "--then", third, "--terminal"],
                                   [first, second, third])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, b"")
            left = self.pair_run([first, "--compare-with", second, "--terminal"], [first, second])
            right = self.pair_run([second, "--compare-with", third, "--terminal"], [second, third])
            self.assertEqual(left.returncode, 0)
            self.assertEqual(right.returncode, 0)
            nl = os.linesep.encode()
            self.assertEqual(result.stdout, b"Ordered aggregate review: adjacent comparisons only." + nl
                             + b"Selection order is not authenticated chronology. Do not combine differences." + nl * 2
                             + b"Snapshot 1 to snapshot 2" + nl + left.stdout + nl
                             + b"Snapshot 2 to snapshot 3" + nl + right.stdout)
            self.assertNotIn(b"received ", result.stdout)

    def test_ordered_three_aggregate_refusals(self):
        samples = self.pair_inputs()
        first, second, third = (samples[n] for n in ("before", "aggregate", "unavailable"))
        invalid = self.folder / "invalid.json"
        invalid.write_bytes(b"{FABRICATED_PRIVATE")
        oversized = self.folder / "oversized.json"
        oversized.write_bytes(b" " * 4097)
        wrong = self.folder / "wrong schema.json"
        wrong.write_bytes(b'{"FABRICATED_PRIVATE": 1}')
        prefix = [first, "--compare-with", second]
        for other, reads in ((first, [first, second, first]), (second, [first, second, second]),
                             ("absent.json", [first, second]), (invalid.name, [first, second, invalid.name]),
                             (oversized.name, [first, second, oversized.name]),
                             (wrong.name, [first, second, wrong.name])):
            result = self.pair_run([*prefix, "--then", other, "--terminal"], reads)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(result.stdout, b"")
            self.assertNotIn(b"FABRICATED_PRIVATE", result.stderr)
        for args in ([first, "--then", third, "--terminal"],
                     [*prefix, "--then", third],
                     [*prefix, "--then", third, "--terminal", "--rows", "changed"],
                     [*prefix, "--then", third, "--terminal", "--triage"],
                     [*prefix, "--then", third, "--then", first, "--terminal"]):
            result = self.pair_run(args, [])
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(result.stdout, b"")

    def test_ordered_three_aggregate_html(self):
        samples = self.pair_inputs()
        first, second = samples["before"], samples["aggregate"]
        for final, digest in (
            ("unavailable", "3a0f0b64e1832980e7e43a6c9f0b309260f473ba8f759d71af18666d2025f09b"),
            ("not-comparable", "0a095170cb00f58a1f2f2b37a891f031688a8618598a32f3eee00295551d8f33"),
        ):
            third = samples[final]
            destination = self.folder / f"three {final}.html"
            prefix = [first, "--compare-with", second, "--then", third]
            before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
            result = self.run_python(RENDERER, "--receive-aggregate", *prefix, "--output", destination)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = destination.read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
            html = data.decode("utf-8")
            self.assertEqual(html.count("<table>"), 2)
            self.assertIn("@media print", html)
            self.assertIn("break-before:page", html)
            self.assertEqual(html.count('class="judgment"'), 2)
            self.assertEqual(html.count('class="judgment-lines"'), 6)
            self.assertEqual(html.count('class="print-limitations"'), 2)
            self.assertEqual(html.count("Interpretation limits"), 2)
            self.assertNotIn("file:", html)
            self.assertNotIn("https:", html)
            self.assertEqual(html.count("<html "), 1)
            self.assertIn('href="#pair-1"', html)
            self.assertIn('href="#pair-2"', html)
            self.assertIn("Do not combine differences.", html)
            left, right = html.split('<section aria-labelledby="pair-2">')
            self.assertIn("<td>0</td><td>2</td><td>+2</td>", left)
            self.assertIn("<td>2</td><td>Not established</td><td>Not established</td>", right)
            self.assertIn("Count differences are withheld", right)
            self.assertEqual(html.count("<strong>Takeaway:</strong>"), 2)
            self.assertIn("Arithmetic differences are available because both summaries contain internally comparable counts.", left)
            reason = ("at least one summary lacks established counts" if final == "unavailable" else
                      "at least one summary has no internally comparable recorded-state pairs")
            self.assertIn("Differences are withheld because " + reason, right)
            for section in (left[left.index('<section aria-labelledby="pair-1">'):], right):
                self.assertLess(section.index("<strong>Takeaway:</strong>"), section.index("First comparison state:"))
                self.assertLess(section.index("First comparison state:"), section.index("<table>"))
            self.assertNotIn("<script", html)
            self.assertNotIn("received ", html)
            self.assertEqual({p.name: p.read_bytes() for p in self.folder.iterdir() if p != destination}, before)
            self.assertEqual(self.pair_run([*prefix, "--output", str(destination)], []).returncode, 2)
            self.assertEqual(destination.read_bytes(), data)
            replay = self.folder / f"replay {final}.html"
            self.assertEqual(self.run_python(RENDERER, "--receive-aggregate", *prefix, "--output", replay).returncode, 0)
            self.assertEqual(replay.read_bytes(), data)
        invalid = self.folder / "invalid third.json"
        invalid.write_bytes(b'{"FABRICATED_PRIVATE": 1}')
        for third in (invalid.name, "absent.json", first, second):
            reads = [first, second] + ([] if third == "absent.json" else [third])
            result = self.pair_run([first, "--compare-with", second, "--then", third,
                                    "--output", "refused.html"], reads)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(result.stdout, b"")
            self.assertNotIn(b"FABRICATED_PRIVATE", result.stderr)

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

    def test_pair_row_selection_mixed_fabricated_counts(self):
        samples = self.pair_inputs()
        first = samples["before"]
        second = "mixed fabricated counts.json"
        value = json.loads((self.folder / first).read_bytes())
        value["counts"].update(changed=2, old_only=1)
        (self.folder / second).write_text(json.dumps(value), encoding="ascii")
        base = [first, "--compare-with", second, "--terminal"]

        def selected(*categories):
            arguments = [flag for category in categories for flag in ("--rows", category)]
            result = self.pair_run(base + arguments, [first, second])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, b"")
            text = result.stdout.decode("ascii")
            self.assertIn("First comparison state: COMPARABLE", text)
            self.assertIn("Second comparison state: COMPARABLE", text)
            self.assertIn("Hidden groups are not asserted to be zero or unchanged.", text)
            rows = [line for line in text.splitlines() if " | " in line and not line.startswith("Group:")]
            return rows, text

        changed = ["Changed recorded state: 0 | 2 | +2", "Old only: 0 | 1 | +1"]
        missing = ["Old only: 0 | 1 | +1"]
        withheld = ["Comparison withheld: 6 | 6 | 0"]
        for category, expected in (("changed", changed), ("missing", missing), ("not-comparable", withheld)):
            rows, text = selected(category)
            self.assertEqual(rows, expected)
            self.assertIn(f"showing {len(expected)} of 5", text)
        union, text = selected("not-comparable", "missing", "changed")
        self.assertEqual(union, changed + withheld)
        self.assertIn("showing 3 of 5", text)
        self.assertEqual(selected("changed", "missing", "not-comparable"), (union, text))
        # Reversed arithmetic is signed; nonzero absence and withheld counts
        # are still selected even when the difference is zero.
        reverse = self.pair_run([second, "--compare-with", first, "--terminal", "--rows", "changed"], [second, first])
        self.assertEqual(reverse.returncode, 0, reverse.stderr)
        self.assertIn(b"Changed recorded state: 2 | 0 | -2", reverse.stdout)
        equal = self.pair_run([first, "--compare-with", samples["aggregate"], "--terminal", "--rows", "missing"],
                              [first, samples["aggregate"]])
        self.assertEqual(equal.returncode, 0, equal.stderr)
        self.assertIn(b"Old only: 0 | 1 | +1", equal.stdout)
        self.assertIn(b"New only: 0 | 1 | +1", equal.stdout)

    def test_pair_row_selection_unavailable_and_not_comparable(self):
        samples = self.pair_inputs()
        first = samples["before"]
        for state in ("unavailable", "not-comparable"):
            second = samples[state]
            base = [first, "--compare-with", second, "--terminal", "--rows"]
            result = self.pair_run(base + ["changed"], [first, second])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(b"showing 0 of 5", result.stdout)
            self.assertIn(b"No count groups match the selection.", result.stdout)
            self.assertNotIn(b"Changed recorded state:", result.stdout)
            selection = "missing" if state == "unavailable" else "not-comparable"
            result = self.pair_run(base + [selection], [first, second])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(b"showing 5 of 5", result.stdout)
            self.assertIn(b"Changed recorded state: 0 | Not established | Not established", result.stdout)
            self.assertIn(b"Old only: 0 | " + (b"Not established" if state == "unavailable" else b"0")
                          + b" | Not established", result.stdout)
            if state == "not-comparable":
                # Zero presence is established and must not be selected as missing.
                other = self.pair_run(base + ["missing"], [first, second])
                self.assertEqual(other.returncode, 0, other.stderr)
                self.assertIn(b"showing 0 of 5", other.stdout)
        unavailable, withheld = samples["unavailable"], samples["not-comparable"]
        result = self.pair_run([unavailable, "--compare-with", withheld, "--terminal",
                                "--rows", "missing", "--rows", "not-comparable"], [unavailable, withheld])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(b"showing 5 of 5", result.stdout)
        self.assertIn(b"Old only: Not established | 0 | Not established", result.stdout)
        self.assertEqual(result.stdout.count(b"Old only:"), 1)
        # Equal established counts have no changed difference, even if positive.
        equal = self.pair_run([samples["aggregate"], "--compare-with", self.source.name, "--terminal",
                               "--rows", "changed"], [samples["aggregate"], self.source.name])
        self.assertEqual(equal.returncode, 0, equal.stderr)
        self.assertIn(b"showing 0 of 5", equal.stdout)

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
                     [first, "--compare-with", second, "--compare-with", samples["unavailable"], "--terminal"],
                     [first, "--terminal", "--rows", "changed"],
                     [first, "--compare-with", second, "--output", "new.html", "--rows", "missing"],
                     [first, "--compare-with", second, "--terminal", "--rows", "changed", "--rows", "changed"],
                     [first, "--compare-with", second, "--terminal", "--rows", "FABRICATED_UNSUPPORTED"]):
            result = self.pair_run(args, [])
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, b"")
            self.assertNotIn(b"FABRICATED_", result.stderr)
        for other in ("missing sample.json", malformed, unsupported):
            result = self.pair_run([first, "--compare-with", other, "--terminal", "--rows", "changed"],
                                   [first] if other.startswith("missing") else [first, other])
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, b"")

    def test_native_pair_html_publication(self):
        samples = self.pair_inputs()
        first = samples["before"]
        for second, digest in (
            ("aggregate", "8f164a55e29b8b6f8374157d1858b9b1969ff238050535471c9690d44c0bc78a"),
            ("unavailable", "39ff73b5db92b2f8ecb78071eb250423da0c4c7a345a7f74941929d073283a84"),
            ("not-comparable", "aebfdfdc69857046ddbe08cd03b8b543e5618522591f1ad4ec021513bdcb1038"),
        ):
            output = self.folder / f"pair {second}.html"
            arguments = [first, "--compare-with", samples[second], "--output", str(output)]
            before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
            result = self.run_python(RENDERER, "--receive-aggregate", *arguments)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(hashlib.sha256(output.read_bytes()).hexdigest(), digest)
            self.assertEqual({p.name: p.read_bytes() for p in self.folder.iterdir() if p != output}, before)
            refused = self.pair_run(arguments, [])
            self.assertEqual(refused.returncode, 2)
            self.assertEqual(refused.stdout, b"")
        triage = self.folder / "triage page.html"
        result = self.run_python(RENDERER, "--receive-aggregate", first, "--compare-with",
                                 samples["aggregate"], "--triage", "--output", triage)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(hashlib.sha256(triage.read_bytes()).hexdigest(),
                         "a778a36c842020f70c42fa46d6be7568cd71b21a6593042643fdd90fdec84049")
        self.assertFalse(any(p.name.startswith(".sentinel-render-") for p in self.folder.iterdir()))
        malformed = self.folder / "malformed.json"
        malformed.write_bytes(b"{FABRICATED_PRIVATE_VALUE")
        result = self.pair_run([first, "--compare-with", malformed.name, "--output", "refused.html"],
                               [first, malformed.name])
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, b"")
        self.assertNotIn(b"FABRICATED_PRIVATE_VALUE", result.stderr)

    def test_aggregate_html_publication_boundary(self):
        samples = self.pair_inputs()
        script = """
import sys
from pathlib import Path
renderer, first, second, output, fault = sys.argv[1:]
sys.path.insert(0, str(Path(renderer).parent))
import render_report as r
original = r._write_staged
def staged(path, data):
    if fault == "interrupted":
        original(path, data[:20])
        raise OSError("fabricated interruption")
    original(path, data)
    assert path.read_bytes() == data
    with Path(output).open("xb") as f:
        f.write(b"FABRICATED_CONFLICT")
r._write_staged = staged
raise SystemExit(r.main(["--receive-aggregate", first, *(["--compare-with", second] if second else []), "--output", output]))
"""
        for second, fault in ((second, fault) for second in ("", samples["aggregate"])
                              for fault in ("interrupted", "conflict")):
            output = self.folder / f"{bool(second)} {fault}.html"
            before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
            result = self.run_python("-c", script, RENDERER, samples["before"], second, output, fault)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(result.stdout, b"")
            if fault == "conflict":
                self.assertEqual(output.read_bytes(), b"FABRICATED_CONFLICT")
            else:
                self.assertFalse(output.exists())
            self.assertEqual({p.name: p.read_bytes() for p in self.folder.iterdir() if p != output}, before)

    def test_native_single_html_publication(self):
        samples = self.pair_inputs()
        for sample, digest in (
            ("before", "ea0af0297e4b610c22db402cd77824fa2b48be250d0bc7852f1ff8b9b849a503"),
            ("aggregate", "74337873dcdf2ebcda13dba94c09cebcbf7d5791c78fa6cb770daa9ca5814fa8"),
            ("unavailable", "09d931605549a9fd380f9fd76257a3964a04000e7016b729f0ea1d1d964395b8"),
            ("not-comparable", "66ba7469729eb21b4e035da34d863f245f8b1c0a461cfe7748efd0b3ee6ce612"),
        ):
            output = self.folder / f"single {sample}.html"
            before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
            args = [samples[sample], "--output", str(output)]
            default = self.pair_run([samples[sample]], [samples[sample]])
            self.assertEqual(default.returncode, 0, default.stderr)
            self.assertIn(b"No output created.", default.stdout)
            result = self.run_python(RENDERER, "--receive-aggregate", *args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(hashlib.sha256(output.read_bytes()).hexdigest(), digest)
            self.assertEqual({p.name: p.read_bytes() for p in self.folder.iterdir() if p != output}, before)
            refused = self.pair_run(args, [])
            self.assertEqual(refused.returncode, 2)
            self.assertEqual(refused.stdout, b"")
        malformed = self.folder / "malformed.json"
        malformed.write_bytes(b"{FABRICATED_PRIVATE_VALUE")
        oversized = self.folder / "oversized.json"
        oversized.write_bytes(b" " * 4097)
        for source in (malformed, oversized):
            result = self.pair_run([source.name, "--output", "refused.html"], [source.name])
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, b"")
            self.assertNotIn(b"FABRICATED_PRIVATE_VALUE", result.stderr)

    @unittest.skipUnless(os.name == "nt", "native Windows starter directory refusal")
    def test_windows_starter_creation_stays_refused(self):
        result = self.run_python(STARTER, "--scenario", "fabricated-coverage-comparison",
                                 "--output-dir", self.folder / "new starter")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(list(self.folder.iterdir()), [self.source])
        self.assertEqual(self.source.read_bytes(), (SAMPLES / "aggregate.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
