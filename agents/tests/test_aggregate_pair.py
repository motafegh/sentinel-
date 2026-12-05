"""Fabricated aggregate pair: canonical sender and isolated stdlib recipient."""

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "agents/scripts/render_report.py"
SAMPLES = ROOT / "agents/examples/reporting-starter"
sys.path.insert(0, str(SCRIPT.parent))

# Sender-side generation only; no original reports are copied to the recipient.
def fabricated_samples():
    from prepare_reporting_starter import FIXTURES, _fixture
    import render_report as renderer
    old, new = (_fixture(FIXTURES / f"fabricated-{side}.json", renderer)
                for side in ("old", "new"))

    def aggregate(previous, current):
        return renderer._render(current, previous_report=previous, aggregate_json=True)

    unavailable = copy.deepcopy(old)
    unavailable.pop("tool_status")
    previous, current = (copy.deepcopy(report) for report in (old, new))
    for report in (previous, current):
        key = "example_scope_mismatch"
        report["tool_status"] = {key: report["tool_status"][key]}
    return {
        "before.json": aggregate(old, old),
        "aggregate.json": aggregate(old, new),
        "unavailable.json": aggregate(unavailable, new),
        "not-comparable.json": aggregate(previous, current),
    }


class View(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.cells = []
        self.cell = None
        self.links = []
        self.ids = set()
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        assert tag not in {"script", "iframe", "img", "link", "object", "embed", "form", "input", "base"}
        assert not any(k.startswith("on") or k in {"src", "srcset", "style"} for k in attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if tag == "a":
            assert attrs["href"].startswith("#")
            self.links.append(attrs["href"][1:])
        if tag == "td":
            self.cell = ""

    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data

    def handle_endtag(self, tag):
        if tag == "td":
            self.cells.append(self.cell)
            self.cell = None


AUDIT = """
import os, runpy, sys
script, first, second, output = sys.argv[1:]
reads = []
def audit(event, args):
    assert not event.startswith('socket.'), 'unexpected network operation'
    if event == 'open' and isinstance(args[0], str) and args[0].endswith('.json'):
        reads.append(os.path.abspath(args[0]))
        assert not args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
sys.addaudithook(audit)
sys.argv = [script, '--receive-aggregate', first, '--compare-with', second, '--output', output]
try:
    runpy.run_path(script, run_name='__main__')
except SystemExit as exc:
    code = exc.code
assert reads == [os.path.abspath(first), os.path.abspath(second)]
assert {n for n in sys.modules if n.startswith('src.')} == {'src.orchestration', 'src.orchestration.coverage_comparison'}
assert not any(n.split('.')[0] in {'pydantic','pydantic_core','torch','langgraph'} for n in sys.modules)
raise SystemExit(code)
"""


class Pair(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="fabricated aggregate pair ")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.folder = root / "received only"
        self.folder.mkdir()
        # The isolated recipient has only standard-library reader code, not
        # the original reports, fixture loader, or the research stack.
        mini = root / "minimal recipient"
        for relative in ("agents/scripts/render_report.py",
                         "agents/src/orchestration/__init__.py",
                         "agents/src/orchestration/coverage_comparison.py"):
            target = mini / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / relative).read_bytes())
        self.script = mini / "agents/scripts/render_report.py"
        for name in ("before.json", "aggregate.json", "unavailable.json", "not-comparable.json"):
            (self.folder / name).write_bytes((SAMPLES / name).read_bytes())

    def cli(self, *args):
        return subprocess.run([sys.executable, "-I", "-S", "-B", str(self.script), "--receive-aggregate", *args],
                              cwd=self.folder, capture_output=True, timeout=20)

    def test_sample_regeneration(self):
        for name, expected in fabricated_samples().items():
            self.assertEqual((SAMPLES / name).read_bytes(), expected)

    def test_pair_and_withheld_states(self):
        original = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        for second in ("aggregate.json", "unavailable.json", "not-comparable.json"):
            output = second + ".html"
            result = self.cli("before.json", "--compare-with", second, "--output", output)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, b"")
            html = (self.folder / output).read_text()
            view = View(html)
            self.assertEqual(set(view.links), {"counts", "top"})
            self.assertTrue(set(view.links) <= view.ids)
            self.assertIn("Population equivalence and per-item transitions cannot be established", html)
            first, other = (json.loads(original[name]) for name in ("before.json", second))
            self.assertIn("First comparison state: COMPARABLE", html)
            self.assertIn("Second comparison state: " + other["comparison_state"], html)
            expected = []
            for key, a in first["counts"].items():
                b = other["counts"][key]
                expected.extend((str(a), "Not established" if b is None else str(b),
                                 (f"{b-a:+d}" if b != a else "0") if second == "aggregate.json" else "Not established"))
            self.assertEqual(view.cells, expected)
            terminal = self.cli("before.json", "--compare-with", second, "--terminal")
            self.assertEqual(terminal.returncode, 0, terminal.stderr)
            text_rows = [line.split(": ", 1)[1].split(" | ")
                         for line in terminal.stdout.decode("ascii").splitlines() if " | " in line
                         and not line.startswith("Group:")]
            self.assertEqual([cell for row in text_rows for cell in row], view.cells)
            legacy_hashes = {
                "aggregate.json": "8f164a55e29b8b6f8374157d1858b9b1969ff238050535471c9690d44c0bc78a",
                "unavailable.json": "39ff73b5db92b2f8ecb78071eb250423da0c4c7a345a7f74941929d073283a84",
                "not-comparable.json": "aebfdfdc69857046ddbe08cd03b8b543e5618522591f1ad4ec021513bdcb1038",
            }
            self.assertEqual(hashlib.sha256((self.folder / output).read_bytes()).hexdigest(),
                             legacy_hashes[second])
            self.assertNotIn("example_", html)
            self.assertNotIn("input_digest", html)
            self.assertNotIn(str(self.folder), html)
            self.assertNotIn(second, html)
            self.assertNotIn("https:", html)
            self.assertNotIn("url(", html)
            self.assertNotIn("@import", html)
        self.assertEqual({p.name: p.read_bytes() for p in self.folder.iterdir() if p.suffix == ".json"}, original)
        result = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", AUDIT, str(self.script),
                                 "before.json", "aggregate.json", "audited.html"],
                                cwd=self.folder, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.folder / "audited.html").read_bytes(), (self.folder / "aggregate.json.html").read_bytes())
        self.assertEqual(set(p.name for p in self.folder.iterdir()),
                         set(original) | {"aggregate.json.html", "unavailable.json.html", "not-comparable.json.html", "audited.html"})

    def test_static_triage_matches_terminal(self):
        original = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        for second in ("aggregate.json", "unavailable.json", "not-comparable.json"):
            output = second + ".html"
            args = ("before.json", "--compare-with", second)
            result = self.cli(*args, "--triage", "--output", output)
            self.assertEqual(result.returncode, 0, result.stderr)
            html = (self.folder / output).read_text()
            view = View(html)
            self.assertEqual(set(view.links), {"counts", "top", "triage-changed",
                                              "triage-missing", "triage-not-comparable"})
            self.assertTrue(set(view.links) <= view.ids)
            self.assertIn("0 is an established count", html)
            self.assertIn("it is not zero", html)
            self.assertNotIn("url(", html)
            self.assertNotIn("@import", html)
            self.assertNotIn(second, html)
            for selection in ("changed", "missing", "not-comparable"):
                section = html.split(f'id="triage-{selection}"', 1)[1].split("</section>", 1)[0]
                focused = self.cli(*args, "--terminal", "--rows", selection)
                self.assertEqual(focused.returncode, 0, focused.stderr)
                rows = [line.split(": ", 1)[1].split(" | ")
                        for line in focused.stdout.decode("ascii").splitlines()
                        if " | " in line and not line.startswith("Group:")]
                self.assertEqual(View(section).cells, [cell for row in rows for cell in row])
                self.assertIn(f"Showing {len(rows)} of 5 count groups.", section)
                self.assertEqual("No count groups match the selection." in section, not rows)
            self.assertEqual(self.cli(*args, "--triage", "--output", output).returncode, 2)
            self.assertEqual((self.folder / output).read_text(), html)
        self.assertEqual({p.name: p.read_bytes() for p in self.folder.iterdir()
                          if p.suffix == ".json"}, original)

    def test_equal_counts_and_second_minus_first(self):
        data = (self.folder / "aggregate.json").read_bytes()
        (self.folder / "same-counts.json").write_bytes(data)
        for first, second, difference in (("aggregate.json", "same-counts.json", "0"),
                                          ("aggregate.json", "before.json", "-2")):
            result = self.cli(first, "--compare-with", second, "--output", second + ".html")
            self.assertEqual(result.returncode, 0, result.stderr)
            html = (self.folder / (second + ".html")).read_text()
            self.assertEqual(View(html).cells[2], difference)
            self.assertIn("zero difference is not proof of the same items", html)

    def test_refusals_leave_files_untouched(self):
        original = json.loads((self.folder / "aggregate.json").read_bytes())
        original["schema_version"] = "FABRICATED_UNSUPPORTED"
        (self.folder / "bad-version.json").write_text(json.dumps(original))
        (self.folder / "bad.json").write_bytes(b"{FABRICATED_MALFORMED")
        extra = json.loads((self.folder / "aggregate.json").read_bytes())
        extra["FABRICATED_EXTRA"] = "FABRICATED_PRIVATE"
        (self.folder / "extra.json").write_text(json.dumps(extra))
        (self.folder / "oversize.json").write_bytes(b" " * 4097)
        (self.folder / "existing.html").write_bytes(b"KEEP")
        before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        for args in (
            ("before.json", "--triage", "--output", "new.html"),
            ("before.json", "--compare-with", "aggregate.json", "--terminal", "--triage"),
            ("before.json", "--compare-with", "bad.json", "--triage", "--output", "new.html"),
            ("before.json", "--compare-with", "extra.json", "--triage", "--output", "new.html"),
            ("before.json", "--compare-with", "absent.json", "--output", "new.html"),
            ("absent.json", "--compare-with", "aggregate.json", "--output", "new.html"),
            ("before.json", "--compare-with", "bad-version.json", "--output", "new.html"),
            ("bad-version.json", "--compare-with", "before.json", "--output", "new.html"),
            ("before.json", "--compare-with", "bad.json", "--output", "new.html"),
            ("before.json", "--compare-with", "extra.json", "--output", "new.html"),
            ("before.json", "--compare-with", "oversize.json", "--output", "new.html"),
            ("before.json", "--compare-with", "aggregate.json", "--output", "new.html", "--output", "other.html"),
            ("before.json", "--compare-with", "before.json", "--output", "new.html"),
            ("before.json", "--compare-with", "aggregate.json", "--output", "existing.html"),
            ("before.json", "--compare-with", "aggregate.json"),
            ("before.json", "--compare-with", "aggregate.json", "--terminal", "--output", "new.html"),
            ("before.json", "--compare-with", "aggregate.json", "--compare-with", "unavailable.json", "--output", "new.html"),
        ):
            result = self.cli(*args)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(result.stdout, b"")
            self.assertNotIn(b"FABRICATED_", result.stderr)
            self.assertNotIn(b"Traceback", result.stderr)
            self.assertEqual({p.name: p.read_bytes() for p in self.folder.iterdir()}, before)


if __name__ == "__main__":
    unittest.main()
