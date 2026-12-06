"""Author-only preview checks in a disposable, aggregate-only checkout."""
import hashlib
import zipfile
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = Path("agents/examples/reporting-starter")
FILES = (
    "tools/preview_reviewer_case.py",
    "tools/reviewer_note.py",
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


CANDIDATE_AUDIT = r"""
import json, os, runpy, sys
from pathlib import Path
script, arguments, scratch, expected_reads = sys.argv[1:]
scratch = Path(scratch).resolve()
reads, publications = [], []
def within_stage(value):
    path = Path(value).absolute()
    return path.parent.parent.resolve() == scratch and path.parent.name.startswith(".sentinel-render-")
def audit(event, args):
    assert not event.startswith("socket."), "unexpected network operation"
    assert event not in {"subprocess.Popen", "os.symlink"}, "unexpected side effect"
    if event == "open":
        if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            assert within_stage(args[0]), "direct or external write"
        if isinstance(args[0], str) and args[0].endswith(".json"):
            reads.append(os.path.normcase(os.path.realpath(args[0])))
    if event in {"os.link", "os.rename"}:
        assert within_stage(args[0]) and Path(args[1]).parent.resolve() == scratch
        assert Path(args[0]).read_bytes().endswith(b"</main></body></html>\n"), "incomplete publication"
        publications.append(event)
    if event in {"os.mkdir", "os.rmdir"}:
        assert Path(args[0]).parent.resolve() == scratch and Path(args[0]).name.startswith(".sentinel-render-")
    if event == "os.remove":
        assert within_stage(args[0])
sys.addaudithook(audit)
sys.argv = [script, *json.loads(arguments)]
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit as exc:
    code = exc.code
assert reads == [os.path.normcase(os.path.realpath(p)) for p in json.loads(expected_reads)]
assert publications == (["os.rename" if os.name == "nt" else "os.link"] if code == 0 else [])
assert not any(n.split(".")[0] in {"pydantic", "pydantic_core", "torch", "langgraph"} for n in sys.modules)
raise SystemExit(code)
"""

BOUNDARY = r"""
import sys
from pathlib import Path
script, destination, fault = sys.argv[1:]
sys.path.insert(0, str(Path(script).parent))
import preview_reviewer_case as preview
import render_report as renderer
dest = Path(destination)
original = renderer._write_staged
def staged(path, data):
    if fault == "interrupted":
        original(path, data[:20])
        raise OSError("fabricated interruption")
    original(path, data)
    assert path.read_bytes() == data
    with dest.open("xb") as f:
        f.write(b"FABRICATED_CONFLICT")
renderer._write_staged = staged
code = preview.main(["--first", "aggregate", "--second", "not-comparable",
                    "--expected-state", "NOT_COMPARABLE", "--expected-differences", "withheld",
                    "--explanation-state", "NOT_COMPARABLE", "--candidate-html", destination])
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


    def run_candidate(self, args, dest, reads):
        return subprocess.run([sys.executable, "-I", "-S", "-B", "-c", CANDIDATE_AUDIT,
                               str(self.script), json.dumps([*args, "--candidate-html", str(dest)]),
                               str(self.cwd), json.dumps([str(self.mini / SAMPLES / f"{n}.json") for n in reads])],
                              cwd=self.cwd, capture_output=True, timeout=20)

    def test_standalone_comparison_text(self):
        before = self.snapshot()
        codes = set()
        for second, expected in (
            ("aggregate", "Changed recorded state: 0 | 2 | +2"),
            ("unavailable", "Changed recorded state: 0 | Not established | Not established"),
            ("not-comparable", "Old only: 0 | 0 | Not established"),
        ):
            dest = self.cwd / f"{second}.txt"
            args = ["--comparison-text", "--first", "before", "--second", second, "--output", str(dest)]
            def run(arguments):
                return subprocess.run([sys.executable, "-I", "-S", "-B", str(self.script), *arguments],
                                      cwd=self.cwd, capture_output=True, timeout=20)
            result = run(args)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = dest.read_bytes()
            text = data.decode("ascii")
            self.assertIn(expected, text)
            self.assertIn("Not established is not zero", text)
            code = text.splitlines()[2].removeprefix("Pair code: ")
            codes.add(code)
            packet = self.cwd / f"{second}.zip"
            self.assertEqual(run(["--practice-packet", *args[1:-1], str(packet)]).returncode, 0)
            with zipfile.ZipFile(packet) as archive:
                self.assertIn(f"Handoff code: {code}", archive.read("judgment.txt").decode())
            self.assertEqual(run(args).returncode, 2)
            self.assertEqual(dest.read_bytes(), data)
            replay = self.cwd / f"{second} replay.txt"
            self.assertEqual(run([*args[:-1], str(replay)]).returncode, 0)
            self.assertEqual(replay.read_bytes(), data)
            self.assertNotIn("<html", text)
            self.assertNotIn("example_", text)
        self.assertEqual(len(codes), 3)
        self.assertEqual({key: self.snapshot()[key] for key in before}, before)

    def test_practice_note_pairing(self):
        packet = self.cwd / "practice.zip"
        generate = ["--practice-packet", "--first", "before", "--second", "aggregate", "--output", str(packet)]
        result = subprocess.run([sys.executable, "-I", "-S", "-B", str(self.script), *generate],
                                cwd=self.cwd, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        with zipfile.ZipFile(packet) as archive:
            blank = archive.read("judgment.txt")
        note = self.cwd / "judgment private.txt"
        for payload, second, code, reason in (
            (blank + b"FABRICATED_PRIVATE_NOTE: arithmetic change.\n", "aggregate", 0, b"correctness, authenticity"),
            (blank + b"FABRICATED_PRIVATE_NOTE\n", "unavailable", 1, b"does not pair"),
            (blank, "aggregate", 2, b"nonempty judgment"),
            (blank + b" \t\n", "aggregate", 2, b"nonempty judgment"),
            (b"\xffFABRICATED_PRIVATE_NOTE", "aggregate", 2, b"bounded UTF-8"),
            (blank + b"x" * 8192, "aggregate", 2, b"bounded UTF-8"),
            (b"\xef\xbb\xbf" + (blank + b"FABRICATED_PRIVATE_NOTE\n").replace(b"\n", b"\r\n"),
             "aggregate", 0, b"correctness, authenticity"),
        ):
            note.write_bytes(payload)
            before = self.snapshot()
            args = ["--check-practice-note", "--first", "before", "--second", second, "--note", str(note)]
            reads = [str(self.mini / SAMPLES / f"{name}.json") for name in ("before", second)]
            result = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", AUDIT, str(self.script),
                                     json.dumps(args), json.dumps(reads)], cwd=self.cwd, capture_output=True, timeout=20)
            self.assertEqual(result.returncode, code, result.stderr)
            self.assertIn(reason, result.stdout if code == 0 else result.stderr)
            self.assertNotIn(b"FABRICATED_PRIVATE_NOTE", result.stdout + result.stderr)
            self.assertNotIn(note.name.encode(), result.stdout + result.stderr)
            self.assertEqual(self.snapshot(), before)

    def test_three_snapshot_practice_handoff(self):
        before = self.snapshot()
        packet = self.cwd / "three practice.zip"
        key = self.cwd / "facilitator key.txt"
        def run(mode, destination, *extra):
            return subprocess.run([sys.executable, "-I", "-S", "-B", str(self.script),
                                   mode, "--output", str(destination), *extra],
                                  cwd=self.cwd, capture_output=True, timeout=20)
        self.assertEqual(run("--three-practice-packet", packet).returncode, 0)
        data = packet.read_bytes()
        with zipfile.ZipFile(packet) as archive:
            self.assertEqual(archive.namelist(), ["START-HERE.html", "review.html"])
            self.assertIsNone(archive.testzip())
            entry = archive.read("START-HERE.html")
            review = archive.read("review.html")
            code = re.search(rb"Practice code: ([0-9A-F-]+)", entry).group(1)
            self.assertIn(b'href="review.html"', entry)
            self.assertIn(b"Finish both judgments", entry)
            self.assertEqual(review.count(b'class="judgment-lines"'), 6)
            self.assertIn(b"Second comparison state: UNAVAILABLE", review)
            self.assertIn(b"Count differences are withheld", review)
            self.assertEqual(review.count(b"<strong>Takeaway:</strong>"), 2)
            self.assertIn(b"Arithmetic differences are available because both summaries contain internally comparable counts.", review)
            self.assertIn(b"Differences are withheld because at least one summary lacks established counts.", review)
            self.assertEqual(hashlib.sha256(review).hexdigest(),
                             "3a0f0b64e1832980e7e43a6c9f0b309260f473ba8f759d71af18666d2025f09b")
            for payload in (entry, review):
                self.assertNotIn(b"<script", payload)
                self.assertNotIn(b"https:", payload)
                self.assertNotIn(b"file:", payload)
                self.assertNotIn(b"facilitator answer key", payload)
            recipient = self.cwd / "recipient only"
            recipient.mkdir()
            archive.extractall(recipient)
        self.assertEqual(set(p.name for p in recipient.iterdir()), {"START-HERE.html", "review.html"})
        self.assertFalse(key.exists())
        # A separate facilitator action happens only after the reviewer packet exists.
        self.assertEqual(run("--three-practice-key", key).returncode, 0)
        answer = key.read_bytes()
        self.assertIn(b"Practice code: " + code, answer)
        self.assertIn(b"Changed recorded state: 0 | 2 | +2", answer)
        self.assertIn(b"Changed recorded state: 2 | Not established | Not established", answer)
        self.assertEqual(run("--three-practice-packet", packet).returncode, 2)
        self.assertEqual(run("--three-practice-key", key).returncode, 2)
        self.assertEqual(packet.read_bytes(), data)
        self.assertEqual(key.read_bytes(), answer)
        replay = self.cwd / "three replay.zip"
        replay_key = self.cwd / "key replay.txt"
        self.assertEqual(run("--three-practice-packet", replay).returncode, 0)
        self.assertEqual(run("--three-practice-key", replay_key).returncode, 0)
        self.assertEqual(replay.read_bytes(), data)
        self.assertEqual(replay_key.read_bytes(), answer)
        # Pin the complete original default packet and key, not only review.html.
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "84df17adf753ba39edde389cc3fd564c0043a3b2b5e734130ef96221b7c44e03")
        self.assertEqual(hashlib.sha256(answer).hexdigest(),
                         "4dbe97c2134df806b33f26ff7890eaa2f6f657628ae885bc904fa1135b3c60f0")
        for mode, suffix, expected in (("packet", ".zip", data), ("key", ".txt", answer)):
            explicit = self.cwd / ("explicit" + suffix)
            self.assertEqual(run("--three-practice-" + mode, explicit, "--case", "unavailable").returncode, 0)
            self.assertEqual(explicit.read_bytes(), expected)
        second_packet = self.cwd / "second practice.zip"
        second_key = self.cwd / "second key.txt"
        args = ("--case", "not-comparable")
        self.assertEqual(run("--three-practice-packet", second_packet, *args).returncode, 0)
        with zipfile.ZipFile(second_packet) as archive:
            self.assertEqual(archive.namelist(), ["START-HERE.html", "review.html"])
            second_entry = archive.read("START-HERE.html")
            second_review = archive.read("review.html")
            second_code = re.search(rb"Practice code: ([0-9A-F-]+)", second_entry).group(1)
            self.assertNotEqual(code, second_code)
            self.assertIn(b"numeric zero in a snapshot is not a zero difference", second_entry)
            self.assertIn(b"Second comparison state: NOT_COMPARABLE", second_review)
            self.assertEqual(hashlib.sha256(second_review).hexdigest(),
                             "0a095170cb00f58a1f2f2b37a891f031688a8618598a32f3eee00295551d8f33")
        self.assertFalse(second_key.exists())
        self.assertEqual(run("--three-practice-key", second_key, *args).returncode, 0)
        second_answer = second_key.read_bytes()
        self.assertIn(b"Practice code: " + second_code, second_answer)
        self.assertNotIn(code, second_answer)
        self.assertIn(b"Changed recorded state: 0 | 2 | +2", second_answer)
        self.assertIn(b"Old only: 1 | 0 | Not established", second_answer)
        self.assertIn(b"Comparison withheld: 7 | 1 | Not established", second_answer)
        for mode, dest in (("packet", second_packet), ("key", second_key)):
            original = dest.read_bytes()
            self.assertEqual(run("--three-practice-" + mode, dest, *args).returncode, 2)
            self.assertEqual(dest.read_bytes(), original)
            repeat = self.cwd / ("second repeat" + dest.suffix)
            self.assertEqual(run("--three-practice-" + mode, repeat, *args).returncode, 0)
            self.assertEqual(repeat.read_bytes(), original)
            invalid = self.cwd / ("invalid" + dest.suffix)
            for selection in (("--case", "unknown"), (*args, "--case", "unavailable")):
                self.assertEqual(run("--three-practice-" + mode, invalid, *selection).returncode, 2)
                self.assertFalse(invalid.exists())
        refused = self.cwd / "refused.zip"
        self.assertEqual(run("--three-practice-packet", refused, "--first", "before").returncode, 2)
        self.assertFalse(refused.exists())
        self.assertEqual({k: self.snapshot()[k] for k in before}, before)

    def test_three_practice_preflight(self):
        def run(*args, audited=None):
            command = [sys.executable, "-I", "-S", "-B"]
            if audited is None:
                command += [str(self.script), *map(str, args)]
            else:
                reads = [str(self.mini / SAMPLES / f"{name}.json")
                         for name in (("before", "aggregate", audited) if audited else ())]
                command += ["-c", AUDIT, str(self.script), json.dumps(list(map(str, args))), json.dumps(reads)]
            return subprocess.run(command, cwd=self.cwd, capture_output=True, timeout=20)

        materials = {}
        for case in ("unavailable", "not-comparable"):
            packet = self.cwd / f"{case} packet.zip"
            key = self.cwd / f"{case} key.txt"
            for mode, dest in (("packet", packet), ("key", key)):
                result = run("--three-practice-" + mode, "--case", case, "--output", dest)
                self.assertEqual(result.returncode, 0, result.stderr)
            materials[case] = packet, key

        case = "not-comparable"
        packet, key = materials[case]
        other_packet, other_key = materials["unavailable"]
        with zipfile.ZipFile(packet) as archive:
            members = [(name, archive.read(name)) for name in archive.namelist()]
        altered = self.cwd / "altered packet.zip"
        extra = self.cwd / "extra member.zip"
        for path, entries in (
            (altered, [members[0], ("review.html", members[1][1].replace(b"Takeaway", b"FABRICATED_MARKER", 1))]),
            (extra, [*members, ("FABRICATED_MARKER.txt", key.read_bytes())]),
        ):
            with zipfile.ZipFile(path, "w") as archive:
                for name, content in entries:
                    archive.writestr(name, content)
        changed_key = self.cwd / "changed key.txt"
        changed_key.write_bytes(key.read_bytes() + b"FABRICATED_MARKER")
        large_key = self.cwd / "oversized key.txt"
        large_key.write_bytes(b"x" * 65537)
        before = self.snapshot()

        def check(selected, zip_path, key_path):
            return run("--check-three-practice-packet", "--case", selected, "--packet", zip_path,
                       "--key", key_path, audited=selected)

        for selected, (zip_path, key_path) in materials.items():
            result = check(selected, zip_path, key_path)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(b"authenticity not established", result.stdout)

        for zip_path, key_path, reason in (
            (packet, other_key, b"key differs"),
            (other_packet, key, b"member payload differs"),
            (packet, changed_key, b"key differs"),
            (packet, large_key, b"key exceeds 64 KiB"),
            (altered, key, b"member payload differs"),
            (extra, key, b"expected only START-HERE.html and review.html"),
        ):
            result = check(case, zip_path, key_path)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(result.stdout, b"")
            self.assertIn(reason, result.stderr)
            self.assertNotIn(b"FABRICATED_MARKER", result.stderr)
            self.assertNotIn(b"Practice code:", result.stderr)
            self.assertNotIn(str(self.cwd).encode(), result.stderr)
        for args in ((), ("--case", "unknown"), ("--case", case, "--case", case)):
            result = run("--check-three-practice-packet", "--packet", packet, "--key", key, *args, audited=[])
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(result.stdout, b"")
        self.assertEqual(self.snapshot(), before)

    def test_practice_packet_preflight(self):
        destination = self.cwd / "practice.zip"
        generate = ["--practice-packet", "--first", "before", "--second", "aggregate", "--output", str(destination)]
        result = subprocess.run([sys.executable, "-I", "-S", "-B", str(self.script), *generate],
                                cwd=self.cwd, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        with zipfile.ZipFile(destination) as archive:
            members = [(name, archive.read(name)) for name in archive.namelist()]
        def variant(name, entries):
            path = self.cwd / name
            with zipfile.ZipFile(path, "w") as archive:
                for member, data in entries:
                    archive.writestr(member, data)
            return path
        incomplete = variant("incomplete.zip", members[:-1])
        changed = variant("changed.zip", members[:-1] + [("judgment.txt", b"FABRICATED")])
        extra = variant("extra.zip", members + [("extra.txt", b"FABRICATED")])
        oversized = self.cwd / "oversized.zip"
        oversized.write_bytes(b" " * 65537)
        envelope = self.cwd / "envelope.zip"
        envelope.write_bytes(destination.read_bytes() + b"FABRICATED")
        malformed = self.cwd / "malformed.zip"
        malformed.write_bytes(b"FABRICATED")
        for path, second, code, reason in (
            (destination, "aggregate", 0, b"authenticity not established"),
            (destination, "unavailable", 2, b"member payload differs"),
            (incomplete, "aggregate", 2, b"exactly the three"),
            (changed, "aggregate", 2, b"member payload differs"),
            (extra, "aggregate", 2, b"exactly the three"),
            (oversized, "aggregate", 2, b"64 KiB"),
            (envelope, "aggregate", 2, b"envelope differs"),
            (malformed, "aggregate", 2, b"invalid or incomplete ZIP"),
        ):
            before = self.snapshot()
            args = ["--check-practice-packet", "--first", "before", "--second", second, "--packet", str(path)]
            reads = [str(self.mini / SAMPLES / f"{name}.json") for name in ("before", second)]
            result = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", AUDIT, str(self.script),
                                     json.dumps(args), json.dumps(reads)], cwd=self.cwd, capture_output=True, timeout=20)
            self.assertEqual(result.returncode, code, result.stderr)
            self.assertIn(reason, result.stdout if code == 0 else result.stderr)
            self.assertNotIn(b"FABRICATED", result.stderr)
            self.assertEqual(self.snapshot(), before)

    def test_practice_packet(self):
        destination = self.cwd / "practice packet.zip"
        args = ["--practice-packet", "--first", "before", "--second", "aggregate", "--output"]
        def run(path, options=args):
            return subprocess.run([sys.executable, "-I", "-S", "-B", str(self.script), *options, str(path)],
                                  cwd=self.cwd, capture_output=True, timeout=20)
        before = self.snapshot()
        result = run(destination)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = destination.read_bytes()
        with zipfile.ZipFile(destination) as archive:
            self.assertEqual(archive.namelist(), ["START-HERE.html", "comparison.html", "judgment.txt"])
            self.assertIsNone(archive.testzip())
            self.assertEqual(hashlib.sha256(archive.read("comparison.html")).hexdigest(),
                             "a778a36c842020f70c42fa46d6be7568cd71b21a6593042643fdd90fdec84049")
            note = archive.read("judgment.txt").decode()
            code = note.splitlines()[1].removeprefix("Handoff code: ")
            self.assertRegex(code, r"^[0-9A-F]{8}(?:-[0-9A-F]{8}){3}$")
            self.assertEqual(note, f"Sentinel fabricated reviewer note v1\nHandoff code: {code}\nPre-reveal judgment:\n")
            entry = archive.read("START-HERE.html").decode()
            self.assertIn(code, entry)
            self.assertIn('href="comparison.html"', entry)
            for name in ("START-HERE.html", "comparison.html"):
                page = archive.read(name).lower()
                self.assertNotIn(b"<script", page)
                self.assertNotIn(b"https:", page)
            extracted = self.cwd / "recipient only"
            extracted.mkdir()
            archive.extractall(extracted)
            self.assertEqual(set(p.name for p in extracted.iterdir()), set(archive.namelist()))
        self.assertEqual(run(destination).returncode, 2)
        self.assertEqual(destination.read_bytes(), data)
        replay = self.cwd / "replay.zip"
        self.assertEqual(run(replay).returncode, 0)
        self.assertEqual(replay.read_bytes(), data)
        self.assertEqual(run(self.cwd / "invalid.zip", ["--practice-packet", "--first", "before",
                                                       "--second", "decoy.json", "--output"]).returncode, 2)
        self.assertFalse((self.cwd / "invalid.zip").exists())
        self.assertEqual({key: self.snapshot()[key] for key in before}, before)

    def test_fabricated_triage_publication(self):
        dest = self.cwd / "triage page.html"
        args = ["--triage-html", "--first", "before", "--second", "aggregate", "--output", str(dest)]
        before = self.snapshot()
        reads = [str(self.mini / SAMPLES / f"{name}.json") for name in ("before", "aggregate")]
        def run(arguments, expected_reads):
            return subprocess.run([sys.executable, "-I", "-S", "-B", "-c", CANDIDATE_AUDIT,
                                   str(self.script), json.dumps(arguments), str(self.cwd),
                                   json.dumps(expected_reads)], cwd=self.cwd, capture_output=True, timeout=20)
        result = run(args, reads)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = dest.read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "a778a36c842020f70c42fa46d6be7568cd71b21a6593042643fdd90fdec84049")
        self.assertEqual(self.snapshot(), before | {str(dest): data})
        self.assertEqual(run(args, reads).returncode, 2)
        self.assertEqual(run([*args, "--second", "before"], []).returncode, 2)
        self.assertEqual(run([*args[:4], "decoy.json", *args[5:]], []).returncode, 2)
        self.assertEqual(self.snapshot(), before | {str(dest): data})
        self.assertEqual(set(self.cwd.iterdir()), {dest, self.cwd / "decoy.json"})

    def test_candidate_success_and_determinism(self):
        from html.parser import HTMLParser
        class View(HTMLParser):
            def __init__(self, data):
                super().__init__()
                self.tags = []
                self.feed(data)
            def handle_starttag(self, tag, attrs):
                self.tags.append((tag, dict(attrs)))
        before = self.snapshot()
        for second, state, mode in (("before", "COMPARABLE", "arithmetic"),
                                    ("not-comparable", "NOT_COMPARABLE", "withheld"),
                                    ("unavailable", "UNAVAILABLE", "withheld")):
            with self.subTest(second=second):
                dest = self.cwd / ("candidate " + second + ".html")
                args = self.args(second, state, mode)
                result = self.run_candidate(args, dest, ["aggregate", second])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, b"")
                data = dest.read_bytes()
                direct = self.cwd / "candidate replay.html"
                replay = self.run_candidate(args, direct, ["aggregate", second])
                self.assertEqual(replay.returncode, 0, replay.stderr)
                self.assertEqual(data, direct.read_bytes())
                html = data.decode("utf-8")
                self.assertIn("Candidate preview — not published or accepted", html)
                self.assertIn("Second comparison state: " + state, html)
                self.assertEqual(html.count("<table>"), 1)
                self.assertEqual(html.count("<tbody>"), 1)
                self.assertEqual(html.count("<details>"), 1)
                self.assertLess(html.index('id="note-a"'), html.index("<details>"))
                self.assertGreater(html.index("Draft claim:"), html.index("<details>"))
                self.assertNotIn("example_", html)
                self.assertNotIn("input_digest", html)
                self.assertNotIn(str(self.cwd), html)
                self.assertNotIn("url(", html.lower())
                for tag, attrs in View(html).tags:
                    self.assertNotIn(tag, {"script", "form", "iframe", "img", "link", "object", "embed"})
                    self.assertFalse(any(k.startswith("on") or k in {"src", "action"} for k in attrs))
                    if "href" in attrs:
                        self.assertIn(attrs["href"], {"#observe", "#explain", "#note-a", "#top"})
                if second == "not-comparable":
                    self.assertEqual(hashlib.sha256(data).hexdigest(),
                                     "ee8526827174aa2268c18d87ec2d6e61a63da17e5838170b00ae5da9e1496923")
                # Compare exact table with the existing canonical pair projection.
                sys.path.insert(0, str(ROOT / "agents/src/orchestration"))
                from coverage_comparison import coverage_summary_pair_html
                pair = coverage_summary_pair_html(
                    json.loads((ROOT / SAMPLES / "aggregate.json").read_bytes()),
                    json.loads((ROOT / SAMPLES / f"{second}.json").read_bytes()))
                self.assertEqual(re.search(r"<table>.*?</table>", html, re.S).group(),
                                 re.search(r"<table>.*?</table>", pair, re.S).group())
                dest.unlink()
                direct.unlink()
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(list(self.cwd.iterdir()), [self.cwd / "decoy.json"])

    def test_candidate_conflicts_and_destination_refusals(self):
        dest = self.cwd / "candidate.html"
        args = self.args("not-comparable", "NOT_COMPARABLE", "withheld")
        before = self.snapshot()
        stale = self.run_candidate(self.args("not-comparable", "NOT_COMPARABLE", "withheld", "UNAVAILABLE"),
                                   dest, ["aggregate", "not-comparable"])
        self.assertEqual(stale.returncode, 1, stale.stderr)
        self.assertEqual(stale.stdout, b"")
        self.assertEqual(self.snapshot(), before)
        dest.write_bytes(b"FABRICATED_EXISTING")
        before = self.snapshot()
        for path in (dest, self.mini / "forbidden.html", self.cwd / "missing" / "candidate.html",
                     self.cwd / "wrong.txt"):
            result = self.run_candidate(args, path, ["aggregate", "not-comparable"])
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(result.stdout, b"")
            self.assertEqual(self.snapshot(), before)
        self.assertEqual(set(self.cwd.iterdir()), {dest, self.cwd / "decoy.json"})

    def test_separate_handoff_and_pair_refusal(self):
        before = self.snapshot()
        keys = []
        for second, state, mode in (("before", "COMPARABLE", "arithmetic"),
                                    ("not-comparable", "NOT_COMPARABLE", "withheld"),
                                    ("unavailable", "UNAVAILABLE", "withheld")):
            args = self.args(second, state, mode)
            pages = []
            for option in ("--review-html", "--explanation-html"):
                dest = self.cwd / (option[2:] + ".html")
                result = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", CANDIDATE_AUDIT,
                                         str(self.script), json.dumps([*args, option, str(dest)]),
                                         str(self.cwd), json.dumps([str(self.mini / SAMPLES / f"{n}.json")
                                                                  for n in ("aggregate", second)])],
                                        cwd=self.cwd, capture_output=True, timeout=20)
                self.assertEqual(result.returncode, 0, result.stderr)
                data = dest.read_bytes()
                dest.unlink()
                replay = subprocess.run([sys.executable, "-I", "-S", "-B", str(self.script), *args, option, str(dest)],
                                        cwd=self.cwd, capture_output=True, timeout=20)
                self.assertEqual(replay.returncode, 0, replay.stderr)
                self.assertEqual(dest.read_bytes(), data)
                dest.unlink()
                pages.append(data)
            review, answer = pages
            if second == "not-comparable":
                self.assertEqual(hashlib.sha256(review).hexdigest(),
                                 "390cb193b60a61bf2869a50e0a64b89e7ef58503ff926dab8a5275721f469fc6")
                self.assertEqual(hashlib.sha256(answer).hexdigest(),
                                 "4c7e0d53d9337ea87c9c32b5a9c6de89afe9375e0c8d4ee46f08f87d2c0e1265")
            code = lambda page: re.search(rb'id="handoff-code">([0-9A-F-]+)</strong>', page).group(1).decode()
            keys.append(code(review))
            self.assertEqual(code(review), code(answer))
            if second == "not-comparable":
                self.assertEqual(code(review), "20BA6163-03B4B29D-20ED4CFB-335E1AE4")
            self.assertIn(b"<textarea", review)
            self.assertIn(("Sentinel fabricated reviewer note v1\nHandoff code: " + code(review) +
                           "\nPre-reveal judgment:\n</textarea>").encode(), review)
            self.assertIn(b"<table>", review)
            for hidden in (b"<details", b"Draft claim:", b"Authored explanation excerpt",
                           b"AGGREGATE_PAIR_REVIEW.md", b"Source: fabricated",
                           b"Both selected summaries are internally COMPARABLE.",
                           b"UNAVAILABLE has no established counts."):
                self.assertNotIn(hidden, review)
            self.assertIn(b"<details>", answer)
            self.assertIn(b"Draft claim: " + state.encode(), answer)
            self.assertNotIn(b"<table>", answer)
            self.assertNotIn(b"<textarea", answer)
            for page in pages:
                self.assertIn(b"do not use the explanation", page)
                self.assertIn(b"do not authenticate either file", page)
                self.assertNotIn(b"<script", page)
                self.assertNotIn(b'href="http', page)
                self.assertNotIn(b"src=", page)
        self.assertEqual(len(set(keys)), 3)
        for supplied, expected in (([keys[0], keys[0]], 0), ([keys[0], keys[1]], 1),
                                   ([keys[0], "FABRICATED_INVALID"], 2)):
            result = self.run_draft(["--match-handoff", *supplied], [])
            self.assertEqual(result.returncode, expected, result.stderr)
            if expected:
                self.assertEqual(result.stdout, b"")
                self.assertNotIn(b"FABRICATED_INVALID", result.stderr)
            if expected == 1:
                self.assertIn(b"do not use the explanation", result.stderr)
        self.assertEqual(self.snapshot(), before)

    def test_separate_handoff_invalid_and_existing_refused(self):
        args = self.args("not-comparable", "NOT_COMPARABLE", "withheld")
        dest = self.cwd / "existing.html"
        dest.write_bytes(b"FABRICATED_EXISTING")
        absent = self.cwd / "absent.html"
        for option in ("--review-html", "--explanation-html"):
            self.assertEqual(self.run_draft([*args, option, str(dest)], ["aggregate", "not-comparable"]).returncode, 2)
            self.assertEqual(self.run_draft([*self.args("not-comparable", "COMPARABLE", "arithmetic"),
                                           option, str(absent)], ["aggregate", "not-comparable"]).returncode, 1)
        self.assertEqual(self.run_draft([*args, "--review-html", str(absent), "--explanation-html", str(dest)], []).returncode, 2)

    def test_candidate_complete_file_boundary(self):
        dest = self.cwd / "candidate.html"
        before = self.snapshot()
        for fault in ("interrupted", "conflict"):
            result = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", BOUNDARY,
                                     str(self.script), str(dest), fault], cwd=self.cwd,
                                    capture_output=True, timeout=20)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(result.stdout, b"")
            if fault == "conflict":
                self.assertEqual(dest.read_bytes(), b"FABRICATED_CONFLICT")
                dest.unlink()
            self.assertEqual(self.snapshot(), before)
            self.assertEqual(list(self.cwd.iterdir()), [self.cwd / "decoy.json"])


if __name__ == "__main__":
    unittest.main()
