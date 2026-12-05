"""Offline contributor journey using only the committed fabricated pair."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "agents/scripts/prepare_reporting_starter.py"
RENDERER = ROOT / "agents/scripts/render_report.py"
FIXTURES = ROOT / "agents/tests/fixtures/report_comparison"
SPEC = importlib.util.spec_from_file_location("reporting_starter", SCRIPT)
STARTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STARTER)


@unittest.skipUnless(os.name == "posix", "starter publishes only on POSIX")
class ReportingStarter(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.parent = Path(self.temporary.name)

    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), *map(str, args)],
                              cwd=self.parent, capture_output=True, timeout=30)

    def starter(self, destination):
        return self.run_cli("--scenario", STARTER.SCENARIO, "--output-dir", destination)

    def test_offline_journey_and_determinism(self):
        first, second = self.parent / "first", self.parent / "second"
        for destination in (first, second):
            result = self.starter(destination)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual({p.name for p in destination.iterdir()},
                             {"aggregate.json", "summary.txt", "MANIFEST.md"})
            self.assertTrue(all(p.is_file() and not p.is_symlink()
                                for p in destination.iterdir()))
        before = {file.name: file.read_bytes() for file in first.iterdir()}
        self.assertEqual(self.starter(first).returncode, 2)
        self.assertEqual({file.name: file.read_bytes() for file in first.iterdir()}, before)
        for file in first.iterdir():
            self.assertEqual(file.read_bytes(), (second / file.name).read_bytes())
            self.assertNotIn(str(self.parent).encode(), file.read_bytes())
            self.assertNotIn(str(ROOT).encode(), file.read_bytes())

        # Native contributors receive exactly the existing canonical bytes.
        samples = ROOT / "agents/examples/reporting-starter"
        for name in ("aggregate.json", "summary.txt"):
            self.assertEqual((samples / name).read_bytes(), (first / name).read_bytes())

        # Follow the manifest with an independent canonical sender and
        # dependency-free receiver, not a second comparison implementation.
        aggregate = self.parent / "replayed.json"
        sender = subprocess.run([
            sys.executable, "-I", "-B", str(RENDERER),
            "--input", str(FIXTURES / "fabricated-new.json"),
            "--compare-old", str(FIXTURES / "fabricated-old.json"),
            "--aggregate-json", str(aggregate),
        ], cwd=self.parent, capture_output=True, timeout=30)
        self.assertEqual(sender.returncode, 0, sender.stderr)
        self.assertEqual(aggregate.read_bytes(), (first / "aggregate.json").read_bytes())
        recipient = subprocess.run([
            sys.executable, "-I", "-S", "-B", str(RENDERER),
            "--receive-aggregate", str(first / "aggregate.json"), "--terminal",
        ], cwd=self.parent, capture_output=True, timeout=30)
        self.assertEqual(recipient.returncode, 0, recipient.stderr)
        self.assertEqual(recipient.stdout, (first / "summary.txt").read_bytes())
        self.assertNotIn(b"tool_status", aggregate.read_bytes())

    def test_refusals_do_not_touch_existing_paths(self):
        existing = self.parent / "existing"
        existing.mkdir()
        marker = existing / "marker"
        marker.write_bytes(b"preserve")
        file = self.parent / "file"
        file.write_bytes(b"preserve")
        link = self.parent / "link"
        link.symlink_to(existing, target_is_directory=True)
        dangling = self.parent / "dangling"
        dangling.symlink_to(self.parent / "missing")
        before = set(self.parent.iterdir())
        for target in (existing, file, link, dangling, link / "new",
                       self.parent / "missing" / "new", existing / ".." / "new"):
            with self.subTest(target=target.name):
                self.assertEqual(self.starter(target).returncode, 2)
        self.assertEqual(self.run_cli("--scenario", "unknown", "--output-dir",
                                      self.parent / "new").returncode, 2)
        self.assertEqual(self.run_cli("--scenario", STARTER.SCENARIO, "--output-dir",
                                     self.parent / "new", "--output-dir",
                                     self.parent / "other").returncode, 2)
        self.assertEqual(self.run_cli("--scenario", STARTER.SCENARIO).returncode, 2)
        self.assertEqual(self.run_cli("--scenario", STARTER.SCENARIO, "--output-dir",
                                     self.parent / "new", "--input", file).returncode, 2)
        self.assertEqual(set(self.parent.iterdir()), before)
        self.assertEqual(marker.read_bytes(), b"preserve")
        self.assertEqual(file.read_bytes(), b"preserve")
        self.assertEqual(set(existing.iterdir()), {marker})
        self.assertTrue(link.is_symlink() and dangling.is_symlink())

    def test_untrusted_parent_refused(self):
        parent = self.parent / "shared"
        parent.mkdir()
        parent.chmod(0o777)
        self.assertEqual(self.starter(parent / "new").returncode, 2)
        self.assertEqual(list(parent.iterdir()), [])

    def test_late_conflict_is_not_replaced(self):
        target = self.parent / "late"

        def create_conflict():
            target.write_bytes(b"late")
            return (("aggregate.json", b"unused"),)

        with patch.object(STARTER, "_contents", side_effect=create_conflict):
            with self.assertRaises(FileExistsError):
                STARTER.prepare(target)
        self.assertEqual(target.read_bytes(), b"late")

    def test_failed_generation_and_interrupted_write(self):
        destination = self.parent / "failed"
        with patch.object(STARTER, "_contents", side_effect=ValueError):
            with self.assertRaises(ValueError):
                STARTER.prepare(destination)
        self.assertFalse(destination.exists())

        neighbor = self.parent / "neighbor"
        neighbor.write_bytes(b"preserve")
        with patch.object(STARTER, "_write_file", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                STARTER.prepare(destination)
        self.assertTrue(destination.is_dir())
        self.assertFalse((destination / "MANIFEST.md").exists())
        self.assertEqual(self.starter(destination).returncode, 2)
        self.assertEqual(neighbor.read_bytes(), b"preserve")

    def test_fixture_symlink_rejected(self):
        target = self.parent / "fixture"
        target.symlink_to(FIXTURES / "fabricated-old.json")
        with self.assertRaises(ValueError):
            STARTER._fixture(target, None)
        folder = self.parent / "fixture-folder"
        folder.symlink_to(FIXTURES, target_is_directory=True)
        with self.assertRaises(OSError):
            STARTER._fixture(folder / "fabricated-old.json", None)


if __name__ == "__main__":
    unittest.main()
