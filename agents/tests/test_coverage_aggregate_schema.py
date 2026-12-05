"""Versioned structural contract parity and independent fabricated consumption."""

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_DIR = ROOT / "agents/schemas"
SCHEMA_NAME = "coverage_aggregate_v1.schema.json"
EXAMPLE = "check_coverage_aggregate.py"
sys.path.insert(0, str(ROOT / "agents"))
from src.orchestration.coverage_comparison import (  # noqa: E402
    comparison_aggregate,
    coverage_summary_text,
)


def canonical_accepts(value):
    try:
        coverage_summary_text(value)
    except (TypeError, ValueError):
        return False
    return True


def empty_aggregate(available):
    # No execution or detailed reports; these empty built-in maps need no
    # status interpreter. Unexpected use of status interpretation fails.
    def unused(_):
        raise AssertionError("empty map must not interpret statuses")

    return comparison_aggregate({"tool_status": {}} if available else {},
                                {"tool_status": {}}, status_display=unused)


@unittest.skipUnless(os.name == "posix", "fabricated starter creation requires POSIX")
class AggregateSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.folder = Path(temporary.name)
        cls.starter = cls.folder / "starter"
        result = subprocess.run([
            sys.executable, "-I", "-B",
            str(ROOT / "agents/scripts/prepare_reporting_starter.py"),
            "--scenario", "fabricated-coverage-comparison",
            "--output-dir", str(cls.starter),
        ], cwd=cls.folder, capture_output=True, timeout=30)
        if result.returncode:
            raise AssertionError("fabricated starter generation failed")
        cls.comparable = json.loads((cls.starter / "aggregate.json").read_bytes())
        cls.examples = (cls.comparable, empty_aggregate(True), empty_aggregate(False))
        schema = json.loads((SCHEMA_DIR / SCHEMA_NAME).read_bytes())
        Draft202012Validator.check_schema(schema)
        cls.validator = Draft202012Validator(schema, registry=Registry())

    def assert_agree(self, value, accepted):
        self.assertEqual(canonical_accepts(value), accepted)
        self.assertEqual(self.validator.is_valid(value), accepted)

    def test_canonical_states_and_boundaries(self):
        self.assertEqual([x["comparison_state"] for x in self.examples],
                         ["COMPARABLE", "NOT_COMPARABLE", "UNAVAILABLE"])
        for example in self.examples:
            self.assert_agree(example, True)
        # Zero is allowed in established individual counts. The maximum
        # union bound is inclusive, not an implied finding count.
        value = copy.deepcopy(self.comparable)
        value["counts"] = dict.fromkeys(value["counts"], 0)
        value["counts"]["unchanged"] = 1024
        self.assert_agree(value, True)
        value = empty_aggregate(True)
        value["counts"]["old_only"] = 1024
        self.assert_agree(value, True)
        value["counts"]["old_only"] = 0
        value["counts"]["withheld"] = 1
        self.assert_agree(value, True)

    def test_closed_objects_and_fixed_vocabulary(self):
        for example in self.examples:
            for key in example:
                value = copy.deepcopy(example)
                del value[key]
                self.assert_agree(value, False)
            for key in example["counts"]:
                value = copy.deepcopy(example)
                del value["counts"][key]
                self.assert_agree(value, False)
            for key, invalid in (
                ("schema_version", "2"), ("schema_version", 1),
                ("comparison_state", "FABRICATED_UNKNOWN"), ("comparison_state", []),
                ("scope_limitation", "FABRICATED_OTHER"), ("counts", []),
                ("FABRICATED_EXTRA", "FABRICATED_VALUE"),
            ):
                value = copy.deepcopy(example)
                value[key] = invalid
                self.assert_agree(value, False)
            value = copy.deepcopy(example)
            value["counts"]["FABRICATED_EXTRA"] = 0
            self.assert_agree(value, False)
        for value in (None, [], "FABRICATED", 1):
            self.assert_agree(value, False)

    def test_count_types_bounds_and_state_nullability(self):
        for example in self.examples:
            for key, original in example["counts"].items():
                for invalid in (-1, 1025, True, False, 0.5, "0", {}, []):
                    value = copy.deepcopy(example)
                    value["counts"][key] = invalid
                    self.assert_agree(value, False)
                value = copy.deepcopy(example)
                value["counts"][key] = 0 if original is None else None
                self.assert_agree(value, False)

    def test_intentional_structural_superset(self):
        # JSON Schema's mathematical integer differs from Python's exact
        # decoded int type. These are documented limits, not schema defects.
        for number in ("1.0", "1e0"):
            value = copy.deepcopy(self.comparable)
            value["counts"]["changed"] = json.loads(number)
            self.assertTrue(self.validator.is_valid(value))
            self.assertFalse(canonical_accepts(value))
        # A per-count bound does not establish a population bound.
        value = copy.deepcopy(self.comparable)
        value["counts"]["changed"] = 1024
        self.assertTrue(self.validator.is_valid(value))
        self.assertFalse(canonical_accepts(value))
        value = empty_aggregate(True)
        value["counts"]["old_only"] = value["counts"]["new_only"] = 1024
        self.assertTrue(self.validator.is_valid(value))
        self.assertFalse(canonical_accepts(value))
        # Established transition state requires at least one admitted pair.
        value = copy.deepcopy(self.comparable)
        value["counts"]["changed"] = value["counts"]["unchanged"] = 0
        self.assertTrue(self.validator.is_valid(value))
        self.assertFalse(canonical_accepts(value))

    def test_independent_consumer_and_refusals(self):
        # Two owned contract files and the restricted starter input only.
        # No Sentinel imports, fixture pair or analysis environment required.
        external = self.folder / "external"
        external.mkdir()
        for name in (SCHEMA_NAME, EXAMPLE):
            shutil.copyfile(SCHEMA_DIR / name, external / name)
        source = external / "aggregate.json"
        shutil.copyfile(self.starter / "aggregate.json", source)

        def check(raw, accepted):
            source.write_bytes(raw)
            before = {p.name: p.read_bytes() for p in external.iterdir()}
            result = subprocess.run([sys.executable, "-I", "-B", str(external / EXAMPLE),
                                     str(source)], cwd=external, capture_output=True,
                                    timeout=30)
            self.assertEqual(result.returncode, 0 if accepted else 2)
            if accepted:
                self.assertEqual(result.stdout, b"Structure accepted (v1 only); canonical semantic validation still required.\n")
                self.assertEqual(result.stderr, b"")
            else:
                self.assertEqual(result.stdout, b"")
                self.assertEqual(result.stderr, b"Aggregate refused: invalid or unsupported structure.\n")
            self.assertEqual({p.name: p.read_bytes() for p in external.iterdir()}, before)

        check(source.read_bytes(), True)
        for example in self.examples[1:]:
            check(json.dumps(example).encode(), True)
        for field in ("schema_version", "comparison_state", "scope_limitation", "FABRICATED_EXTRA"):
            value = copy.deepcopy(self.comparable)
            value[field] = "FABRICATED_PRIVATE_VALUE"
            check(json.dumps(value).encode(), False)
        value = copy.deepcopy(self.comparable)
        value["counts"]["FABRICATED_PRIVATE_FIELD"] = "FABRICATED_PRIVATE_VALUE"
        check(json.dumps(value).encode(), False)
        good = (self.starter / "aggregate.json").read_bytes()
        for raw in (b'{broken FABRICATED_PRIVATE_VALUE', b'\xffFABRICATED_PRIVATE_VALUE',
                    b'{"schema_version":"1","schema_version":"FABRICATED_PRIVATE_VALUE"}',
                    good + b" " * 4096, b'{"counts":{"changed":NaN}}',
                    b'{"counts":{"changed":1,"changed":2}}'):
            check(raw, False)


if __name__ == "__main__":
    unittest.main()
