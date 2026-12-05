"""Preview a draft teaching pair from the four committed fabricated v1 summaries."""
from __future__ import annotations

import sys

if __name__ == "__main__" and not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
    print("ERROR: use Python -I -S -B and select exactly one value per field.", file=sys.stderr)
    raise SystemExit(2)

import argparse
from collections import Counter
from pathlib import Path
import stat

# Match the existing exercise builder's resolved checkout root. On Windows
# a trusted temporary directory can be spelled with an 8.3 alias by the OS.
# The fixed files and directory components inside this root are checked below.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "agents/scripts"))
sys.path.insert(0, str(ROOT / "agents/src/orchestration"))
from build_reviewer_independent_exercise import CASES, GUIDE, SAMPLES, _paragraph
from coverage_comparison import _SUMMARY_STATES, _summary_pair_values, coverage_summary_pair_text
from render_report import MAX_AGGREGATE_INPUT_BYTES, _load_report
from review_fixture_expectations import EXPECTED

# Explicitly reuse the exercise's selected teaching operands, plus its baseline.
SAMPLE_NAMES = ("before", *(sample for _, sample, _ in CASES))
BASELINES = ("before", "aggregate")


class DraftConflict(ValueError):
    """An independent draft claim or authored expectation needs review."""


def _trusted_file(path: Path) -> Path:
    # Only fixed checkout files; refuse links/reparse points in the selected
    # tree. As with the starter, use an intact checkout not being modified.
    if not path.is_relative_to(ROOT):
        raise ValueError("teaching input outside checkout")
    for part in (path, *path.parents):
        info = part.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("linked teaching input")
        if part == ROOT:
            break
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("teaching input is not regular")
    return path


def _sample(name: str) -> dict:
    if name not in SAMPLE_NAMES:
        raise ValueError("unsupported teaching operand")
    return _load_report(_trusted_file(SAMPLES / f"{name}.json"), max_bytes=MAX_AGGREGATE_INPUT_BYTES)


def _check_authored_case(name: str, aggregate: dict, expected: dict) -> None:
    """Check existing guide conditions and applicable authored group totals."""
    if name == "aggregate":
        groups = Counter(row[0] for row in expected.values())
        # The original full old-to-new teaching pair is the one EXPECTED labels.
        if any(key not in {"changed", "unchanged", "old-only", "new-only", "withheld"} for key in groups):
            raise DraftConflict("Authored group vocabulary differs; review the fixture expectations.")
        for key, count in aggregate["counts"].items():
            if count != groups[key.replace("_", "-")]:
                raise DraftConflict("Authored full-pair group totals disagree with the shipped summary.")
    elif name == "not-comparable":
        # The guide explicitly selects ONLY the authored scope-mismatch row.
        if (expected.get("example_scope_mismatch", (None,))[0] != "withheld"
                or aggregate["comparison_state"] != "NOT_COMPARABLE"
                or any(aggregate["counts"][key] != value
                       for key, value in (("withheld", 1), ("old_only", 0), ("new_only", 0)))):
            raise DraftConflict("Authored scope-mismatch expectation disagrees with the shipped summary.")
    elif name == "unavailable" and aggregate["comparison_state"] != "UNAVAILABLE":
        raise DraftConflict("The authored omitted-map case no longer shows UNAVAILABLE.")
    elif name == "before" and aggregate["comparison_state"] != "COMPARABLE":
        raise DraftConflict("The authored old-to-old baseline no longer shows COMPARABLE.")
    # EXPECTED does not label the old-to-old or omitted-map exercise.
    # Do not invent independent row expectations for those operands.


def preview(first: str, second: str, expected_state: str, expected_differences: str,
            explanation_state: str) -> str:
    if first not in BASELINES or second not in SAMPLE_NAMES or first == second:
        raise ValueError("select distinct built-in teaching operands")
    left, right = _sample(first), _sample(second)
    left_state, right_state, _, rows = _summary_pair_values(left, right)
    if left_state != "COMPARABLE":
        raise DraftConflict("The selected authored baseline is no longer internally comparable.")
    _check_authored_case(first, left, EXPECTED)
    _check_authored_case(second, right, EXPECTED)
    mode = "withheld" if all(row[3] == "Not established" for row in rows) else "arithmetic"
    # Compare independently entered intentions, never derive or update them.
    conflicts = []
    if expected_state != right_state:
        conflicts.append("Expected second state disagrees with the canonical summary.")
    if expected_differences != mode:
        conflicts.append("Expected difference mode disagrees with the canonical pair.")
    if explanation_state != right_state:
        conflicts.append("Selected explanation state disagrees with the canonical summary.")
    if conflicts:
        raise DraftConflict(" ".join(conflicts))
    guide = _trusted_file(GUIDE).read_text(encoding="utf-8")
    if right_state == "COMPARABLE":
        # Reuse the direction-independent portion of the authored arithmetic
        # explanation; its subsequent +2 example applies only to before -> aggregate.
        paragraph = _paragraph(guide, "Both selected summaries are internally COMPARABLE.")
        explanation, marker, _ = paragraph.partition(" In particular,")
        if not marker or not any(row[3] not in ("0", "Not established") for row in rows):
            raise DraftConflict("Authored arithmetic explanation requires review.")
    else:
        explanation = _paragraph(guide, "UNAVAILABLE has no established counts.")
    return (
        "Fabricated case draft only; not published or accepted ground truth.\n"
        f"Selected teaching operands: {first}.json -> {second}.json\n"
        f"Draft claim: {expected_state}; differences {expected_differences}; explanation {explanation_state}.\n"
        "Canonical preview:\n"
        + coverage_summary_pair_text(left, right)
        + "\nAuthored explanation excerpt (AGGREGATE_PAIR_REVIEW.md):\n"
        + explanation + "\n"
        + "Draft claims agree with the canonical projection and applicable authored group expectations.\n"
        + "Review the excerpt in context before proposing a static exercise change; no files or labels changed.\n"
    )


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "ERROR: select exactly one value for each built-in draft field; no input paths are supported.\n")


def main(argv=None) -> int:
    parser = Parser(description=__doc__, allow_abbrev=False)
    for option, choices in (("first", BASELINES), ("second", SAMPLE_NAMES),
                            ("expected-state", tuple(_SUMMARY_STATES)),
                            ("expected-differences", ("arithmetic", "withheld")),
                            ("explanation-state", tuple(_SUMMARY_STATES))):
        parser.add_argument("--" + option, choices=choices, required=True, action="append")
    args = parser.parse_args(argv)
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode) or any(
        len(values) != 1 for values in vars(args).values()
    ):
        print("ERROR: use Python -I -S -B and select exactly one value per field.", file=sys.stderr)
        return 2
    try:
        result = preview(args.first[0], args.second[0], args.expected_state[0],
                         args.expected_differences[0], args.explanation_state[0])
    except DraftConflict as exc:
        # Only fixed, authored diagnostics above; never echo input data.
        print(f"REVIEW REQUIRED: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ImportError):
        print("ERROR: fabricated case draft refused; verify selections and intact teaching inputs.", file=sys.stderr)
        return 2
    print(result, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
