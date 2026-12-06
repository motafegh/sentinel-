"""Preview a draft teaching pair from the four committed fabricated v1 summaries."""
from __future__ import annotations

import sys

if __name__ == "__main__" and not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
    print("ERROR: use Python -I -S -B and select exactly one value per field.", file=sys.stderr)
    raise SystemExit(2)

import argparse
import hashlib
import io
import zipfile
import os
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
from build_reviewer_independent_exercise import CASES, GUIDE, SAMPLES, _paragraph, candidate_html, handoff_html
from coverage_comparison import _SUMMARY_STATES, _summary_pair_values, coverage_summary_pair_text, coverage_summary_pair_html, coverage_summary_three_html
from render_report import MAX_AGGREGATE_INPUT_BYTES, _load_report, _write_trusted_output
from review_fixture_expectations import EXPECTED
from reviewer_note import HANDOFF_CODE, note_template, note_code, _read_note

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


def _validate_draft(first: str, second: str, expected_state: str, expected_differences: str,
                    explanation_state: str):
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
    return left, right, explanation


def preview(first: str, second: str, expected_state: str, expected_differences: str,
            explanation_state: str) -> str:
    left, right, explanation = _validate_draft(first, second, expected_state, expected_differences, explanation_state)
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


def _write_candidate(path: Path, data: bytes, *, suffix: str = ".html") -> None:
    _write_trusted_output(path, data, root=ROOT, suffix=suffix)


def create_candidate(path: Path, first: str, second: str, expected_state: str,
                     expected_differences: str, explanation_state: str, *, handoff=None) -> None:
    left, right, explanation = _validate_draft(first, second, expected_state, expected_differences, explanation_state)
    fields = (left, right, first, second, expected_state, expected_differences, explanation_state, explanation)
    data = candidate_html(*fields) if handoff is None else handoff_html(*fields, answer=handoff == "explanation")
    _write_candidate(path, data)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "ERROR: select exactly one value for each built-in draft field; no input paths are supported.\n")


def _practice_code(first: str, second: str, comparison: bytes) -> str:
    # Pair code binds the ordered selection and exact comparison, not an answer.
    digest = hashlib.sha256(b"sentinel-practice-v1\0" + first.encode("ascii") +
                            b"\0" + second.encode("ascii") + b"\0" + comparison).hexdigest().upper()[:32]
    return "-".join(digest[i:i+8] for i in range(0, 32, 8))


def _practice_packet(first: str, second: str, comparison: bytes) -> bytes:
    code = _practice_code(first, second, comparison)
    entry = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Fabricated comparison practice</title></head><body><main>'
        '<h1>Fabricated comparison practice</h1>'
        f'<p>Selected pair: {first} to {second}. Pair code: {code}.</p>'
        '<ol><li><a href="comparison.html">Inspect comparison</a> offline.</li>'
        '<li>Open judgment.txt in a local text editor, keep its header and write your own judgment.</li>'
        '<li>Save your note locally. No answer or scoring is included.</li></ol>'
        '<p>The code associates the note with this pair; it does not authenticate it or establish independence.</p>'
        '</main></body></html>\n'
    ).encode("utf-8")
    return _practice_zip((("START-HERE.html", entry), ("comparison.html", comparison),
                          ("judgment.txt", note_template(code).encode("utf-8"))))


def _practice_zip(members: tuple[tuple[str, bytes], ...]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, data in members:
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
    return buffer.getvalue()


THREE_PRACTICE_CASES = ("unavailable", "not-comparable")


def _three_practice_material(case: str) -> tuple[bytes, str, tuple[dict, dict, dict]]:
    names = ("before", "aggregate", case)
    first, second, third = (_sample(name) for name in names)
    review = coverage_summary_three_html(first, second, third).encode("utf-8")
    for name, summary in zip(names, (first, second, third)):
        _check_authored_case(name, summary, EXPECTED)
    selection = b"\0".join(name.encode("ascii") for name in names)
    digest = hashlib.sha256(b"sentinel-three-practice-v1\0" + selection + b"\0" + review).hexdigest().upper()[:32]
    code = "-".join(digest[i:i+8] for i in range(0, 32, 8))
    return review, code, (first, second, third)


def _three_practice_key(code: str, first: dict, second: dict, third: dict) -> bytes:
    text = ("Fabricated facilitator answer key (keep separate from reviewer packet)\n"
            f"Practice code: {code}\n"
            "Code associates materials only; not authenticity, correctness of a reviewer judgment or independence.\n"
            "Selection order is not authenticated chronology. Do not combine differences.\n\n"
            "Snapshot 1 to snapshot 2\n" + coverage_summary_pair_text(first, second) +
            "\nSnapshot 2 to snapshot 3\n" + coverage_summary_pair_text(second, third))
    return text.encode("utf-8")


def _three_practice_packet(case: str, review: bytes, code: str) -> bytes:
    entry = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Fabricated three-snapshot practice</title></head><body><main>'
        '<h1>Fabricated three-snapshot practice</h1>'
        f'<p>Practice code: {code}.</p>'
        '<p>Selection order is not authenticated chronology. Do not combine differences.</p>'
        '<ol><li><a href="review.html">Open the three-snapshot review</a> offline.</li>'
        '<li>Read both adjacent comparisons. For each, record what is established, withheld and not inferable.</li>'
        + ('<li>Check the difference column before subtracting visible counts; a numeric zero in a snapshot is not a zero difference.</li>'
           if case == "not-comparable" else '') +
        '<li>Print the review with browser headers and footers disabled, or write your two judgments on paper.</li>'
        '<li>Finish both judgments before consulting the facilitator. No key, score, response collection or network is needed.</li></ol>'
        '<p>The code associates materials only; it does not authenticate them or establish independence.</p>'
        '</main></body></html>\n'
    ).encode("utf-8")
    return _practice_zip((("START-HERE.html", entry), ("review.html", review)))


def _three_practice_main(arguments: list[str], *, key: bool) -> int:
    """Selected fabricated lesson; separate reviewer and facilitator files."""
    parser = Parser(description="Publish the built-in three-snapshot practice lesson.", allow_abbrev=False)
    parser.add_argument("--case", choices=THREE_PRACTICE_CASES, action="append")
    parser.add_argument("--output", type=Path, required=True, action="append")
    args = parser.parse_args(arguments)
    try:
        if len(args.output) != 1:
            raise ValueError("select one destination")
        if args.case is not None and len(args.case) != 1:
            raise ValueError("select one case")
        case = args.case[0] if args.case else "unavailable"
        review, code, summaries = _three_practice_material(case)
        data = _three_practice_key(code, *summaries) if key else _three_practice_packet(case, review, code)
        _write_candidate(args.output[0], data, suffix=".txt" if key else ".zip")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        print("ERROR: fabricated three-snapshot practice refused; select one absent destination in trusted local scratch.", file=sys.stderr)
        return 2
    print("Created separate fabricated facilitator key." if key else "Created fabricated reviewer packet without answer key.")
    return 0


MAX_PACKET_BYTES = 65536


def _check_packet(path: Path, expected: bytes, *, three: bool = False) -> str | None:
    """Only inspect bounded bytes; never extract or interpret HTML."""
    try:
        raw = _read_note(path, suffix=".zip", max_bytes=MAX_PACKET_BYTES)
    except (OSError, ValueError):
        return "unreadable, unsupported path/type, or packet exceeds 64 KiB"
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as actual, zipfile.ZipFile(io.BytesIO(expected)) as reference:
            infos = actual.infolist()
            if sorted(info.filename for info in infos) != sorted(reference.namelist()):
                return ("expected only START-HERE.html and review.html, once each" if three
                        else "expected exactly the three practice members, once each")
            for info in infos:
                canonical = reference.getinfo(info.filename)
                if info.file_size > MAX_PACKET_BYTES:
                    return "member exceeds 64 KiB"
                if (info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 1
                        or info.compress_size != info.file_size):
                    return "unsupported member encoding"
                if info.file_size != canonical.file_size or actual.read(info) != reference.read(canonical):
                    return ("member payload differs from selected case" if three
                            else "member payload differs from selected ordered pair")
    except (OSError, ValueError, EOFError, RuntimeError, NotImplementedError, zipfile.BadZipFile):
        return "invalid or incomplete ZIP"
    if raw != expected:
        return "ZIP envelope differs from canonical generation"
    return None


def _packet_preflight_main(arguments: list[str]) -> int:
    class PreflightParser(argparse.ArgumentParser):
        def error(self, message):
            self.exit(2, "ERROR: select one distinct built-in ordered pair and one ZIP.\n")

    parser = PreflightParser(description="Read-only fabricated packet consistency check.", allow_abbrev=False)
    parser.add_argument("--first", choices=BASELINES, required=True, action="append")
    parser.add_argument("--second", choices=SAMPLE_NAMES, required=True, action="append")
    parser.add_argument("--packet", type=Path, required=True, action="append")
    args = parser.parse_args(arguments)
    if any(len(values) != 1 for values in vars(args).values()) or args.first == args.second:
        print("ERROR: select one distinct built-in ordered pair and one ZIP.", file=sys.stderr)
        return 2
    try:
        first, second = args.first[0], args.second[0]
        comparison = coverage_summary_pair_html(_sample(first), _sample(second), triage=True).encode("utf-8")
        reason = _check_packet(args.packet[0], _practice_packet(first, second, comparison))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        reason = "canonical fabricated inputs unavailable or invalid"
    if reason:
        print(f"REFUSED: {reason}.", file=sys.stderr)
        return 2
    print("Consistent with canonical fabricated packet for selected ordered pair; authenticity not established.")
    return 0


def _three_practice_preflight_main(arguments: list[str]) -> int:
    class PreflightParser(argparse.ArgumentParser):
        def error(self, message):
            self.exit(2, "ERROR: select one built-in case, one ZIP and one separate TXT key.\n")

    parser = PreflightParser(description="Read-only three-snapshot practice consistency check.", allow_abbrev=False)
    parser.add_argument("--case", choices=THREE_PRACTICE_CASES, required=True, action="append")
    parser.add_argument("--packet", type=Path, required=True, action="append")
    parser.add_argument("--key", type=Path, required=True, action="append")
    args = parser.parse_args(arguments)
    if any(len(values) != 1 for values in vars(args).values()):
        parser.error("repeated selection")

    case = args.case[0]
    try:
        review, code, summaries = _three_practice_material(case)
        packet = _three_practice_packet(case, review, code)
        key = _three_practice_key(code, *summaries)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        print("REFUSED: canonical fabricated inputs unavailable or invalid.", file=sys.stderr)
        return 2

    reason = _check_packet(args.packet[0], packet, three=True)
    if reason is None:
        try:
            actual_key = _read_note(args.key[0], max_bytes=MAX_PACKET_BYTES)
        except (OSError, ValueError):
            reason = "unreadable, unsupported path/type, or key exceeds 64 KiB"
        else:
            if actual_key != key:
                reason = "key differs from canonical generation for selected case"
    if reason:
        print(f"REFUSED: {reason}.", file=sys.stderr)
        return 2
    print("Packet and separate key match canonical generation for selected fabricated case; authenticity not established.")
    return 0


def _practice_note_main(arguments: list[str]) -> int:
    class NoteParser(argparse.ArgumentParser):
        def error(self, message):
            self.exit(2, "ERROR: select one distinct built-in ordered pair and one note.\n")

    parser = NoteParser(description="Read-only fabricated practice note pairing.", allow_abbrev=False)
    parser.add_argument("--first", choices=BASELINES, required=True, action="append")
    parser.add_argument("--second", choices=SAMPLE_NAMES, required=True, action="append")
    parser.add_argument("--note", type=Path, required=True, action="append")
    args = parser.parse_args(arguments)
    if any(len(values) != 1 for values in vars(args).values()) or args.first == args.second:
        print("ERROR: select one distinct built-in ordered pair and one note.", file=sys.stderr)
        return 2
    try:
        first, second = args.first[0], args.second[0]
        comparison = coverage_summary_pair_html(_sample(first), _sample(second), triage=True).encode("utf-8")
        expected = _practice_code(first, second, comparison)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        print("REFUSED: canonical fabricated inputs unavailable or invalid.", file=sys.stderr)
        return 2
    try:
        selected = note_code(_read_note(args.note[0]))
    except (OSError, ValueError):
        print("REFUSED: require a bounded UTF-8 note with original header and nonempty judgment.", file=sys.stderr)
        return 2
    if selected != expected:
        print("REVIEW REQUIRED: note does not pair with selected ordered pair.", file=sys.stderr)
        return 1
    print("Note pairs with selected fabricated ordered pair; correctness, authenticity, timing and independence not verified.")
    return 0


def _triage_main(arguments: list[str], *, packet: bool = False, plain: bool = False) -> int:
    """Explicitly selected built-in comparison; reuse candidate publication."""
    parser = Parser(description="Publish a fabricated-only triage page.", allow_abbrev=False)
    parser.add_argument("--first", choices=BASELINES, required=True, action="append")
    parser.add_argument("--second", choices=SAMPLE_NAMES, required=True, action="append")
    parser.add_argument("--output", type=Path, required=True, action="append")
    args = parser.parse_args(arguments)
    try:
        if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
            raise ValueError("isolated Python required")
        if any(len(values) != 1 for values in vars(args).values()) or args.first == args.second:
            raise ValueError("select distinct built-in operands")
        left, right = _sample(args.first[0]), _sample(args.second[0])
        data = coverage_summary_pair_html(left, right, triage=True).encode("utf-8")
        if plain:
            code = _practice_code(args.first[0], args.second[0], data)
            text = (f"Fabricated comparison practice\nSelected pair: {args.first[0]} to {args.second[0]}\n"
                    f"Pair code: {code}\n"
                    "Pair code associates the note with the comparison; authenticity and independence not established.\n\n"
                    + coverage_summary_pair_text(left, right))
            _write_candidate(args.output[0], text.encode("utf-8"), suffix=".txt")
        elif packet:
            _write_candidate(args.output[0], _practice_packet(args.first[0], args.second[0], data), suffix=".zip")
        else:
            _write_candidate(args.output[0], data)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ImportError, RecursionError):
        print("ERROR: fabricated triage refused; select distinct built-in operands and an absent destination in trusted local scratch.", file=sys.stderr)
        return 2
    if plain:
        print("Created requested fabricated text comparison; no authenticity or acceptance established.")
        return 0
    print("Created requested fabricated practice packet; no authenticity or acceptance established." if packet else
          "Created requested fabricated triage page; no authenticity or acceptance established.")
    return 0


def main(argv=None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if arguments and arguments[0] in {"--three-practice-packet", "--three-practice-key"}:
        return _three_practice_main(arguments[1:], key=arguments[0] == "--three-practice-key")
    if arguments and arguments[0] == "--check-three-practice-packet":
        return _three_practice_preflight_main(arguments[1:])
    if arguments and arguments[0] == "--check-practice-note":
        return _practice_note_main(arguments[1:])
    if arguments and arguments[0] == "--check-practice-packet":
        return _packet_preflight_main(arguments[1:])
    if arguments and arguments[0] in {"--triage-html", "--practice-packet", "--comparison-text"}:
        return _triage_main(arguments[1:], packet=arguments[0] == "--practice-packet",
                            plain=arguments[0] == "--comparison-text")
    if arguments and arguments[0] == "--match-handoff":
        # Compare transcribed codes only. No file paths or content are read.
        if len(arguments) != 3 or any(not HANDOFF_CODE.fullmatch(key)
                                       for key in arguments[1:]):
            print("ERROR: supply exactly two complete handoff codes.", file=sys.stderr)
            return 2
        if arguments[1] != arguments[2]:
            print("REVIEW REQUIRED: handoff codes differ; do not use the explanation.", file=sys.stderr)
            return 1
        print("Handoff codes match; this does not authenticate either file or establish blind independence.")
        return 0
    parser = Parser(description=__doc__, allow_abbrev=False)
    for option, choices in (("first", BASELINES), ("second", SAMPLE_NAMES),
                            ("expected-state", tuple(_SUMMARY_STATES)),
                            ("expected-differences", ("arithmetic", "withheld")),
                            ("explanation-state", tuple(_SUMMARY_STATES))):
        parser.add_argument("--" + option, choices=choices, required=True, action="append")
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--candidate-html", type=Path, action="append", help="explicit new HTML destination in trusted scratch outside checkout")
    outputs.add_argument("--review-html", type=Path, action="append", help="new review-only handoff HTML")
    outputs.add_argument("--explanation-html", type=Path, action="append", help="new separate explanation HTML")
    args = parser.parse_args(argv)
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode) or any(
        len(values) != 1 for values in vars(args).values() if values is not None
    ):
        print("ERROR: use Python -I -S -B and select exactly one value per field.", file=sys.stderr)
        return 2
    output = args.candidate_html or args.review_html or args.explanation_html
    try:
        fields = (args.first[0], args.second[0], args.expected_state[0],
                  args.expected_differences[0], args.explanation_state[0])
        if output is not None:
            handoff = "review" if args.review_html else "explanation" if args.explanation_html else None
            create_candidate(output[0], *fields, handoff=handoff)
            result = ("Created requested fabricated candidate preview; not published or accepted.\n" if handoff is None
                      else "Created requested fabricated handoff page; not published or accepted.\n")
        else:
            result = preview(*fields)
    except DraftConflict as exc:
        # Only fixed, authored diagnostics above; never echo input data.
        print(f"REVIEW REQUIRED: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ImportError):
        if output is not None:
            print("ERROR: candidate preview refused; check draft inputs and select an absent HTML file in trusted local scratch.", file=sys.stderr)
        else:
            print("ERROR: fabricated case draft refused; verify selections and intact teaching inputs.", file=sys.stderr)
        return 2
    print(result, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
