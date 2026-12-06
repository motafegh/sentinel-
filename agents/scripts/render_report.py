#!/usr/bin/env python3
"""Render selected saved report metadata to offline HTML or restricted comparison JSON."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any

MAX_INPUT_BYTES = 4 * 1024 * 1024
MAX_AGGREGATE_INPUT_BYTES = 4 * 1024
MAX_OUTPUT_BYTES = 16 * 1024 * 1024
MAX_DEPTH = 32
MAX_NODES = 100_000
MAX_ROWS = 512


class RenderError(ValueError):
    """An input or local output cannot be safely rendered."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RenderError("JSON contains duplicate object keys")
        result[key] = value
    return result


def _reject_constant(_value: str) -> None:
    raise RenderError("JSON contains a non-finite number")


def _check_structure(report: Any) -> dict[str, Any]:
    if not isinstance(report, dict):
        raise RenderError("expected a saved report JSON object, not an array or scalar")
    pending = [(report, 1)]
    seen = 0
    while pending:
        value, depth = pending.pop()
        seen += 1
        if depth > MAX_DEPTH or seen > MAX_NODES:
            raise RenderError("JSON exceeds the supported nesting or item limit")
        if isinstance(value, (dict, list)):
            child_count = len(value) * (2 if isinstance(value, dict) else 1)
            if seen + len(pending) + child_count > MAX_NODES:
                raise RenderError("JSON exceeds the supported nesting or item limit")
            if isinstance(value, dict):
                pending.extend((child, depth + 1) for child in value.values())
                pending.extend((key, depth + 1) for key in value)
            else:
                pending.extend((child, depth + 1) for child in value)
        elif isinstance(value, str):
            try:
                value.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise RenderError("JSON contains invalid Unicode") from exc
        elif isinstance(value, float) and not math.isfinite(value):
            raise RenderError("JSON contains a non-finite number")
    return report


def _load_report(path: Path, *, max_bytes: int = MAX_INPUT_BYTES) -> dict[str, Any]:
    limit_error = "input exceeds the 4 MiB limit" if max_bytes == MAX_INPUT_BYTES else "input exceeds the aggregate size limit"
    # Reject symlinks and special files before opening; on POSIX also protect
    # the final component at open time and prevent FIFO blocking on a race.
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise RenderError("input must be a regular JSON file, not a symlink or special file")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(path, flags), "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise RenderError("input must be a regular JSON file")
            if info.st_size > max_bytes:
                raise RenderError(limit_error)
            raw = source.read(max_bytes + 1)
    except OSError as exc:
        raise RenderError(f"cannot open/read selected input ({exc.strerror or type(exc).__name__})") from exc
    if len(raw) > max_bytes:
        raise RenderError(limit_error)
    try:
        report = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                            parse_constant=_reject_constant)
    except RenderError:
        raise
    except (ValueError, RecursionError) as exc:
        raise RenderError("invalid UTF-8 JSON or excessive nesting/number size") from exc
    return _check_structure(report)


def _number(value: Any, field: str) -> None:
    # The existing renderer interpolates attribution widths in CSS and formats
    # probabilities. Only numeric finite values may reach those fields.
    if type(value) not in (int, float):
        raise RenderError(f"{field} must be a finite number")
    try:
        valid = math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise RenderError(f"{field} must be a finite number")


def _validate_presentation(report: dict[str, Any]) -> None:
    """Validate renderer input shape, not evidence eligibility or findings."""
    address = report.get("contract_address")
    if address is not None and not isinstance(address, str):
        raise RenderError("contract_address must be text when present")
    verdicts = report.get("vulnerability_verdicts")
    if verdicts is None:
        verdicts = []
    if not isinstance(verdicts, list) or len(verdicts) > MAX_ROWS:
        raise RenderError("vulnerability_verdicts must be a list of at most 512 rows")
    for row in verdicts:
        if not isinstance(row, dict):
            raise RenderError("each verdict row must be an object")
        for field in ("vulnerability_class", "verdict"):
            if field in row and not isinstance(row[field], str):
                raise RenderError(f"verdict {field} must be text")
        if "probability" in row and row.get("ml_probability_available") is not False:
            _number(row["probability"], "verdict probability")
    confidence = report.get("confidence_by_class")
    if confidence is not None:
        if not isinstance(confidence, dict):
            raise RenderError("confidence_by_class must be an object")
        for value in confidence.values():
            if value is not None:
                _number(value, "confidence")
    attribution = report.get("metric_attribution")
    if attribution is not None:
        if not isinstance(attribution, dict):
            raise RenderError("metric_attribution must be an object")
        for row in attribution.values():
            if not isinstance(row, dict):
                raise RenderError("each metric_attribution entry must be an object")
            for field in ("ml_pct", "slither_pct", "rag_pct"):
                if field in row:
                    _number(row[field], f"metric_attribution {field}")
    statuses = report.get("tool_status")
    if isinstance(statuses, dict) and len(statuses) > MAX_ROWS:
        raise RenderError("tool_status exceeds the 512 entry limit")
    # Missing/malformed coverage and individual statuses are intentionally left
    # to the existing renderer's UNKNOWN/MISSING/WITHHELD behavior.


def _demo_report() -> dict[str, Any]:
    """Invented metadata only; no executed checks or source code."""
    return {
        "contract_address": "FABRICATED DEMO — no target or execution",
        "overall_verdict": "INCONCLUSIVE",
        "assessment": {
            "coverage": "INCOMPLETE",
            "coverage_reasons": ["Fabricated example: missing recorded evidence and incomplete scope."],
            "scope": "Demonstration metadata only; no checks were performed.",
        },
        "tool_status": {
            "slither": {"ran": True, "n_findings": 0, "screen_scope": {
                "completed": True, "selection": "explicit", "requested_detectors": ["example-one", "example-two"],
                "registered_detectors": ["example-one"], "missing_requested_detectors": ["example-two"],
            }},
            "aderyn": {"ran": False, "reason": "not_installed"},
            "example_failed": {"ran": False, "reason": "run_error"},
            "example_skipped": {"ran": False, "reason": "skipped_static_profile"},
            "example_not_run": {"ran": False, "reason": "not_started"},
            "example_unknown": {"ran": "unrecognized"},
            "example_completed": {"ran": True, "n_findings": 0},
        },
    }


def _render(report: dict[str, Any], *, previous_report: dict[str, Any] | None = None,
            aggregate_json: bool = False, coverage_summary: bool = False) -> bytes:
    if sys.version_info < (3, 11) or sys.version_info >= (3, 15):
        raise RenderError("use the supported AGENTS Python (3.11–3.14)")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        # Explicit prerequisite: do not silently degrade canonical statuses
        # merely because the caller selected an unprovisioned interpreter.
        from src.contracts.execution import parse_status  # noqa: F401
        from src.orchestration.visualizer import generate_hotspot_html
    except ImportError as exc:
        raise RenderError("AGENTS renderer prerequisites unavailable; use provisioned AGENTS Python with Pydantic v2") from exc
    try:
        if aggregate_json or coverage_summary:
            from src.orchestration.coverage_comparison import comparison_aggregate, coverage_summary_html
            from src.orchestration.visualizer import _status_display
            if previous_report is None:
                raise RenderError("aggregate requires two explicitly selected snapshots")
            aggregate = comparison_aggregate(previous_report, report, status_display=_status_display)
            if coverage_summary:
                rendered = coverage_summary_html(aggregate).encode("utf-8")
            else:
                rendered = (json.dumps(aggregate, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
        else:
            rendered = generate_hotspot_html({"final_report": report}, previous_report=previous_report).encode("utf-8")
    except (TypeError, ValueError, AttributeError, OverflowError, RecursionError) as exc:
        raise RenderError("report contains unsupported presentation metadata") from exc
    if len(rendered) > MAX_OUTPUT_BYTES:
        raise RenderError("rendered HTML exceeds the 16 MiB limit")
    return rendered


def _write_staged(path: Path, data: bytes) -> None:
    """Complete the private file before any final-name operation."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    try:
        remaining = memoryview(data)
        while remaining:
            written = os.write(fd, remaining)
            if written <= 0:
                raise OSError("staged write made no progress")
            remaining = remaining[written:]
        os.fsync(fd)
    finally:
        os.close(fd)


def _cleanup_stage(directory: Path, payload: Path) -> None:
    # Never recursively remove a directory or unlink the published name.
    # A cleanup failure must not mask a publication result.
    try:
        payload.unlink(missing_ok=True)
        directory.rmdir()
    except OSError:
        print(f"WARNING: private output staging cleanup incomplete: {directory}", file=sys.stderr)


def _write_new(path: Path, data: bytes) -> None:
    """Publish completed bytes by an exclusive hard link; no clobber fallback."""
    if os.name != "posix" or not hasattr(os, "link"):
        raise RenderError("complete output publication requires POSIX hard-link support")
    _publish_staged(path, data, lambda source, destination: os.link(source, destination, follow_symlinks=False))


def _publish_staged(path: Path, data: bytes, publish) -> None:
    """Shared complete-file staging; caller selects a verified no-replace primitive."""
    try:
        parent = path.parent.resolve(strict=True)
        destination = parent / path.name
        directory = Path(tempfile.mkdtemp(prefix=".sentinel-render-", dir=parent))
    except OSError as exc:
        raise RenderError("cannot create private output staging directory") from exc
    payload = directory / "payload"
    try:
        try:
            _write_staged(payload, data)
        except OSError as exc:
            raise RenderError("output write failed before publication; no destination created by this command") from exc
        try:
            # The selected primitive must create the final name only if absent;
            # an existing file, directory, hardlink or dangling symlink is not replaced.
            publish(payload, destination)
        except FileExistsError as exc:
            raise RenderError("output already exists; choose a new output path") from exc
        except (OSError, NotImplementedError) as exc:
            raise RenderError("complete output publication failed; local hard-link support required; no overwrite") from exc
    finally:
        _cleanup_stage(directory, payload)


def _trusted_output_destination(path: Path, *, root: Path, suffix: str = ".html") -> Path:
    """Only explicit absent HTML in an existing trusted local scratch parent."""
    if path.suffix.lower() != suffix or ".." in path.parts or not path.name:
        raise ValueError("select a new HTML destination")
    if os.name == "nt":
        if path.anchor and not path.is_absolute():
            raise ValueError("select an ordinary local path")
        def reserved(part):
            check = getattr(os.path, "isreserved", None)
            return check(part) if check else Path(part).is_reserved()
        if any(reserved(part) or any(c in '<>:"|?*' or ord(c) < 32 for c in part)
               or part.endswith((" ", ".")) for part in path.parts[1 if path.anchor else 0:]):
            raise ValueError("select an ordinary local path")
    path = path.absolute()
    if os.name == "nt":
        if not re.fullmatch(r"[A-Za-z]:", path.drive) or path.anchor != path.drive + "\\":
            raise ValueError("select a local fixed drive")
        # GetDriveTypeW: DRIVE_FIXED, not mapped network/remote/removable media.
        import ctypes
        if ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(path.anchor)) != 3:
            raise ValueError("select a local fixed drive")
    for component in (*reversed(path.parent.parents), path.parent):
        info = component.lstat()
        if (not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError("select an existing unlinked scratch parent")
    parent = path.parent.resolve(strict=True)
    destination = parent / path.name
    if destination.is_relative_to(root) or os.path.lexists(destination):
        raise ValueError("select an absent destination outside the checkout")
    if os.name == "posix":
        info = parent.stat()
        if info.st_uid != os.geteuid() or info.st_mode & 0o022:
            raise ValueError("select a trusted scratch parent")
    return destination


def _write_trusted_output(path: Path, data: bytes, *, root: Path, suffix: str = ".html") -> None:
    destination = _trusted_output_destination(path, root=root, suffix=suffix)
    if os.name == "posix":
        _write_new(destination, data)
    elif os.name == "nt":
        # Windows rename fails if the destination exists. Staging is inside
        # the selected parent, on the same fixed volume; never use replace.
        _publish_staged(destination, data, os.rename)
    else:
        raise ValueError("candidate publication unsupported")


class _RecipientParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        # Do not echo arbitrary arguments or paths, even for syntax errors.
        self.exit(2, "ERROR: invalid recipient arguments; use --receive-aggregate --help\n")


def _receive_aggregate(argv: list[str]) -> int:
    """Validate one received aggregate, or display explicit adjacent aggregate comparisons."""
    parser = _RecipientParser(prog="render_report.py --receive-aggregate", allow_abbrev=False,
                                     description="Inspect restricted aggregates without report dependencies.")
    parser.add_argument("aggregate", type=Path, help="explicit aggregate JSON file (max 4 KiB)")
    parser.add_argument("--compare-with", type=Path, action="append", help="explicit second restricted aggregate JSON (requires --terminal or --output)")
    parser.add_argument("--then", type=Path, action="append", help="explicit third aggregate JSON (requires --compare-with and --terminal or --output)")
    parser.add_argument("--rows", action="append", choices=("changed", "missing", "not-comparable"),
                        help="select count groups in a two-aggregate terminal view (repeat for union)")
    parser.add_argument("--triage", action="store_true", help="include static count-group navigation in a two-aggregate HTML output")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output", type=Path, action="append", help="optional new .html destination (Windows or POSIX)")
    destination.add_argument("--terminal", action="store_true", help="display restricted counts without creating a file")
    args = parser.parse_args(argv)
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        print("ERROR: use selected Python with -I -S -B for aggregate receipt", file=sys.stderr)
        return 2
    if args.output is not None and len(args.output) != 1:
        print("ERROR: select at most one output destination", file=sys.stderr)
        return 2
    output = args.output[0] if args.output else None
    if args.compare_with is not None and (len(args.compare_with) != 1 or (output is None and not args.terminal)):
        print("ERROR: select exactly one second aggregate and --terminal or a new HTML output", file=sys.stderr)
        return 2
    if args.then is not None and (len(args.then) != 1 or args.compare_with is None
                                  or (not args.terminal and output is None) or args.rows is not None or args.triage):
        print("ERROR: select exactly one third aggregate with --compare-with and --terminal or --output; no row filters or triage", file=sys.stderr)
        return 2
    if args.rows is not None and (not args.terminal or args.compare_with is None
                                  or len(set(args.rows)) != len(args.rows)):
        print("ERROR: select distinct row categories only with --compare-with and --terminal", file=sys.stderr)
        return 2
    if args.triage and (output is None or args.compare_with is None):
        print("ERROR: select --triage only with --compare-with and a new HTML output", file=sys.stderr)
        return 2
    try:
        if output is not None:
            if os.name == "nt":
                try:
                    output = _trusted_output_destination(output, root=Path(__file__).resolve().parents[2])
                except (OSError, ValueError) as exc:
                    raise RenderError("select an absent .html destination in trusted local scratch outside the checkout") from exc
            if os.path.lexists(output):
                raise RenderError("output already exists; choose a new output path")
            if output.suffix.lower() != ".html":
                raise RenderError("output must have an .html suffix")
            if not output.parent.is_dir():
                raise RenderError("output parent directory must already exist")
        try:
            aggregate = _load_report(args.aggregate, max_bytes=MAX_AGGREGATE_INPUT_BYTES)
        except (ValueError, OSError, RecursionError) as exc:
            raise RenderError("invalid or unreadable aggregate JSON (regular file, at most 4 KiB)") from exc
        second = None
        if args.compare_with:
            try:
                second = _load_report(args.compare_with[0], max_bytes=MAX_AGGREGATE_INPUT_BYTES)
                if args.aggregate.samefile(args.compare_with[0]):
                    raise RenderError("select distinct aggregate files")
            except (ValueError, OSError, RecursionError) as exc:
                raise RenderError("invalid or unreadable second aggregate JSON (distinct regular file, at most 4 KiB)") from exc
        third = None
        if args.then:
            try:
                third = _load_report(args.then[0], max_bytes=MAX_AGGREGATE_INPUT_BYTES)
                if any(path.samefile(args.then[0]) for path in (args.aggregate, args.compare_with[0])):
                    raise RenderError("select distinct aggregate files")
            except (ValueError, OSError, RecursionError) as exc:
                raise RenderError("invalid or unreadable third aggregate JSON (distinct regular file, at most 4 KiB)") from exc
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        try:
            from src.orchestration.coverage_comparison import (coverage_summary_html, coverage_summary_text,
                                                               coverage_summary_pair_html, coverage_summary_pair_text,
                                                               coverage_summary_three_html)
            if third is not None and args.terminal:
                # Build both validated projections before printing any results.
                first_pair = coverage_summary_pair_text(aggregate, second)
                second_pair = coverage_summary_pair_text(second, third)
                text = ("Ordered aggregate review: adjacent comparisons only.\n"
                        "Selection order is not authenticated chronology. Do not combine differences.\n\n"
                        "Snapshot 1 to snapshot 2\n" + first_pair + "\n"
                        "Snapshot 2 to snapshot 3\n" + second_pair)
                if len(text.encode("utf-8")) > MAX_OUTPUT_BYTES:
                    raise RenderError("rendered summary exceeds output limit")
                print(text, end="")
                return 0
            if args.terminal:
                text = (coverage_summary_pair_text(aggregate, second, selections=tuple(args.rows or ())) if second is not None
                        else coverage_summary_text(aggregate))
                print(text, end="")
                return 0
            data = (coverage_summary_three_html(aggregate, second, third) if third is not None else
                    coverage_summary_pair_html(aggregate, second, triage=args.triage) if second is not None
                    else coverage_summary_html(aggregate)).encode("utf-8")
        except ImportError as exc:
            raise RenderError("aggregate presenter unavailable; use an intact checkout") from exc
        except (ValueError, TypeError, AttributeError, OverflowError, RecursionError) as exc:
            raise RenderError("unsupported or inconsistent coverage aggregate schema") from exc
        if len(data) > MAX_OUTPUT_BYTES:
            raise RenderError("rendered summary exceeds output limit")
        if output is not None:
            if os.name == "nt":
                try:
                    _write_trusted_output(output, data, root=Path(__file__).resolve().parents[2])
                except ValueError as exc:
                    raise RenderError("complete local aggregate publication refused; choose a new trusted scratch destination") from exc
            else:
                _write_new(output, data)
    except KeyboardInterrupt:
        print("ERROR: interrupted; destination may be absent or fully published; inspect before retrying", file=sys.stderr)
        return 130
    except RenderError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except OSError:
        print("ERROR: local aggregate inspection or publication failed", file=sys.stderr)
        return 2
    print("Accepted aggregate schema only; no authenticity, findings, assurance or sharing approval established.")
    if output is None:
        if os.name in {"posix", "nt"}:
            print("No output created. Select --terminal to inspect counts or --output with a new .html path.")
        else:
            print("No output created. Select --terminal to inspect counts; HTML publication is not supported on this platform.")
    else:
        print("Created requested aggregate count comparison. Counts may be sensitive." if args.compare_with
              else "Created requested coverage-only HTML summary. Counts may be sensitive.")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--receive-aggregate":
        return _receive_aggregate(argv[1:])
    if argv and argv[0] == "--preflight":
        # A separate read-only branch before any renderer dependency imports.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from reviewer_preflight import main as preflight
        return preflight(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     epilog="Read-only setup diagnosis: python -I -S -B render_report.py --preflight [--wheelhouse DIR]. "
                                            "Aggregate receipt: python -I -S -B render_report.py --receive-aggregate JSON [--terminal | --output HTML].")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="explicit saved UTF-8 report JSON file (max 4 MiB)")
    source.add_argument("--demo", action="store_true", help="use clearly labeled fabricated metadata; no input file")
    parser.add_argument("--compare-old", type=Path, help="explicit older saved report JSON; --input is the new snapshot")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output", type=Path, help="new .html file in an existing directory")
    destination.add_argument("--aggregate-json", type=Path, help="new .json file; restricted comparison counts only")
    destination.add_argument("--coverage-summary", type=Path, help="new .html file; restricted comparison summary only")
    args = parser.parse_args(argv)
    try:
        if args.demo and args.compare_old is not None:
            raise RenderError("--compare-old requires an explicitly selected --input, not --demo")
        aggregate_json = args.aggregate_json is not None
        if aggregate_json and (args.demo or args.compare_old is None):
            raise RenderError("--aggregate-json requires --input and --compare-old")
        coverage_summary = args.coverage_summary is not None
        if coverage_summary and (args.demo or args.compare_old is None):
            raise RenderError("--coverage-summary requires --input and --compare-old")
        output = args.aggregate_json if aggregate_json else args.coverage_summary if coverage_summary else args.output
        if os.path.lexists(output):
            raise RenderError("output already exists; choose a new output path")
        suffix = ".json" if aggregate_json else ".html"
        if output.suffix.lower() != suffix:
            raise RenderError("output must have a .json suffix" if aggregate_json else "output must have an .html suffix")
        if not output.parent.is_dir():
            raise RenderError("output parent directory must already exist")
        report = _demo_report() if args.demo else _load_report(args.input)
        _validate_presentation(report)
        previous_report = None
        if args.compare_old is not None:
            previous_report = _load_report(args.compare_old)
            if args.input.samefile(args.compare_old):
                raise RenderError("old and new inputs must be distinct files")
            _validate_presentation(previous_report)
        data = _render(report, previous_report=previous_report, aggregate_json=aggregate_json,
                       coverage_summary=coverage_summary)
        _write_new(output, data)
    except KeyboardInterrupt:
        print("ERROR: interrupted; destination may be absent or fully published; inspect before retrying", file=sys.stderr)
        return 130
    except (RenderError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if coverage_summary:
        print("Created requested coverage-only HTML summary. Counts may be sensitive; not permission to share.")
        return 0
    if aggregate_json:
        print("Created requested restricted comparison JSON only. Counts may be sensitive; not permission to share.")
        return 0
    print("Rendered fabricated demo metadata." if args.demo else "Rendered selected report metadata.")
    if args.compare_old is not None:
        print("Included separate old/new recorded coverage comparison; no audit outcome comparison.")
    print("Created requested HTML only. No source loaded or checks executed/authenticated; full HTML may be sensitive.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
