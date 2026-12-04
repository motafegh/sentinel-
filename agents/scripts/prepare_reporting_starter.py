#!/usr/bin/env python3
"""Prepare a disposable developer workspace from the built-in fabricated comparison."""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from contextlib import contextmanager
from pathlib import Path

SCENARIO = "fabricated-coverage-comparison"
ROOT = Path(__file__).absolute().parents[2]
FIXTURES = ROOT / "agents/tests/fixtures/report_comparison"
RENDERER = ROOT / "agents/scripts/render_report.py"
MANIFEST = """# Fabricated coverage reporting starter

Scenario: fabricated-coverage-comparison. No checks were performed.
Only restricted counts are included. They do not establish authenticity,
findings, assurance or permission to share.

Input: aggregate.json (canonical versioned comparison JSON).
Output: summary.txt (canonical recipient terminal view).
This manifest is written last. Use the workspace only after the command
succeeds; do not use an incomplete workspace.

From the intact checkout root, with WORKSPACE set to this directory:
```sh
python -I -S -B agents/scripts/render_report.py --receive-aggregate "$WORKSPACE/aggregate.json" --terminal
```
Compare stdout with summary.txt. No AGENTS environment is needed for receipt.

To regenerate the input using the provisioned reporting interpreter, from
the checkout root and with an explicitly absent output file:
```sh
python -I -B agents/scripts/render_report.py --input agents/tests/fixtures/report_comparison/fabricated-new.json --compare-old agents/tests/fixtures/report_comparison/fabricated-old.json --aggregate-json "$WORKSPACE/replayed.json"
```
Compare replayed.json with aggregate.json. The two built-in fabricated
snapshots remain in the checkout and are not copied into this workspace.
"""


def _absolute(path: Path) -> Path:
    if ".." in path.parts or not path.name:
        raise ValueError("select a new directory without parent traversal")
    absolute = path.absolute()
    if absolute.anchor != "/":
        raise ValueError("select an ordinary POSIX path")
    return absolute


@contextmanager
def _directory(path: Path):
    """Walk absolute directory components without following symbolic links."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(path.anchor, flags)
    try:
        for part in path.parts[1:]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _fixture(path: Path, renderer):
    # The checkout is trusted and must not be modified while running.
    # Reject symlink ancestors and use the canonical bounded input reader.
    with _directory(path.parent):
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError("built-in fixture must be a regular file")
        report = renderer._load_report(path)
        renderer._validate_presentation(report)
        return report


def _contents() -> tuple[tuple[str, bytes], ...]:
    with _directory(RENDERER.parent):
        if not stat.S_ISREG(RENDERER.lstat().st_mode):
            raise ValueError("renderer must be a regular file")
        sys.path.insert(0, str(RENDERER.parent))
        import render_report as renderer
    old, new = (_fixture(FIXTURES / f"fabricated-{side}.json", renderer)
                for side in ("old", "new"))
    aggregate = renderer._render(new, previous_report=old, aggregate_json=True)
    from src.orchestration.coverage_comparison import coverage_summary_text

    summary = coverage_summary_text(json.loads(aggregate)).encode("utf-8")
    return (("aggregate.json", aggregate), ("summary.txt", summary),
            ("MANIFEST.md", MANIFEST.encode("utf-8")))


def _write_file(directory: int, name: str, data: bytes) -> None:
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                 0o600, dir_fd=directory)
    with os.fdopen(fd, "wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())


def prepare(destination: Path) -> None:
    if os.name != "posix":
        raise ValueError("starter creation requires a POSIX local filesystem")
    destination = _absolute(destination)
    if destination.is_relative_to(ROOT):
        raise ValueError("select a destination outside the checkout")
    with _directory(destination.parent) as parent:
        info = os.fstat(parent)
        if info.st_uid != os.geteuid() or info.st_mode & 0o022:
            raise ValueError("select a trusted parent owned by the current user")
        # Refuse conflicts before generation. mkdir is the authoritative
        # no-replace boundary even if the name appears during generation.
        try:
            os.stat(destination.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError("destination already exists")
        contents = _contents()
        os.mkdir(destination.name, mode=0o700, dir_fd=parent)
        directory = os.open(destination.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                            dir_fd=parent)
        try:
            for name, data in contents:
                _write_file(directory, name, data)
        finally:
            os.close(directory)
        # An interrupted write may leave a partial new directory. Never
        # delete or retry into that path automatically; manifest is last.


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--scenario", required=True, choices=[SCENARIO], action="append")
    parser.add_argument("--output-dir", required=True, type=Path, action="append")
    args = parser.parse_args(argv)
    if len(args.scenario) != 1 or len(args.output_dir) != 1:
        print("ERROR: select exactly one scenario and destination.", file=sys.stderr)
        return 2
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode):
        print("ERROR: use Python with -I -B.", file=sys.stderr)
        return 2
    try:
        prepare(args.output_dir[0])
    except KeyboardInterrupt:
        print("ERROR: interrupted; inspect the selected destination before retrying.", file=sys.stderr)
        return 130
    except (OSError, ValueError, ImportError, TypeError, KeyError):
        print("ERROR: starter refused or incomplete; check prerequisites and choose a fresh local destination.",
              file=sys.stderr)
        return 2
    print("Created fabricated reporting starter. Read MANIFEST.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
