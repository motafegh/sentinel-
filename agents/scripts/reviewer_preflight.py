"""Read-only setup diagnosis for the optional offline report reviewer environment."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import stat
import sys
from dataclasses import dataclass
from email.parser import BytesParser
from pathlib import Path

_REQUIRED = frozenset({"pydantic", "pydantic-core", "annotated-types", "typing-extensions", "typing-inspection"})
_MAX_METADATA = 256 * 1024
_MAX_WHEEL = 16 * 1024 * 1024
_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Pin:
    name: str
    version: str
    wheel: str
    digest: str


class DiagnosticError(ValueError):
    pass


def _read_regular(path: Path, limit: int) -> bytes:
    # No final symlink or special-file reads; bounded even if size changes.
    if not stat.S_ISREG(path.lstat().st_mode):
        raise DiagnosticError("not a regular file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise DiagnosticError("file outside supported bounds")
        data = source.read(limit + 1)
    if len(data) > limit:
        raise DiagnosticError("file outside supported bounds")
    return data


def _supported_platform() -> bool:
    if (sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12)
            or sys.platform != "linux" or sys.maxsize <= 2**32):
        return False
    try:
        if os.uname().machine != "x86_64":
            return False
        libc = os.confstr("CS_GNU_LIBC_VERSION") or ""
        match = re.fullmatch(r"glibc (\d+)\.(\d+)(?:\.\d+)?", libc)
        return match is not None and tuple(map(int, match.groups())) >= (2, 17)
    except (OSError, ValueError, AttributeError):
        return False


def _pins(root: Path = _ROOT) -> tuple[Pin, ...]:
    import tomllib

    lock = tomllib.loads(_read_regular(root / "poetry.lock", 16 * 1024 * 1024).decode("utf-8"))
    packages = {}
    for package in lock["package"]:
        name = package["name"]
        if name in _REQUIRED:
            if name in packages:
                raise DiagnosticError("ambiguous lock")
            packages[name] = package
    pins = {}
    for line in _read_regular(root / "requirements-report-reviewer.txt", _MAX_METADATA).decode("utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        match = re.fullmatch(r"([a-z-]+)==([0-9.]+) --hash=sha256:([0-9a-f]{64})", line)
        if match is None:
            raise DiagnosticError("invalid reviewer requirements")
        name, version, digest = match.groups()
        if name not in _REQUIRED or name in pins or packages[name]["version"] != version:
            raise DiagnosticError("reviewer pins disagree with lock")
        files = [f["file"] for f in packages[name]["files"] if f["hash"] == "sha256:" + digest]
        if len(files) != 1:
            raise DiagnosticError("ambiguous wheel identity")
        wheel = files[0]
        prefix = name.replace("-", "_") + "-" + version + "-"
        tag = "cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl" if name == "pydantic-core" else "py3-none-any.whl"
        if wheel != prefix + tag:
            raise DiagnosticError("unsupported reviewer wheel")
        pins[name] = Pin(name, version, wheel, digest)
    if set(pins) != _REQUIRED:
        raise DiagnosticError("incomplete reviewer pins")
    closure = {"pydantic"}
    while True:
        expanded = closure | {dep for name in closure for dep in packages[name].get("dependencies", {})}
        if expanded == closure:
            break
        closure = expanded
        if not closure <= _REQUIRED:
            raise DiagnosticError("reviewer closure changed")
    if closure != _REQUIRED:
        raise DiagnosticError("reviewer closure changed")
    return tuple(pins[name] for name in sorted(pins))


def _site_directory(executable: Path) -> Path:
    # On CPython 3.12 -S suppresses venv prefix initialization. Use the lexical
    # selected executable location, not its resolved symlink into system Python.
    if not executable.is_absolute() or executable.parent.name != "bin":
        raise DiagnosticError("select an isolated reviewer venv")
    root = executable.parent.parent
    config = _read_regular(root / "pyvenv.cfg", _MAX_METADATA).decode("utf-8")
    values = [line.partition("=")[2].strip().lower() for line in config.splitlines()
              if line.partition("=")[0].strip().lower() == "include-system-site-packages"]
    if values != ["false"]:
        raise DiagnosticError("select an isolated reviewer venv")
    site = root / "lib" / "python3.12" / "site-packages"
    if not site.is_dir() or site.is_symlink() or not site.resolve().is_relative_to(root.resolve()):
        raise DiagnosticError("select an isolated reviewer venv")
    return site


def _metadata_states(site: Path, pins: tuple[Pin, ...]) -> dict[str, str]:
    # Enumerate only the selected environment's metadata directory entries;
    # never search other environments, import distributions or read package code.
    entries = tuple(site.iterdir())
    states = {}
    for pin in pins:
        prefix = pin.name.replace("-", "_") + "-"
        candidates = [p for p in entries if p.name.lower().startswith(prefix) and p.name.lower().endswith(".dist-info")]
        if not candidates:
            states[pin.name] = "MISSING"
            continue
        states[pin.name] = "MISMATCHED"
        if len(candidates) != 1:
            continue
        folder = candidates[0]
        try:
            if folder.is_symlink() or not folder.is_dir() or folder.name.lower() != prefix + pin.version + ".dist-info":
                continue
            metadata = BytesParser().parsebytes(_read_regular(folder / "METADATA", _MAX_METADATA), headersonly=True)
            names, versions = metadata.get_all("Name", []), metadata.get_all("Version", [])
            if len(names) == len(versions) == 1 and names[0].lower().replace("_", "-") == pin.name and versions[0] == pin.version:
                states[pin.name] = "MATCHED_METADATA"
        except (OSError, ValueError, UnicodeError):
            continue
    return states


def _wheel_states(wheelhouse: Path, pins: tuple[Pin, ...]) -> dict[str, str]:
    if not wheelhouse.is_dir() or wheelhouse.is_symlink():
        raise DiagnosticError("select a local wheel directory")
    states = {}
    for pin in pins:
        try:
            data = _read_regular(wheelhouse / pin.wheel, _MAX_WHEEL)
            states[pin.name] = "MATCHED_LOCK_HASH" if hashlib.sha256(data).hexdigest() == pin.digest else "MISMATCHED"
        except FileNotFoundError:
            states[pin.name] = "MISSING"
        except (OSError, ValueError):
            states[pin.name] = "MISMATCHED"
    return states


def _refuse(state: str, action: str) -> int:
    print(state)
    print("Next action: " + action)
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="render_report.py --preflight", allow_abbrev=False,
                                     description="Read-only offline reviewer setup diagnosis (no package imports).")
    parser.add_argument("--wheelhouse", type=Path, help="explicit local directory of original approved wheels (optional)")
    args = parser.parse_args(argv)
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        return _refuse("INSPECTION_MODE_REQUIRED", "Rerun the selected Python with -I -S -B before the script path.")
    if not _supported_platform():
        return _refuse("UNSUPPORTED_INTERPRETER_OR_PLATFORM", "Select CPython 3.12 on Linux x86_64 with glibc 2.17 or newer.")
    try:
        pins = _pins()
    except (OSError, ValueError, KeyError, TypeError):
        return _refuse("REVIEWER_LOCK_UNAVAILABLE", "Use an intact checkout containing the published reviewer requirements and AGENTS lock.")
    try:
        runtime = _metadata_states(_site_directory(Path(sys.executable)), pins)
    except (OSError, ValueError):
        return _refuse("ISOLATED_ENVIRONMENT_REQUIRED", "Create a new reviewer venv without system site-packages and select its Python.")
    ready = all(value == "MATCHED_METADATA" for value in runtime.values())
    print("Runtime: " + ("RUNTIME_READY (metadata only)" if ready else "RUNTIME_BLOCKED"))
    for name, state in runtime.items():
        print(f"  {name}: {state}")
    print("Installed metadata is not wheel provenance, import validation or a verified installation.")
    if args.wheelhouse is not None:
        try:
            wheels = _wheel_states(args.wheelhouse, pins)
        except (OSError, ValueError):
            return _refuse("WHEELHOUSE_UNAVAILABLE", "Select an existing local directory containing only the approved original wheels.")
        complete = all(value == "MATCHED_LOCK_HASH" for value in wheels.values())
        wheel_state = "WHEEL_SET_MATCHED" if complete else "WHEEL_SET_MISMATCHED" if "MISMATCHED" in wheels.values() else "WHEEL_SET_INCOMPLETE"
        print("Wheel set: " + wheel_state)
        for name, state in wheels.items():
            print(f"  {name}: {state}")
        print("Wheel checks compare original file bytes to the published lock only; no wheel is installed or executed.")
        if not complete:
            return _refuse("SETUP_BLOCKED", "Supply the missing or mismatched approved original wheels in the selected local wheelhouse.")
    else:
        print("Wheel set: NOT_CHECKED (no wheelhouse selected)")
    if not ready:
        if args.wheelhouse is None:
            return _refuse("SETUP_BLOCKED", "Rerun preflight with the explicitly selected approved local wheelhouse.")
        return _refuse("SETUP_BLOCKED", "Use the documented hash-pinned offline install in a new reviewer venv.")
    print("Next action: Run the documented fabricated --demo with the selected Python using -I -B and a new output path.")
    return 0
