"""Check a manually saved, fabricated reviewer note against a selected handoff code."""
from __future__ import annotations

import sys

if __name__ == "__main__" and not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
    print("ERROR: use Python -I -S -B.", file=sys.stderr)
    raise SystemExit(2)

import os
from pathlib import Path
import re
import stat
import unicodedata

HANDOFF_CODE = re.compile(r"[0-9A-F]{8}(?:-[0-9A-F]{8}){3}")
NOTE_TITLE = "Sentinel fabricated reviewer note v1"
NOTE_HEADING = "Pre-reveal judgment:"
MAX_NOTE_BYTES = 8192


def note_template(code: str) -> str:
    if not HANDOFF_CODE.fullmatch(code):
        raise ValueError("invalid code")
    return f"{NOTE_TITLE}\nHandoff code: {code}\n{NOTE_HEADING}\n"


def _read_note(path: Path, *, suffix: str = ".txt", max_bytes: int = MAX_NOTE_BYTES) -> bytes:
    # A single explicitly selected local text file in trusted scratch. Never
    # resolve a path from the note itself or follow links/reparse points.
    if path.suffix.lower() != suffix or ".." in path.parts:
        raise ValueError("select a text file")
    if os.name == "nt":
        if path.anchor and not path.is_absolute():
            raise ValueError("select an ordinary local path")
        if any((getattr(os.path, "isreserved", None) or (lambda p: Path(p).is_reserved()))(part)
               or any(c in '<>:"|?*' or ord(c) < 32 for c in part)
               or part.endswith((" ", ".")) for part in path.parts[1 if path.anchor else 0:]):
            raise ValueError("select an ordinary local path")
    path = path.absolute()
    if os.name == "nt":
        if not re.fullmatch(r"[A-Za-z]:", path.drive) or path.anchor != path.drive + "\\":
            raise ValueError("select a local fixed drive")
        import ctypes
        if ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(path.anchor)) != 3:
            raise ValueError("select a local fixed drive")
    for part in (*reversed(path.parents), path):
        info = part.lstat()
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or not (stat.S_ISREG(info.st_mode) if part == path else stat.S_ISDIR(info.st_mode))):
            raise ValueError("select an unlinked regular file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > max_bytes:
            raise ValueError("invalid note size or type")
        raw = source.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError("invalid note size")
    return raw


def note_code(raw: bytes) -> str:
    if len(raw) > MAX_NOTE_BYTES:
        raise ValueError("invalid note size")
    # Text editors on Windows/POSIX may save UTF-8 with BOM and CRLF/LF.
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    if any(unicodedata.category(c) == "Cc" and c not in "\n\t" for c in text):
        raise ValueError("invalid control character")
    lines = text.split("\n", 3)
    if (len(lines) != 4 or lines[0] != NOTE_TITLE or lines[2] != NOTE_HEADING
            or not lines[1].startswith("Handoff code: ") or not lines[3].strip()):
        raise ValueError("invalid or empty note")
    code = lines[1].removeprefix("Handoff code: ")
    if not HANDOFF_CODE.fullmatch(code):
        raise ValueError("invalid code")
    return code


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if (len(args) != 4 or args[0] != "--check" or args[2] != "--handoff-code"
            or not HANDOFF_CODE.fullmatch(args[3])):
        print("ERROR: select --check NOTE.txt --handoff-code CODE with one complete intended code.", file=sys.stderr)
        return 2
    try:
        selected = note_code(_read_note(Path(args[1])))
    except (OSError, ValueError):
        print("ERROR: fabricated note refused; require one bounded UTF-8 text note with its original header and a nonempty judgment.", file=sys.stderr)
        return 2
    if selected != args[3]:
        print("REVIEW REQUIRED: note handoff code differs; do not associate this note with the intended case.", file=sys.stderr)
        return 1
    print("Note pairs with the selected code; judgment, timing, authorship and independence are not verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
