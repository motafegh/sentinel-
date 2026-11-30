"""Linux x86_64 Landlock launcher for the isolated Wake research worker.

Filesystem read access to selected runtime roots, write access to scratch only.
Not a general hostile-code sandbox: kernel attack surface, metadata operations,
aggregate descendant resource limits and process isolation remain separate.
"""
from __future__ import annotations

import ctypes
import os
import platform
import resource
import sys
from pathlib import Path

POLICY = "wake-landlock-v1"
EXEC, WRITE, READ, LIST = 1, 2, 4, 8
HANDLED = (1 << 15) - 1  # ABI 3: includes REFER and TRUNCATE
SCRATCH = EXEC | WRITE | READ | LIST | (1 << 4) | (1 << 5) | (1 << 7) | (1 << 8) | (1 << 13) | (1 << 14)


class Ruleset(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def restrict(scratch: Path, venv: Path) -> int:
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("unsupported_landlock_platform")
    libc = ctypes.CDLL(None, use_errno=True)

    def checked(result: int) -> int:
        if result < 0:
            raise OSError(ctypes.get_errno(), "landlock operation failed")
        return result

    abi = checked(libc.syscall(444, 0, 0, 1))
    if abi < 3:
        raise RuntimeError("landlock_abi_3_required")
    rules = Ruleset(HANDLED)
    fd = checked(libc.syscall(444, ctypes.byref(rules), ctypes.sizeof(rules), 0))
    try:
        # Fixed operator-owned runtime paths. Do not grant the host home,
        # project checkout, /tmp, /mnt, /etc or /proc wholesale.
        def allow(path: Path, access: int) -> None:
            if not path.exists():
                return
            pfd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathRule(access if path.is_dir() else access & (EXEC | WRITE | READ | (1 << 14)), pfd)
                checked(libc.syscall(445, fd, 1, ctypes.byref(rule), 0))
            finally:
                os.close(pfd)

        allow(scratch, SCRATCH)
        allow(venv, EXEC | READ | LIST)
        for directory in ("/usr/lib", "/usr/lib64", "/usr/local/lib", "/usr/share"):
            allow(Path(directory), EXEC | READ | LIST)
        allow(Path(sys.executable).resolve(), EXEC | READ)
        for name in ("/etc/ld.so.cache", "/dev/urandom", "/dev/random"):
            allow(Path(name), READ)
        allow(Path("/dev/null"), READ | WRITE)
        checked(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
        checked(libc.syscall(446, fd, 0))
    finally:
        os.close(fd)

    # Per-process limits inherited by the compiler; not cgroup aggregate caps.
    for key, soft, hard in (
        (resource.RLIMIT_AS, 2 * 1024**3, 2 * 1024**3),
        (resource.RLIMIT_CPU, 20, 22),
        (resource.RLIMIT_FSIZE, 8_000_000, 8_000_000),
        (resource.RLIMIT_NOFILE, 128, 128),
        (resource.RLIMIT_CORE, 0, 0),
    ):
        resource.setrlimit(key, (soft, hard))
    return abi


def main() -> None:
    scratch, venv, target, *args = sys.argv[1:]
    abi = restrict(Path(scratch), Path(venv))
    os.environ["SENTINEL_WAKE_CONTAINMENT"] = POLICY
    os.environ["SENTINEL_WAKE_LANDLOCK_ABI"] = str(abi)
    os.execv(sys.executable, [sys.executable, "-I", target, *args])


if __name__ == "__main__":
    main()
