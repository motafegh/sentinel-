"""Research adapter for operator-prepared local Solidity fixtures.

The worker uses a separately installed Wake 4.22.1 and a pinned compiler cache.
Network isolation and Landlock allowlist are mandatory; not a full sandbox. No automatic
execution of downloaded/untrusted projects, no default routing eligibility.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping

SCHEMA = "wake-execution-v1"
COMPILER_SHA256 = "8be0aeb74fc1b8213292a09a84cb524a403602526df87ecad5f5cd2a7ea7d089"
COMPILER_NAME = "solc-linux-amd64-v0.8.22+commit.4fc1097e"
WORKER = Path(__file__).with_name("wake_worker.py")
LAUNCHER = Path(__file__).with_name("containment.py")
EXPECTED_ROSTER = frozenset(['abi-encode-with-signature', 'array-delete-nullification', 'axelar-proxy-contract-id', 'balance-relied-on', 'call-options-not-called', 'calldata-tuple-reencoding-head-overflow-bug', 'chainlink-deprecated-function', 'complex-struct-getter', 'empty-byte-array-copy-bug', 'incorrect-interface', 'invalid-memory-safe-assembly', 'missing-return', 'msg-value-nonpayable-function', 'reentrancy', 'struct-mapping-deletion', 'tx-origin', 'unchecked-return-value', 'unprotected-selfdestruct', 'unsafe-delegatecall', 'unsafe-erc20-call', 'unused-contract', 'unused-error', 'unused-event', 'unused-function', 'unused-import', 'unused-modifier'])


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _failure(reason: str, **extra: Any) -> dict:
    return {"schema": SCHEMA, "completed": False, "reason": reason, **extra}


def validate_receipt(receipt: Any, expected: dict[str, str],
                     requested: list[str] | None) -> dict:
    """Fail closed on mismatched identity, coverage or malformed observations."""
    if not isinstance(receipt, dict) or receipt.get("schema") != SCHEMA:
        return _failure("invalid_receipt")
    if receipt.get("completed") is not True:
        return _failure("execution_not_established", worker_receipt=receipt)
    if (receipt.get("version") != "4.22.1"
            or receipt.get("compiler_sha256") != COMPILER_SHA256
            or receipt.get("expected_sources") != expected
            or receipt.get("compiled_sources") != expected):
        return _failure("identity_or_coverage_mismatch", worker_receipt=receipt)
    available = receipt.get("available_detectors")
    selected = receipt.get("requested_detectors")
    executed = receipt.get("executed_detectors")
    if not all(isinstance(x, list) and x and all(isinstance(n, str) and n for n in x)
               and len(x) == len(set(x)) for x in (available, selected, executed)):
        return _failure("invalid_detector_roster")
    if (set(available) != EXPECTED_ROSTER
            or set(selected) != set(available if requested is None else requested)
            or not set(selected) <= set(available) or set(executed) != set(selected)
            or receipt.get("detector_errors") != {} or receipt.get("reason") is not None):
        return _failure("detector_coverage_mismatch", worker_receipt=receipt)

    def valid_location(loc: Any) -> bool:
        if not isinstance(loc, dict):
            return False
        path = loc.get("path")
        if not isinstance(path, str) or path not in expected or loc.get("source_sha256") != expected[path]:
            return False
        a, b = loc.get("start_offset"), loc.get("end_offset")
        first, last = loc.get("start_line"), loc.get("end_line")
        children = loc.get("subdetections")
        return (type(a) is int and type(b) is int and 0 <= a <= b
                and type(first) is int and type(last) is int and 1 <= first <= last
                and isinstance(children, list) and all(valid_location(x) for x in children))
    observations = receipt.get("observations")
    if not isinstance(observations, list):
        return _failure("invalid_observations")
    for item in observations:
        if (not isinstance(item, dict) or item.get("detector") not in executed
                or type(item.get("suppressed")) is not bool
                or item.get("impact") not in ("info", "warning", "low", "medium", "high")
                or item.get("confidence") not in ("low", "medium", "high")
                or not valid_location(item.get("location"))):
            return _failure("invalid_observation", worker_receipt=receipt)
    return receipt


def run_wake(sources: Mapping[str, str], *, python: Path, compiler_cache: Path,
             requested: list[str] | None = None, timeout: float = 25,
             trusted_fixture: bool = False, project_profile: str | None = None) -> dict:
    """Run a bounded trusted fixture in scratch; no configuration from the target."""
    if not trusted_fixture:
        return _failure("trusted_fixture_required")
    if project_profile not in (None, "sentinel-contracts-0.8.22-v1"):
        return _failure("unsupported_project_profile")
    if not 0 < timeout <= 60:
        return _failure("invalid_timeout")
    if not sources or len(sources) > 32:
        return _failure("invalid_source_population")
    if requested is not None and (not requested or len(requested) > 128
            or any(not isinstance(n, str) or not re.fullmatch(r"[a-z0-9-]+", n) for n in requested)
            or len(set(requested)) != len(requested)):
        return _failure("invalid_detector_request")
    total = 0
    for name, value in sources.items():
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*/[A-Za-z0-9_.-]+\.sol|[A-Za-z0-9_.-]+\.sol", name)
                or not isinstance(value, str) or not value.strip()):
            return _failure("invalid_source_path_or_content")
        total += len(value.encode())
    if total > 512 * 1024:
        return _failure("source_budget_exceeded")
    # Keep the venv interpreter path rather than resolving its symlink.
    python = python.absolute()
    if not python.is_file() or not shutil.which("unshare"):
        return _failure("runtime_unavailable")
    cache = compiler_cache / "wake/compilers"
    compiler = cache / COMPILER_NAME / COMPILER_NAME
    try:
        index = (cache / "solc.json").read_bytes()
        if len(index) > 1_000_000 or _hash(compiler.read_bytes()) != COMPILER_SHA256:
            return _failure("compiler_identity_mismatch")
        data = json.loads(index)
        if data.get("releases") != {"0.8.22": COMPILER_NAME}:
            return _failure("compiler_index_scope_mismatch")
        with tempfile.TemporaryDirectory(prefix="sentinel-wake-") as t:
            scratch = Path(t)
            project = scratch / "project"
            project.mkdir()
            home = scratch / "home"
            home.mkdir()
            xdg = scratch / "xdg"
            dest = xdg / "wake/compilers" / COMPILER_NAME
            dest.mkdir(parents=True)
            (dest.parent / "solc.json").write_bytes(index)
            shutil.copy2(compiler, dest / COMPILER_NAME)
            expected = {name: _hash(value.encode()) for name, value in sources.items()}
            for name, value in sources.items():
                target = project / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(value.encode())
            worker = scratch / "wake_worker.py"
            launcher = scratch / "containment.py"
            shutil.copyfile(WORKER, worker)
            shutil.copyfile(LAUNCHER, launcher)
            request = scratch / "request.json"
            output = scratch / "receipt.json"
            request.write_text(json.dumps({"source_sha256": expected,
                "detectors": requested, "compiler_sha256": COMPILER_SHA256,
                "project_profile": project_profile}))
            env = {"HOME": str(home), "XDG_DATA_HOME": str(xdg), "PATH": "/usr/bin:/bin",
                   "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
                   "TMPDIR": t}
            with subprocess.Popen(["unshare", "-Urn", "--", str(python), "-I", str(launcher),
                                  str(scratch), str(python.parent.parent), str(worker),
                                  str(request), str(output)], cwd=project, env=env,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  start_new_session=True) as proc:
                try:
                    code = proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    return _failure("timeout")
            if code != 0 or output.is_symlink() or not output.is_file() or output.stat().st_size > 8_000_000:
                return _failure("worker_output_unavailable", exit_code=code)
            raw = json.loads(output.read_text())
            if not isinstance(raw, dict) or raw.get("containment") != "wake-landlock-v1" or type(raw.get("landlock_abi")) is not int or raw["landlock_abi"] < 3:
                return _failure("containment_not_established", worker_receipt=raw)
            if raw.get("completed") is True and raw.get("project_profile") != project_profile:
                return _failure("project_profile_mismatch", worker_receipt=raw)
            result = validate_receipt(raw, expected, requested)
            # Bound exact byte ranges against supplied source text.
            def within(loc):
                return (loc["end_offset"] <= len(sources[loc["path"]].encode())
                        and loc["end_line"] <= len(sources[loc["path"]].splitlines()) + 1
                        and all(within(x) for x in loc["subdetections"]))
            if result.get("completed") and not all(within(x["location"]) for x in result["observations"]):
                return _failure("observation_out_of_bounds")
            return result
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return _failure("adapter_error", error_type=type(exc).__name__)
