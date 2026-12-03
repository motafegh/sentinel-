"""One benign property and syntax-failure control, existing local Echidna only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import tempfile
import time
from pathlib import Path

E = Path(__file__).resolve().parent
R = E.parents[4]
SEED = 123
LIMIT = 40
SEQUENCE_LENGTH = 4
WALL_SECONDS = 25
PINNED = {
    "echidna": ("Echidna 2.3.2", "3a337e4d99850367f64cbfc15c0894438baa986c6134b919075cd838a80e0cca"),
    "solc": ("0.8.22+commit.4fc1097e", "8be0aeb74fc1b8213292a09a84cb524a403602526df87ecad5f5cd2a7ea7d089"),
    "crytic-compile": ("0.3.11", "87f622f2af64e3f315f14b067f14aff3af9473813d4902a67c75892e81c05168"),
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def capture(cmd, cwd, env, timeout=WALL_SECONDS):
    start = time.monotonic()
    with subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, start_new_session=True) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            stdout, stderr = proc.communicate()
            timed_out = True
    return {"exit_code": proc.returncode, "timed_out": timed_out,
            "seconds": round(time.monotonic()-start, 3),
            "stdout": stdout, "stderr": stderr}


def classify(compile_run, campaign):
    """Fail closed: a compile error, missing budget or malformed result is not a pass."""
    if compile_run["timed_out"] or compile_run["exit_code"] != 0:
        return {"outcome": "NOT_ESTABLISHED", "reason": "compiler_preflight_failed"}
    if campaign["timed_out"] or campaign["exit_code"] != 0:
        return {"outcome": "NOT_ESTABLISHED", "reason": "campaign_did_not_complete"}
    try:
        records = [json.loads(line) for line in campaign["stdout"].splitlines() if line.startswith("{")]
        if len(records) != 1:
            raise ValueError("expected exactly one final JSON record")
        result = records[0]
        tests = result["tests"]
        progress = re.findall(r"\[status\] tests: (\d+)/(\d+), fuzzing: (\d+)/(\d+)", campaign["stdout"])
        stopped = "Test limit reached. Stopping." in campaign["stdout"]
        if not (result["success"] is True and result["error"] is None
                and result["seed"] == SEED and isinstance(tests, list) and len(tests) == 1
                and tests[0]["type"] == "property" and tests[0]["status"] == "fuzzing"
                and tests[0]["error"] is None and tests[0]["transactions"] is None
                and progress and stopped):
            raise ValueError("property completion not established")
        failed, count, actual, budget = map(int, progress[-1])
        if (failed, count, budget) != (0, 1, LIMIT) or not LIMIT <= actual <= LIMIT+SEQUENCE_LENGTH:
            raise ValueError("budget not completed or unexpected count")
        return {"outcome": "PASS_BOUNDED", "reason": "budget_completed_no_counterexample",
                "reported_fuzzing_count": actual, "reported_test_limit": budget,
                "property_record": tests[0]}
    except (ValueError, KeyError, TypeError, IndexError):
        return {"outcome": "NOT_ESTABLISHED", "reason": "invalid_or_incomplete_property_receipt"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    binaries = {"echidna": Path.home()/".local/bin/echidna",
                "solc": Path.home()/".solc-select/artifacts/solc-0.8.22/solc-0.8.22",
                "crytic-compile": R/"agents/.venv/bin/crytic-compile"}
    identity = {}
    for name, path in binaries.items():
        expected_version, expected_hash = PINNED[name]
        assert sha(path) == expected_hash, f"{name} identity changed"
        version = subprocess.check_output([str(path), "--version"], text=True, timeout=5).strip()
        assert expected_version in version
        identity[name] = {"version": version, "sha256": sha(path)}
    rows = []
    for case, filename in (("passing", "Control.sol"), ("compilation_failure", "CompileFailure.sol")):
        with tempfile.TemporaryDirectory(prefix="sentinel-t3-control-") as t:
            scratch = Path(t)
            home = scratch/"home"
            home.mkdir()
            bin_dir = scratch/"bin"
            bin_dir.mkdir()
            (bin_dir/"solc").symlink_to(binaries["solc"])
            source = scratch/"Control.sol"
            source.write_bytes((E/filename).read_bytes())
            env = {"HOME": str(home), "PATH": str(bin_dir)+":"+str(binaries["crytic-compile"].parent)+":/usr/bin:/bin",
                   "LANG": "C.UTF-8", "TMPDIR": t, "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
            ns = subprocess.check_output(["unshare", "-Urn", "--", "readlink", "/proc/self/ns/net"], env=env, text=True).strip()
            assert ns != os.readlink("/proc/self/ns/net")
            prefix = ["unshare", "-Urn", "--"]
            compile_run = capture(prefix+[str(binaries["solc"]), "--bin", "Control.sol"], scratch, env)
            campaign = capture(prefix+[str(binaries["echidna"]), "Control.sol", "--contract", "Control",
                                "--workers", "1", "--test-limit", str(LIMIT), "--seq-len", str(SEQUENCE_LENGTH),
                                "--seed", str(SEED), "--format", "json"], scratch, env)
            result = classify(compile_run, campaign)
            row = {"case": case, "source_file": filename, "source_sha256": sha(source),
                   "compile": compile_run, "campaign": campaign, "result": result}
            rows.append(json.loads(json.dumps(row).replace(t, "<scratch>")))
            print(case, compile_run["exit_code"], campaign["exit_code"], result, flush=True)
    output = {"schema": "t3-property-control-v1", "tool_identity": identity,
              "budget": {"workers": 1, "test_limit": LIMIT, "sequence_length": SEQUENCE_LENGTH,
                         "seed": SEED, "wall_seconds_per_process": WALL_SECONDS},
              "network_isolated": True, "scope": "authored single-property control; not proof or general property parser",
              "rows": rows}
    with args.output.open("x") as f:
        json.dump(output, f, indent=2)
        f.write("\n")
    assert rows[0]["result"]["outcome"] == "PASS_BOUNDED"
    assert rows[1]["result"]["outcome"] == "NOT_ESTABLISHED"
    assert rows[1]["compile"]["exit_code"] != 0 and not rows[1]["compile"]["timed_out"]
    assert rows[1]["campaign"]["exit_code"] != 0 and not rows[1]["campaign"]["timed_out"]


if __name__ == "__main__":
    main()
