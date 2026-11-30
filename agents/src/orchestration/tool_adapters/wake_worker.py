"""Wake 4.22.1 worker. Run only in a dedicated, network-isolated scratch project.

Not a general untrusted-project sandbox. Accepts only operator-prepared sources,
no project config, plugins, shell hooks or caller-supplied compiler arguments.
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path


def digest(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def source_path(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root).as_posix()


def location(detection, root: Path) -> dict:
    unit = detection.ir_node.source_unit
    start, end = detection.ir_node.byte_location
    line, col = unit.get_line_col_from_byte_offset(start)
    last, last_col = unit.get_line_col_from_byte_offset(end)
    return {
        "path": source_path(unit.file, root),
        "source_sha256": digest(unit.file_source),
        "start_offset": start, "end_offset": end,
        "start_line": line, "end_line": last,
        "start_col": col, "end_col": last_col,
        "message": detection.message,
        "subdetections": [location(x, root) for x in detection.subdetections],
    }


async def analyze(request: dict) -> dict:
    version = importlib.metadata.version("eth-wake")
    if version != "4.22.1":
        raise RuntimeError("unsupported_wake_version")
    from wake.config import WakeConfig
    from wake.compiler.compiler import SolidityCompiler
    from wake.compiler.solc_frontend.input_data_model import SolcOutputSelectionEnum
    from wake.compiler.solc_frontend import SolcOutputErrorSeverityEnum
    from wake.detectors.api import detect, run_detect
    from wake.svm import SolcVersionManager

    root = Path.cwd().resolve()
    expected = request["source_sha256"]
    requested = request["detectors"]
    config = WakeConfig(project_root_path=root)
    profile = request.get("project_profile")
    solc = {"target_version": "0.8.22"}
    if profile == "sentinel-contracts-0.8.22-v1":
        solc.update({"remappings": [
            "@openzeppelin/contracts/=lib/openzeppelin-contracts/contracts/",
            "@openzeppelin/contracts-upgradeable/=lib/openzeppelin-contracts-upgradeable/contracts/",
        ], "optimizer": {"enabled": True, "runs": 200}})
    elif profile is not None:
        raise RuntimeError("unsupported_project_profile")
    config.update({"compiler": {"solc": solc}, "detectors": {"ignore_paths": [], "exclude_paths": [], "exclude": [], "only": requested}}, [])
    manager = SolcVersionManager(config)
    if not manager.installed("0.8.22"):
        raise RuntimeError("compiler_unavailable")
    compiler_hash = digest(manager.get_path("0.8.22").read_bytes())
    if compiler_hash != request["compiler_sha256"]:
        raise RuntimeError("compiler_identity_mismatch")
    available = sorted(set(run_detect.list_commands(None, plugin_paths=frozenset())) - {"all", "list"})
    wanted = available if requested is None else requested
    receipt = {"schema": "wake-execution-v1", "version": version,
               "compiler_sha256": compiler_hash, "project_profile": profile, "expected_sources": expected,
               "compiled_sources": {}, "available_detectors": available,
               "requested_detectors": wanted, "executed_detectors": [],
               "detector_errors": {}, "observations": [], "completed": False,
               "reason": None}
    if not wanted or set(wanted) - set(available):
        return {**receipt, "reason": "unsupported_detector"}
    paths = {root / name for name in expected}
    if any(digest(path.read_bytes()) != expected[source_path(path, root)] for path in paths):
        return {**receipt, "reason": "source_identity_mismatch"}
    compiler = SolidityCompiler(config)
    build, errors = await compiler.compile(paths, [SolcOutputSelectionEnum.ALL], write_artifacts=False)
    compiled = {source_path(path, root): digest(unit.file_source) for path, unit in build.source_units.items()}
    receipt["compiled_sources"] = compiled
    if any(e.severity == SolcOutputErrorSeverityEnum.ERROR for e in errors):
        return {**receipt, "reason": "compiler_error"}
    if compiled != expected:
        return {**receipt, "reason": "compiled_source_population_mismatch"}
    if compiler.latest_build_info is None or compiler.latest_graph is None:
        return {**receipt, "reason": "build_metadata_missing"}
    _, results, exceptions = detect(wanted, build, compiler.latest_build_info,
                                      compiler.latest_graph, config, None, None,
                                      capture_exceptions=True, strip_in_known_contracts=False)
    receipt["executed_detectors"] = sorted(results)
    receipt["detector_errors"] = {name: type(exc).__name__ for name, exc in exceptions.items()}
    for name, pair in results.items():
        for suppressed, bucket in zip((False, True), pair):
            for result in bucket:
                receipt["observations"].append({"detector": name, "suppressed": suppressed,
                    "impact": str(result.impact), "confidence": str(result.confidence),
                    "location": location(result.detection, root)})
    receipt["completed"] = not exceptions and set(results) == set(wanted)
    receipt["reason"] = None if receipt["completed"] else "detector_execution_incomplete"
    return receipt


def main() -> None:
    try:
        request = json.loads(Path(sys.argv[1]).read_text())
        result = asyncio.run(analyze(request))
    except Exception as exc:
        result = {"schema": "wake-execution-v1", "completed": False,
                  "reason": "worker_error", "error_type": type(exc).__name__, "detail": str(exc)[:500]}
    result["containment"] = os.environ.get("SENTINEL_WAKE_CONTAINMENT")
    result["landlock_abi"] = int(os.environ.get("SENTINEL_WAKE_LANDLOCK_ABI", "0"))
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
