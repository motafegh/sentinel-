"""Contained Slither 0.11.6 single-file research screen worker."""
from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import os
import sys
from pathlib import Path


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def analyze(source: Path, compiler: Path) -> dict:
    from slither import Slither
    from slither.detectors import all_detectors
    from slither.detectors.abstract_detector import AbstractDetector

    root = Path.cwd().resolve()
    expected = {source.name: sha(source.read_bytes())}
    version = importlib.metadata.version("slither-analyzer")
    crytic = importlib.metadata.version("crytic-compile")
    if version != "0.11.6" or crytic != "0.4.2":
        raise RuntimeError("unsupported_version")
    sl = Slither(str(source), solc=str(compiler))
    actual = {}
    for unit in sl.crytic_compile.compilation_units.values():
        for filename in unit.source_units:
            path = Path(filename.absolute).resolve()
            actual[path.relative_to(root).as_posix()] = sha(path.read_bytes())
    # Slither's parsed source must also agree with exact file bytes.
    parsed = {Path(p).resolve().relative_to(root).as_posix(): sha(s.encode())
              for p, s in sl.source_code.items()}
    for _, detector in inspect.getmembers(all_detectors, inspect.isclass):
        if detector is not AbstractDetector and issubclass(detector, AbstractDetector):
            sl.register_detector(detector)
    roster = [d.ARGUMENT for d in sl._detectors]
    receipt = {"schema": "slither-research-screen-v1", "version": version,
               "crytic_version": crytic, "compiler_sha256": sha(compiler.read_bytes()),
               "expected_sources": expected, "compiled_sources": actual,
               "parsed_sources": parsed, "registered_detectors": sorted(roster),
               "executed_detectors": [], "observations": [], "completed": False,
               "reason": None, "suppression_markers": "slither-disable" in source.read_text().lower()}
    if expected != actual or expected != parsed:
        return {**receipt, "reason": "source_population_mismatch"}
    results = sl.run_detectors()
    if len(results) != len(roster) or len(set(roster)) != len(roster):
        return {**receipt, "reason": "detector_population_mismatch"}
    for detector, observations in zip(roster, results, strict=True):
        if not isinstance(observations, list):
            return {**receipt, "reason": "invalid_detector_results"}
        receipt["executed_detectors"].append(detector)
        for finding in observations:
            if finding.get("check") != detector:
                return {**receipt, "reason": "observation_detector_mismatch"}
            receipt["observations"].append({"detector": detector, "impact": finding.get("impact")})
    receipt["executed_detectors"].sort()
    receipt["completed"] = True
    return receipt


def main():
    try:
        result = analyze(Path(sys.argv[1]), Path(sys.argv[2]))
    except Exception as exc:
        result = {"schema": "slither-research-screen-v1", "completed": False,
                  "reason": "worker_error", "error_type": type(exc).__name__}
    result["containment"] = os.environ.get("SENTINEL_WAKE_CONTAINMENT")
    result["landlock_abi"] = int(os.environ.get("SENTINEL_WAKE_LANDLOCK_ABI", "0"))
    Path(sys.argv[3]).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
