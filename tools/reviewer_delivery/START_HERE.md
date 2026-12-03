# Sentinel — offline reviewer kit v1

This is a fixed, guided engineering demonstration, not a live audit, blind review, or evidence-admission gate. You do not need the Sentinel datasets, model weights, GPU, compiler, RPC, API keys, or installed project dependencies.

## First run

Use Python 3.12 (tested on Linux/WSL2, Python 3.12.3). Obtain the expected SHA-256 of manifest.json independently from the published Sentinel reviewer-kit guide or build receipt. In this directory:

```bash
python3 -I -B -S kit.py verify --root . --manifest-sha256 EXPECTED_DIGEST
python3 -I -B -S kit.py replay --root . --manifest-sha256 EXPECTED_DIGEST
```

Replace EXPECTED_DIGEST with that 64-character value. Verification checks the entire allowed file population and bytes before any retained evaluator runs. Replay uses a scratch copy of verified bytes. On Linux with user/network namespace support, prefix commands with `unshare -Urn --` for network isolation; this is not filesystem containment. No Git history is required by the recipient.

## What to open

| File inside this kit | What it shows |
|---|---|
| [showcase.json](core/docs/plan/portfolio-professionalization/evidence/2026-12-03_offline_reviewer/showcase.json) | Four recorded static checks and five NOT_RUN live boundaries |
| [walkthrough.json](core/docs/plan/portfolio-professionalization/evidence/2026-12-03_offline_reviewer/walkthrough.json) | Seven fabricated policy controls; accepted, inconclusive and tampered retained evidence |
| [manifest.json](core/docs/plan/system-modernization/evidence/2026-12-03_t3_retained_integrity/manifest.json) | Fixed T3 retained-file reference, not a live campaign |
| [quality_report.json](historical/docs/plan/system-modernization/evidence/2026-12-03_s4_data_synthetic_quality/quality_report.json) | Original 47-control fabricated DATA report, physical eligibility withheld |
| [verification.json](core/docs/plan/system-modernization/evidence/2026-12-03_s4_data_provenance/verification.json) | Exact historical input/report verification and explicit withheld claims |
| [report.json](core/docs/plan/system-modernization/evidence/2026-12-03_s4_data_claim_conflicts/report.json) | Closed fabricated contradiction study, inspect only; not replayed by this kit |

Use the retained JSON files as proofs of the exact expected outputs, not as claims of real contract safety. The runner compares all three replay outputs byte-for-byte to the included receipts. An expected inconclusive or withheld observation is a successful control, not a newly established label.

## Limits

VERIFIED_INVENTORY means only that the file population and bytes match the trusted manifest. VERIFIED_REPLAY adds local reproduction of the three named existing entry points. WITHHELD (exit 2) explains a missing, mismatched or unavailable prerequisite; no partial pass is issued. Build requires the fixed Git objects named in the manifest and the published delivery tooling; portable replay requires no Git. Historical reference reconstruction (T3 or DATA) is separate and Git-dependent, not run here. Capture/probe source retained as required hash-bound bytes is inspect-only; do not execute it. The contradiction study remains closed. Live inference, live analyzers, campaigns, proof generation, chain operations, actual dataset/physical binding validation, independent review and training are not run or established. The kit is not a full runnable project checkout. No cross-platform or authenticated execution claim. Trust the independently obtained manifest digest and the published verifier; this directory cannot authenticate itself.
