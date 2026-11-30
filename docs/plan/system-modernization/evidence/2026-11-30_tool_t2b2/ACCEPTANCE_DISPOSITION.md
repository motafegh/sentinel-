# T2-B2 acceptance disposition and closure sequence

This document responds to the outstanding-limitations question with explicit gates rather than an indefinite backlog. The current slice closes measured local containment, source identity, actual project analysis, local wheel reproducibility and shadow policy evidence; it does not claim production acceptance.

| Item | Disposition | Remaining acceptance / owner |
|---|---|---|
| Wake filesystem read/write boundary | Actual Landlock ABI7, allowlist and child inheritance controls pass; network namespace separate, bounded wall time, file/CPU/address-space/fd limits | T2 closeout: supported-runtime threat assessment; process/aggregate bounds, IPC/syscall surface and host runtime read scope. Trusted-fixture-only guard remains. |
| Project source/rights | 25 source hashes, 22 upstream blobs match, two license blobs match, actual tool runs complete | S4-06/T3: local behavioral property harness for project observations; separate generated verifier lineage. |
| Wake source builds | Hash-locked builder, two offline same-host repeats per sdist, exact prior wheel hashes match | Cross-host/publisher attestation not established; no production promotion. |
| Wake advisories | eth-abi recursive DoS fixed 5.0.1, pytest tmpdir issue fixed 9.0.3 (two advisory IDs). Both direct fixes independently fail actual resolution because Wake requires eth-abi<5 and pytest<8. | Explicit restricted research-only disposition. No forced incompatible upgrade; assess patched upstream/fork or choose not to deploy. No assumption that isolation removes reachability. |
| Alternative screen | Fixed shadow profile checks actual Slither 102/Wake 26 detector receipts, exact source/compiler identity, suppression and eligible complete ML | No live ML supplied, no route authorization. Do not make T3 depend on an indefinitely unavailable safe Wake release. |
| Slither 0.11.6 | Exact 145-package candidate, actual local project run and regression evidence | T2 closeout/S4-02-006: supported runtime migration and rollback with live boundaries and risk disposition. |
| Aderyn retirement | Existing active fast path unchanged; no implicit downgrade | Next implementation: explicit deployment-owned Slither-only deep-investigation candidate, Aderyn optional legacy, no fast clearance. Validate configuration, routing, report, rollback and unavailable tool states. Only then consider supported promotion. |
| Graph inspector and optional AI contributions | Explicit failures already repaired, live provenance unestablished | S4-05/T5: backend identity, source/payload bindings and live bounded service evaluation. |
| R4 label/model evidence | Unchanged | S4-03 and R4 independent review/admission authority; no labels/training from tool runs. |

T2 closeout should establish an explicit operational route that does not require the retired Aderyn and does not rely on unaccepted Wake for fast clearance. Retain the conservative deep-only choice if no supported alternate screen is admissible. Then move to T3 Echidna/Foundry. Do not keep repairing the retired tool or force speculative dependency changes. Final supported-runtime acceptance and integrated G01/G02 remain open.
