# Static research profile — selection and rollback

## Scope and authority

The explicit development/test process profile `slither-deep-v1` is a usable local research baseline, not a supported production migration. The existing default is `legacy-dual-screen-v1`. Production configuration rejects the new candidate. Neither a job input, LLM, nor a failed analyzer selects a different profile.

For the bounded replay use the existing isolated candidate interpreter (Slither 0.11.6, crytic-compile 0.4.2), the pinned candidate lock in ../2026-11-30_tool_t2b/agents-candidate, and the exact cached compiler. From the repository root:

```bash
ev=docs/plan/system-modernization/evidence/2026-12-03_tool_closeout
python3 "$ev/capture_graph.py" --profile slither-deep-v1 \
  --python "$PWD/data_module/data/s4-tool-static-v1/agents-slither-candidate/.venv/bin/python" \
  --output /tmp/sentinel-deep-replay.json
```

Choose a fresh output filename if it already exists. The capture script uses an archived source snapshot with explicit hash-bound overlays, scratch HOME and network namespace, a harmless failing Aderyn invocation sentinel, no live external services, and disabled LLM. No network credentials or live chain action. It is not a general untrusted-input sandbox. Use only authored/authorized local sources.

For a separate local development process, select the profile at startup using the operator-owned YAML `agents/configs/runtime_slither_deep.yaml` via `SENTINEL_RUNTIME_CONFIG` or set `SENTINEL_RUNTIME_STATIC_PROFILE=slither-deep-v1` with `SENTINEL_RUNTIME_PROFILE=development`. Runtime bootstrap can load a development dotenv; verify the effective runtime config before executing. No new service is launched by this runbook. Do not select this profile in production, expose it to untrusted requests or treat the research venv as accepted. Do not use project sources as configuration.

The quick-screen node explicitly skips both Tier-0 analyzers. The router always selects deep analysis including static_analysis; Slither runs the full known roster even when ML flags a subset. Versions 0.11.5 and 0.11.6 have pinned roster identities; missing, duplicate, unexpected or incomplete detector results fail closed. Aderyn is SKIPPED_POLICY even if Slither fails. Report assessment carries the profile and cannot grant fast clearance. Existing Slither direct API scope is not a full compiler/import/provenance receipt or a hostile-code containment guarantee. Optional graph/formal/RAG/ML dependencies retain their own availability boundaries.

## Rollback

Finish/stop the development process and use a new process and new job IDs with `SENTINEL_RUNTIME_STATIC_PROFILE=legacy-dual-screen-v1` (or the default YAML). Do not resume a job across a profile change; nodes and report assessment reject a mismatched recorded marker, but older unbound checkpoints and checkpoints already beyond those nodes are not a complete migration protocol. No deletion of checkpoints, data or environments is needed. The replay with `--profile legacy-dual-screen-v1` verifies legacy Aderyn invocation behavior using only a failing stub. It does not establish a successful retired Aderyn installation. Wake remains separately restricted research-only.

## Remaining acceptance ownership

T2 bounded closeout is complete after the tested candidate and rollback. Proceed to T3 verified Echidna acquisition/local campaign and Foundry replay. The remaining production/runtime work is specifically S4-02-006: support/rollback with exact lock and actual service boundaries, exposure/advisory assessment, stronger execution containment, DATA/ML parity. S4-05/T5 owns live optional-component provenance. No deployment, training or scientific label change. Revisit Wake only if an admissible patched release/fork or explicit risk disposition warrants it; do not make T3 wait for that.
