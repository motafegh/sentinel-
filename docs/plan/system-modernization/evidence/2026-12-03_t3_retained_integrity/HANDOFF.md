# Offline T3 evidence track — handoff (2026-12-03)

**Disposition: CLOSED_BOUNDED_RESEARCH_ONLY.** Review target `f7aeeafa8205d29e3153d2e72f1425dc9fc67a3f`. GitHub Actions exact-head [Security hygiene #47132343795](https://github.com/motafegh/sentinel-/actions/runs/47132343795) and [Portfolio showcase #47132343775](https://github.com/motafegh/sentinel-/actions/runs/47132343775) completed successfully on 2026-12-03 at 14:58:28Z and 14:56:27Z respectively. Both API records match the full head SHA; 2/2 recorded runs passed. No AGENTS CPU or Handbook run recorded for this head. Earlier green runs are separate evidence; these workflows are not proof that the offline replay ran in CI.

## Clean checkout replay

Observed on Linux 6.18.58.1-microsoft-standard-WSL2, Python 3.12.3, Git 2.43.0, util-linux unshare 2.39.3. Prerequisites: local repository object store containing both the review target and historical T3-C commit `5888b91d23ba08822dcc05e23ea97c618f4eeede`; Linux user/network namespace support (`unshare -Urn`); Python standard library, Git, cmp and writable scratch storage. No Echidna, Solidity compiler, virtual environment, network service or new package required. Fresh local shared-object clone (not an independent remote clone); detached sparse checkout materialized exactly 20 committed evidence files, no datasets or active runtime files. No preexisting untracked files copied. Network namespace probe differed from host (4026532254 vs 4026531833). Every command ran in a fresh user/network namespace with scratch HOME and minimal environment; no filesystem sandbox claim.

Equivalent replay commands (fresh scratch; run in Bash with local repository path adjusted if needed). The actual run used subprocess argv with the same commands and environment, absolute output paths, 60s timeout per command, and removed only its own temporary directory afterward.

```bash
set -euo pipefail
repo=/home/motafeq/projects/sentinel
head=f7aeeafa8205d29e3153d2e72f1425dc9fc67a3f
base=5888b91d23ba08822dcc05e23ea97c618f4eeede
scratch=$(mktemp -d)
mkdir "$scratch/home" "$scratch/output"
offline() {
  unshare -Urn -- env -i HOME="$scratch/home" PATH=/usr/bin:/bin \
    LANG=C.UTF-8 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
    GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null \
    GIT_LFS_SKIP_SMUDGE=1 GIT_TERMINAL_PROMPT=0 "$@"
}
test "$(offline readlink /proc/self/ns/net)" != "$(readlink /proc/self/ns/net)"
offline git clone --local --shared --no-checkout "$repo" "$scratch/checkout"
cd "$scratch/checkout"
p=docs/plan/system-modernization/evidence
ev=$p/2026-12-03_t3_retained_integrity
c=$p/2026-12-03_t3_multi_property
offline git sparse-checkout set --no-cone "/$ev/" \
  "/$c/Control.sol" "/$c/capture.py" "/$c/qualify.py" \
  "/$c/raw_results.json" "/$c/qualification.json" \
  "/$c/qualification_checks.json" "/$c/summary.json" \
  "/$p/2026-12-03_t3_receipt_qualification/raw_results.json" \
  "/$p/2026-12-03_t3_property_control/probe.py"
offline git -c advice.detachedHead=false checkout --detach "$head"
test "$(offline git rev-parse HEAD)" = "$head"
offline git cat-file -e "$base^{commit}"
test -z "$(offline git status --porcelain --untracked-files=all)"
out=$scratch/output
offline python3 "$ev/integrity.py" --output "$out/verification.json"
offline python3 "$ev/check_integrity.py" --output "$out/integrity_checks.json"
offline python3 "$ev/build_reference.py" --output-dir "$out/reference"
for f in verification.json integrity_checks.json reference/manifest.json \
  reference/receipt_text.json reference/receipt_json.json; do
  offline cmp "$out/$f" "$ev/${f##*/}"
done
test -z "$(offline git status --porcelain --untracked-files=all)"
```

All commands exited 0; no blocker. Clean before and after. Observed: `VERIFIED_RETAINED_FILES 9 2`; `30 / 30 passed` (2 acceptance, 28 rejection); manifest SHA-256 `b2cc5e6f54aabf2b9386ea6be3cb4427da0b23fb6ab505867e38dc934d67ab3a`. All five cmp comparisons passed (verification, checks, manifest and both receipts byte-identical to retained files). Temporary clone/output removed after validation. Historical T3-D files unchanged.

## Claims and decision

Supported: reproducible offline qualification and integrity of these exact retained files relative to the trusted historical commit, pinned manifest and verifier; named text mixed result preserved (true PASS_BOUNDED, false FALSE_PROPERTY_OBSERVED); ambiguous JSON remains NOT_ESTABLISHED/unqualified; tested tampering and substitutions rejected. The output is the previously normalized retained representation, not an authenticated original stream. Not supported: authenticated execution or publisher identity, same-invocation compiled-artifact attestation, arbitrary/general parser acceptance, general campaign accounting, security proof, stateful replay, cross-host reproducibility or production readiness. No new campaign, compilation, exploit reproduction, external contract, upgrade, integration, dependency or production/scientific change.

**Recommendation: keep research-only as-is.** This fixed historical evidence verifier has demonstrated its intended narrow use; do not promote it to a runtime admission gate. Remaining T3 tool acquisition/MCP/Foundry and broader acceptance are separate work, not authorized by this handoff. Offline evidence track closed; stop here.
