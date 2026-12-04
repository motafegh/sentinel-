# S4-08 — checkout-independent smoke prerequisites (2026-12-04)

Plan: reproduce only the ZKML integration test's existing prerequisite marker expressions in a temporary harmless pytest canary, varying invocation cwd and marker presence, with a separate deliberate policy skip. Do not collect or run the integration module. Repair root-relative resolution only if reproduced, keeping test fixture path references consistent. Re-run the canary and the existing AGENTS isolation selection under a clean environment and network namespace; record actual statuses and withheld paths. No production, dependency, data, model, proof or reviewer-kit change. S4-08 integrated gate remains open.

## Evidence and disposition

Baseline exact published main `85e0779048eab58af7ba10807c021ad0bd2c6fbf`: independently confirmed GitHub push runs AGENTS CPU research [47222959178](https://github.com/motafegh/sentinel-/actions/runs/47222959178), Portfolio showcase [47222959036](https://github.com/motafegh/sentinel-/actions/runs/47222959036), Security hygiene [47222959938](https://github.com/motafegh/sentinel-/actions/runs/47222959938) all completed success. These are baseline CI only, not candidate CI. Governance, roadmap, previous working record and validation selection reviewed. Primary WSL checkout was behind at c90ba055 and had nine status entries; no checkout, reset, fetch, edits or cleanup were performed there. Its already installed AGENTS interpreter was invoked read-only with `-B`; no dependency install/change. Initial disposable full clone was stopped before checkout in favor of a shallow blob-filtered sparse clone, verified at exact published SHA. Sparse selection contained only governing docs, test files and AGENTS test configuration, not heavy assets.

The original teacher and paired EZKL marker expressions depend on process cwd. The regression extracts the actual top-level assignments via AST into a synthetic pytest file under a temporary checkout-shaped directory, without importing the integration module, torch, or any production code. Each marker is just harmless text at a temporary path; presence is not authenticity or readiness. A separately marked synthetic policy-excluded test fails if its body is executed, and the reported skip reason is distinct from prerequisite unavailability. Actual integration is excluded by explicit file selection, not counted as passed or as a measured prerequisite skip.

| Marker layout | Expected benign passes / skips (including one policy skip) | Baseline root | Baseline outside | Candidate root / outside |
|---|---|---|---|---|
| All present in synthetic checkout | 2 / 1 | correct | 0 / 3, false unavailable | correct / correct |
| All absent | 0 / 3 | correct | correct | correct / correct |
| Teacher + compiled marker, missing key | 1 / 2 | correct | 0 / 3, false unavailable | correct / correct |
| All present only in unrelated cwd | 0 / 3 | correct | 2 / 1, false available | correct / correct |

Baseline outer suite exit 1, 3 failed / 5 passed (0.97 s). Candidate final outer suite exit 0 from checkout root (8 passed, 1.02 s) and outside (8 passed, 0.99 s). Existing AGENTS session-isolation exact selected test exit 0 (12 passed, 1.70 s). Python 3.12.3, pytest 8.4.2, WSL Linux, `unshare -Urn`, minimal environment, disabled third-party plugin autoload, scratch HOME and pytest temporary paths. Static AST inspection found 15 literal checkout-relative references in the integration test, all now anchored to `REPO_ROOT`; `git diff --check` passed. Final test file Git blobs: integration `a51bb8333c6b34c5ec5ef9f5cdd1e46793a032c1`, canary `514246ffa38d8a323f50c0ed570a165be2fcc807`.

Repair: anchor existing test-only marker expressions and fixture/body file arguments consistently to the checkout containing the test. No change to marker reasons, GPU check, test assertions, runtime or dependency code. The marker checks remain existence checks (not content validity); they are not a complete readiness preflight. Existing integration test uses other prerequisites and fixed `/tmp` output names; those are outside this bounded repair, and no integration body is authorized or verified here. No new runner, kit, or CI workflow. Existing system alignment workflow does not trigger on push to main; no manual dispatch. Actual published exact-head CI is tracked separately.

## Reproduction

Use a disposable checkout of this increment and preexisting pytest interpreter. No dependency setup implied. The baseline reproduction uses the new canary file with the exact baseline integration test bytes; do not overwrite a primary checkout. Run only the named files. Commands used (variable names normalized, scratch paths generated per invocation):

```bash
repo="$(git rev-parse --show-toplevel)"
py=/home/motafeq/projects/sentinel/agents/.venv/bin/python
scratch="$(mktemp -d)"
mkdir "$scratch/home"
printf '[pytest]\n' > "$scratch/pytest.ini"
for where in "$repo" "$scratch/home"; do
  (cd "$where" && unshare -Urn -- env -i HOME="$scratch/home" PATH=/usr/bin:/bin LANG=C.UTF-8 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$py" -I -B -m pytest -q -c "$scratch/pytest.ini" -p no:cacheprovider --confcutdir "$repo/zkml/tests" --basetemp "$scratch/pytest" "$repo/zkml/tests/test_smoke_prerequisites.py")
done
(cd "$scratch/home" && unshare -Urn -- env -i HOME="$scratch/home" PATH=/usr/bin:/bin LANG=C.UTF-8 AGENTS_DISABLE_LLM=0 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$py" -I -B -m pytest -q -c "$repo/agents/pyproject.toml" -o addopts= -p no:cacheprovider --confcutdir "$repo/agents/tests" --basetemp "$scratch/agents-pytest" "$repo/agents/tests/test_session_isolation.py")
```

Remove only disposable scratch created by this run. Namespace or pytest absence is unavailable, not PASS. Do not collect ZKML integration or whole-module suites; withhold DATA/ML, live AGENTS, retained proof/bundle validation, model/checkpoint loading, CUDA, contract/compiler/proof execution, external target acquisition and all closed research/kit work. The exact sparse checkout and selected tests do not establish full module or integrated S4-08 acceptance. No primary working-tree changes; no production, dataset, model, proof, dependency, compiler or public kit bytes modified.

**Disposition: BOUNDED_CHECKOUT_INDEPENDENT_PREREQUISITE_REPAIR_VERIFIED.** S4-08 integrated gate remains open, including lifecycle/retention, historical D2 reconciliation and broader environment-specific validation. Candidate push CI is separate from local evidence.
