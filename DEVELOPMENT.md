# Developing SENTINEL

SENTINEL is a multi-environment research/engineering monorepo. A fresh clone is intentionally **not** installed as one universal Python environment.

Use the environment owned by the module you are working on. This keeps incompatible ML, AGENTS, DATA, Solidity, and proving dependencies from being collapsed into a misleading single setup.

For what the current CI/checks establish—and what they deliberately do not establish—see [`VALIDATION.md`](VALIDATION.md).

## 1. Fresh-clone expectations

A fresh clone contains the source code, tests, current handbook, R4 governance/evidence records, committed dependency manifests/locks, contract sources, and retained lightweight ZKML artifacts that are tracked in Git.

A fresh clone does **not** guarantee the following heavy or machine-local artifacts:

- the historical Run12 teacher checkpoint and every companion runtime artifact;
- the accepted R4-D-011 physical V10 V2.6 representation root;
- a future R4-D-012 guarded-selector successor representation;
- local RAG indexes/runtime databases;
- private DVC remotes;
- private RPC/API credentials;
- every proving key/SRS/runtime artifact needed for live proof regeneration.

Missing local artifacts must remain explicit `unavailable`/`not configured` conditions. Do not substitute historical artifacts, regenerate protected R4 artifacts casually, or reinterpret missing data as a successful/clean state.

For the detailed artifact boundary, see [`docs/handbook/14_operations.md`](docs/handbook/14_operations.md).

## 2. Recommended host/tooling

The commands below assume a POSIX shell. Linux or WSL is the simplest environment for the Solidity/analyzer tooling used by the project.

Install as needed for the module you are working on:

- Git;
- Python;
- Poetry;
- Foundry (`forge`, and optionally `anvil`/`cast`) for `contracts/`;
- Solidity compiler tooling such as `solc-select`/Slither for workflows that actually require it;
- CUDA-capable PyTorch only for ML operations that need a GPU.

A practical common interpreter for the Python modules is **Python 3.12.1+ and <3.13**. It satisfies the current ML and DATA constraints and is also accepted by AGENTS. Keep separate virtual environments even when they use the same Python interpreter.

Current declared Python ranges:

| Scope | Declared Python range | Environment owner |
|---|---|---|
| `ml/` | `>=3.12.1,<3.13` | `ml/pyproject.toml` + `ml/poetry.lock` |
| `data_module/` | `>=3.12,<3.13` | `data_module/pyproject.toml` + `data_module/poetry.lock` |
| `agents/` | `>=3.11,<3.15` | `agents/pyproject.toml` + `agents/poetry.lock` |
| repository root | historical compatibility metadata; unsupported for new installs | root `pyproject.toml` + `poetry.lock` |
| `contracts/` | Foundry/Solidity, not Poetry | `contracts/foundry.toml` + `foundry.lock` |
| `zkml/` | currently exercised through the ML Python environment plus Foundry where required | ML + `contracts/` tooling |

The DATA lockfile is generated under the pinned Poetry 2.1.3 reproducibility toolchain and committed. CI checks the committed lock before resolution, then regenerates it from `data_module/pyproject.toml` and requires zero lock drift. That establishes dependency resolution only; it does not make protected/local DATA artifacts available.

## 3. Clone and verify repository/documentation state

The repository contains substantial historical engineering/evidence history. For a normal development clone, Git partial clone is the preferred lightweight entry point because it preserves commit identities while deferring unneeded historical blob transfer:

```bash
git clone --filter=blob:none https://github.com/motafegh/sentinel-.git
cd sentinel-

export REPO_ROOT="$(git rev-parse --show-toplevel)"
export TMPDIR=/tmp TMP=/tmp TEMP=/tmp

python3 docs/handbook/tools/verify_handbook.py static
python3 docs/handbook/tools/verify_current_r4.py
python3 docs/handbook/tools/verify_handbook.py inventory
```

The first validator preserves historical G6/G7/runtime compatibility checks; `verify_current_r4.py` separately checks the later logical-V3 / D-011 / D-012 authority chain against committed evidence and current-facing documentation.

A conventional full clone remains valid when all historical blobs are required locally. Do not rewrite/shallow-republish project history merely to reduce portfolio clone size; historical commit identities are used by the R4 evidence/provenance chain. See [`docs/plan/portfolio-professionalization/2026-09-04_REPOSITORY_WEIGHT_AND_ARTIFACT_AUDIT.md`](docs/plan/portfolio-professionalization/2026-09-04_REPOSITORY_WEIGHT_AND_ARTIFACT_AUDIT.md).

For benign repository materials, follow the [S4-08 lifecycle and retention policy](docs/plan/system-modernization/06_REPOSITORY_LIFECYCLE_POLICY.md). The ignored `/docs/archive/` directory is not a publication mechanism; existing tracked historical files remain preserved. Ignore status does not establish whether an output is disposable or reproducible.

These checks validate tracked documentation/source/evidence relationships. They do not prove that heavy local artifacts or external services are present.

For an offline contributor task limited to restricted reporting outputs, start
with the [fabricated developer starter](agents/scripts/README.md#offline-restricted-reporting-developer-starter).
It prepares an explicitly selected disposable directory without running the
analysis pipeline or needing a full AGENTS installation.

## 4. ML environment

Use `ml/` for teacher architecture, historical Run12 inference compatibility, Phase-8 training mechanics, ML tests, and ZKML Python validation.

```bash
cd "$REPO_ROOT/ml"
poetry env use python3.12
poetry install

poetry run pytest tests -q
```

Equivalent existing-project invocations may use `ml/.venv/bin/python` when that environment is already provisioned.

Important current boundary: installing the ML environment does **not** authorize a repaired/full training run. Historical R4 G0-G7 remain passed/immutable, Phase 8 is in progress, and full training remains gated by the current R4 decision/evidence chain.

See [`ml/README.md`](ml/README.md).

## 5. DATA environment

Use `data_module/` for DATA vNext/R4 code, ingestion/preprocessing mechanics, representation work, and the module-local historical DVC lifecycle.

Core CLI/tests:

```bash
cd "$REPO_ROOT/data_module"
poetry env use python3.12
poetry install
```

`poetry install` resolves against the committed `data_module/poetry.lock`. If dependency constraints in `data_module/pyproject.toml` change, regenerate the lock with the pinned Poetry version used by `.github/workflows/data-reproducibility.yml` and commit both changes together.

Add heavy pipeline dependencies only when needed:

```bash
poetry install --with pipeline
```

Add graph/token ML dependencies only when needed:

```bash
poetry install --with ml
```

Or install both optional groups for work that crosses those boundaries:

```bash
poetry install --with pipeline,ml
```

The module-local `data_module/.dvc/` and `data_module/dvc.yaml` describe a historical DATA lifecycle. They are **not** proof that a fresh clone can reproduce the currently accepted R4-D-011 physical representation by running `dvc repro`.

See [`data_module/README.md`](data_module/README.md).

## 6. AGENTS environment

Use `agents/` for the 14-node LangGraph audit pipeline, gateway, RAG/evidence logic, MCP services, security controls, registry observation, and feedback boundaries.

**Current fresh-install blocker:** the committed AGENTS lock is stale relative to its manifest (S4-F-0002). The existing local environment passed dependency metadata checks, not clean-install reproduction. Do not install or regenerate the lock in a historical working environment to bypass this blocker. The following is the intended setup sequence once the lock check passes; until then use an already provisioned, validated module environment for bounded tests.

```bash
cd "$REPO_ROOT/agents"
poetry check --lock || exit 1
poetry env use python3.12
poetry install

poetry run pytest -q
```

A separate **offline research/test setup** is available through the frozen CPU and six-package security-tranche uv candidates in [S4-02-003](docs/plan/system-modernization/evidence/2026-11-29_s4_02_003/WORKING_RECORD.md). Both installed in isolated local environments and passed the 377-test bounded regression suite. The [next security tranche](docs/plan/system-modernization/evidence/2026-11-29_s4_02_004/WORKING_RECORD.md) adds nine controlled package changes with the same bounded test result; CI now compares the [coupled-framework full and optional-scheduler research candidates](docs/plan/system-modernization/evidence/2026-11-29_s4_02_005/WORKING_RECORD.md), with 377 regressions and six transport seam tests each. These are offline research profiles only. They are not the active AGENTS manifest or production runtime: known dependency advisories and compatibility/coverage work remain open. Do not substitute them for a network-exposed service or a live audit environment.

The AGENTS pytest configuration intentionally belongs to `agents/pyproject.toml`; do not rely on the repository-root pytest configuration for this module.

Starting the full runtime additionally requires the relevant external services/artifacts. The gateway remains off-chain and the live audit MCP on port 8012 remains read-only.

See [`agents/README.md`](agents/README.md).

## 7. Contracts environment

Use Foundry from `contracts/`:

```bash
cd "$REPO_ROOT/contracts"
./scripts/bootstrap_deps.sh
forge build
forge test
```

Network deployment is a separate live operation. It requires explicit local credentials and configured V3 verifier/policy-signer trust roots. Never place private keys in tracked files.

The current `foundry.toml` references RPC/API values through environment variables such as `SEPOLIA_RPC_URL` and `ETHERSCAN_API_KEY`; the deployment script reads `DEPLOYER_PRIVATE_KEY` from the environment.

See [`contracts/README.md`](contracts/README.md) and [`SECURITY.md`](SECURITY.md).

## 8. ZKML environment

The retained proxy/proof code is currently validated with the ML Python environment:

```bash
cd "$REPO_ROOT"
ml/.venv/bin/python -m pytest zkml/tests -q
```

Contract-side verifier validation belongs to Foundry:

```bash
cd "$REPO_ROOT/contracts"
forge test
```

Live proof regeneration has additional local cryptographic/data prerequisites and is not part of the fresh-clone baseline. The retained proof statement remains the fixed 128-to-10 proxy computation; V3 context attestation is a separate trust claim.

See [`zkml/README.md`](zkml/README.md).

## 9. Root Poetry metadata is not the universal environment

The root `pyproject.toml`/`poetry.lock` and existing root virtual environment are retained as historical compatibility assets, not supported new-install or runtime entry points (S4-F-0001). Poetry 2.2.1 rejects the legacy source priority and the root environment has dependency conflicts. Do not run root `poetry install`, `poetry lock` or `poetry sync` to repair module environments. Root-level repository-safe commands may use the system interpreter or explicit module interpreter as documented. No root manifest/lock has been rewritten.

In particular:

- AGENTS owns its own Poetry environment and lockfile;
- ML owns its own Poetry environment and lockfile;
- DATA owns a separate Poetry environment and lockfile;
- Contracts use Foundry;
- ZKML crosses the ML/Foundry boundary.

For new development, enter the target module first and use that module's manifest/test commands.

## 10. DVC and local artifacts

Two DVC contexts exist:

1. root `.dvc/` for repository-level/local artifact operations;
2. `data_module/.dvc/` for the historical DATA module lifecycle.

The public root DVC config intentionally has no machine-specific default remote. Configure private/local remotes without modifying tracked config, for example:

```bash
cd "$REPO_ROOT"
dvc remote add --local -d localbackup /path/to/local/dvc/remote
```

Machine-local DVC configuration belongs in ignored local config, not in committed absolute WSL/laptop paths.

## 11. Secrets and environment variables

Do not commit:

- `.env` files containing real values;
- RPC/API credentials;
- private keys or mnemonics;
- PEM/PKCS/SSH private-key material;
- private endpoint URLs or machine-specific artifact remotes.

Safe `.env.example` templates may be committed when they contain names/placeholders only.

P5 adds `tools/security/scan_repository_secrets.py` and Security-hygiene CI. Current-tree scanning is intended to block newly introduced high-signal credential shapes. A reviewed historical provider-RPC finding is tracked by exact Git blob identity in `tools/security/known_history_findings.json`; that baseline does not prove the external credential is revoked. Confirm revocation/rotation before the portfolio release if it has not already been completed.

For vulnerability or accidental-secret reporting, follow [`SECURITY.md`](SECURITY.md). See [`VALIDATION.md`](VALIDATION.md) for scanner scope and limitations.

## 12. What to run before a change is considered reviewable

Choose validation proportionately to the changed scope.

For full current-facing documentation/governance review readiness, run the following checks within their supported scope and prerequisites:

```bash
cd "$REPO_ROOT"
python3 docs/handbook/tools/verify_handbook.py static
python3 docs/handbook/tools/verify_current_r4.py
python3 docs/handbook/tools/verify_handbook.py inventory
python3 -m unittest discover -s docs/handbook/tools/tests -p 'test_*.py'
```

An explicitly bounded documentation-only increment may use a narrower allowlisted link/identity check when broader validators require excluded or unavailable material. Record exactly what ran, what was withheld and why, and the outstanding full review checks; do not call the narrower result a full handbook, domain or integrated gate pass. Do not fetch excluded prerequisites merely to turn NOT_RUN into PASS. The validation maintainer routes scope questions; the relevant program/module owner resolves authority conflicts.

Then add the affected module suite when the change affects that module and its prerequisites and authorization permit execution:

```bash
# ML
cd "$REPO_ROOT/ml" && poetry run pytest tests -q

# DATA (when its environment is provisioned)
cd "$REPO_ROOT/data_module" && poetry run pytest -q

# AGENTS
cd "$REPO_ROOT/agents" && poetry run pytest -q

# Contracts
cd "$REPO_ROOT/contracts" && forge test
```

Do not convert missing GPU, model, analyzer, RPC, proving, or physical-DATA prerequisites into fake passing results. Record them as not run/unavailable and state the prerequisite explicitly.

Use [`VALIDATION.md`](VALIDATION.md) to determine which CI surface establishes which bounded claim.

## 13. Running the complete system

A complete live audit is not the first fresh-clone smoke test. It depends on historical/local model artifacts and external analyzer/RAG/RPC services.

When those prerequisites are intentionally provisioned, follow [`docs/handbook/14_operations.md`](docs/handbook/14_operations.md) for the current service order, ports, artifact rules, and V3/off-chain boundaries.

For a dependency-light public boundary check instead, run:

```bash
cd "$REPO_ROOT"
python3 tools/showcase_sentinel.py
```

That showcase reports capabilities it does not execute as `NOT_RUN`; it is not a substitute for a live audit.

### Read an existing report offline

Newly generated `hotspot.html` includes **Evidence availability and coverage** above the existing verdict cards. It reads the saved report assessment and tool-status snapshot, including coverage reasons and any recorded screen/deep scope receipts. Missing, policy-skipped, unavailable, failed and not-run checks are distinct; a completed zero-finding check is not a safety assurance. The displayed row counts are not a planned-tool coverage percentage.

Use the sticky **Overview / Coverage reasons / Checks / Verdicts** navigation links to jump within the report. With the keyboard, Tab to Checks and press Enter, Tab to the filter and use arrow keys to select **Needs review**, **Recorded completion**, or an exact recorded state. The visible-row count updates; **First matching check** moves focus directly to the first visible row, and its **Back to overview** link returns focus to the overview. **Clear filter** restores all rows and returns focus to the filter. Needs review includes non-completion states and explicitly present incomplete or unrecognized scope metadata; a recorded completion can also need review. Counts are row counts, not a coverage or evidence-eligibility decision. Without JavaScript, the native section links and all unfiltered rows remain readable; filter controls are hidden.

Use **Handoff** in the report navigation to preview a deliberately limited coverage summary. It contains only fixed assessment/status labels, counts of all displayed check rows (independent of filters) and fixed limitations. It excludes names, raw reasons, findings, targets, paths, identifiers, logs, source and payloads. Review the read-only text, select all within the preview and copy manually, or activate **Save summary text locally** to save exactly that text as sentinel-coverage-summary.txt. Both actions work without JavaScript; nothing is automatically copied, saved or transmitted. Missing/empty/malformed status populations or inconsistent aggregates yield WITHHELD with no counts or save link. Unrecognized coverage is UNKNOWN, not inferred from completion counts. A malformed individual entry remains UNKNOWN when the row population is countable. Aggregate counts may still be sensitive; this is not permission to share, and the full HTML still contains report content.

#### Optional lightweight reviewer environment (offline)

For saved-report reading only, the full AGENTS analysis environment is not required. The existing renderer imports the canonical execution-status parser; its only direct third-party dependency is Pydantic, with four transitive dependencies. Use the existing renderer directly from an updated checkout, not a second renderer or package.

The opt-in [reviewer requirements](agents/requirements-report-reviewer.txt) pin the five distributions and approved wheel hashes from the existing AGENTS lock. This bounded setup targets CPython 3.12, Linux x86_64 with manylinux_2_17-compatible glibc, and a trusted local POSIX filesystem supporting the publication operation described below. It does not install the project or change the default AGENTS environment. A reviewer needs a local wheelhouse containing these exact wheels:

- `annotated_types-0.7.0-py3-none-any.whl`
- `pydantic-2.12.5-py3-none-any.whl`
- `pydantic_core-2.41.5-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl`
- `typing_extensions-4.15.0-py3-none-any.whl`
- `typing_inspection-0.4.2-py3-none-any.whl`

##### Diagnose the selected environment before installing

Create a new reviewer venv outside the checkout, then use its Python to run the read-only preflight. Substitute your own absolute paths:

```bash
SENTINEL_ROOT=/path/to/sentinel
WHEELHOUSE=/path/to/local-wheelhouse
REVIEWER_ENV=/path/to/new-reviewer-venv

test ! -e "$REVIEWER_ENV" && test ! -L "$REVIEWER_ENV" || exit 1
python3.12 -m venv "$REVIEWER_ENV" || exit 1
"$REVIEWER_ENV/bin/python" -I -S -B \
  "$SENTINEL_ROOT/agents/scripts/render_report.py" --preflight
```

The diagnostic intentionally uses **-S** as well as -I and -B: it does not initialize site-packages, process .pth startup files, import renderer dependencies or write bytecode. Supply --preflight as the first script argument. It checks the supported interpreter/platform, the selected venv's configuration and only matching installed distribution metadata under its site-packages directory. It does not search for other environments or authenticate installed code. Use a trusted selected Python and stable local directories; omitting -S can allow normal Python startup hooks to execute before any diagnostic checks. This is not a sandbox for untrusted interpreters.

To diagnose original wheel availability independently, explicitly choose the local wheelhouse:

```bash
"$REVIEWER_ENV/bin/python" -I -S -B \
  "$SENTINEL_ROOT/agents/scripts/render_report.py" --preflight \
  --wheelhouse "$WHEELHOUSE"
```

Only the five exact lock-selected wheel basenames are read (regular files, bounded to 16 MiB each). The diagnostic compares SHA-256 to the existing lock-selected hashes; a matching filename alone proves nothing. It does not list unrelated wheelhouse files, unpack, import or install wheels. Keep the selected wheelhouse restricted to approved originals for subsequent installation. Installed metadata matching is distinct from original file hash matching, and neither authenticates execution or proves installation provenance.

| Diagnostic result | Interpretation |
|---|---|
| UNSUPPORTED_INTERPRETER_OR_PLATFORM | Outside the CPython 3.12 Linux x86_64/glibc scope |
| ISOLATED_ENVIRONMENT_REQUIRED | Select a new venv without system site-packages |
| RUNTIME_BLOCKED | Required distribution metadata missing, mismatched or ambiguous |
| RUNTIME_READY (metadata only) | All five required metadata identities/versions match; imports still untested |
| NOT_CHECKED | No explicit wheelhouse selected |
| WHEEL_SET_INCOMPLETE | One or more expected original files absent |
| WHEEL_SET_MISMATCHED | At least one expected file has wrong bytes or unsupported file shape |
| WHEEL_SET_MATCHED | All five expected original file hashes match the published lock |

Preflight prints one next action, returns 2 on a refusal, and returns 0 only for metadata-ready runtime with no wheelhouse selected or all explicitly requested wheel checks matched. A runtime may be ready while a requested wheel set is incomplete or mismatched; that combined diagnostic still returns 2. A missing runtime with a hash-matched wheel set is a setup instruction, not a successful runtime check. The diagnostic never installs or creates outputs. Its fixed messages do not echo user-supplied paths or metadata values.

After a metadata-ready diagnostic, deliberately run the fabricated first render using **-I -B without -S**, a new local HTML path, and the same selected interpreter. This exercises the actual imports that metadata inspection deliberately avoided. Existing renderer limits and no-clobber publication apply. The actual walkthrough and original-wheel limitations are in the [preflight acceptance record](docs/plan/system-modernization/evidence/2026-12-04_offline_reviewer_preflight/WORKING_RECORD.md).

##### Provision from approved original wheels

Choose existing local checkout and wheelhouse directories, a **new** environment directory outside the checkout, and a new output file. Python 3.12 must already support venv/ensurepip. Substitute your own absolute paths (the following is the complete setup for a new venv, not a command to modify the diagnostic environment above):

```bash
SENTINEL_ROOT=/path/to/sentinel
WHEELHOUSE=/path/to/local-wheelhouse
REVIEWER_ENV=/path/to/new-reviewer-venv

test ! -e "$REVIEWER_ENV" && test ! -L "$REVIEWER_ENV" || exit 1
python3.12 -m venv "$REVIEWER_ENV" || exit 1
PIP_CONFIG_FILE=/dev/null "$REVIEWER_ENV/bin/python" -I -B -m pip \
  --isolated --disable-pip-version-check install \
  --no-index --no-cache-dir --only-binary=:all: --require-hashes \
  --find-links "$WHEELHOUSE" \
  -r "$SENTINEL_ROOT/agents/requirements-report-reviewer.txt" || exit 1
PIP_CONFIG_FILE=/dev/null "$REVIEWER_ENV/bin/python" -I -B -m pip \
  --isolated --disable-pip-version-check check || exit 1
"$REVIEWER_ENV/bin/python" -I -B "$SENTINEL_ROOT/agents/scripts/render_report.py" \
  --demo --output /tmp/sentinel-reviewer-demo.html
```

The wheelhouse is an explicit local prerequisite; no acquisition is performed by this procedure. Keep only the approved local wheel files there, do not supply a URL or remote index, and use an isolated network namespace or disconnected environment where a hard offline boundary is required. Missing wheels or hash mismatches cause pip to refuse; do not fall back to a live index or bypass hashes. The setup was runtime-validated on WSL2/ext4 with the exact five versions in a fresh venv (three lock-verified cached wheels and two RECORD-verified copies of approved installed distributions because their original wheels were unavailable). Full five-wheel installation from a complete wheelhouse remains unqualified; see the [lightweight reviewer acceptance record](docs/plan/system-modernization/evidence/2026-12-04_lightweight_offline_reviewer/WORKING_RECORD.md). The installed-distribution copying was a disposable qualification method, not the supported installation procedure.

From any working directory, use the same lightweight interpreter and absolute script path for explicitly selected saved metadata or the shipped fabricated pair. For example:

```bash
"$REVIEWER_ENV/bin/python" -I -B "$SENTINEL_ROOT/agents/scripts/render_report.py" \
  --input "$SENTINEL_ROOT/agents/tests/fixtures/report_comparison/fabricated-new.json" \
  --compare-old "$SENTINEL_ROOT/agents/tests/fixtures/report_comparison/fabricated-old.json" \
  --aggregate-json /tmp/sentinel-reviewer-aggregate.json
```

The lightweight interpreter uses the same canonical status parser, input limits, comparison model and non-replacing writer as the AGENTS interpreter. The existing prerequisite error referring to provisioned AGENTS Python means a Python environment containing the renderer's required imports; the lightweight setup satisfies them. Do not use this environment to execute the audit graph, models, compilers or proofs.

#### Render with an existing AGENTS environment

Alternatively, to render a saved `report.json` without running the audit graph, use the supported AGENTS command with the already provisioned AGENTS Python (3.11–3.14 and Pydantic v2). From the repository root:

```bash
agents/.venv/bin/python -I -B agents/scripts/render_report.py --input /path/to/report.json --output /path/to/new-hotspot.html
```

For a clearly labeled fabricated demonstration, with no report input and no execution:

```bash
agents/.venv/bin/python -I -B agents/scripts/render_report.py --demo --output /path/to/demo-hotspot.html
```

From another working directory use absolute paths to the same provisioned Python and script; input and output arguments may be relative to your current directory. Run `--help` for options. There is no default report, output or discovery. Exactly one of `--input` and `--demo` is required. Choose a new `.html` output in an existing directory. Existing files, hardlinks and dangling output symlinks are refused; no implicit directory creation or overwrite. Input must be a regular UTF-8 JSON object (no final-component symlinks or special files), at most 4 MiB, with bounded nesting/items and at most 512 verdict/status entries each. Invalid JSON, duplicate keys, nonfinite numbers, invalid presentation fields and rendered HTML over 16 MiB are refused. Missing/malformed coverage and individual statuses retain the renderer's existing unknown/withheld behavior. Missing AGENTS prerequisites produce a clear error; no automatic installation or fallback to an unrelated environment. Both HTML and aggregate JSON use complete-file publication on supported POSIX local filesystems. In the selected output parent, the command creates a private staging directory (mode 0700) and an exclusive payload (mode 0600), writes, syncs and closes the payload, then publishes using a non-replacing hard link. Ordinary write/sync/close errors before publication leave the final name absent (unless a separate process creates it); a competing destination is refused and preserved. Cleanup removes only the owned staging payload and directory, never the final name. If cleanup fails, the command warns about the private staging directory; a completed publication is not rolled back. A cooperative interrupt returns 130; inspect the destination before retrying because an interrupt at or after publication can leave a complete file. Verified on Linux/WSL2 ext4; requires a trusted local POSIX directory and filesystem with atomic non-replacing hard-link semantics. Non-POSIX platforms or unsupported link operations are refused, without a direct-write fallback. Abrupt termination may leave private staging material; no power-loss, directory durability, network filesystem, hostile parent-directory or abrupt-kill cleanup guarantee. Do not remove unrelated files or assume that a pre-existing destination belongs to the command.

Open the resulting HTML locally; try **Checks** and **Handoff** in the fabricated demo. The saved JSON is unchanged; source fields and referenced paths are not loaded, execution is not performed or authenticated, and the full HTML may still contain sensitive metadata. Only the limited handoff text is restricted in content. Existing HTML is not regenerated automatically. See the [command and fabricated acceptance record](docs/plan/system-modernization/evidence/2026-12-04_offline_report_render_command/WORKING_RECORD.md).

### Compare two recorded coverage snapshots offline

Use the same report-render command with explicit **new** and **old** JSON paths. Try the shipped, clearly fabricated metadata (no target or executed checks):

```bash
agents/.venv/bin/python -I -B agents/scripts/render_report.py \
  --input agents/tests/fixtures/report_comparison/fabricated-new.json \
  --compare-old agents/tests/fixtures/report_comparison/fabricated-old.json \
  --output /tmp/sentinel-fabricated-comparison.html
```

Choose a new output file in an existing directory. The same absolute script/interpreter paths work outside the repository. No input is selected automatically; the existing single-report and `--demo` modes remain unchanged, and comparison requires `--input` rather than `--demo`. Both inputs use the same local JSON and size/shape guards; identical physical input files and duplicate JSON object keys are refused. No output overwrite, input modification or referenced source read.

Open the HTML and use **Compare** to reach the comparison overview; Tab/Enter through **Changed**, **Unchanged**, **Old only**, **New only** and **Comparison withheld** group links, then return to the comparison or new report overview. All rows remain readable with JavaScript disabled. The two sides retain their recorded states and coverage labels. Old/new-only means the row is absent from the other supplied status map, not that a check was skipped or removed from the actual execution plan. An unavailable map is unknown, not an empty observed map.

A counted pair requires the same exact check key, explicit canonical schema v1, valid canonical state/provenance, matching recorded dependency and input digest and a unique identity in both snapshots. Ambiguous aliases (even malformed aliases with the same dependency/digest), missing scope, mismatched identities, unknowns, mock records and explicit recorded context disagreements are withheld. Known conflicting address, assessment policy/static profile, or ML model hash veto a pair; equality of these fields alone never establishes scope. This is a **recorded dependency input-scope comparison**, not authentication or proof of identical tool versions, environment, full analysis scope or evidence eligibility. Legacy rows remain visible but are not paired by names or phase prose. Counts are changed/unchanged recorded states among comparable pairs only; presence and withheld counts are separate. If no comparable pairs exist, transition counts are withheld. The existing report and limited handoff still describe the new snapshot alone, not a merged comparison. No findings, scores, security assurance, gate decision or authorization to share. See the [fabricated comparison and acceptance record](docs/plan/system-modernization/evidence/2026-12-04_offline_coverage_comparison/WORKING_RECORD.md).

### Consume comparison aggregates without HTML

For a local machine-readable handoff, select the same two snapshots but request a new JSON file instead of HTML:

```bash
agents/.venv/bin/python -I -B agents/scripts/render_report.py \
  --input agents/tests/fixtures/report_comparison/fabricated-new.json \
  --compare-old agents/tests/fixtures/report_comparison/fabricated-old.json \
  --aggregate-json /tmp/sentinel-fabricated-aggregate.json
```

`--aggregate-json`, `--coverage-summary` and `--output` are mutually exclusive. Both snapshot paths are required, not `--demo`; select a new .json file in an existing directory. All existing input bounds, distinct-file and no-clobber checks apply. No HTML, sidecar or additional file is generated. The output has exactly four top-level fields: `schema_version` (string "1"), `comparison_state`, `scope_limitation` (fixed text) and `counts`. The five count keys are `changed`, `unchanged`, `old_only`, `new_only` and `withheld`. Integer counts are nonnegative, with a combined maximum of 1024 (two 512-entry maps). No raw report content or identifiers enter the aggregate.

- `COMPARABLE`: at least one admitted pair, all five counts established; not a claim that every row is comparable.
- `NOT_COMPARABLE`: both maps available but no admitted pair; changed/unchanged are JSON null, and old-only/new-only/withheld counts are established (including real zeroes).
- `UNAVAILABLE`: one or both maps absent or malformed; all five counts are null. The HTML can still show available-side rows as withheld, but the aggregate does not certify their count as a complete two-snapshot population.

The following standard-library consumer requires only the selected aggregate file, not the input snapshots or HTML:

```bash
python3 -I -B - /tmp/sentinel-fabricated-aggregate.json <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as source:
    result = json.load(source)
if result["schema_version"] != "1":
    raise SystemExit("Unsupported comparison aggregate version")
print(result["comparison_state"])
for key in ("changed", "unchanged", "old_only", "new_only", "withheld"):
    value = result["counts"][key]
    print(f"{key}: {value if value is not None else 'not established'}")
PY
```

For the shipped fabricated pair this prints COMPARABLE and counts 2, 1, 1, 1, 7. These are counts of recorded-state pairs/presence/withholding only. The aggregate does not authenticate execution or establish full-scope comparability; aggregate counts may themselves be sensitive. No automatic transfer or permission to share. See the [structured aggregate acceptance record](docs/plan/system-modernization/evidence/2026-12-04_coverage_comparison_aggregate/WORKING_RECORD.md).

### Read a standalone coverage-only comparison summary

For a reviewer-facing document without the detailed report or machine-readable JSON, explicitly request the coverage-only HTML destination. Use the same lightweight interpreter and two selected snapshots:

```bash
"$REVIEWER_ENV/bin/python" -I -B "$SENTINEL_ROOT/agents/scripts/render_report.py" \
  --input "$SENTINEL_ROOT/agents/tests/fixtures/report_comparison/fabricated-new.json" \
  --compare-old "$SENTINEL_ROOT/agents/tests/fixtures/report_comparison/fabricated-old.json" \
  --coverage-summary /tmp/sentinel-reviewer-summary.html
```

Alternatively use the already provisioned AGENTS interpreter and the same script. Choose a new .html file in an existing local directory. Both distinct snapshot files are required; single-snapshot and demo-only modes are not accepted for this output. No sidecar or full report is generated. The same validated inputs, canonical aggregate and complete non-replacing writer apply; the existing outputs are unchanged.

Open the new HTML locally. It contains aggregate schema version 1, the allowlisted comparison state, five neutral count rows and fixed scope explanations. JSON null is displayed as **Not established**, not zero. Unknown individual states are withheld by the canonical comparison model; unavailable maps leave all counts not established, whereas available maps with no comparable pair can establish presence/withheld counts. The summary contains no report names, keys, paths, digests, raw status text, source, detailed findings, report metadata payload, links or scripts; styles are local and fixed. No browser networking or JavaScript is needed. This is not a findings report, assurance assessment or sharing approval; aggregate counts may themselves be sensitive. See the [standalone summary acceptance record](docs/plan/system-modernization/evidence/2026-12-04_offline_coverage_summary/WORKING_RECORD.md).

### Receive a restricted comparison aggregate without AGENTS dependencies

A recipient needs only the deliberately supplied aggregate JSON and the current Sentinel command source in an intact checkout, not the original snapshots, analysis environment or lightweight reviewer wheelhouse. Use a trusted Python 3.12 interpreter with the standard library, selected local files and the existing supported local POSIX publication boundary. No setup preflight or package installation is necessary for this recipient-only route.

From any working directory, validate one explicitly chosen received aggregate (no output file by default):

```bash
python3.12 -I -S -B "$SENTINEL_ROOT/agents/scripts/render_report.py" \
  --receive-aggregate /path/to/received.json
```

To inspect the same restricted summary as the sender, explicitly select a new HTML destination:

```bash
python3.12 -I -S -B "$SENTINEL_ROOT/agents/scripts/render_report.py" \
  --receive-aggregate /path/to/received.json \
  --output /tmp/sentinel-received-summary.html
```

The first script argument selects the recipient route; it takes exactly one input artifact (regular UTF-8 JSON, at most 4 KiB). It rejects duplicate keys, invalid JSON, nonfinite numbers, detailed reports, unexpected fields, unsupported versions, inconsistent availability and invalid counts using the existing bounded loader and canonical restricted aggregate presenter. No input content is echoed on refusal. Exit 2 means refusal; exit 0 means the schema was accepted and any explicitly requested output was produced. Recipient syntax errors use a fixed refusal without echoing explicitly supplied arguments. No input paths from data are followed. No original snapshot is needed or sought. No additional report or JSON file is created. Existing output collision, exclusive complete-file publication and interruption limitations apply; no replacement of input or existing output.

Use -I -S -B before the script path to avoid site-package startup, package imports through site initialization and bytecode writes. The recipient route imports only standard-library and owned comparison/presenter code, not the execution-status parser or detailed renderer. This is a trusted-interpreter/local-directory workflow, not an isolation sandbox. Open the generated summary locally; the existing static, script-free view works without network or JS. It is not a findings report, assurance assessment, authenticity check or sharing approval. Counts may themselves be sensitive. Schema acceptance cannot establish that the received counts were generated by Sentinel or derived from particular reports. No automatic transfer or authentication is performed.

The [two-party acceptance record](docs/plan/system-modernization/evidence/2026-12-04_offline_aggregate_recipient/WORKING_RECORD.md) records sender generation, manual handoff of aggregate bytes only, dependency-free recipient validation and byte-identical summary publication, plus refusal/no-leak controls.

#### Read the received aggregate in a terminal (including qualified native Windows)

For recipients who do not need a file, explicitly select the terminal view. It uses the same closed aggregate validation, fixed labels, state explanations, scope note and disclaimer as the restricted HTML, with null counts displayed as Not established. No report metadata or paths are echoed, no file is created, and no third-party packages are needed.

On Linux:

```bash
python3.12 -I -S -B "$SENTINEL_ROOT/agents/scripts/render_report.py" \
  --receive-aggregate /path/to/received.json --terminal
```

On native Windows PowerShell, with a working existing Python launcher and selected trusted local checkout and input:

```powershell
py.exe -3.13 -I -S -B "$env:SENTINEL_ROOT\agents\scripts\render_report.py" `
  --receive-aggregate .\received.json --terminal
```

Set SENTINEL_ROOT to the local checkout location first, and run from the selected input directory. Native Windows 32-bit CPython 3.13.0 and 3.14.3 were verified in disposable local directories on Windows NT 10.0.26300.0; the registered 3.12 interpreter did not initialize its standard library and was not repaired. Linux CPython 3.12.3 was also verified. These are historical native terminal checks, not a claim that every Python installation/platform works. Use a trusted interpreter and stable local directories; -I -S -B prevents site initialization and bytecode writing, not arbitrary OS access. Native verification used a Python audit hook to deny socket events and writes, not OS-level network isolation.

The terminal option is mutually exclusive with --output. Validation-only remains the default. Explicit single or paired aggregate HTML publication also supports native Windows in an existing trusted local fixed-drive scratch directory outside the checkout, with no linked path components. It stages complete bytes and uses no-replace rename; the raw-report writer remains POSIX-scoped. No replacing or direct-write fallback is provided. Do not treat shell redirection as a supported no-replace publication path. The recipient view is not proof of authenticity, findings, assurance or permission to share. See the [portable terminal acceptance record](docs/plan/system-modernization/evidence/2026-12-04_portable_aggregate_terminal/WORKING_RECORD.md).

## 14. Current reproducibility limitations

The repository intentionally documents rather than hides the remaining gaps:

- heavy R4 physical DATA is not publicly reconstructed by a one-command fresh-clone path;
- Run12/proving/runtime artifacts may be local or historical;
- repository history is relatively large; partial clone is the preferred non-destructive mitigation;
- there is no supported universal monorepo environment;
- full repaired training remains unauthorized;
- no production signer/broadcaster is claimed;
- a reviewed historical provider-RPC credential-shaped endpoint remains reachable in immutable Git history; current tracked source is clean, but external revocation/rotation status must be confirmed separately before portfolio release.

The previous DATA dependency-lock gap is closed: `data_module/poetry.lock` is committed and enforced by read-only pinned-Poetry CI. These remaining constraints are not reasons to weaken evidence boundaries.
