# SENTINEL

**Evidence-aware smart-contract security research and engineering.**

SENTINEL explores how an automated smart-contract audit system can combine machine learning, multi-tool agentic analysis, verifiable inference, and on-chain provenance **without collapsing uncertainty or overstating what the evidence proves**.

The repository is a long-running engineering and research project spanning Solidity DATA pipelines, graph/code ML, LangGraph orchestration, MCP services, ZKML, and upgradeable smart contracts. It is under active development and is **not presented as a production-ready security product**.

## Project eras and contribution boundary

SENTINEL has two important development eras.

The **original project** was Ali's long-running AI-assisted learning/building work across Python, data preparation, repeated ML training, Linux, graph/agent experiments, and dataset/model-quality diagnosis.

The later **R4 continuation** is substantially AI-led research under Ali's direction. It should not be interpreted as independent ownership of the current ML/data pipeline, LangGraph, ZKML, blockchain, or full-system implementation. Repository capability, Ali's original hands-on experience, and later AI-led research are intentionally kept separate.

The portfolio therefore distinguishes what the repository demonstrates from what it claims about individual implementation authorship. The later R4 work is valuable as evidence of research direction, technical decision-making, evidence review, and AI-assisted engineering practice, not as a claim that Ali manually implemented or independently mastered every current subsystem.

## Why this project exists

A vulnerability classifier is only one part of a trustworthy audit system. Real systems also have to answer harder questions:

- Where did the training/evaluation evidence come from?
- Is an unknown label really a negative example?
- Did equivalent or related contracts leak across dataset roles?
- What happens when an analyzer or external tool did not run?
- Which part of an AI result can a cryptographic proof actually establish?
- Which component is allowed to sign or broadcast an on-chain action?
- Can later reviewers reproduce the exact artifact and decision that a claim came from?

SENTINEL is built around those boundaries rather than hiding them behind a single confidence score.

## What SENTINEL contains

| Area | What is implemented |
|---|---|
| **DATA / evidence** | Solidity ingestion, preprocessing, graph/token representations, versioned evidence semantics, leakage-safe grouping/roles, DVC-backed historical lifecycle, and the current R4 repair path |
| **Machine learning** | A four-eye graph/code teacher architecture, historical Run12 inference, interpretation/evaluation utilities, and Phase-8-compatible repaired-training mechanics |
| **Agentic analysis** | A 14-node LangGraph pipeline combining ML, RAG, static/graph/formal evidence, explicit degraded states, and five MCP services |
| **ZKML** | Distillation of the 128-value teacher fusion representation into a compact 128→64→32→10 proxy plus retained EZKL proof artifacts |
| **Smart contracts** | `SentinelToken`, an EZKL verifier boundary, and an upgradeable `AuditRegistry` with historical V1/V2 compatibility and the current V3 context-attested protocol |
| **Engineering governance** | Versioned ADRs, evidence manifests, physical-lineage binding, fail-closed gates, reproducibility records, and explicit claim/authorization boundaries |

## Architecture at a glance

SENTINEL has separate runtime, DATA/ML-repair, and proof/protocol tracks. They are related, but they are **not one currently connected end-to-end production pipeline**.

```mermaid
flowchart LR
    subgraph RUNTIME["Current off-chain runtime"]
        C["Client"] --> G["Gateway :8000"]
        G --> A["14-node LangGraph"]
        A --> M["ML API :8001\nRun12 historical runtime"]
        A --> T["RAG / static / graph / formal tools"]
        A --> R["Off-chain audit report"]
    end

    subgraph REPAIR["Current R4 DATA/ML repair"]
        S["Solidity / source evidence"] --> D["accepted repaired DATA + logical V3 +\nD-011 V10 V2.6 physical representation"]
        D --> N["D-013 guarded-token successor\nphysically accepted; training still gated"]
        N --> RM["later repaired teacher\nonly if explicitly authorized"]
    end

    subgraph TRUST["Proof / protocol trust path"]
        M --> F["fusion[128]"]
        F --> Z["128→64→32→10 proxy\nEZKL proof boundary"]
        Z --> P["V3 request +\nEIP-712 policy attestation"]
        P --> AR["AuditRegistry V3"]
        RO["Audit MCP :8012\nread-only"] --> AR
    end

    RM -. "future selected-teacher replacement; not current runtime" .-> F
```

Three boundaries are intentionally separate:

1. **Analysis runtime:** gateway + LangGraph currently use the historical Run12 ML service and produce an off-chain report. The accepted R4 V10 physical lineage has not replaced Run12 in live inference.
2. **Proof boundary:** the retained EZKL proof establishes the compact proxy computation only; it does not prove Solidity analysis, teacher execution, LangGraph routing, or the final audit verdict.
3. **Submission authority:** V3 binds audit context/provenance with a separate EIP-712 policy attestation. A production signer/broadcaster is not part of the current analysis service.

The handbook’s [Current architecture](docs/handbook/01_architecture.md) owns the four canonical technical views: whole-system ownership, normal audit request flow, DATA/ML lifecycle, and proof/attestation/on-chain trust path. See also [Runtime flows](docs/handbook/02_runtime_flows.md) and [Security and trust](docs/handbook/12_security_and_trust.md).

## Offline reviewer kit

For a browser-only first look, save the [offline coverage walkthrough HTML](docs/reviewer-first-look.html) (use the raw/download file option on GitHub) and open it locally. Three clearly fabricated examples explain comparable, unavailable and not-comparable recorded coverage; no Python, install or network is needed after obtaining the file.

For independent review, download the [offline interpretation exercise](docs/reviewer-independent-exercise.html) and open it locally. Inspect three shipped fabricated summary pairs, write or copy your own notes, then reveal the existing authored explanations. No submission, score, Python or network is needed.

For Persian-language reviewers: [نسخهٔ فارسی مرور اولیهٔ آفلاین](docs/reviewer-first-look.fa.html) — همان سه مثال ساختگی با راهنمای فارسی.

For a first review without datasets, Git history or installed project dependencies, use the [first-read reviewer kit](docs/REVIEWER_KIT.md). Download the fixed ZIP, verify its published hashes and replay the existing benign evidence. The kit is not a live audit or independent review.

## Try the fresh-clone showcase

The fastest reproducible project demonstration needs only Python and the committed repository:

```bash
python3 tools/showcase_sentinel.py
```

It checks selected static graph declarations, audit-MCP declared read-only surface, retained ZKML proxy/settings, and recorded R4 authority from source/config and committed evidence. It does not execute those runtime components. Capabilities that are not actually exercised—such as live ML inference, external analyzers, proof generation, or V3 signing/broadcast—are reported as `NOT_RUN` instead of being treated as clean.

See [SHOWCASE.md](SHOWCASE.md) for expected output, the exact claim boundary, JSON mode, and the optional deeper LangGraph smoke.

For a reproducible offline engineering review, follow the [reviewer walkthrough](docs/REVIEWER_WALKTHROUGH.md) and run `python3 tools/reviewer_walkthrough.py`. It demonstrates provenance, fabricated label-policy controls, accepted retained evidence, inconclusive identity and tamper rejection without new campaigns or training.

## Selected engineering highlights

### 1. [Unknown is not negative](docs/case-studies/01_unknown_is_not_negative.md)

A major DATA/ML correction was recognizing that many historical binary `0` cells represented **unknown, unsupported, absent, or dropped evidence**, not trustworthy negatives. The repaired semantic layer therefore carries nullable targets, evidence strength, loss/metric eligibility, and explicit dataset roles instead of manufacturing negative labels.

### 2. [Leakage grouping was treated as an evidence problem](docs/case-studies/02_leakage_grouping_was_an_evidence_problem.md)

A previous grouping approach allowed common Ethereum address literals to connect unrelated contracts into a 10,327-contract component. R4 replaced that authority with defensible artifact/code/family identity rules. The accepted logical V3 population contains **22,394 groups**, maximum group size **7**, and zero address-authority edges.

### 3. [Representation defects were fixed before retraining](docs/case-studies/03_version_the_representation_instead_of_patching_history.md)

Full-population investigation showed that historical graph schema v9 did not reliably represent important call semantics. Rather than train on a known-bad representation or weaken the checks, SENTINEL moved to a versioned V10 lineage and independently reconciled every observed structural drift before physical acceptance. The separate [structural-drift case](docs/case-studies/04_fail_closed_on_unexplained_structural_drift.md) explains the fail-closed acceptance process.

### 4. [Tool silence is not a clean result](docs/case-studies/06_tool_silence_is_not_a_clean_result.md)

The AGENTS layer distinguishes `tool did not run`, `tool failed/degraded`, and `tool ran with zero findings`. This prevents unavailable evidence from silently becoming a benign security conclusion.

### 5. [ZK proof scope is deliberately narrow](docs/case-studies/07_a_valid_proof_does_not_prove_the_whole_audit.md)

The retained proof verifies only the compact proxy computation. V3 provenance/context authentication is a separate mechanism. The project explicitly refuses the stronger—but unsupported—claim that the circuit proves the source audit or final agent verdict.

The curated [engineering case studies](docs/case-studies/README.md) explain seven selected decisions using a consistent evidence-first format, including the separate [guarded-selector promotion case](docs/case-studies/05_promote_a_selector_without_rewriting_the_accepted_lineage.md). The complete evidence trail remains in the [R4 control plane](docs/plan/ml-R4/00_MASTER_PLAN.md) and [current status ledger](docs/handbook/16_current_status.md).

## Current project status

SENTINEL is active research/engineering work. The concise current boundary is:

| Surface | Current state |
|---|---|
| Historical R4 gates | **G0–G7 PASSED and immutable** |
| Phase 8 / G8 | **IN PROGRESS / open** |
| Current accepted physical representation | exact **V10 V2.6** lineage under R4-D-011 |
| Guarded token selector | R4-D-012 defines `target_aware_guarded_v1`; R4-D-013 accepts the exact full guarded-token physical successor. This still does not authorize full training |
| ML runtime | **Run12** remains the historical operational baseline; no repaired R4 teacher has been trained/promoted |
| Confirmed negatives | **0**; candidate review work remains evidence-gated |
| Threshold/calibration/untouched acceptance | currently unsupported/empty for the repaired path |
| Full repaired training | **not authorized** |
| AGENTS chain behavior | default gateway path is off-chain; live audit MCP is **read-only** |
| ZKML assurance | retained proxy-only proof; current bundle still records `check_mode="UNSAFE"` as a production-assurance limitation |
| V3 transaction authority | protocol exists; no production signer/broadcaster is claimed |
| License | **MIT for original project code/docs; third-party/generated/data/model/proof material remains subject to its own rights and notices** |

For exact counts, digests and candidate-review state, use [Current status and gap ledger](docs/handbook/16_current_status.md) as the canonical explanatory status surface, not as independent execution authorization. Governing domain decisions and exact evidence retain their authority. For S4 modernization stage state and sequencing, start with [S4 current status](docs/plan/system-modernization/CURRENT_STATUS.md) and its governing navigation.

## Explore the project

| If you have… | Start here |
|---|---|
| **2 minutes** | this README → [Current status](docs/handbook/16_current_status.md) |
| **5 minutes + Python** | [Fresh-clone showcase](SHOWCASE.md) → `python3 tools/showcase_sentinel.py` |
| **10 minutes** | [Architecture](docs/handbook/01_architecture.md) → [Runtime flows](docs/handbook/02_runtime_flows.md) → [Security/trust](docs/handbook/12_security_and_trust.md) |
| **An engineering-decision review** | [Engineering case studies](docs/case-studies/README.md) |
| **A development task** | [DEVELOPMENT.md](DEVELOPMENT.md) → target module README |
| **A CI / evidence-gate review** | [VALIDATION.md](VALIDATION.md) |
| **S4 maintenance or ownership** | [S4 current status](docs/plan/system-modernization/CURRENT_STATUS.md) → [master program](docs/plan/system-modernization/00_MASTER_PROGRAM.md) → [execution roadmap](docs/plan/system-modernization/05_EXECUTION_ROADMAP.md) → [bounded lifecycle policy](docs/plan/system-modernization/06_REPOSITORY_LIFECYCLE_POLICY.md) |
| **A DATA/ML review** | [DATA pipeline](docs/handbook/03_data_pipeline.md) → [DATA artifacts / ML seam](docs/handbook/04_data_artifacts.md) → [R4 control plane](docs/plan/ml-R4/00_MASTER_PLAN.md) |
| **A deep technical audit** | source/tests → current R4 machine-readable evidence/ADRs → handbook → historical records |

## Repository map

| Path | Responsibility |
|---|---|
| [`data_module/`](data_module/) | ingestion, preprocessing, representations, historical lifecycle, DATA vNext/R4 |
| [`ml/`](ml/) | four-eye teacher, historical Run12 runtime, repaired-training mechanics, evaluation/interpretation |
| [`agents/`](agents/) | LangGraph orchestration, RAG/evidence, gateway, five MCP services, security and feedback boundaries |
| [`zkml/`](zkml/) | proxy distillation, ONNX/EZKL proof lifecycle, retained proof artifacts |
| [`contracts/`](contracts/) | staking token, verifier, UUPS AuditRegistry V1/V2/V3 protocol |
| [`docs/handbook/`](docs/handbook/) | canonical current explanatory documentation |
| [`docs/case-studies/`](docs/case-studies/) | curated evidence-backed engineering decisions for external technical review |
| [`docs/plan/ml-R4/`](docs/plan/ml-R4/) | active DATA/ML evidence, policies, manifests, gates, ADRs and decision history |

## Technology stack

**AI / ML:** Python, PyTorch, PyTorch Geometric, Transformers / GraphCodeBERT, NumPy, scikit-learn

**Agentic / services:** LangGraph, MCP, FastAPI, Pydantic, SQLite, RAG tooling

**Smart-contract analysis:** Solidity, Slither and graph/representation tooling

**ZK / blockchain:** EZKL, ONNX, Solidity, Foundry, OpenZeppelin/UUPS, EIP-712

**Data / engineering:** DVC, Poetry, pytest, GitHub Actions, structured JSON/YAML/CSV evidence artifacts

## Development and validation

SENTINEL is a **multi-environment monorepo**. There is intentionally no fake universal `poetry install` path across ML, DATA, AGENTS, ZKML, and Contracts.

For a lighter history-preserving clone:

```bash
git clone --filter=blob:none https://github.com/motafegh/sentinel-.git
cd sentinel-
```

Then start with the environment contract:

```text
DEVELOPMENT.md
```

A dependency-light documentation/invariant check is:

```bash
export TMPDIR=/tmp TMP=/tmp TEMP=/tmp
python3 docs/handbook/tools/verify_handbook.py static
python3 docs/handbook/tools/verify_current_r4.py
python3 docs/handbook/tools/verify_handbook.py inventory
python3 -m unittest discover -s docs/handbook/tools/tests -p 'test_*.py'
```

Module-specific setup/test commands, local artifact requirements, GPU/analyzer prerequisites, DVC boundaries, and full-runtime instructions are documented in [DEVELOPMENT.md](DEVELOPMENT.md). The meaning and limits of current CI/checks are summarized in [VALIDATION.md](VALIDATION.md), and full operational ordering lives in [Operations](docs/handbook/14_operations.md).

Large historical DATA, teacher, RAG, runtime, or proving artifacts are **not** claimed to be available from every fresh clone.

## Engineering approach

SENTINEL is developed with extensive AI assistance, but the contribution model differs by project era. The original project included substantial hands-on learning/building by Ali with AI assistance. The later R4 continuation is substantially AI-led research under Ali's direction.

AI assistants are used for implementation, investigation, review, documentation, and evidence synthesis. The repository therefore treats transparent provenance, defensible decisions, validation, and an honest statement of limitations as more important than implying that one person manually authored or independently mastered every subsystem.

## Documentation authority

For current behavior and claims, use this order:

1. executable source/config/tests;
2. committed machine-readable R4 governance/evidence under `docs/plan/ml-R4/`;
3. canonical handbook under `docs/handbook/`;
4. ADRs/decision/register records;
5. supplementary or historical documents.

Historical plans, reports, learning artifacts, and case studies are intentionally retained for auditability/explanation but do not override current authority. The order above distinguishes implemented behavior from governing semantics: a source/decision conflict must be resolved by the appropriate owner, not silently by choosing the higher-listed document. For S4, the master governs mandate and gates, current status records bounded stage dispositions, and the roadmap guides sequencing; none substitutes for exact run evidence. Route setup guidance to the affected module maintainer via [DEVELOPMENT.md](DEVELOPMENT.md), validation claims to the owning validation maintainer via [VALIDATION.md](VALIDATION.md), and benign retention decisions to the roles in the [lifecycle policy](docs/plan/system-modernization/06_REPOSITORY_LIFECYCLE_POLICY.md). These are routing roles, not confirmed individual assignments; unresolved cross-program conflicts go to the project owner.

## Security

Do not commit `.env` values, private keys, mnemonics, RPC/API credentials, or private artifact endpoints. For a suspected vulnerability or accidental credential exposure, follow [SECURITY.md](SECURITY.md) rather than posting sensitive details in a public issue.

P5 also established a reachable-history secret-scan baseline. The current tracked tree is clean under that bounded scanner; a reviewed historical provider-RPC credential-shaped finding remains documented without reproducing the credential value. See [VALIDATION.md](VALIDATION.md) for its exact scope and release prerequisite.

## License

Sentinel's original project code and documentation are available under the [MIT License](LICENSE). Third-party dependencies, generated material, datasets, model/proof artifacts, and other externally sourced research evidence are **not automatically relicensed** by the root MIT license; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the scope and attribution boundary.
