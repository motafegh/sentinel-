# S4 current execution status

Initial status reconciliation: 2026-11-30. Latest bounded S4-08 documentation update: 2026-12-04; this does not refresh other stage evidence.

Program: ACTIVE; governing documents established; S4-00 complete with limitations; S4-G00 PASS_WITH_LIMITATIONS.

Reconnaissance source baseline: 61854a32a2badbcd84b98cef3f3976f070b1341e. The program-establishment commit is 2c4dd3cee0a1313d1f23d87fdb17e682340cacd6; later evidence must record its own exact source SHA.

## Governing navigation

- [Master program](00_MASTER_PROGRAM.md)
- [Audit protocol](01_AUDIT_PROTOCOL.md)
- [Execution roadmap and priorities](05_EXECUTION_ROADMAP.md)
- [Bounded benign lifecycle and retention policy](06_REPOSITORY_LIFECYCLE_POLICY.md)

This page records bounded S4 dispositions and routes to their evidence. It does not replace the master mandate, roadmap sequencing, domain authorities or exact tested revisions in receipts. Route S4 status/sequence discrepancies to the S4 program maintainer, validation-identity gaps to the owning validation maintainer, and unresolved cross-program conflicts to the project owner; role labels do not establish individual acceptance.
- [Technical completion](../system-finalization/technical-completion/00_MASTER_TECHNICAL_COMPLETION_ROADMAP.md)
- [R4 status](../ml-R4/PLAN_STATUS_MATRIX.md)

## Stage state

| Stage | State |
|---|---|
| S4-00 Baseline | COMPLETE / G00 PASS_WITH_LIMITATIONS |
| S4-01 Architecture/usefulness | IN_PROGRESS (001/002/003A complete; 003B deterministic slice complete, comparisons pending) |
| S4-02 Dependencies/CI | IN_PROGRESS (001–005 complete with limitations; G02 open) |
| S4-03 DATA | IN_PROGRESS; L0A/L0B/L1A/L1B and L3B0C packet preparation complete; L-G0 PASS_WITH_LIMITATIONS; independent reviews and L-G1 open |
| S4-04 ML/inference | NOT_STARTED |
| S4-05 AGENTS/LLM/RAG | NOT_STARTED |
| S4-06 ZKML/contracts | NOT_STARTED |
| S4-07 Security/reliability | NOT_STARTED |
| S4-08 Maintainability/governance | IN_PROGRESS — four bounded maintenance slices; acceptance-readiness assessed, S4-G08 NOT_ESTABLISHED / OPEN |
| S4-09 Experiments/decisions | NOT_STARTED |
| S4-10 Implementation | NOT_STARTED |
| S4-11 Integrated acceptance | NOT_STARTED |

G00 passed with limitations. F-0004 CLOSED on exact remote CI; F-0011/F-0012/F-0013 have bounded regression coverage; dedicated AGENTS research CI passed on prior exact commits (not integrated live acceptance). S4-D-0001 product direction accepted; no model/toolchain promotion. Existing historical domain gates retain their own authority.

## Completed slice: S4-00-001

Inspected source: 2c4dd3cee0a1313d1f23d87fdb17e682340cacd6 (local and remote main matched). Evidence is published in the commit containing this updated record.

- [Baseline inventory](02_BASELINE_INVENTORY.md) and [findings register](03_FINDINGS_REGISTER.md); five evidence records E-0001 through E-0005.
- Five core roots: 292 source files, 64,738 physical lines; 189 test-source files. Inventory, not exhaustive audit.
- Root/AGENTS Poetry checks failed; DATA/ML passed lock checks. DATA 69 and AGENTS 10 common installed/locked version mismatches; ML zero common differences, not full environment equivalence.
- D-011/D-013 roots and selected runtime/proof artifacts present; physical integrity/live operation not reverified.
- Six of seven local dependency-light checks passed; exact historical G4 replay failed at line 75. GitHub three triggered workflows at the inspected SHA passed; G4 not triggered there.
- D2 86 raw rows, 84 unique queued UNVERIFIED, two duplicate tombstones retained. No historical closures asserted.

## Completed slice: S4-00-002

Source: 5d8dd776ad647c0c32778653342f84ab5b5d27df. [Evidence and gate decision](evidence/2026-11-26_s4_00_002/WORKING_RECORD.md). G4 typo traced to b7deb49f6; one-character correction, exact local and remote gate pass (run 45836727069); all seven prior workflows green. Five bounded module test slices pass 153 tests; AGENTS initial harness collection failure retained. Full test suites, clean installs, live tools, physical rehash and proof generation remain NOT_RUN/unestablished. Local Foundry library lock conformance unverified. G00 PASS_WITH_LIMITATIONS permits S4-01 and S4-02 research, not product or domain promotion.

## Completed slice: S4-01-001

Inspected 9eaaae171c09650f6cca6eae3f4b56c7965cf050. [Architecture and scope](module-audits/S4-01_ARCHITECTURE_AND_SCOPE.md), [evidence](evidence/2026-11-26_s4_01_001/WORKING_RECORD.md). S4-D-0001: evidence-first off-chain investigation as primary product, DATA/ML and optional trust tracks separately governed. User delegated design/direction and engineering authority; no bypass of evidence/safety/launch gates. Reproduced and repaired F-0011 per-job LLM disable and F-0012 screen eligibility/actual routing trace. Final selected runs 28 + 46 + 47 passed (overlap); initial failures preserved. F-0013 no-evidence SAFE exposed and confirmed; F-0014 ZK claim mismatch confirmed; F-0015 durable recovery candidate. G01 remains IN_PROGRESS; no empirical product usefulness established.

## Completed slice: S4-01-002

Inspected 154896459942c772b267e2de4e11670a1d812819. [Evidence and decision](evidence/2026-11-26_s4_01_002/WORKING_RECORD.md). S4-D-0002 evidence-adequacy-v1 projects report verdicts separately from raw fusion, abstains for insufficient evidence, preserves target signals, prevents RAG-only promotion, explicitly scopes no findings; no safety assurance. Legacy evaluation rejects new report policy until coverage-aware metrics exist. 135 selected test executions pass; prior commit three workflows green. F-0013 VALIDATING; narrow F-0014 wording corrected, broader sweep pending. No physical artifact, scientific label or training change.

[S4-03-L Solidity source and label recovery](module-audits/S4-03_LABEL_RECOVERY_PROGRAM.md) approved for planning/bounded evidence research. L0 independently ready: recover exact current class/source/outcome/group/role counts, source provenance and review queue gaps. Committed logical V3 seed: 225,400 cells, 932 effective loss, 143 outcome metric, zero confirmed negatives. Do not infer physical revalidation or admit labels from counts. R4 authority and independent GAP-007 remain intact.

## Completed slices: S4-01-003A and S4-03-L0A

Inspected ee9a2e0202bb0a729c60a05906b71bd3195e67b6. [Evidence](evidence/2026-11-26_s4_01_003/WORKING_RECORD.md). Actual V3 label and target rows read-only reconciled (seven hashes, 225,400 cells, no checked projection mismatches or cross-role groups). 474 confirmed positive and 606 weak target cells; zero negatives. GasException/UnusedReturn no positive targets, DoS six; TOD 633 of 932 effective loss. L0A complete, L-G0 remains open pending native source provenance. Actual Slither timestamp detector on three synthetic inputs: positive observation, completed zero finding, failed compilation. All 15 preregistered checks pass; current report WATCH/INCONCLUSIVE/INCONCLUSIVE, unrelated synthetic context not promoted. Raw legacy fusion comparator CONFIRMED on all with synthetic context. No actual ML/RAG/LLM/full graph comparison, no security label truth, no empirical user utility. Prior exact SHA three workflows green.

## Completed slice: S4-03-L0B

Inspected ca7e47c6ce7a1aeaf49f9ee5689e0862bf0dbf06. [Native provenance evidence](evidence/2026-11-26_s4_03_l0b/WORKING_RECORD.md). 22,823 raw bytes/size manifest checks, 22,540 normalized source identities, 22,801 source records and all 58,056 native claims reconcile. DIVE 22 omitted paths match historical compile-failure count; per-path linkage not revalidated. Original CSV, SmartBugs 207 annotations and SolidiFI 350 injection logs available; exact local pins/license notices captured. DIVE portable origin/license unresolved; per-contract rights, annotation semantics and fresh compilation unestablished. L-G0 PASS_WITH_LIMITATIONS for local recovery research, not scientific acceptance. User's DATA quality priority advanced; no new labels or protected data changes. Prior exact SHA CI 2/2 green.

## Completed slice: S4-03-L1A

Inspected 604d882dac7958baed50c3cafb957b5d060ae28e. [Evidence](evidence/2026-11-26_s4_03_l1a/WORKING_RECORD.md). Frozen 16 distinct DIVE groups (all TRAIN_UNLABELED, excluded R4 reserved groups), 8 annotation calibration files. All 57 spans in bounds; partial exact coordinate anchoring. 16/16 live Slither runs complete with six detectors; DoS native 3/4 and UnusedReturn native 1/4 relevant signals, no mapped claim strata 0/4 each. Three DoS spot-checks insufficient for class confirmation; two source-supported UnusedReturn positive candidates, one cross-class post hoc missing native claim. No labels admitted. L1A complete for triage, L-G1 remains open; reservation recorded not enforced in successor. Previous CI 2/2 green.

## Completed slice: S4-03-L1B

Inspected 820bc1457f3260c54c946c704f7695240b19f1d4. [Evidence](evidence/2026-11-27_s4_03_l1b/WORKING_RECORD.md). Complementary direct-return helper fixture pass after retained compilation/API failures, 16/16 parsed, 730 function/modifier inventory entries, 10 direct sites/four contracts. 11 primary reviewed cells (five UnusedReturn positive candidates including two missing native claim, six insufficient); no admission, no complete semantic scope claim, risk unestablished. 11/11 neutral source-only local packets validated with tamper and extra-member rejection. Independent review pending and no DIVE redistribution. Prior exact CI 2/2 success. L1B complete for primary preparation, L-G1 open.

## Completed slice: S4-03-L3A

Inspected 40ee9feb93c54ae303fe5b0f0a64106e503aa7b4. [External source acquisition plan](module-audits/S4-03_L3_EXTERNAL_SOURCE_ACQUISITION.md), [research catalog](evidence/2026-11-27_s4_03_l3a/source_catalog.json). 13 discovery entries compared to current registry and legacy config; new official DIVE locator/dataset license identified, exact archive equivalence unresolved. Gas Gauge, CVE Smart Contracts, FORGE Curated prioritized; Bastet/ScaBench and new EVMbench for project evaluation, Sourcify/DISL for targeted source research only. No download/ingestion, new label or training authorization. Prior CI 2/2 success.

## Completed slice: S4-03-L3B0/B1 preflight

Inspected 099b9d66c8a7edaae5323dcbb09cbe6b48b76a4d. [Evidence](evidence/2026-11-27_s4_03_l3b/WORKING_RECORD.md). DIVE official label ZIP verified, local CSV exact match all 22,330 records; additional six-tool results (26,071 rows) profiled, semantics pending. Gas Gauge 2,000 paths/1,683 distinct blobs; frozen 10 paths, 9 source paths and 10 reports verified, four author aggregate logs verified. Source rights and exact run-source identity unresolved, no staging/compile or class truth. Prior exact CI 2/2 green. Both preflight slices PASS_WITH_LIMITATIONS; no new labels or training.

## Completed slice: S4-03-L3B0A

Inspected 38d15e1b9ce281193eb064f12278cf22b196571c. [Evidence](evidence/2026-11-27_s4_03_l3b0a/WORKING_RECORD.md). DIVE 3,741 repeated IDs with complementary observations and no conflicting nonblank values. First-row published-rule replay contains all published positives, four categories exact; remaining extra positives consistent with heuristic removal, exact validator not rerun. Nine published Time positives lack positive tool observation in either row; 880 native Unchecked Return Values zeros have positive observation. No ground truth inference. All 22,330 original source names/size/CRC32 match official raw ZIP directory fetched by bounded ranges; full archive checksum not verified. PASS_WITH_LIMITATIONS; prior CI 2/2 green.

## Completed slice: S4-03-L3B0B

Inspected d267df59bf92a744a13fc98a094dedb76d29fd7e. [Evidence](evidence/2026-11-27_s4_03_l3b0b/WORKING_RECORD.md). Implemented strict evidence-only DIVE observations module and local Parquet ledger. 26,071 rows, 1,251,408 cells (696,540 missing), 178,640 native-category rows, 22,308 original path links/22,054 normalized artifacts, 22 unmatched IDs retained. All 21 frozen review quotas filled, unique groups, combined reservations 237; overlap guard tested but not integrated in successor. 34 focused tests plus governance passed; prior CI 2/2 green. No label/role changes.

## Completed slice: S4-03-L3B2

Inspected f5c0dcd415ed376c71b28b3c68e9afffd2a7e29f. [Evidence](evidence/2026-11-27_s4_03_l3b2/WORKING_RECORD.md). CVE 2026-08-14 pinned catalog/index/labels/localizations reconciled; 491 catalog records, 437 arithmetic, rare-class coverage limited. Five frozen cases, 19/20 artifacts verified, 4/4 inspected explorer location ranges in bounds; one DIVE raw source overlap, distributed source byte identity differs. Source rights/run linkage and grouping unresolved; no staging, execution, admission. PASS_WITH_LIMITATIONS; prior CI 5/5 green.

## Completed slice: S4-03-L3B3

Inspected ca12b0adff26fee6f096a39099badfccf6b883f2. [Evidence](evidence/2026-11-28_s4_03_l3b3/WORKING_RECORD.md). FORGE pinned complete subtrees 208 associated/115 unmatched finding reports; 10 frozen, 9 verified, 72 findings, 8 upstream repos. Eight mapped files resolved, six verified, three verified files match claimed audit commit, two numeric ranges in bounds, no exact raw/normalized digest match. Project grouping, rights, version and dependency closure unresolved; no source persistence, execution, labels or RAG admission. PASS_WITH_LIMITATIONS; prior CI 2/2 green.

## Completed slice: S4-03-L3B0C primary review

Inspected 908814328cf65105f6b708143ac0a0304189d97c. [Evidence](evidence/2026-11-28_s4_03_l3b0c/WORKING_RECORD.md). All 21 frozen sources parsed; 847 function/modifier entries; targeted non-blind primary review supports eight class candidates (six UnusedReturn, one Timestamp, one scoped DoS), 13 insufficient. Both UnusedReturn no-positive comparison cases support class candidates. No admitted labels, no runtime impact proof, no negatives; independent review packet preparation pending. Accepted claims/targets unchanged. L-G1 open.

## Completed slice: S4-03-L3B0C packet preparation and reservation preflight

[Evidence](evidence/2026-11-28_s4_03_l3b0c_packets/WORKING_RECORD.md). 21/21 local neutral packets verified, four tamper checks rejected; independent review still pending. Prospective reservation preflight projects exact accepted members across changed group IDs; read-only V3 check covers 237 groups/239 members and 932 optimizer contracts, simulated merge rejected. 26 focused tests pass; CI coverage added. No successor builder exists yet, integration required before its publication; accepted V3 unchanged.

## Completed slice: S4-02-001 dependency baseline and ownership

[Evidence](evidence/2026-11-28_s4_02_001/WORKING_RECORD.md). Root/AGENTS lock checks fail; DATA/ML pass; pip check root 23 diagnostics, ML one, AGENTS/DATA pass. Common-name version mismatches root 53, AGENTS 10, DATA 71, ML zero. Root retained as unsupported historical workspace; active setup docs expose stale AGENTS lock; DATA CI adds committed-lock check before resolution. Isolated AGENTS resolver timed out without candidate lock; no installs/lock changes. G02 open; next bounded AGENTS candidate resolution/clean test, DATA/ML environment lineage and CI coverage.

## Completed slice: S4-02-002 isolated AGENTS resolution candidate

[Evidence](evidence/2026-11-28_s4_02_002/WORKING_RECORD.md). 27 verified direct pins, 192-package marker/extra-aware installed closure (377 edges, no metadata conflicts). Same input: Poetry 65s timeout; uv 0.9.26 resolved 204 entries, fresh-cache offline lock check/dry-run pass. Host plan 197 packages, 98 common version changes, six added/one absent; research candidate only, no clean install or migration. Current-runtime regression 212 pass/3 stale assertions; test-only reconciliation preserves raw fusion and checks adequacy projection, 215 pass. Candidate lock-only CI added. Active environments/locks unchanged. Next: parity-constrained candidate, package provenance/advisories, isolated CPU install and runtime acceptance.

## Completed slice: S4-02-003 host-parity and isolated CPU candidates

[Evidence](evidence/2026-11-29_s4_02_003/WORKING_RECORD.md). Host parity lock selects exact 192 observed versions; CPU lock selects 173 packages with only Torch CPU variant and 19 GPU packages absent. Fresh CPU installation, exact population, dependency check and 377 isolated tests pass. Security tranche six upgrades resolves after checkpoint constraint repair; independently installed 173 packages, 377 tests pass. OSV original 29 matched packages/212 associations, follow-up 23/144; all six updated versions no matches in follow-up, remaining risk and incomplete advisory details block promotion. Dedicated CPU research CI added; no active lock/environment replacement. Next: targeted advisory/compatibility remediation, runtime acceptance and DATA/ML environment work. G02 open.

## Completed slice: S4-02-004 targeted advisory remediation

[Evidence](evidence/2026-11-29_s4_02_004/WORKING_RECORD.md). Previous isolated CPU CI passed remotely. Nine controlled changes (eight advisory candidates plus yarl requirement) resolve/install; exact 173 packages, 377 offline tests pass. Complete OSV query 15 matched packages/63 associations versus prior 23/144 and original 29/212, all nine changed versions no matches. Remaining coupling documented; no active lock promotion. CI now compares CPU baseline with latest v3 research candidate. G02 open; next coupled framework migrations.

## Completed slice: S4-02-005 coupled framework and scheduler profiles

[Evidence](evidence/2026-11-29_s4_02_005/WORKING_RECORD.md). Previous exact remote CI 3/3 passed. Web candidate 174 packages, orchestration 177, optional-scheduler default 145; all fresh wheel-only installs, exact populations, 377 regressions each; full and lean additionally six seam tests each. Full OSV scan 7 matched packages/23 ID associations versus initial 29/212; lean subset projection 6/21. Scheduler definitions loadable, no ingestion execution. Active Poetry locks and runtime unchanged. G02 open; proposed uv/optional scheduler architecture retained research-only.

## Completed slice: S4-01-003B deterministic baseline

[Evidence](evidence/2026-11-30_s4_01_003b/WORKING_RECORD.md). Source-bound Slither screen/deep receipts and task-scoped evaluation distinguish observations, completed silence and unavailable coverage. Four actual graph cases, 31/31 conditional checks after repairing unsupported unchecked-lowlevel → IntegerUO mapping; 401 bounded regressions pass. Aderyn compiler-list acquisition failed offline; graph-inspector unavailable without explicit status; ML/RAG/LLM contributions unestablished. G01 open, next controlled live-boundary and optional contribution comparison. Prior remote CI 3/3 passed. No scientific label or active environment changes.

## Tool landscape follow-up (2026-11-30)

[Selection and evidence](evidence/2026-11-30_tool_landscape/TOOL_SELECTION.md). Aderyn officially retired and archived 2026-11-17; replacement feasibility prioritized over permanent repair. Wake stable and Slither update candidates, Echidna 2.4.0 experimental MCP and Foundry replay prioritized. Existing Echidna 2.3.2 offline constant-property controls passed expected outcomes; no new tool installed or accepted. Current routing unchanged until alternate screen policy validated. Previous exact CI 4/4 passed.

## Tool modernization T1 static pilot (2026-11-30)

[Evidence](evidence/2026-11-30_tool_static_pilot/WORKING_RECORD.md). Separate Wake 4.22.1 (78 exact packages, two explicit offline source-build exceptions) and Slither 0.11.6 (47 wheel-only packages) installed. Eight authored controls across three tools, 24/24 expected completion outcomes after Wake compiler-population/unknown-detector checks; two initial false-success controls preserved. Slither parity and +1 detector; Wake unchecked-return localization/suppression, two-file compilation. OSV 78/78 (2 packages/3 associations) and 47/47 (zero matches). Research-only; T2 actual coverage receipts and alternate-screen policy, broader cases, graph-inspector status next. No active environment/label changes.

## Tool modernization T2-A execution truth (2026-11-30)

[Evidence](evidence/2026-11-30_tool_t2/WORKING_RECORD.md). Actual version-bound Wake worker/receipt validator: eight authored controls, five complete (26 actual detectors), three unavailable; source population, compiler identity and suppression preserved. Research-only trusted fixtures; not full containment. Graph inspector explicit unavailable and no synthetic fallback after failure; four graph replays preserve 31 checks and report unavailable. 430 bounded regressions pass. [Alternate-screen policy](evidence/2026-11-30_tool_t2/ALTERNATE_SCREEN_POLICY.md) proposed, current routing unchanged. T2-B mapping, containment, project-level and AGENTS-only Slither upgrade acceptance next.

## T2-B1 semantic mapping and Slither AGENTS candidate (2026-11-30)

[Evidence](evidence/2026-11-30_tool_t2b/WORKING_RECORD.md). 19 legacy detector identifiers reviewed; static-class-support-v2 separates broad scope from exact class signals and removes unvalidated Aderyn substring support. Eight actual graph controls/67 checks, 470 regressions in both Slither profiles. Separate 145-package candidate changes only Slither 0.11.6 and crytic-compile 0.4.2; exact locked install/re-sync, offline and CPU checks pass. No matches for changed versions; residual risks remain. Active locks and screen policy unchanged. T2-B2 containment/project-level/alternate-screen acceptance pending.

## T2-B2-A contained project analysis and acceptance disposition (2026-11-30)

[Evidence](evidence/2026-11-30_tool_t2b2/WORKING_RECORD.md) and [closure sequence](evidence/2026-11-30_tool_t2b2/ACCEPTANCE_DISPOSITION.md). Landlock ABI7 controls pass; 25-source local project closure, 22 upstream source and two license matches; three actual analyzers complete, source triage retained. Two source wheels reproduce exact bytes twice; Wake patched dependency pins independently unsatisfiable, restricted research-only. Six actual shadow controls require deep, 497 tests in each Slither profile. No active runtime/policy promotion. Next explicit Slither-only deep candidate/Aderyn legacy disposition, supported setup/rollback, then T3.

## T2 closeout — retired-tool-free research profile (2026-12-03)

[Evidence](evidence/2026-12-03_tool_closeout/WORKING_RECORD.md) and [runbook](evidence/2026-12-03_tool_closeout/RUNBOOK.md). Explicit development/test slither-deep-v1 skips Tier-0 and Aderyn, requires full known Slither roster and deep route, no fast clearance. Default legacy unchanged, production rejects candidate. Actual four graph cases each profile, 51+35 checks, zero vs ten failing-stub Aderyn attempts, 512 tests each. T2 bounded closeout complete; T3 Echidna/Foundry next. Supported runtime and risk remain S4-02-006, live optional provenance S4-05/T5.

## T3-A bounded property execution control (2026-12-03)

[Evidence](evidence/2026-12-03_t3_property_control/WORKING_RECORD.md). Exact T2 closeout CI 4/4 green (separate prior 4/4). Existing Echidna 2.3.2/solc 0.8.22: authored bounded invariant PASS_BOUNDED, syntax-invalid variant NOT_ESTABLISHED; actual compiler/campaign exits 0/0 and 1/1; budget 40, observed 44/40, 10 receipt checks (two actual receipts/eight synthetic). No production or scientific changes. T3-A bounded increment complete, 2.4.0/MCP/Foundry and broader evaluation open; stop as requested.

## T3-B named property receipt qualification (2026-12-03)

[Evidence](evidence/2026-12-03_t3_receipt_qualification/WORKING_RECORD.md). Exact d83747545 CI 2/2 recorded green, separate from T2 closeout 4/4. Six isolated Echidna 2.3.2 campaigns (three authored controls, JSON/text each). Named text receipts qualify bounded pass and initial-state false property; placeholder JSON receipts unqualified, malformed compile NOT_ESTABLISHED. 44/40 scoped to exact observed configuration; no general accounting rule. 19 receipt checks. No runtime, production or scientific changes. T3-B complete, stop as requested.

## T3-C two-property identity qualification (2026-12-03)

[Evidence](evidence/2026-12-03_t3_multi_property/WORKING_RECORD.md). Exact 2de009b11 CI 2/2 recorded green. Two isolated Echidna 2.3.2 campaigns on one authored constant true/false fixture. Named text results bound to distinct ABI selectors; JSON placeholders withheld. 23 checks including coordinated swap rejection using authored oracle and order invariance. Mixed campaign only; 44/40 observed configuration, no general accounting inference. No runtime or scientific changes. T3-C bounded increment complete.

## T3-D retained-file integrity (2026-12-03)

[Evidence](evidence/2026-12-03_t3_retained_integrity/WORKING_RECORD.md). Exact 5888b91d2 CI 2/2 recorded green. Offline fixed historical reference: nine exact files, two distinct campaign receipts, byte-identical reference/replay; 30/30 controls (28 rejection, two acceptance). JSON placeholders withheld, no new compilation or campaign. File integrity only relative to trusted manifest/verifier; no execution authentication or general parser acceptance. No runtime or scientific changes. T3-D complete.

## Synthetic DATA-quality qualification (2026-12-03)

[Evidence](evidence/2026-12-03_s4_data_synthetic_quality/WORKING_RECORD.md). Separate offline research slice: 33 fabricated source records, 32 artifact identities, 30 groups, 320 cells; 47/47 control checks and eight regressions. Real raw/claim/grouping/reservation/adjudication seams; physical role freeze refuses missing representation, conditional role algorithm uses explicitly hypothetical availability. Positive-only builder accepts out-of-domain contradictory null-target claim; research QA withholds it. No full publication/binding, real label truth, dataset changes or training. T3 offline remains closed research-only; S4-03 and R4 independent review gates unchanged.

## Synthetic DATA provenance and reproducibility (2026-12-03)

[Evidence](evidence/2026-12-03_s4_data_provenance/WORKING_RECORD.md). Fixed historical reference and read-only verifier bind 31 files, exact policy/report versions and candidate receipt; new replay inventories 72 initial/75 final scratch files and 392 selected seam input fingerprints. Portable no-Git-directory replay matches; 9 calibration controls and 12 new regressions pass. Internal consistency only; no independent review, actual label truth, physical qualification or training. Existing synthetic report unchanged; T3 closed research-only; S4-03 and R4 review gates open.

## Synthetic contradictory-observation research (2026-12-03)

[Evidence](evidence/2026-12-03_s4_data_claim_conflicts/WORKING_RECORD.md). Separate generic observation-only policy, 28 research and ten actual builder-interface controls; 11 regressions. All observations withheld from truth, explicit opposition distinct from unknown/abstention, duplicate/related and unresolved provenance not independent evidence. Existing contradictory-null domain limitation and same-key claim-order tie documented. Research-only; further work conditional on governed claim-domain extension. No production, scientific or T3 changes.

## S4-08 acceptance readiness and residual gaps (2026-12-04)

[Working record](evidence/2026-12-04_s4_08_acceptance_readiness/WORKING_RECORD.md): four unchanged maintenance receipts, exact publication lineage, selected tested-input blob identities and 13 successful exact push runs across five revisions independently corroborated; 13 fabricated receipt-identity controls passed. Bounded friction, authority routing and history continuity supported, not integrated acceptance. Distinguish tested inputs from publication/summary commits and local from CI evidence. Actual integration and broad local validation NOT_RUN; earlier unavailable environment documented, no present outage inferred. Restricted materials OUTSIDE_APPROVED_SCOPE; individual custody UNCONFIRMED_OWNERSHIP. Resolve permitted exact receipt/ownership gaps, then separately scope broader maintainability/authority and lifecycle evidence; historical D2/later findings reconciliation and integrated debt disposition remain outstanding. No new gate, domain execution or cleanup authorization. S4-G08 NOT_ESTABLISHED / OPEN.

## S4-08 bounded documentation authority and ownership (2026-12-04)

[Working record](evidence/2026-12-04_s4_08_documentation_authority/WORKING_RECORD.md): seven allowlisted governance documents, clarified README and master authority, explicit bounded validation/evidence routing, historical/current date labels, two maintainer-question traces with abstention. No individual owner acceptance, D2 reconciliation or integrated gate acceptance. Local reference checks bounded; exact push CI separate.

## S4-08 bounded lifecycle and retention (2026-12-04)

[Policy](06_REPOSITORY_LIFECYCLE_POLICY.md) and [working record](evidence/2026-12-04_s4_08_lifecycle/WORKING_RECORD.md): benign class ownership, KEEP/ARCHIVE/REBUILD/HOLD rules, exact-reference and evidence limits; corrected stale maintenance audit link and clarified ignored archive path. Fabricated controls only; no actual item dispositions, archive moves or cleanup. Historical D2 aggregate 84 unchanged and reconciliation not performed. Integrated gate open.

## S4-08 checkout-independent smoke prerequisites (2026-12-04)

[Working record](evidence/2026-12-04_s4_08_smoke_prerequisites/WORKING_RECORD.md): exact sparse WSL checkout at published baseline; actual prerequisite expressions tested using temporary text markers only. Baseline 5/8, repaired 8/8 from root and outside; existing AGENTS selection 12/12. Test paths anchored; integration bodies withheld, policy skip separate from unavailable prerequisites. No production or dependency changes. Exact candidate CI separate; integrated gate open.

## S4-08 bounded test isolation (2026-12-03)

[Working record](evidence/2026-12-03_s4_08_test_isolation/WORKING_RECORD.md): audited existing module validation entry points; reproduced ambient AGENTS LLM-test flag/cleanup gap (10 failures, 2 passes); focused test-only repair passed 12 controls, including clean minimal fixture checkout. WSL/full checkout unavailable locally; exact broader CI separate. No production semantics or closed research/kit changes. S4-08 integrated gate remains open.

## Offline report-reading product increment (2026-12-04)

[Working record](evidence/2026-12-04_report_coverage_view/WORKING_RECORD.md): existing hotspot HTML now exposes recorded evidence availability, coverage reasons and phase-specific scope metadata above verdict cards. Missing/unknown, policy skip, unavailable, failed and not-run remain distinct; no safety claim from zero findings. Identical fabricated inputs rendered before/after, 29 selected acceptance tests passed. Presentation only: existing assessment, report schema, analysis and trust policy unchanged. No live execution or domain/integrated gate acceptance.

## Offline reviewer report navigator (2026-12-04)

[Working record](evidence/2026-12-04_report_navigator/WORKING_RECORD.md): existing hotspot HTML now has stable section/check anchors, keyboard-operable state filters, counts, first-match focus and return navigation, clear/empty states and an unfiltered no-script fallback. Fabricated large-report keyboard exercise passed in isolated Chromium; 36 selected presentation regressions passed. Presentation-only navigation groups preserve recorded statuses, scope limitations and verdicts. No gate acceptance or live execution.

## Offline limited coverage handoff (2026-12-04)

[Working record](evidence/2026-12-04_report_coverage_handoff/WORKING_RECORD.md): existing hotspot HTML now offers a read-only aggregate preview and deliberate local text save, using the existing unfiltered status counts. Fixed labels/limitations only; unknown and incomplete coverage distinct from recorded completion; invalid population or inconsistent counts withheld. Fabricated exclusions and exact browser save verified with and without JavaScript; 55 selected presentation regressions passed. No automatic transfer, sharing authorization, domain execution or gate acceptance.

## Supported offline report-render command (2026-12-04)

[Working record](evidence/2026-12-04_offline_report_render_command/WORKING_RECORD.md): AGENTS script replaces the manual DEVELOPMENT inline renderer snippet with explicit input/demo and new output arguments. Existing renderer, evidence and verdict semantics unchanged; fabricated demo exercises navigator and handoff, bounded JSON/presentation validation and exclusive creation prevent silent clobber. Root/outside invocation and failure controls passed in disposable offline WSL; 86 focused regressions passed. No live execution, dependencies, gate or production change.

## Offline recorded coverage snapshot comparison (2026-12-04)

[Working record](evidence/2026-12-04_offline_coverage_comparison/WORKING_RECORD.md): existing offline render command accepts a separately chosen older JSON and displays a keyboard-navigable old/new coverage section. Counted transitions require matching unique canonical recorded dependency/input scope; legacy, conflicting, ambiguous, unknown and one-sided rows withheld from transition counts. Two shipped fabricated metadata snapshots demonstrate 3 comparable pairs (2 changed, 1 unchanged), 2 one-sided and 7 withheld rows; 106 selected tests and actual Chromium keyboard checks passed. Default renderer byte-identical; new-side handoff unchanged. No domain execution or gate acceptance.

## Structured offline coverage comparison handoff (2026-12-04)

[Working record](evidence/2026-12-04_coverage_comparison_aggregate/WORKING_RECORD.md): explicit --aggregate-json alternative output in the existing report command uses the same canonical comparison grouping as HTML. Fixed schema v1, five bounded nullable counts and comparable/not-comparable/unavailable distinction; no identifiers or report content. Fabricated JSON-only consumer reproduced all five HTML counts; deterministic bytes, sentinel exclusions, refusal checks and byte-identical baseline HTML verified. 128 focused tests passed. No new dependency, execution, CI policy or gate change.

## Complete local offline output publication (2026-12-04)

[Working record](evidence/2026-12-04_offline_output_publication/WORKING_RECORD.md): shared HTML/aggregate write path stages privately, completes and syncs bytes before non-replacing hard-link publication on supported POSIX local filesystems. Baseline partial-name failure reproduced; WSL ext4 CLI fault/interrupt, competing creation, cleanup and rerun controls passed, all four rendered output variants and help byte-identical to baseline. 153 focused tests passed. No abrupt-kill/power-loss or unsupported filesystem durability claim; no gate or execution changes.

## Lightweight offline reviewer environment (2026-12-04)

[Working record](evidence/2026-12-04_lightweight_offline_reviewer/WORKING_RECORD.md): optional lock-derived five-dependency requirements and explicit local wheelhouse setup, reusing the existing saved-report command. Fresh isolated CPython 3.12 WSL2 venv with exact five packages, no analysis imports, and all four fabricated output variants byte-identical to prior receipts. Three exact wheels installed offline; two original Pydantic wheels unavailable, so their approved installed distributions were RECORD-verified and copied only into disposable qualification environment. Full wheelhouse installation remains unqualified. No default dependency, renderer, analysis or CI changes.

## Standalone offline coverage-only summary (2026-12-04)

[Working record](evidence/2026-12-04_offline_coverage_summary/WORKING_RECORD.md): explicit --coverage-summary alternative HTML output presents only the canonical comparison aggregate schema v1, fixed labels, neutral counts and scope limitations. Unavailable versus not-comparable distinguished; no detailed report or embedded report metadata, links or scripts. Actual lightweight CLI and offline Chromium (JS disabled) verified all three comparison states and JSON parity; existing four outputs byte-identical; sentinel exclusions and refusal controls passed. 192 focused tests passed. No dependency, execution, CI policy or gate change.

## Offline reviewer setup preflight (2026-12-04)

[Working record](evidence/2026-12-04_offline_reviewer_preflight/WORKING_RECORD.md): explicit stdlib-only --preflight branch in existing render command, with -I -S -B selected isolated reviewer interpreter. Distinguishes unsupported scope, missing/mismatched installed metadata, separately selected original wheel hash checks, and metadata-ready runtime with fixed next action. Actual empty/incomplete/fabricated wrong-wheel/mismatched/ready sequence and first render in disposable venv; no package imports during diagnosis, all five output variants byte-identical, 213 focused tests passed. Complete original wheelhouse installation remains unqualified; no dependency, analysis, CI policy or gate change.

## Offline aggregate recipient (2026-12-04)

[Working record](evidence/2026-12-04_offline_aggregate_recipient/WORKING_RECORD.md): explicit --receive-aggregate route accepts one bounded versioned aggregate JSON with no renderer dependencies, validates closed schema via existing restricted presenter, optionally publishes identical HTML using existing non-replacing writer. Actual disposable two-party transfer of only fabricated aggregate data, empty recipient venv, exact sender/recipient view parity and no-analysis/file-open trace; five prior outputs byte-identical, refusal/no-leak controls passed, 259 focused tests passed. No authenticity, sharing or assurance claim; no dependency, analysis, CI policy or gate change.

## Portable aggregate terminal recipient (2026-12-04)

[Working record](evidence/2026-12-04_portable_aggregate_terminal/WORKING_RECORD.md): native baseline validation confirmed; Windows HTML publication remains refused. Explicit --terminal uses shared closed schema and display values, no output files or dependencies, fixed syntax refusal. Native Windows 32-bit CPython 3.13/3.14 and Linux CPython 3.12 terminal text parity, all three states, read-only/no-socket audit controls and refusal acceptance passed; existing POSIX writer unchanged. 279 focused tests passed. No Windows file-publication qualification, installation, dependency, CI policy or gate change.

## Offline browser first look (2026-12-04)

[Working record](evidence/2026-12-04_offline_first_look/WORKING_RECORD.md): single-file static reviewer journey generated from three deliberately restricted fabricated snapshot comparisons using the existing canonical summary CLI. One changed pair, unavailable population and one withheld scope-mismatch pair; fixed teaching prompts, keyboard-native anchors and explanations, no scripts/network or setup. README discovery link, deterministic regeneration/check, two focused tests and actual offline browser and previous-output parity verified. Existing renderer, evidence kit, dependencies, analysis, CI policy and gates unchanged.

## Next bounded slices

[Execution roadmap](05_EXECUTION_ROADMAP.md) coordinates next actions. S4-01-003B deterministic baseline complete; next implementation priority is controlled live-boundary/optional contribution comparison, starting with Aderyn retirement/alternate-screen feasibility and graph-explain status; see tool selection. In parallel, L1C/L3B0C independent reviews and R4-GAP-007 require genuinely isolated reviewers; L3B1/B2/B3 rights/source/run follow-ups and L3C eligible. S4-02-006 bounded residual advisory/optional scheduler/AGENTS acceptance and DATA/ML lineage follow, without blocking independent work. No training/promotion.

## Known initial blockers and independent work

- G4 reference repaired, local and remote exact gate passed. F-0004 closed; prior baseline evidence retained.
- Root Poetry config and AGENTS manifest/lock mismatch observed; actual dependency environment drift. No broad upgrades authorized.
- Nine pre-existing untracked WSL paths are preserved; their disposition remains unreviewed.
- R4-GAP-007 isolated independent review remains pending; confirmed negatives zero, M5/full training and G8 not authorized. That separate evidence path can proceed without S4 context.
- ZKML proof scope, read-only audit MCP, production signing/deployment and accepted DATA/ML roots unchanged.

Next actions: S4-01-003B, DATA independent/source work and bounded S4-02-006 as coordinated in the execution roadmap. No training without admissible evidence.
