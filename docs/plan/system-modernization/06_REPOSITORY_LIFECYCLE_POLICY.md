# S4-08 — repository lifecycle and retention policy (bounded benign classes)

Status: accepted bounded maintenance decision under the owner's S4-08 authorization, 2026-12-04. This is a classification and preservation policy, not permission to move, delete, publish previously private content, rebuild existing evidence, change ignores or rewrite history. It complements the [master program](00_MASTER_PROGRAM.md), [roadmap](05_EXECUTION_ROADMAP.md), [repository weight and artifact audit](../portfolio-professionalization/2026-09-04_REPOSITORY_WEIGHT_AND_ARTIFACT_AUDIT.md), [development guide](../../../DEVELOPMENT.md) and [validation contract](../../../VALIDATION.md). Domain-specific evidence authorities and immutability rules take precedence; unassessed classes are out of scope.

## Ownership and class defaults

| Benign class | Accountable role (proposed ownership, not a verified individual assignment) | Default when verified | Required provenance and reproduction boundary |
|---|---|---|---|
| Current canonical docs and governing decisions | Maintaining program/module owner; project owner resolves cross-program authority | KEEP | Canonical tracked path, exact commit and governing source links; source-first validation, not proof of runtime behavior. |
| Superseded benign explanatory docs | Original owning program plus successor maintainer | ARCHIVE candidate | Exact historical path and commit, verified retrievable copy/identity, explicit successor and inbound reference continuity; no rewriting historical prose or implied relocation. |
| Authored benign text/unit-test fixtures | Owning test/module maintainer | KEEP while referenced | Exact source revision, fixture identity, test selection, expected oracle and limits; a fixture result is not operational evidence. |
| Compact benign CI/test receipts | Owning validation surface maintainer | KEEP | Exact tested commit, run/check identity, command and status, scope and omissions; immutable observed receipt, not equivalent to a rerun. External log expiry must be distinguished from durable observed receipt. |
| Disposable benign generated outputs (cache, ordinary temporary reports, coverage output) | Owner of generating test/tool | REBUILD candidate only | Exact input revision, recipe, dependencies/environment, verification criterion and successful benign replay; no unique evidence or outstanding reference depends on the output. Ignored does not mean reproducible. |
| Unowned, ambiguous, unavailable or disputed benign records | Project owner to assign/resolve with relevant maintainer | HOLD | Record missing evidence and next owner/action; no assumption of availability, equivalence, or eligibility. |

A maintainer role is a routing responsibility, not proof that a named owner has accepted custody. Per-item decisions require an explicit accountable owner. No actual item is classified by this table.

## Required inventory record and decision order

Record logical identity and all reference edges (claim/consumer, locator and revision), owning role and confirmed accountable owner, class, current/superseded/ephemeral state, authoritative or unique evidence dependency, evidence state (verified/unavailable/conflicting), canonical source revision, and proposed disposition with reason. For ARCHIVE additionally record verified retrievable copy and successor/reference continuity. For REBUILD additionally record recipe, input/environment identity, verification criterion and verified replay; distinguish byte identity from semantic verification. Record limits, missing prerequisites and review trigger. An exact Git locator identifies an object; it does not prove that the claimed observation happened. An external link alone is not a durable retained receipt.

Apply in order:

1. Missing owner, unknown class, absent identity, unavailable/conflicting provenance or conflicting identity references => HOLD. Keep existing bytes unchanged even while blocked. Never resolve a conflict by picking a convenient reference.
2. KEEP if current authority, an active required fixture, a compact observed receipt, or unique/reference-dependent evidence. KEEP preserves observed evidence rather than re-running it. A known missing reference/receipt remains HOLD, not KEEP-as-verified.
3. ARCHIVE only for superseded benign explanatory docs with a verified successor, retrievable retained identity and reference continuity. ARCHIVE is a proposed logical disposition; no action in this increment. A directory label or a local copy alone is insufficient.
4. REBUILD only for ephemeral generated output with no retained evidence/reference dependency and verified inputs/recipe/environment/criterion/replay. A recipe without verification remains HOLD; a unique generated observation remains KEEP if provenance verified.
5. Otherwise HOLD with the outstanding condition. A resolved duplicate exact identity does not multiply the evidence count; keep all distinct consumer/reference edges. Same locator+revision with conflicting asserted identities => HOLD affected records until reconciled; same basename alone does not establish identity.

All decisions are prospective; KEEP/ARCHIVE/REBUILD/HOLD do not authorize any physical cleanup. For an eventual move or rebuild, require separately approved bounded change, intact exact historical identities, reference validation, access/rights confirmation and rollback. No new retention period or deletion trigger is established. Use tracked, owner-approved documentation locations for new benign published records; `/docs/archive/` is ignored for new paths and already tracked files may remain tracked. Never infer absence from an ignore rule or force-add/archive materials to bypass governance. Existing ignore rules, historical audit KEEP decisions, and CI/validation status vocabulary are unchanged.

## Historical D2 boundary

The master program records 84 historical unique findings/requirements (6 P0, 62 P1, 15 P2, 1 P3 evidence gap). These are historical counts, not present open defects or archive candidates. A future separately authorized reconciliation must bind each unique entry to its old identity and current authority, ownership, disposition, evidence/limitations and unresolved action, preserve references and deduplicate only on verified identity, and reconcile totals without implying remediation. No entries were opened or classified here. The lifecycle policy applies only to the benign classes above and cannot resolve D2 or promote S4-G08.

Verification: [working record and fabricated controls](evidence/2026-12-04_s4_08_lifecycle/WORKING_RECORD.md). Integrated S4-08 remains IN_PROGRESS.
