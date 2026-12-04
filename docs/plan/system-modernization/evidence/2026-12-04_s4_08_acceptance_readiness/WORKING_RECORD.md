# S4-08 — bounded acceptance readiness and residual gaps (2026-12-04)

Plan: reconcile the existing S4-G08 criteria and outputs with the four approved maintenance working records, distinguish local tested inputs from publication and CI identities, verify representative exact tree references and run IDs, and exercise fabricated receipt controls. Only the seven previously approved governance documents and four named working records may be read. Use Git metadata without opening other contents. Update existing roadmap/status, not a second registry; integrated acceptance requires all applicable evidence and remains open wherever absent. No D2 item handling, archive traversal, domain execution or changes.

## Exact baseline and scope

Published main and disposable sparse WSL checkout: `a954545d0f982cc21c0b323d0c3ec6c19efb3460`. Five-commit shallow blob-filtered history; Git 2.43.0, Python 3.12.3. All 11 allowed current document worktree hashes match exact HEAD tree entries (`git hash-object` versus `git rev-parse HEAD:<path>`). The four named working records match their publication blobs. No existing content outside README, DEVELOPMENT, VALIDATION, master, roadmap, status, lifecycle policy and the four working records was opened. Metadata lookups for named test paths did not materialize or read their blobs. The primary WSL checkout remains separately at c90ba055 with nine existing status entries, read-only observation. No primary fetch, checkout, change or cleanup.

## Durable evidence and exact revision distinctions

| Slice | Original input baseline / tested input boundary | Publication commit | Unchanged working record Git blob |
|---|---|---|---|
| [AGENTS isolation](../2026-12-03_s4_08_test_isolation/WORKING_RECORD.md) | c90ba0552bad1a3ab185366c33b6f6837413cad3 baseline conftest; candidate two-file minimal fixture checkout, not full upstream SHA | 85e0779048eab58af7ba10807c021ad0bd2c6fbf | 1dd8678221457bf9e68e216244c6280e8b2041df |
| [Checkout-independent prerequisites](../2026-12-04_s4_08_smoke_prerequisites/WORKING_RECORD.md) | 85e0779048eab58af7ba10807c021ad0bd2c6fbf sparse checkout plus new/edited test files, exact candidate blobs below | 3c2a390677b27f9449488a75927e5a04e40116da | 443e1945eaa569182129a5b51933cbadb589daa5 |
| [Lifecycle governance](../2026-12-04_s4_08_lifecycle/WORKING_RECORD.md) | 3c2a390677b27f9449488a75927e5a04e40116da plus working-tree policy/record, fabricated controls | e274d6765443561a42d6b02b4bef93e91fcbd595 | 71082b3679db9ea426c7c0f89eaa92bd0fe60077 |
| [Documentation authority](../2026-12-04_s4_08_documentation_authority/WORKING_RECORD.md) | e274d6765443561a42d6b02b4bef93e91fcbd595 plus working-tree doc changes, scoped links/prose checks | a954545d0f982cc21c0b323d0c3ec6c19efb3460 | f0e01e41b53bf5b5415162c8fc9b3f5bb872b567 |

Representative exact-reference checks executed with `git rev-parse <revision>:<named-path>` and equality against receipt values:

| Revision | Named path | Matched Git blob |
|---|---|---|
| c90ba055 | agents/tests/conftest.py | 902d0ed976814f1a6cd3ea59351acbb468a161d2 |
| 3c2a390 | zkml/tests/test_e2e_integration.py | a51bb8333c6b34c5ec5ef9f5cdd1e46793a032c1 |
| 3c2a390 | zkml/tests/test_smoke_prerequisites.py | 514246ffa38d8a323f50c0ed570a165be2fcc807 |
| e274d67 | docs/plan/system-modernization/06_REPOSITORY_LIFECYCLE_POLICY.md | 13b43ecdeb88c4c02e27adbdbfb039b9d4b4ebc1 |

All four matched. AGENTS conftest `15a8aae3601008072da092de04a63fc2f1c2117c` and isolation test `b1de0b632d9992540f521d80836fb84085089517` are unchanged in trees 85e0779, 3c2a390 and a954545; both ZKML paths above unchanged from 3c2a390 to a954545 (four additional continuity checks). The first isolation record references a subordinate verification.json with local candidate identities; not one of the four approved working records, not opened. Its exact minimal-checkout candidate binding is therefore not independently corroborated here; recorded local outcome and successful published CI are separate. A later receipt records the AGENTS rerun, not a reconstruction of that first local run.

Concrete contrast: a954545 summarizes earlier local prerequisite checks; 85e0779 is the checkout baseline for that run, and the two candidate test blobs in the receipt match publication 3c2a390. This establishes selected input-file identity relative to the receipt, not a claim that the full 3c2a390 or a954545 tree was locally tested. No fresh pytest run or execution authentication. Four consecutive parent links verified by `git rev-parse <child>^`; zero deleted paths per increment using `git diff --diff-filter=D --name-only <parent> <child>`. This proves bounded history continuity, not repository-wide retention/access or absence of all historical changes.

## Independently observed exact push CI (metadata, not local reruns)

GitHub exact-commit push-run lookup for each row returned the listed runs completed/success. No job logs/artifacts or workflow definitions opened. This corroborates workflow identity and conclusion, not every job assertion or unexecuted capability.

| Exact head | Successful observed runs |
|---|---|
| c90ba0552bad1a3ab185366c33b6f6837413cad3 | [Handbook 47209414281](https://github.com/motafegh/sentinel-/actions/runs/47209414281), [Portfolio 47209414273](https://github.com/motafegh/sentinel-/actions/runs/47209414273), [Security hygiene 47209414232](https://github.com/motafegh/sentinel-/actions/runs/47209414232) |
| 85e0779048eab58af7ba10807c021ad0bd2c6fbf | [AGENTS CPU research regression 47222959178](https://github.com/motafegh/sentinel-/actions/runs/47222959178), [Portfolio 47222959036](https://github.com/motafegh/sentinel-/actions/runs/47222959036), [Security hygiene 47222959938](https://github.com/motafegh/sentinel-/actions/runs/47222959938) |
| 3c2a390677b27f9449488a75927e5a04e40116da | [Portfolio 47334811592](https://github.com/motafegh/sentinel-/actions/runs/47334811592), [Security hygiene 47334811703](https://github.com/motafegh/sentinel-/actions/runs/47334811703) |
| e274d6765443561a42d6b02b4bef93e91fcbd595 | [Portfolio 47345085805](https://github.com/motafegh/sentinel-/actions/runs/47345085805), [Security hygiene 47345085965](https://github.com/motafegh/sentinel-/actions/runs/47345085965) |
| a954545d0f982cc21c0b323d0c3ec6c19efb3460 | [Handbook 47356241429](https://github.com/motafegh/sentinel-/actions/runs/47356241429), [Portfolio 47356241310](https://github.com/motafegh/sentinel-/actions/runs/47356241310), [Security hygiene 47356241652](https://github.com/motafegh/sentinel-/actions/runs/47356241652) |

## Acceptance-readiness map

The existing [master program](../../00_MASTER_PROGRAM.md) is gate authority; this dated record is an assessment, not a replacement gate or new debt registry. Its S4-G08 criteria are concrete friction/risk supports change; navigation and authority unambiguous; history preserved. Do not equate four bounded successes or CI with integrated acceptance.

| Gate criterion | Established evidence | Unestablished integrated portion |
|---|---|---|
| Concrete friction/risk supports change | Isolation receipt baseline 10 failures/2 passes versus 12 pass; prerequisite receipt baseline 3 failures/5 passes versus 8 pass from root and outside, AGENTS rerun 12 pass; lifecycle stale link/ignored archival path; authority receipt stale/conflicting labels and explicit repairs | Wider maintainability debt, actual environment-specific validation, later findings reconciliation |
| Navigation and authority unambiguous | Lifecycle receipt 17 fabricated decisions and six selected backlinks; authority receipt 13 links, 13 prose anchors, two maintainer traces; exact later Handbook workflow successful | Broader handbook/validator/plan/ADR/instruction reconciliation, receipt completeness and accountable owner acceptance; exact CI scope not expanded by this record |
| History preserved | Four immutable working-record blob matches, parent continuity and zero deleted paths across these four increments; lifecycle forbids automatic cleanup | Full retention, retrieval/rights and history assurance NOT_ESTABLISHED; no archive access or restoration undertaken |

| Master stage activity / required output | Bounded contribution | Residual evidence state and next authority |
|---|---|---|
| Reachability, responsibility, coupling, duplication, dead/legacy paths, testability, types, lint/formatting, errors | Two focused testability/isolation defects repaired; responsibility routing for docs; known errors and unavailable states documented | NOT_RUN for broad code/quality/debt assessment and module suites; OUTSIDE_APPROVED_SCOPE for domain materials/execution. Module maintainers and S4 program maintainer need separately authorized benign inventory and exact evidence for relevant findings; no inferred metrics or debt closure. |
| Reconcile handbook/current-state validators/plans/ADRs/instructions; single authority | Documentation-authority working record and exact later Handbook CI; tested links and conflict routing bounded | NOT_RUN for full local validators; broader authority sources OUTSIDE_APPROVED_SCOPE here. Relevant governing owners must provide scoped evidence/decisions or authorize review. No blanket full-review claim from CI metadata. |
| docs/.bin, archive access, licensing, clone/index/agent-context cost, untracked files, retention | Lifecycle/ownership class policy and prior category-only counts; sparse clone viable for this selected scope, not cost study | OUTSIDE_APPROVED_SCOPE for archive, restricted material and untracked item inspection; actual access/rights, cost/scale measurements and per-item retention not established; UNCONFIRMED_OWNERSHIP for individual custody. Project owner and relevant maintainers must establish permitted non-destructive scope and evidence; no physical action. |
| Reconcile every unique D2 entry and later relevant findings; preserve unresolved/non-goals | Master aggregate 84 = 6 P0 + 62 P1 + 15 P2 + 1 P3 evidence gap; four recent slices mapped only | OUTSIDE_APPROVED_SCOPE; no D2 items handled; no current defect count or closure inferred. Separately authorized reconciliation must bind unique historical identity to current authority, owner, disposition and evidence/limits; later finding coverage and integrated debt register remain open. S4 program/project owner routes scope. |
| Lifecycle/ownership map, debt register, documentation/CI and retention options (required outputs) | Bounded lifecycle class/role map and logical retention options, explicit validation limits and navigation; four dated receipts | Item-level ownership and integrated debt register NOT_ESTABLISHED, broad options/access assessment incomplete. Reuse existing owners/registers only under authorized scope; no new parallel register or workflow change. |

Explicit state semantics: NOT_RUN means no execution in the specified scope (actual ZKML integration remains NOT_RUN, not a measured unavailable-prerequisite skip); UNAVAILABLE means a required input/environment is evidenced inaccessible (first isolation receipt records WSL offline and full upstream clone unavailable then, not a present outage); OUTSIDE_APPROVED_SCOPE means intentionally withheld, not an availability finding; UNCONFIRMED_OWNERSHIP means role known or proposed but individual acceptance unverified, not abandonment. NOT_ESTABLISHED is the resulting unsupported exact claim, not FAIL unless an executed check actually failed. Historical local baseline failures remain evidence. No fresh actual module execution or gate promotion.

## Fabricated receipt identity controls

Pure in-memory examples only; invented revisions, run identities and blob labels. This is a decision-table transcription for this record, not a runtime validator or new runner. Keep identity qualification separate from recorded execution status and custody; matching metadata does not authenticate execution.

```python
from collections import namedtuple

base = dict(allowed=True, ran=True, available=True, owner=True,
            tested="fake-test-r1", observed="fake-test-r1", run="fake-run-1",
            observed_run="fake-run-1", blobs_match=True,
            summary="fake-summary-r2", result="PASS")

def assess(r):
    if not r["allowed"]:
        return "OUTSIDE_APPROVED_SCOPE", "HOLD"
    if not r["ran"]:
        return "NOT_RUN", "HOLD"
    if not r["available"]:
        return "UNAVAILABLE", "HOLD"
    if not all(r[k] for k in ("tested", "observed", "run", "observed_run")) or r["blobs_match"] is None:
        return "NOT_ESTABLISHED", "HOLD"
    if r["tested"] != r["observed"] or r["run"] != r["observed_run"] or not r["blobs_match"]:
        return "CONFLICT", "HOLD"
    if not r["owner"]:
        return "IDENTITY_MATCH", "HOLD_UNCONFIRMED_OWNERSHIP"
    return "IDENTITY_MATCH", "KEEP_RECORDED_RESULT"

cases = [
    ("matching", {}, ("IDENTITY_MATCH", "KEEP_RECORDED_RESULT")),
    ("later-summary-distinct", {"summary":"fake-new-r3"}, ("IDENTITY_MATCH", "KEEP_RECORDED_RESULT")),
    ("summary-substituted-for-tested", {"tested":"fake-summary-r2"}, ("CONFLICT", "HOLD")),
    ("missing-tested", {"tested":None}, ("NOT_ESTABLISHED", "HOLD")),
    ("missing-run", {"run":None}, ("NOT_ESTABLISHED", "HOLD")),
    ("contradictory-run", {"observed_run":"fake-other-run"}, ("CONFLICT", "HOLD")),
    ("contradictory-blob", {"blobs_match":False}, ("CONFLICT", "HOLD")),
    ("unverified-blob", {"blobs_match":None}, ("NOT_ESTABLISHED", "HOLD")),
    ("not-run", {"ran":False, "result":"NOT_RUN"}, ("NOT_RUN", "HOLD")),
    ("unavailable", {"available":False}, ("UNAVAILABLE", "HOLD")),
    ("outside", {"allowed":False}, ("OUTSIDE_APPROVED_SCOPE", "HOLD")),
    ("owner-unconfirmed", {"owner":False}, ("IDENTITY_MATCH", "HOLD_UNCONFIRMED_OWNERSHIP")),
    ("recorded-failure-preserved", {"result":"FAIL"}, ("IDENTITY_MATCH", "KEEP_RECORDED_RESULT")),
]
for name, changes, expected in cases:
    r = base | changes
    before = r.copy()
    actual = assess(r)
    assert actual == expected, (name, actual, expected)
    assert r == before  # neither recorded result nor tested/summary identity is rewritten
    print(name, *actual)
print(f"{len(cases)} fabricated receipt controls passed; no execution claim inferred")
```

Observed exit 0 with Python 3.12.3, `python3 -I -B - "$record"` and stdin `import sys; from pathlib import Path; s=Path(sys.argv[1]).read_text(); exec(compile(s.split('```python\n',1)[1].split('\n```',1)[0],'fabricated-receipt-controls','exec'))` (record path is this file). All 13 expected outcomes passed. A known failure remains a recorded failure even if its identity matches; later summary substitution, missing/contradictory identity, unavailable receipt and unconfirmed owner cannot yield an accepted new result. These are fabricated states, not actual artifact dispositions or a new general-purpose validator.

## Next actionable gaps and stop lines

1. S4 program/validation maintainer: resolve exact local receipt binding gaps only with separately permitted benign receipt evidence (e.g. subordinate isolation receipt) and accountable owner confirmation. Maintain distinct local, publication and CI identities. No need to rerun already bounded slices without new evidence of a defect.
2. S4 program/module/documentation maintainers: authorize a specific benign maintainability/debt and authority assessment with explicit selection, supported prerequisites, recorded limitations and current finding references. No domain execution from this record; full review remains NOT_ESTABLISHED.
3. Project owner and appropriate custodians: establish permitted non-destructive lifecycle ownership/access, rights and cost evidence. Archive, historical materials and primary untracked items remain outside approved scope; no cleanup or inferred ownership.
4. Project owner/S4 program maintainer: separately determine authority/scope for D2 and later-finding reconciliation; integrated debt disposition cannot be inferred from aggregate counts or from four completed slices. If not authorized, explicitly retain the blocker. Domain gate and safety restrictions unchanged.

These are routing responsibilities, not individual assignments or acceptance. The order prioritizes available benign evidence and does not authorize or require any excluded action. **Integrated S4-G08: NOT_ESTABLISHED / OPEN; S4-08 IN_PROGRESS.** No new criteria, promotion, release, workflows, production changes, deletion or history rewrite. Candidate exact push CI is separate from this local metadata/decision-control verification.

## Final bounded verification

Narrow standard-library/Git check of added/changed Markdown lines in status/roadmap and all local links in this new record: 11 distinct source/target edges resolve to files inside the explicit allowlist; zero outside edges on those checked lines. Three explicit open-gate anchors pass. No broad handbook validator or external link retrieval invoked. `git diff --check` passes. These are local text/metadata checks only, not additional domain or integrated acceptance. The exact candidate push status is to be reported separately.
