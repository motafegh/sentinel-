# S4-08 — bounded repository lifecycle and retention (2026-12-04)

Plan: inspect published governance, maintenance audit, ignore and validation rules; use category-level counts only, correct the demonstrated stale reference and clarify archival publication. Establish a bounded documentation policy and exercise its decision table on fabricated cases. No migration, deletion, historical D2 inspection or integrated gate acceptance. Validate only named references with Git, not broad repository validators.

## Exact baseline and category inventory

Exact GitHub main and disposable sparse WSL checkout: `3c2a390677b27f9449488a75927e5a04e40116da`. Exact push checks [47334811703](https://github.com/motafegh/sentinel-/actions/runs/47334811703) and [47334811592](https://github.com/motafegh/sentinel-/actions/runs/47334811592) independently observed completed/success. Previous integration bodies remain NOT_RUN. Read published governance and selected maintenance docs; no historical D2 item opened. Git tree metadata counts only (`git ls-tree -r --name-only HEAD -- "$p" | wc -l`): handbook 46 paths, system-modernization planning 438, tools/tests 5, docs/archive 95. Counts include mixed contents and are NOT per-class disposition counts, inventory completeness, or evidence of asset availability. No contents of archive or test fixtures opened. The historical master-program aggregate is 84 = 6 + 62 + 15 + 1; not current defects. Primary HEAD c90ba055 and nine existing status entries observed read-only; no fetch/checkout or changes there.

## Conflict evidence and policy repair

Baseline Git `cat-file -e HEAD:<path>` returned absent for the DEVELOPMENT link ending `_REPOSITORY_WEIGHT_AND_HISTORY_AUDIT.md`, present for `_REPOSITORY_WEIGHT_AND_ARTIFACT_AUDIT.md`. Corrected both link text and destination. The actual September audit rejects normal history rewriting and retains unique evidence; it keeps ordinary runtime/generated cruft outside Git. Existing `/docs/archive/` ignore rule conflicts with treating archive location as proof of publication: 95 tracked paths exist under that prefix, but a new fabricated archive path is ignored. Do not remove the ignore rule or force-add existing material. The new [bounded lifecycle policy](../../06_REPOSITORY_LIFECYCLE_POLICY.md) separates ownership and evidence identity from Git visibility. DEVELOPMENT and VALIDATION link it; the roadmap/current status record the bounded increment. No changes to historical decisions, operational policy, workflows or ignore rules.

The following exact non-existent path probes ran with `git check-ignore -v --non-matching --no-index --stdin`:

| Fabricated path | Observed baseline |
|---|---|
| `docs/archive/fabricated-note.md` | ignored line 19 |
| `docs/handbook/fabricated-note.md` | not ignored |
| `tools/tests/fixtures/fabricated.txt` | not ignored |
| `tools/tests/.pytest_cache/fabricated.txt` | ignored line 123 |
| `htmlcov/fabricated.html` | ignored line 128 |
| `scratch/fabricated.log` | ignored line 82 |
| `scratch/fabricated.tmp` | ignored line 77 |

## Fabricated decision controls

This standalone Python snippet is a bounded policy-table exercise, not a production classifier, repository scanner or new runner. All locators, identities and owners below are invented; no file, archive or external reference is resolved by this exercise. Explicit expected outcomes are asserted against a direct transcription of the decision precedence. Duplicate logical identity preserves consumer edges; conflicting identity at the same locator/revision holds both. A valid generated observation may still be unique evidence; an ignored cache without verified replay remains HOLD. Reproduction fields in these controls are abstract booleans, not evidence that any real object is reproducible.

```python
from collections import defaultdict

base = dict(owner="fixture-maintainer", verified=True, kind="doc",
            state="current", evidence=False, archive_ready=False,
            rebuild_ready=False, locator="synthetic/note", revision="fake-r1")
def row(name, expect, **fields):
    return base | dict(name=name, expect=expect, identity=name, locator=name) | fields

rows = [
    row("current-doc", "KEEP"),
    row("historical-doc", "ARCHIVE", state="superseded", archive_ready=True),
    row("missing-successor", "HOLD", state="superseded"),
    row("text-fixture", "KEEP", kind="fixture"),
    row("observed-receipt", "KEEP", kind="receipt", state="historical"),
    row("expired-unretained-receipt", "HOLD", kind="receipt", verified=False),
    row("cache-replay", "REBUILD", kind="generated", state="ephemeral", rebuild_ready=True),
    row("cache-no-replay", "HOLD", kind="generated", state="ephemeral"),
    row("unique-generated-evidence", "KEEP", kind="generated", state="ephemeral", evidence=True, rebuild_ready=True),
    row("missing-owner", "HOLD", owner=None),
    row("missing-identity", "HOLD", identity=None),
    row("unknown-class", "HOLD", kind="unassessed"),
    row("duplicate-a", "KEEP", identity="same-object", locator="synthetic/shared"),
    row("duplicate-b", "KEEP", identity="same-object", locator="synthetic/shared"),
    row("conflict-a", "HOLD", identity="asserted-a", locator="synthetic/conflict"),
    row("conflict-b", "HOLD", identity="asserted-b", locator="synthetic/conflict"),
    row("unique-old-doc", "KEEP", state="superseded", evidence=True, archive_ready=True),
]
by_locator = defaultdict(set)
for r in rows:
    by_locator[r["locator"], r["revision"]].add(r["identity"])

def decide(r):
    if (not r["owner"] or not r["identity"] or not r["verified"]
        or r["kind"] not in {"doc", "fixture", "receipt", "generated"}
        or len(by_locator[r["locator"], r["revision"]]) > 1):
        return "HOLD"
    if (r["evidence"] or r["kind"] == "receipt"
        or (r["kind"] in {"doc", "fixture"} and r["state"] == "current")):
        return "KEEP"
    if r["kind"] == "doc" and r["state"] == "superseded" and r["archive_ready"]:
        return "ARCHIVE"
    if r["kind"] == "generated" and r["state"] == "ephemeral" and r["rebuild_ready"]:
        return "REBUILD"
    return "HOLD"

for r in rows:
    actual = decide(r)
    assert actual == r["expect"], (r["name"], actual, r["expect"])
    print(r["name"], actual)
retained = [r for r in rows if decide(r) == "KEEP"]
identities = {r["identity"] for r in retained}
assert len(retained) == 7 and len(identities) == 6
assert sum(r["identity"] == "same-object" for r in retained) == 2
assert sum([6, 62, 15, 1]) == 84
print(f"{len(rows)} decision controls passed; {len(retained)} KEEP reference edges / {len(identities)} unique identities; aggregate arithmetic passed")
```

## Observed verification receipt

- Fabricated controls executed with `python3 -I -B` on the Python block above, using Python 3.12.3, exit 0: 17/17 decisions, seven KEEP reference edges / six identities, both duplicate consumer edges preserved, 84 aggregate arithmetic passed. The reference transcription tests the decision table, not a production implementation or real inventory.
- Existing handbook `Check` class and `_check_links` function were extracted unchanged via AST from the exact published `docs/handbook/tools/verify_handbook.py` and called with only the new policy and working record paths, `ROOT` set to the disposable checkout and standard-library imports. Result `links True all local Markdown links resolve`. Six exact added/repaired backlinks in DEVELOPMENT, VALIDATION, roadmap and CURRENT_STATUS checked for literal link and target file existence, 6/6. No full handbook static/inventory/current-R4 validator invoked: broader scope reaches excluded material. No remote links retrieved in the reference checks; exact baseline CI was separately retrieved via GitHub API.
- `git diff --exit-code -- .gitignore` and `git diff --check` exited 0. No workflow, ignore, production, test or dependency changes. Policy Git blob `13b43ecdeb88c4c02e27adbdbfb039b9d4b4ebc1`.
- Local environment: WSL, Git 2.43.0, Python 3.12.3; exact shallow blob-filtered sparse clone, not full checkout or full inventory. Primary checkout remained read-only; publication will be a non-forced fast-forward to main. Candidate push CI separate and not counted as passed here.

Reproduce the fabricated exercise from this file, in a disposable checkout, with `python3 -I -B - "$record"` and the following stdin (set `record` to this working record path):

```text
import sys
from pathlib import Path
s=Path(sys.argv[1]).read_text()
snippet=s.split('```python\n',1)[1].split('\n```',1)[0]
exec(compile(snippet,'fabricated-controls','exec'))
```

Only the documented fabricated block is to be executed. To reproduce scoped link validation without importing any broad validation runtime: AST-select the top-level `Check` class and `_check_links` function from the published handbook tool, compile those nodes with `Path`, `dataclass`, `Iterable`, `re`, and `ROOT` in scope, then call `_check_links` on the two named pages. Reference validation establishes local path existence and bounded navigation only; no scientific/operational or execution claim. Git reference presence can be independently checked via `git cat-file -e HEAD:<named-doc-path>` once committed.

## Remaining uncertainty and disposition

No item-level owner acceptance, contents/rights audit, archive restoration, rebuild of an existing output, actual receipt replay or retention migration established. No policy-based deletion/cleanup, history compaction, release, or workflow change. D2 historical population is unchanged: 84 aggregate entries require future separately authorized reconciliation to current owners/dispositions and evidence. No item-level inspection or classification was performed. No real data, security artifacts, contracts, models, proofs, exploit material or external targets accessed for this increment. Existing held/immutable authorities and integrated S4-G08 remain open. Broader lifecycle ownership/access verification and environment-specific validation are still required.

**Disposition: BOUNDED_BENIGN_LIFECYCLE_GOVERNANCE_VERIFIED.** Policy published as documentation, no runtime enforcement or item-level decisions. Integrated S4-08 remains IN_PROGRESS.
