# Review fabricated coverage fixture expectations

Contributor-only, offline, read-only. This is **not** a findings label
registry, training data, execution record or accepted ground truth.

## One source of authored expectations

The fixed pair is `agents/tests/fixtures/report_comparison/fabricated-old.json`
and `fabricated-new.json`. The row identity is the explicit pair name
`fabricated-coverage-comparison` and the fabricated row key (not a row
position, input digest, execution identity or proof of authenticity).
Use the checkout commit to associate a review with a particular revision.

The expectations previously embedded in
`agents/tests/test_coverage_comparison.py::test_fabricated_comparison_and_unchanged_new_report_handoff`
now live in `EXPECTED` in [review_fixture_expectations.py](review_fixture_expectations.py).
The existing acceptance test uses that same table; it still checks the
canonical HTML, the new-report handoff, counts and selected reason wording.
Each tuple is (comparison group, old recorded display state, new recorded
display state). The six rows for which the original test asserted no side
states retain `None` for each of those fields. No expected value is inferred
from the fixture or copied from the renderer.

The tool uses the starter's bounded fixture loader and the canonical
comparison and status-display functions. It reports only fabricated row
identity, field, authored label(s) with provenance and canonical observed
state. No detailed report, input digest, tool message, source or artifact is
exported. These are teaching expectations, even when they agree.

## Before and after an authored proposal

Use the existing provisioned POSIX AGENTS reporting interpreter with Pydantic
v2 (see the [starter prerequisites](README.md#linuxwsl-generate-the-starter)).
From an intact disposable checkout, no network, services or additional
installation is needed. There are no input/output path arguments and
neither command writes files.

```sh
python -I -B agents/scripts/review_fixture_expectations.py --scenario current
python -I -B agents/scripts/review_fixture_expectations.py --scenario authored-proposals
```

Both currently exit 1: review is required, not an execution failure.
The first shows the authored baseline; the second overlays three fixed,
deliberately authored teaching proposals in memory without touching the
baseline or the fixtures.

| Fabricated row / field | Before | After | Contributor decision |
| --- | --- | --- | --- |
| example_scope_mismatch / old_state | Missing; observed FAILED | Proposed FAILED agrees | Consider an explicit label in a separate reviewed change; not accepted automatically. |
| example_changed / group | Authored changed agrees | Competing authored unchanged conflicts | Retain both claims in the review; investigate the teaching intent, do not choose by majority or observed value. |
| example_missing_scope / old_state | Missing; observed UNAVAILABLE | Proposed CLEAN disagrees | Do not adopt the proposal; revisit its intended meaning and the existing fixture. |

Current: 24 agreements, 12 missing, zero conflicts/disagreements.
Proposal exercise: 24 agreements, 10 missing, one conflict and one disagreement.
Both have 36 reviewed fields. The matching proposal increased agreement by
one, while the competing proposal replaced one agreement. This is not a
confidence metric. The current table is unchanged by either run.

- **missing**: no authored label; distinct from an expected UNKNOWN or NOT_RECORDED.
- **conflict**: distinct authored values for one field; canonical observation
  is shown but does not settle the conflict.
- **disagreement**: a sole authored value differs from canonical observation.
- **agreement**: all available claims equal the observed value, not acceptance.
- **missing-row**: expected row absent (counted per field).
- **unlisted-row**: observed row without an authored identity (counted per row;
  unexpected key is not echoed).

For ordinary maintenance, review a proposed edit to the single `EXPECTED`
table together with the corresponding existing fixture definition. Explain
the intended teaching state in the change review, preserve missing labels
where not established, and do not simply update a test to mirror actual
output. If a new authored expectation is intentional, the existing
acceptance test will enforce it after review. The proposal exercise is not
an approval or mutation mechanism and never modifies that table.

Exit 0 means every field has an agreeing authored label and no row is
missing/unlisted; exit 1 means unresolved items, and exit 2 means refusal
or unavailable prerequisites. Exit 0 would not be ground truth.

Focused offline regression:
```sh
python -I -B agents/tests/test_fixture_expectation_review.py -v
```
CI runs it and the existing comparison acceptance test in the existing
network-isolated step.
