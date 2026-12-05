# Author one fabricated coverage-review case

Use a disposable checkout of this repository and a separate empty working
directory. This is an **author-only preview**, not a new recipient format,
label writer or acceptance mechanism. The published browser exercise stays
static. No installation, WSL, network or raw reports are required: use
existing standard-library Python 3.11–3.14.

## The manual seam

The [independent exercise](../../docs/reviewer-independent-exercise.html)
uses committed restricted v1 summaries, while its after-observation prose
comes from [the authored pair guide](AGGREGATE_PAIR_REVIEW.md). The
[original fixture expectation authority](FIXTURE_EXPECTATION_REVIEW.md)
labels the old-to-new fabricated rows. Changing a pair selection without
revisiting its expected state, arithmetic permission and explanation can
leave a convincing but contradictory teaching case.

The preview accepts only four explicit shipped operands from
`agents/examples/reporting-starter/` (no path arguments or file discovery).
The first operand must be `before` or `aggregate`; the second must be a
distinct known operand. The independent draft fields are the expected second
internal state, expected difference mode and explanation state. They are
claims, not automatically inferred labels. The tool uses the existing
bounded reader, v1 validator and pair projection; it also checks the full
`aggregate` row-group totals against the authored `EXPECTED` table and the
single-row `not-comparable` selection against its authored withheld group.
The old-to-old baseline and omitted-map selections have no authored
row-group table, so their guide-described states are checked only. Nothing
is inferred from individual items.

The canonical terminal text and the applicable existing explanation excerpt
are printed together. For an arithmetic case in reverse order, the
direction-specific +2 example in the guide is not reused; the canonical
projection supplies the actual signed number. The shared withheld excerpt
explains both unavailable and not-comparable cases. No free-form explanation
is accepted or generated. This validates a selected explanation's state,
not arbitrary prose or the original snapshot semantics. Use the existing
provisioned POSIX fixture-review and regeneration checks separately if
changing the underlying fixture records; this path does not replace them.

## Worked authoring journey

From your disposable checkout, set `repo="$(pwd)"`, create a fresh scratch
directory, and run the commands from there:

```sh
repo="$(pwd)"
work="$(mktemp -d)"
cd "$work"
python -I -S -B "$repo/tools/preview_reviewer_case.py" --first aggregate --second before --expected-state COMPARABLE --expected-differences arithmetic --explanation-state COMPARABLE
python -I -S -B "$repo/tools/preview_reviewer_case.py" --first aggregate --second not-comparable --expected-state COMPARABLE --expected-differences arithmetic --explanation-state COMPARABLE
python -I -S -B "$repo/tools/preview_reviewer_case.py" --first aggregate --second not-comparable --expected-state NOT_COMPARABLE --expected-differences withheld --explanation-state NOT_COMPARABLE
```

In native Windows PowerShell from the disposable checkout (including paths
with spaces):

```powershell
$repo = (Get-Location).Path
$work = Join-Path ([IO.Path]::GetTempPath()) ('Sentinel case ' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work | Out-Null
Set-Location -LiteralPath $work
py -3 -I -S -B "$repo/tools/preview_reviewer_case.py" --first aggregate --second before --expected-state COMPARABLE --expected-differences arithmetic --explanation-state COMPARABLE
py -3 -I -S -B "$repo/tools/preview_reviewer_case.py" --first aggregate --second not-comparable --expected-state COMPARABLE --expected-differences arithmetic --explanation-state COMPARABLE
py -3 -I -S -B "$repo/tools/preview_reviewer_case.py" --first aggregate --second not-comparable --expected-state NOT_COMPARABLE --expected-differences withheld --explanation-state NOT_COMPARABLE
```

If the launcher is absent, use your already installed native Python.
This creates only the explicitly chosen disposable scratch directory; the
preview itself writes nothing. The three drafts illustrate:

| Draft | Expected outcome |
| --- | --- |
| Reverse the published arithmetic pair | Exit 0; changed recorded state is `2 \| 0 \| -2`. No item transition implied. |
| Change only the second operand to the authored scope-mismatch condition | Exit 1; no preview on stdout; the old state, difference mode and explanation all disagree. |
| Revise the three independent claims after review | Exit 0; changed is not established, old only is `1 \| 0 \| Not established`, withheld is `7 \| 1 \| Not established`. |

The last pair is a **new draft teaching combination**, not a fourth published
exercise case. You can now propose the selected operands, intended outcome,
and guide excerpt together for human review. Do not amend the three
existing fixtures, the expectation table or published exercise just to make
a draft pass. For the unavailable control, select `--second unavailable
--expected-state UNAVAILABLE --expected-differences withheld
--explanation-state UNAVAILABLE`; all second counts and differences are
not established, unlike the zero presence counts in the scope-mismatch case.

Exit 0 means the selected draft claims agree with the canonical view and
applicable authored expectations, **not** accepted ground truth. Exit 1 is
a contradiction requiring review, and exit 2 is an invalid/unreadable
selection or invocation. Refusals emit no preview and do not echo raw
values. Neither successful nor refused invocations create a report, update
the guide, collect responses or publish anything.

From the checkout root, the focused check uses only the owned restricted
samples and a minimal copied checkout in a freshly created temporary
directory (no original reports or research stack):

```sh
python -I -S -B tools/tests/test_preview_reviewer_case.py -v
```

The test exercises success, invalid and contradictory drafts, altered
fabricated copies, no file or socket effects, and complete portable stdout
parity. Hosted Portfolio showcase runs it on native Windows and POSIX.
