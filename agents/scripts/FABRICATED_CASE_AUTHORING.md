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
values. Terminal-only invocations create no files. Neither terminal nor candidate
invocations create a report, update the guide, collect responses or publish
the exercise.

## Hand off one validated candidate to a second reviewer

Use the repaired worked draft from the previous section, in the same fresh,
trusted scratch directory **outside** the checkout. Add the explicit new
HTML destination; this validates all three claims again before staging
anything. POSIX (from the scratch directory):

```sh
python -I -S -B "$repo/tools/preview_reviewer_case.py" --first aggregate --second not-comparable --expected-state NOT_COMPARABLE --expected-differences withheld --explanation-state NOT_COMPARABLE --candidate-html candidate.html
```

Native Windows PowerShell (from the scratch directory):

```powershell
py -3 -I -S -B "$repo/tools/preview_reviewer_case.py" --first aggregate --second not-comparable --expected-state NOT_COMPARABLE --expected-differences withheld --explanation-state NOT_COMPARABLE --candidate-html candidate.html
```

Only after exit 0, give the second person the single explicitly created
`candidate.html`. No checkout, Python, reports or network are needed to
open it. It is marked **draft candidate, not published or accepted**. It
contains one pair, one empty note and one initially closed explanation.
Tab/Enter through the skip link, type an independent interpretation, Tab
to continue and use Space to reveal the contributor claims and authored
explanation. Tab/Enter returns to the retained note. No responses are
submitted, collected, saved or scored by the page.

### Separate the authored answer from the reviewer file

For a staged human handoff, use the same validated selection with the two
alternative output modes. Run each separately from the scratch directory;
on native Windows substitute `py -3` for `python`. Do not pass both modes in
one invocation. Each validates the draft and creates only its explicitly
selected absent file.

```sh
python -I -S -B "$repo/tools/preview_reviewer_case.py" --first aggregate --second not-comparable --expected-state NOT_COMPARABLE --expected-differences withheld --explanation-state NOT_COMPARABLE --review-html review.html
python -I -S -B "$repo/tools/preview_reviewer_case.py" --first aggregate --second not-comparable --expected-state NOT_COMPARABLE --expected-differences withheld --explanation-state NOT_COMPARABLE --explanation-html explanation.html
```

1. Give the reviewer **only** `review.html` initially. It contains the
   canonical pair and a copyable note template with its handoff code,
   but no authored claims or answer (not even hidden in its source).
   Tab/Enter to the observation, Tab to the note, Ctrl+End (or move to
   the end), and type an interpretation below the heading. Keep the
   first three lines intact. Before requesting the explanation, Ctrl+A,
   Ctrl+C and paste the whole note into a local plain-text editor. Save
   As a new UTF-8 `.txt` file (at most 8 KiB) in trusted scratch; never
   overwrite an existing file. The page does not save or collect notes.
   Keep the tab open and hand over the note only if you deliberately choose.
2. When the reviewer is ready, provide `explanation.html` separately.
   Open it in another local browser tab, Tab/Enter to its code and compare
   all four groups against the code in the review page. Stop if absent or
   different; do not open the explanation. On a match, Tab to the
   disclosure and press Space, then return to the original tab and note.
   Neither page needs the other file, Python, network or JavaScript.
3. For a deliberate wrong-pair exercise, generate a separate explanation
   for the unavailable selection (see previous section). Its code differs;
   leave its disclosure closed. If desired, the contributor can check two
   copied codes in the terminal with
   `python -I -S -B "$repo/tools/preview_reviewer_case.py" --match-handoff CODE1 CODE2`
   (replace both placeholders with complete displayed codes). Exit 0 means
   equal codes, exit 1 refuses a mismatch, and exit 2 refuses invalid
   syntax. It reads no artifact and creates no file.

#### Check a saved note without an answer

The contributor selects the intended code from the **review-only page**
and a single manually saved fabricated note. For the worked draft above:

```sh
python -I -S -B "$repo/tools/reviewer_note.py" --check "reviewer note.txt" --handoff-code 20BA6163-03B4B29D-20ED4CFB-335E1AE4
```

This standard-library checker can also be copied alone into a trusted
scratch directory; it needs no Sentinel fixtures, guide, HTML or answer
file. It reads one explicitly selected local regular `.txt` (no linked
paths, discovery or writes). UTF-8 with optional BOM and LF or CRLF is
supported. The three fixed header lines must be intact, followed by a
nonempty free-text judgment; remaining text is not scored or interpreted.
No code, filename or judgment is printed. Exit 0 means the note's code
matches the selected code, exit 1 means **do not associate the note with
that case**, and exit 2 means malformed input or invalid selection. For
the deliberate mismatch, use the unavailable case's code
`DB4C5D62-130CA47D-6581C3CC-807EDE39` with the same note; exit 1.
Do not edit the code to make a note pass. This comparison checks pairing
only, not correctness, when the note was written, identity, integrity or
independence. The reviewer must choose to save before revealing; that
ordering cannot be enforced or certified. The file is not automatically
submitted, collected, logged, or uploaded.

The four-group code is a deterministic, 128-bit truncated SHA-256 of the
existing complete fabricated candidate rendering, domain-separated for
this handoff. It changes when that rendering (including the selected
claims or authored excerpt) changes. It is a pairing aid, not a signature,
file integrity check, access control, or proof of independence: codes can
be copied, and the published fabricated examples are already known. The
reviewer makes the decision to stop; static HTML does not enforce it.
Generate both pages from the same intact checkout and inspect the codes
before handing off. If either command fails, retain any earlier file
untouched; do not deliver an incomplete pair or silently overwrite it.

An already existing destination (including a directory or link), an
inconsistent draft, missing parent or path inside the checkout is refused.
Choose a private, trusted, existing local scratch parent, not a shared
or concurrently modified directory. POSIX uses the existing complete-file
hard-link publication. Native Windows uses the same private staged write
and cleanup with same-volume no-replace rename on a fixed local drive;
network paths, linked/reparse directory components and device names are
refused. This is candidate-only: the ordinary aggregate HTML writer and
starter creation remain POSIX-only. There is no direct or replacing
write fallback. An interrupted process can leave a private staging
directory; inspect it yourself, never merge/retry into it automatically.

A candidate with agreeing claims is not acceptance, and generating one
does not update the published exercise. A second person's interpretation
is not authenticated evidence or a new fixture expectation. This route
does not validate arbitrary prose or underlying raw snapshot semantics.

From the checkout root, the focused check uses only the owned restricted
samples and a minimal copied checkout in a freshly created temporary
directory (no original reports or research stack):

```sh
python -I -S -B tools/tests/test_preview_reviewer_case.py -v
python -I -S -B tools/tests/test_reviewer_note.py -v
```

The test exercises success, invalid and contradictory drafts, altered
fabricated copies, read-only terminal behavior, no socket effects, complete
portable stdout parity, and candidate complete-file publication and refusal. Hosted Portfolio showcase runs it on native Windows and POSIX.
