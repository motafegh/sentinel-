# Offline recipient: compare two restricted aggregate summaries

This is a count comparison between two existing v1 aggregates, not a
comparison of original recorded rows. The terminal view works with native
Windows or POSIX Python 3.11–3.14 and only the standard library. It prints to
stdout; it creates no files. Neither view needs report dependencies, network
or an account. The optional standalone HTML is local and script-free.
Generate aggregate HTML using native Windows or POSIX Python 3.11–3.14
with only the standard library; publication stages complete bytes without replacement.
A recipient with a generated HTML file can open it on any ordinary browser,
including Windows, without Python. The single-aggregate terminal route remains
unchanged; both single and paired aggregate HTML support native Windows.

## Fabricated reviewer journey

The starter sample directory contains the original `aggregate.json` and
three additional small teaching aggregates from the same two owned fabricated
coverage fixtures. `before.json` compares the old fixture to itself,
`aggregate.json` compares the old and new fixture as before,
`unavailable.json` omits one status map, and `not-comparable.json` selects
the existing scope-mismatch pair. The latter two illustrate distinct states.
The labels "before" and "after" here describe a teaching exercise, not
authenticated chronology. No underlying source, report or row identity is
included in any recipient artifact.

### Native Windows or POSIX: terminal receipt

From a plain Windows checkout in PowerShell, with already installed native
Python and the committed samples (no sender or generation step):

```powershell
Set-Location -LiteralPath 'C:\path with spaces\sentinel-'
$samples = 'agents/examples/reporting-starter'
py -3 -I -S -B 'agents/scripts/render_report.py' --receive-aggregate "$samples/before.json" --compare-with "$samples/aggregate.json" --terminal
py -3 -I -S -B 'agents/scripts/render_report.py' --receive-aggregate "$samples/before.json" --compare-with "$samples/unavailable.json" --terminal
py -3 -I -S -B 'agents/scripts/render_report.py' --receive-aggregate "$samples/before.json" --compare-with "$samples/not-comparable.json" --terminal
```

If the launcher is absent, use the installed native `python.exe`. On POSIX
use `python -I -S -B` with the same relative paths and options. No WSL,
browser, original report or output file is needed.

The compact text uses the same validated count rows and difference rule as
HTML. For example, `Changed recorded state: 0 | 2 | +2` means first count,
second count, and difference (second minus first). A valid unavailable
summary displays `Not established`; a valid not-comparable summary retains
established zero presence counts, but withholds every difference. You can
read or select the text in the terminal without redirecting stdout.
Native Windows text streams use CRLF; the content matches POSIX LF output.

A missing selected file is refused (exit 2, empty stdout), not treated as
an unavailable summary:

```powershell
py -3 -I -S -B 'agents/scripts/render_report.py' --receive-aggregate "$samples/before.json" --compare-with "$samples/absent.json" --terminal
```

Malformed or unsupported aggregate inputs are likewise refused without
echoing raw contents, and two references to the same file are refused.
Use only explicitly selected local files. Do not request both `--terminal`
and `--output`.

### Review three ordered aggregate snapshots offline

Explicitly select three distinct local restricted v1 summaries, in the
order to review them. For example, using the committed fabricated samples:

```powershell
$samples = 'agents/examples/reporting-starter'
py -3 -I -S -B agents/scripts/render_report.py --receive-aggregate "$samples/before.json" --compare-with "$samples/aggregate.json" --then "$samples/unavailable.json" --terminal
```

On POSIX use `python -I -S -B`. Two separate adjacent comparisons appear:
snapshot 1 to 2, then snapshot 2 to 3. The first has changed count 0 to 2
(+2); the second has 2 to Not established, with all differences withheld.
Replace the third selection with `not-comparable.json` to see established
zero presence counts alongside withheld differences. The order is chosen
by the reader, not authenticated chronology. Do not combine differences,
infer per-item transitions or treat a withheld count as zero.

Every input is bounded to 4 KiB and validated before either comparison is
printed. Duplicate files, invalid schemas, missing files or excess selections
refuse with empty stdout. For a standalone offline browser review on native
Windows or POSIX, use the same command with `--output "$scratch/three.html"` instead of
`--terminal`, selecting a new destination in an existing trusted scratch
directory outside the checkout. Both adjacent tables appear in one static
document with keyboard links to each section. To use it as a paper review
sheet, open the local HTML and choose the browser's Print preview (Ctrl+P).
Select A4 or Letter, normal scale, and **disable browser headers and
footers** so the browser does not add a local file URL or date. The print
layout starts each adjacent pair on a separate page, with three blank
judgment lines and the interpretation limits visible even if the screen
disclosure is closed. Do not combine the differences or infer chronology
or individual transitions. No response is collected.

Both are validated before
publication; an existing destination is refused. No triage or row filters
are supported for three inputs. The original one- and two-file modes are
unchanged; terminal review creates no files.

### Focus the terminal view on selected count groups

Add `--rows changed`, `--rows missing`, or `--rows not-comparable` only
to an explicit two-aggregate `--terminal` command. Repeat distinct
selectors for their union; the original order is retained and overlapping
groups appear once. Without any selector the original five-group view is
unchanged. HTML and single-aggregate receipt do not accept this option.

| Selector | Count groups included |
| --- | --- |
| `changed` | A nonzero, established arithmetic difference (positive or negative). |
| `missing` | Old-only/new-only groups with a positive presence count on either side, or every count group when either summary is UNAVAILABLE. |
| `not-comparable` | The withheld group when either side has a positive withheld count, or every group when either summary is NOT_COMPARABLE (all arithmetic is withheld). |

These are presentation selections, not original item filters. A recorded
absence count is not an unavailable count; an established zero is not a
missing or withheld value. A positive withheld count can have a zero
arithmetic difference. When a summary is UNAVAILABLE its counts remain
Not established; when NOT_COMPARABLE the changed/unchanged counts remain
Not established and available presence/withheld counts stay numeric.
No arithmetic is manufactured from an absent count. The two summary
states, scope limitations, and displayed-group total remain visible; a
zero-match view is not evidence that all underlying counts are zero.

For a mixed fabricated example using only the shipped summaries:

```sh
samples=agents/examples/reporting-starter
python -I -S -B agents/scripts/render_report.py --receive-aggregate "$samples/before.json" --compare-with "$samples/aggregate.json" --terminal --rows missing --rows not-comparable
python -I -S -B agents/scripts/render_report.py --receive-aggregate "$samples/before.json" --compare-with "$samples/not-comparable.json" --terminal --rows changed
```

The first displays old-only, new-only and withheld counts while omitting
the two other groups; the second reports no matching groups, not zero
changed items. The native focused tests also construct a disposable
fabricated mixed pair with changed 0 to 2, old-only 0 to 1, unchanged
5 to 5, new-only 0 to 0 and withheld 6 to 6. Its three selectors together
show changed, old-only and withheld (including its established zero
difference), not the unchanged or zero-presence groups. No shipped
sample is edited. Invalid selectors, duplicates, missing files and
inconsistent aggregate schemas refuse without partial output.

### Browser-only count-group triage

A sender can explicitly generate one self-contained page from the shipped
mixed fabricated pair using the existing POSIX publication boundary:

```sh
scratch="$(mktemp -d)"
samples=agents/examples/reporting-starter
python -I -S -B agents/scripts/render_report.py \
  --receive-aggregate "$samples/before.json" \
  --compare-with "$samples/aggregate.json" --triage --output "$scratch/triage.html"
```

Give the recipient only the generated HTML. Open it offline in a browser;
no terminal, Python or JavaScript is required for receipt. Tab to the skip
link and press Enter, then Tab to a category link and press Enter. Read its
count table and use its return link to choose another category. The three
sections use the same selectors as the terminal: changed (5 groups),
missing (2), and not-comparable (1) for this fabricated pair. Overlapping
groups can appear in multiple sections. The full comparison and limitations
remain available. Zero is numeric; unavailable counts and withheld
differences are explicitly Not established. Empty sections say no groups
match rather than asserting zero. `--triage` is only for explicit paired
HTML output; it neither replaces the default page nor changes `--rows`.

#### Native Windows: named fabricated triage shortcut

From an intact checkout, use installed native Python and a new trusted local
fixed-drive scratch directory outside the checkout:

```powershell
$scratch = Join-Path $env:TEMP ('Sentinel triage ' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $scratch | Out-Null
$dest = Join-Path $scratch 'triage page.html'
py -3 -I -S -B tools/preview_reviewer_case.py --triage-html --first before --second aggregate --output "$dest"
```

The named operands are built-in fabricated samples only; no input paths
are accepted. This uses the existing candidate staged no-replace writer
and produces identical bytes to the POSIX triage command above. Repeating
the command at the same destination refuses without replacing it. The same trusted local staged boundary also supports explicit single-aggregate HTML.

### Offline fabricated practice packet (Windows or POSIX)

Select a new ZIP destination in an existing trusted scratch directory outside
the checkout, using native Python with the same isolation flags:

```sh
python -I -S -B tools/preview_reviewer_case.py --practice-packet --first before --second aggregate --output "$scratch/practice.zip"
```

Extract all three files into a fresh empty local folder and open
`START-HERE.html`. Follow its local comparison link, then edit
`judgment.txt` in a local text editor. Keep the pair code and header.
No authored answer, raw report, executable script or installation is included.
The ZIP is deterministic, and an existing destination is refused. The pair code
associates the note with the ordered comparison bytes, not authenticity or independence.

#### Facilitator preflight (before sharing)

```sh
python -I -S -B tools/preview_reviewer_case.py --check-practice-packet --first before --second aggregate --packet "$scratch/practice.zip"
```

Select exactly one existing local ZIP and the intended ordered built-in pair.
The check is read-only, without extraction or HTML execution. It refuses
packets above 64 KiB, missing or extra members, noncanonical payloads or ZIP
envelopes. Use an unedited generated packet, before a reviewer fills the note.
Success establishes consistency with local canonical generation only, not
authenticity, safety or approval to share.

### Check a completed practice note (facilitator)

After the recipient saves their own fabricated judgment locally, select the
same ordered built-in pair and the saved note explicitly:

```sh
python -I -S -B tools/preview_reviewer_case.py --check-practice-note --first before --second aggregate --note "$scratch/judgment.txt"
```

On Windows use `py -3 -I -S -B` and the selected local note path.
Exit 0 means the nonempty note has the canonical pair code; exit 1 means
a different pair; exit 2 means a refused selection or invalid/blank note.
Select `--second unavailable` instead to see the mismatch with the same
completed note. The check reads only the selected built-in aggregates and
bounded UTF-8 note, computes the existing pair code in memory, and neither
opens the explanation nor prints the judgment, code or path. No output files
are created. Pairing does not establish correctness, authenticity, timing
or independence. Use only trusted local fabricated practice notes.

### Three-snapshot fabricated practice packet

The default built-in lesson selects `before`, `aggregate`, then
`unavailable`. Generate the reviewer ZIP and the separate facilitator
answer key with two explicit no-replace commands:

```sh
python -I -S -B tools/preview_reviewer_case.py --three-practice-packet --output "$scratch/three.zip"
python -I -S -B tools/preview_reviewer_case.py --three-practice-key --output "$scratch/facilitator-key.txt"
```

On Windows use `py -3 -I -S -B`. Keep the key outside the recipient
folder. Give the reviewer only the ZIP; extract it into an empty local
folder, open START-HERE.html, follow the review link and record two
separate judgments on the printed sheet or paper. No Python, network
or key is necessary for receipt. Disable browser headers and footers
when printing. The facilitator can later compare the practice code in
the entry page with the separate key and discuss each canonical pair
individually. The code associates materials, not authenticity or
independence; no judgment is scored or collected. Neither command
accepts input paths. The pair packet
commands and bytes are unchanged.

For the second lesson, explicitly select the same case for both files:

```sh
python -I -S -B tools/preview_reviewer_case.py --three-practice-packet --case not-comparable --output "$scratch/counts.zip"
python -I -S -B tools/preview_reviewer_case.py --three-practice-key --case not-comparable --output "$scratch/counts-key.txt"
```

This selects the committed `before`, `aggregate`, and `not-comparable`
summaries. Some counts in the final snapshot are visible, but the evidence
does not support arithmetic differences. The practice code differs from
the default case; check it before consulting the key. Explicit
`--case unavailable` is identical to omitting the option. Repeated case
options and unknown names are refused. Both cases use the same canonical
renderer and no-replace writer.

#### Three-snapshot facilitator preflight

Select the case and both files before handing out the reviewer ZIP.

```sh
python -I -S -B tools/preview_reviewer_case.py --check-three-practice-packet --case not-comparable --packet "$scratch/counts.zip" --key "$scratch/counts-key.txt"
```

For the original packet, select `--case unavailable` and use the original
ZIP and key. Each selected file is bounded to 64 KiB. Exit 0 means the ZIP
and separate key match canonical generation byte for byte. Exit 2 reports
a short refusal reason, including a wrong key, changed content, unexpected
ZIP members, or unreadable files. The check is read-only and runs offline.
It does not extract the ZIP, open a page in a browser, print key contents,
or establish authenticity.

### Standalone text comparison (Windows or POSIX)

```sh
python -I -S -B tools/preview_reviewer_case.py --comparison-text --first before --second unavailable --output "$scratch/comparison.txt"
```

Open the generated UTF-8 plain text in any text editor. The recipient needs
neither Python nor a browser. The ordered pair code matches the corresponding
practice packet; it is not authentication. Numeric zero, unavailable counts
and withheld differences retain the canonical terminal distinctions. No
answer or raw detail is included. Select a previously absent text destination
in trusted scratch outside the checkout.

### Optional native Windows or POSIX HTML receipt

On Windows, from a plain checkout with native Python, select a fresh trusted
local fixed-drive scratch directory outside the checkout (no linked path components):

```powershell
$scratch = Join-Path $env:TEMP ('Sentinel pair ' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $scratch | Out-Null
$samples = 'agents/examples/reporting-starter'
py -3 -I -S -B agents/scripts/render_report.py --receive-aggregate "$samples/before.json" --compare-with "$samples/aggregate.json" --output "$scratch/pair.html"
```

Repeating the command refuses the existing output without replacing it.
On POSIX, select a fresh disposable output directory:

```sh
scratch="$(mktemp -d)"
samples=agents/examples/reporting-starter
python -I -S -B agents/scripts/render_report.py \
  --receive-aggregate "$samples/before.json" \
  --compare-with "$samples/aggregate.json" --output "$scratch/pair.html"
```

Open `pair.html` locally. Tab to the skip link, press Enter, inspect the
table, Tab to the limitations disclosure, press Space, then Tab and Enter
to return to the beginning. The table has a caption, column and row headers,
visible focus, and no script-driven controls.

| Group | First | Second | Difference (second minus first) |
| --- | ---: | ---: | ---: |
| Changed recorded state | 0 | 2 | +2 |
| Unchanged recorded state | 5 | 1 | -4 |
| Old only | 0 | 1 | +1 |
| New only | 0 | 1 | +1 |
| Comparison withheld | 6 | 7 | +1 |

Both selected summaries are internally COMPARABLE. The numbers differ.
The recipient cannot establish whether the underlying populations are equal,
which items changed, or whether any execution occurred. In particular, +2
does not mean two newly changed items, and a zero difference does not mean
identical items. Do not add the summaries or treat counts as rates.

Try the two valid withheld cases:

```sh
python -I -S -B agents/scripts/render_report.py \
  --receive-aggregate "$samples/before.json" \
  --compare-with "$samples/unavailable.json" --output "$scratch/unavailable.html"
python -I -S -B agents/scripts/render_report.py \
  --receive-aggregate "$samples/before.json" \
  --compare-with "$samples/not-comparable.json" --output "$scratch/not-comparable.html"
```

UNAVAILABLE has no established counts. NOT_COMPARABLE has two established
zero presence counts and one withheld pair, but no established changed or
unchanged count. In both cases the view withholds every arithmetic difference
rather than treating absent or withheld comparisons as changes or zeros.

A missing file is different from a valid UNAVAILABLE aggregate. This
command refuses with exit 2 and no output:

```sh
python -I -S -B agents/scripts/render_report.py \
  --receive-aggregate "$samples/before.json" \
  --compare-with "$scratch/absent.json" --output "$scratch/refused.html"
```

An unsupported version or malformed artifact is also refused, without
printing its contents. Both files must be distinct explicitly selected
regular JSON files (at most 4 KiB each), valid under the same closed canonical
v1 contract. Select either `--terminal` for stdout only or exactly one new
HTML output (Windows or POSIX). No file is created on validation refusal; the
existing writer never replaces an existing name.
Use only trusted local paths. Counts may themselves be sensitive.
No authenticity, findings, assurance or sharing approval is established.

## Maintainer checks

For a native standard-library check, run:

```powershell
py -3 -I -S -B 'agents/tests/test_reporting_starter_samples.py' -v
```

On POSIX use `python -I -S -B`. The pair tests check exact content across
platforms (after native newline encoding), all three states, reversed and
equal counts, missing/malformed/unsupported/oversized inputs, duplicate
selection, and no side effects; subprocess audit hooks deny writes and
socket operations. The same tests run in the existing Windows and Linux CI
jobs. Single and paired HTML checks use exact POSIX byte digests, existing-output
refusal, and staged interruption/conflict checks.


With the provisioned reporting interpreter (Pydantic v2) on POSIX, the
following regenerates expected bytes in memory from the fixed fixture pair,
then runs the recipient with `-I -S -B` in a disposable minimal checkout
containing only the reader modules and selected restricted samples.
It also tests malformed and missing operands, unsupported versions,
unexpected fields, bounded input, no-replace, zero/reversed differences,
and exact output determinism. The hosted Linux isolation step additionally
runs the existing single-recipient regressions.

```sh
python -I -B agents/tests/test_aggregate_pair.py -v
```

Optional browser proof with an existing Chromium/Chrome and Node 22+:
```sh
node tools/tests/check_aggregate_pair_browser.cjs /path/to/chromium "$scratch/pair.html"
```
The checker creates a disposable browser profile, connects only to loopback
DevTools, disables page script execution and emulates offline page networking.
It verifies actual keyboard navigation, reflow at 320/375/768 CSS pixels,
the count row and absence of page network/subresource requests.
No browser installation or browser research-stack dependency is required for
the recipient. The checker is optional and does not change project dependencies.
