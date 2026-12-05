# Offline recipient: compare two restricted aggregate summaries

This is a count comparison between two existing v1 aggregates, not a
comparison of original recorded rows. The standalone HTML is local,
script-free, and requires no report dependencies, network or account.
Generate it using POSIX Python 3.11–3.14 with only the standard library;
the existing complete-file, no-replace publication boundary stays POSIX-only.
A recipient with a generated HTML file can open it on any ordinary browser,
including Windows, without Python. The existing single-aggregate terminal
route remains available on Windows; this feature does not add a writer there.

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

From the checkout root on POSIX, select a fresh disposable output directory:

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
v1 contract. Exactly one new HTML output is required. No file is created on
validation refusal; the existing writer never replaces an existing name.
Use only trusted local paths. Counts may themselves be sensitive.
No authenticity, findings, assurance or sharing approval is established.

## Maintainer checks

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
