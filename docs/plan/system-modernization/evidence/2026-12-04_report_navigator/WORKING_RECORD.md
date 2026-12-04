# Offline report navigator (2026-12-04)

Plan: exact af79d149 baseline; extend existing HTML presentation with stable overview/reasons/checks/verdict anchors, native keyboard controls for recorded-state filtering, a review group including explicit incomplete scope receipts, counts and first-match navigation, clear and empty result. All rows and native links remain available without script. Preserve report/assessment/verdict/status semantics; filters are reading aids, not eligibility or completeness decisions. Use fabricated report metadata and ordinary text only; isolate local tests, compare actual baseline/candidate HTML via existing offline Chromium if available, no new dependencies or primary checkout changes. Publish one bounded product increment; S4-G08 remains open.

## Implementation

Baseline exact published main af79d14998b9c6264c46da03d6a4e1a87c51f5c9; exact push runs 47378618851 (Handbook), 47378619077 (Portfolio), 47378618746 (AGENTS CPU research), 47378618779 (Security hygiene) independently observed success. Existing visualizer.py had the evidence table and overall coverage but no in-page anchors, filter, jump action or keyboard route to individual checks. Extend the existing renderer only: sticky semantic navigation, focusable section headings, stable SHA-256-derived row IDs (key identity, independent of order), native labeled select with counts for each state and two navigation groups, first matching row focus, per-row return link, live visible count, empty message and clear/reset. All original rows remain in HTML and no JS is required to read them or follow section links. Controls are hidden until script initializes. No raw metadata becomes a selector/ID. No schema, evidence eligibility, execution state, assessment, verdict or analysis changes. Recorded completion is CLEAN/SUCCEEDED/COMPLETED as already rendered; Needs review includes other rendered states and explicitly present incomplete/unrecognized phase scope. These groups may overlap; scope absence is not inferred as a gap for every tool, and row totals are not a planned roster. Scope review is a presentation flag, not a coverage calculation. Existing hotspot card behavior retained.

## Actual keyboard-driven before/after

A disposable WSL checkout at the exact baseline generated both actual renderer outputs from the same fabricated state: ordinary text, overall INCONCLUSIVE, coverage INCOMPLETE, 60 repeated fabricated reasons to make the panel long, 13 check rows (including two absent core references; one completed check with one missing requested detector; unavailable, failed, policy skip, not-run, unknown and six recorded completions). Four ordinary fabricated completed extra checks. Input deep equality unchanged. Baseline HTML SHA-256 df1415f81d1e2a28bdc869c5c62aeccb4ba1d84f2b562d5faa884379c777716c; candidate HTML SHA-256 3cfecac54e515c8cd00f0a8ac8ac913af2767ea29d8889817bb03523bbec7592. Both exact documents transferred as gzip/base64 text into the isolated browser environment and verified against these hashes before testing. No actual report or artifact used. WSL lacked browser/Playwright; isolated validation container had Chromium 144.0.7559.96 and Playwright. Direct file navigation was blocked by that browser's administrative policy; loaded the exact HTML text into an empty document with page.set_content instead. Browser launched under unshare -Urn, offline context, nonlocal requests blocked, no external content. This tests browser DOM, native keyboard behavior, focus and filtering, not desktop file-opening policy or every browser/screen reader.

| Actual keyboard exercise (1100 x 650 viewport) | Observed result |
|---|---|
| Baseline eight Tab presses | Only panel/body focus, no section links or filter; all 13 rows present |
| Candidate Tab three times, Enter on Checks, Tab | Check heading focus then labeled select focus |
| ArrowDown from All checks | Needs review: 8/13, including completed partial-scope row |
| Tab to Clear, Tab to First matching check, Enter | Missing ml row focused directly |
| Tab to row return link, Enter | Overview heading focused, panel scrollTop 0 |
| Shift+Tab twice, Enter on Checks, Tab, ArrowDown from review | Recorded completion 6/13, overlap retained |
| ArrowDown to CLEAN (0 in this fabricated report) | 0/13, explicit empty message, first-match disabled |
| Tab to Clear filter, Enter | 13/13 restored, focus returned to select |
| Native select End then ArrowUp to MISSING | 2/13; first-match and return focus passed |
| JavaScript disabled | 13/13 visible, filter controls hidden, native Checks and row return anchors navigate |

No page errors in the main candidate exercise. Actual browser screenshot inspected: focus outline on filter, visible count, sticky navigation, readable labels. No assistive-technology conformance claim. Reproduce using the existing generate_hotspot_html interface with fabricated state described above and a local provisioned browser; run the keyboard steps in order, verify visible table row count, activeElement and URL fragment. No installation or network needed for the report. Existing saved HTML is not modified automatically.

## Scoped regression receipt

WSL Python 3.12.3, pytest 8.4.2, pre-provisioned AGENTS interpreter, scratch HOME, minimal env, disabled pytest plugin autoload/cache, isolated network namespace, explicit agents/pyproject.toml and confcutdir agents/tests. Selected only agents/tests/test_visualizer_coverage.py: 36 passed in 0.19s (29 prior coverage tests and seven new navigation/phase-scope cases). Added tests check unique/stable anchor IDs, resolved links, labels/counts, unfiltered initial markup, live region, unchanged state/assessment, overlapping groups, malformed scope and no fabricated roster. No existing broad graph-node fixtures run. Git diff --check passed. Candidate CI is separate from local regression and browser evidence. S4-G08 remains open; no production, workflow, runtime, real artifact, target or analysis changes. Primary checkout observed read-only at c90ba055 with nine existing status entries. Disposition: OFFLINE_REPORT_NAVIGATOR_IMPLEMENTED_AND_KEYBOARD_VERIFIED_BOUNDED.

Exact candidate Git blobs: renderer 1d8b3874c75118b70f0701453dfd18ffbfe76742; tests 813c0909355a7151e4a9acd9cee1c293311cab85.
