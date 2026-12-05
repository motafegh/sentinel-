"""Maintain the offline independent-review exercise from committed teaching aggregates."""
from __future__ import annotations

import argparse
import importlib.util
from html import escape
from hashlib import sha256
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "agents/src/orchestration"))
from build_reviewer_first_look import STYLE
from reviewer_note import note_template
from coverage_comparison import coverage_summary_pair_html

SAMPLES = ROOT / "agents/examples/reporting-starter"
GUIDE = ROOT / "agents/scripts/AGGREGATE_PAIR_REVIEW.md"
PUBLISHED = ROOT / "docs/reviewer-independent-exercise.html"
CASES = (
    ("a", "aggregate", "What arithmetic difference can you establish for changed recorded state? What cannot be inferred about individual items?"),
    ("b", "unavailable", "Which counts are not established in the second summary? Can you establish any differences? Is this the same as a missing file?"),
    ("c", "not-comparable", "Which second-summary counts are established? What is withheld, and why is this different from the preceding case?"),
)


def _paragraph(source: str, start: str) -> str:
    # Deliberately reuse the existing authored interpretation, not another registry.
    matches = [p for p in source.split("\n\n") if p.startswith(start)]
    if len(matches) != 1:
        raise ValueError("authored explanation missing")
    return " ".join(matches[0].splitlines())


def _header(title, eyebrow, heading, intro, scope, *, separate=None):
    skip = "Skip introduction to the handoff code" if separate == "answer" else "Skip introduction to the exercise"
    step = "Check handoff code" if separate == "answer" else "Observe and record"
    instructions = (
        "Use Tab and Enter to navigate, and Space to open the explanation only after confirming the code."
        if separate == "answer" else
        "Use Tab and Enter to navigate, and type in the labeled notes. To copy a note, focus it and use Ctrl+A then Ctrl+C (or your platform's equivalent)."
    )
    reveal_link = '' if separate else '<li><a href="#explain">Compare with explanations</a></li>'
    code_style = '#handoff-code{overflow-wrap:anywhere}\n' if separate else ''
    return '''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>''' + escape(title) + '''</title>
<style>''' + STYLE + '''
table{table-layout:fixed}th,td{vertical-align:top}
textarea{display:block;width:100%;font:inherit;padding:.6rem;border:1px solid var(--muted);border-radius:.25rem;resize:vertical}
textarea:focus-visible{outline:3px solid #164d83;outline-offset:4px}
label{display:block;font-weight:600;margin-top:1rem}
@media(max-width:480px){th,td{font-size:.9rem;padding:.3rem}}
''' + code_style + '''</style></head><body><main>
<a href="#observe">''' + skip + '''</a>
<header><p class="eyebrow">''' + escape(eyebrow) + '''</p>
<h1 id="top" tabindex="-1">''' + escape(heading) + '''</h1>
<p>''' + escape(intro) + '''</p>
<p>Open this file locally in an existing browser. No installation, account, network or JavaScript is needed. ''' + instructions + ''' The page does not submit, save, collect or score responses; your browser may retain text in its session. Use only fabricated observations.</p>
<nav aria-label="Review steps"><ol><li><a href="#observe">''' + step + '''</a></li>''' + reveal_link + '''</ol></nav>
</header>
<h2 id="observe" tabindex="-1">Step 1 — ''' + step + '''</h2>
<p>''' + escape(scope) + '''</p>
'''


def _case_section(index, anchor, first, second, prompt, *, template=""):
    document = coverage_summary_pair_html(first, second)
    # Retain the canonical state headings and entire table, without the
    # explanatory prose: the reviewer interprets these before the reveal.
    states = re.findall(r"<h2>(?:First|Second) comparison state: [A-Z_]+</h2>", document)
    tables = re.findall(r"<table>.*?</table>", document, re.DOTALL)
    if len(states) != 2 or len(tables) != 1:
        raise ValueError("unsupported canonical pair wrapper")
    content = "".join(states).replace("<h2>", "<h3>").replace("</h2>", "</h3>") + tables[0]
    return f'''<section aria-labelledby="{anchor}">
<h2 id="{anchor}" tabindex="-1">Case {index}</h2>
<div class="example">{content}</div>
<label for="note-{anchor}">{escape(prompt)}</label>
<textarea id="note-{anchor}" rows="{7 if template else 4}" autocomplete="off" spellcheck="false">{escape(template)}</textarea>
</section>
'''


REVEAL_START = '''<p class="next"><a href="#explain">I have recorded my interpretation — continue to explanations</a></p>
<section aria-labelledby="explain">
<h2 id="explain" tabindex="-1">Step 2 — Compare with explanations</h2>
<p>Keep your notes above. Open each disclosure with Enter or Space only when ready. These are explanations of the authored teaching cases, not accepted ground truth about any real system.</p>
'''


def _footer(label):
    return '''<p>Compare your own wording with these explanations. Could a reader distinguish an established zero, an unavailable count, and a withheld comparison? Revise your note if you wish; there is no submission or score.</p>
<p>These are fabricated recorded-state counts, not findings, authentication, assurance or permission to share. No item-level transitions, equal population, or execution can be inferred from differences between summaries.</p>
<p><a href="#top">Return to beginning</a></p>
</section><footer>''' + escape(label) + '''</footer>
</main></body></html>
'''


def generate() -> bytes:
    guide = GUIDE.read_text(encoding="utf-8")
    explanations = (
        _paragraph(guide, "Both selected summaries are internally COMPARABLE."),
        _paragraph(guide, "UNAVAILABLE has no established counts."),
        _paragraph(guide, "A missing file is different from a valid UNAVAILABLE aggregate."),
    )
    first = json.loads((SAMPLES / "before.json").read_bytes())
    parts = [_header(
        "Sentinel | Independent offline review",
        "Sentinel / Fabricated learning examples",
        "Independent review: three restricted summary pairs",
        "Inspect the three pairs and write your own interpretations before revealing any explanation. All four inputs are the committed fabricated starter aggregates, schema v1. No original reports or research software are required.",
        "In each pair, First is the same fabricated baseline. Second is a different shipped summary. A difference is second minus first, where established. The labels do not establish chronology or equal populations.",
    )]
    for index, (anchor, sample, prompt) in enumerate(CASES, 1):
        parts.append(_case_section(index, anchor, first,
                                   json.loads((SAMPLES / f"{sample}.json").read_bytes()), prompt))
    # The two withheld cases share an existing authored explanation; give the
    # reviewer the missing-file distinction and both states without relabeling.
    parts.append(REVEAL_START)
    parts.append(f'''<details><summary>Reveal case 1 — arithmetic change</summary>
<p>Source: fabricated before.json and aggregate.json (old-to-old and old-to-new teaching summaries).</p>
<p>{escape(explanations[0])}</p>
<p><a href="#note-a">Return to your case 1 notes</a></p></details>
<details><summary>Reveal cases 2 and 3 — withheld differences</summary>
<p>Source: fabricated unavailable.json (one status map omitted) and not-comparable.json (the authored scope-mismatch pair), each compared with before.json.</p>
<p>{escape(explanations[1])}</p>
<p>{escape(explanations[2].splitlines()[0].partition(". ")[0] + ".")} A missing file is refused; this exercise uses a valid unavailable summary.</p>
<p><a href="#note-b">Return to case 2 notes</a> · <a href="#note-c">Return to case 3 notes</a></p></details>
''' + _footer("Independent offline review / fabricated metadata only"))
    return "".join(parts).encode("utf-8")



def _candidate_claims(first, second, state, differences, explanation_state, explanation):
    return f'''<p>Source: fabricated {escape(first)}.json and {escape(second)}.json.</p>
<p>Draft claim: {escape(state)}; differences {escape(differences)}; explanation {escape(explanation_state)}.</p>
<p>Authored explanation excerpt (AGGREGATE_PAIR_REVIEW.md): {escape(explanation)}</p>
<p>Claims agree with the canonical projection and applicable authored group expectations. Review the excerpt in context; this candidate has not been accepted or published.</p>
'''


def candidate_html(left, right, first, second, state, differences, explanation_state, explanation):
    """Compose one already validated draft using the same static exercise components."""
    return (
        _header(
            "Sentinel | Candidate offline review",
            "Sentinel / Draft candidate / Fabricated metadata only",
            "Candidate preview — not published or accepted",
            "Inspect this single fabricated teaching pair and record your interpretation before revealing the contributor's validated draft claims and authored explanation. No original reports or research software are required.",
            "A difference is second minus first, where established. The labels do not establish chronology or equal populations.",
        )
        + _case_section(1, "a", left, right,
                        "Which counts and arithmetic differences are established or withheld? What cannot be inferred from this pair?")
        + REVEAL_START
        + f'''<details><summary>Reveal candidate claims and authored explanation</summary>
{_candidate_claims(first, second, state, differences, explanation_state, explanation)}<p><a href="#note-a">Return to your candidate notes</a></p></details>
'''
        + _footer("Candidate offline review / fabricated metadata only / not published")
    ).encode("utf-8")

def handoff_html(left, right, first, second, state, differences, explanation_state, explanation, *, answer):
    """Split the existing candidate; the matching code is not an authenticity check."""
    candidate = candidate_html(left, right, first, second, state, differences, explanation_state, explanation)
    digest = sha256(b"sentinel-fabricated-handoff-v1\0" + candidate).hexdigest()[:32].upper()
    key = "-".join(digest[i:i + 8] for i in range(0, 32, 8))
    match = (
        f'<p>Handoff code: <strong id="handoff-code">{key}</strong></p>\n'
        '<p>Compare all four groups with the code on the other page. If either code is missing or differs, stop: do not use the explanation. '
        'Matching codes identify the intended generated draft only; they do not authenticate either file or establish blind independence.</p>\n'
    )
    if answer:
        # Same shared static shell and authored claims; no notes or duplicated table.
        document = _header(
            "Sentinel | Separate candidate explanation",
            "Sentinel / Draft candidate / Fabricated metadata only",
            "Separate explanation — open only after recording your interpretation",
            "Keep the review-only page open. Compare the handoff codes before reading the claims below.",
            "Confirm the code before opening the disclosure.", separate="answer",
        ) + match + '''<section aria-labelledby="explain">
<h2 id="explain" tabindex="-1">Check the code, then reveal</h2>
<details><summary>Reveal candidate claims and authored explanation only if codes match</summary>
''' + _candidate_claims(first, second, state, differences, explanation_state, explanation) + "</details>\n" + _footer(
            "Separate candidate explanation / fabricated metadata only / not published")
    else:
        document = _header(
            "Sentinel | Review-only candidate",
            "Sentinel / Draft candidate / Fabricated metadata only",
            "Review-only candidate — not published or accepted",
            "Inspect this single fabricated teaching pair and record your interpretation. The contributor's claims and authored explanation are not in this file. No original reports or research software are required.",
            "A difference is second minus first, where established. The labels do not establish chronology or equal populations.",
            separate="review",
        ) + match + _case_section(
            1, "a", left, right,
            "Which counts and arithmetic differences are established or withheld? What cannot be inferred from this pair? Keep the first three lines; press Ctrl+End (or move to the end) and type your judgment below the heading.",
            template=note_template(key),
        ) + '''<section aria-labelledby="next">
<h2 id="next" tabindex="-1">Step 2 — Save your note before requesting the explanation</h2>
<p>Focus the note, select all and copy it (Ctrl+A then Ctrl+C, or your platform's equivalent). Paste the complete text into a local plain-text editor and save as a new UTF-8 .txt file (at most 8 KiB). Keep the header, code and judgment together. Do this before opening any explanation; do not replace an existing file. The page does not save the file for you.</p>
<p>Only hand over the fabricated note deliberately. The contributor can check its pairing code without an explanation; this does not verify your judgment, timing, authorship or independence.</p>
<p>Keep this page and your note open. When ready, ask the contributor for the separate explanation file. Open it locally in another tab and compare the entire handoff code before revealing its contents. A known public fabricated example is not a blind review.</p>
<p>These are fabricated recorded-state counts, not findings, authentication, assurance or permission to share. No item-level transitions, equal population, or execution can be inferred from differences between summaries.</p>
<p><a href="#note-a">Return to your candidate notes</a> · <a href="#top">Return to beginning</a></p>
</section><footer>Review-only candidate / fabricated metadata only / not published</footer>
</main></body></html>
'''
    return document.encode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--output", type=Path, help="new HTML destination (maintainer only)")
    args = parser.parse_args()
    try:
        data = generate()
        if args.check:
            if PUBLISHED.read_bytes() != data:
                raise ValueError("exercise bytes differ")
            print("Independent exercise matches committed aggregates and authored guide.")
        else:
            if args.output.suffix.lower() != ".html":
                raise ValueError("select an HTML destination")
            spec = importlib.util.spec_from_file_location("exercise_writer", ROOT / "agents/scripts/render_report.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module._write_new(args.output, data)
    except (OSError, ValueError, KeyError, TypeError):
        print("Independent exercise generation/check refused.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
