"""Maintain the offline independent-review exercise from committed teaching aggregates."""
from __future__ import annotations

import argparse
import importlib.util
from html import escape
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "agents/src/orchestration"))
from build_reviewer_first_look import STYLE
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


def generate() -> bytes:
    guide = GUIDE.read_text(encoding="utf-8")
    explanations = (
        _paragraph(guide, "Both selected summaries are internally COMPARABLE."),
        _paragraph(guide, "UNAVAILABLE has no established counts."),
        _paragraph(guide, "A missing file is different from a valid UNAVAILABLE aggregate."),
    )
    first = json.loads((SAMPLES / "before.json").read_bytes())
    parts = ['''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Sentinel | Independent offline review</title>
<style>''' + STYLE + '''
table{table-layout:fixed}th,td{vertical-align:top}
textarea{display:block;width:100%;font:inherit;padding:.6rem;border:1px solid var(--muted);border-radius:.25rem;resize:vertical}
textarea:focus-visible{outline:3px solid #164d83;outline-offset:4px}
label{display:block;font-weight:600;margin-top:1rem}
@media(max-width:480px){th,td{font-size:.9rem;padding:.3rem}}
</style></head><body><main>
<a href="#observe">Skip introduction to the exercise</a>
<header><p class="eyebrow">Sentinel / Fabricated learning examples</p>
<h1 id="top" tabindex="-1">Independent review: three restricted summary pairs</h1>
<p>Inspect the three pairs and write your own interpretations before revealing any explanation. All four inputs are the committed fabricated starter aggregates, schema v1. No original reports or research software are required.</p>
<p>Open this file locally in an existing browser. No installation, account, network or JavaScript is needed. Use Tab and Enter to navigate, and type in the labeled notes. To copy a note, focus it and use Ctrl+A then Ctrl+C (or your platform's equivalent). The page does not submit, save, collect or score responses; your browser may retain text in its session. Use only fabricated observations.</p>
<nav aria-label="Review steps"><ol><li><a href="#observe">Observe and record</a></li><li><a href="#explain">Compare with explanations</a></li></ol></nav>
</header>
<h2 id="observe" tabindex="-1">Step 1 — Observe and record</h2>
<p>In each pair, First is the same fabricated baseline. Second is a different shipped summary. A difference is second minus first, where established. The labels do not establish chronology or equal populations.</p>
''']
    for index, (anchor, sample, prompt) in enumerate(CASES, 1):
        document = coverage_summary_pair_html(first, json.loads((SAMPLES / f"{sample}.json").read_bytes()))
        # Retain the canonical state headings and entire table, without the
        # explanatory prose: the reviewer interprets these before the reveal.
        states = re.findall(r"<h2>(?:First|Second) comparison state: [A-Z_]+</h2>", document)
        tables = re.findall(r"<table>.*?</table>", document, re.DOTALL)
        if len(states) != 2 or len(tables) != 1:
            raise ValueError("unsupported canonical pair wrapper")
        content = "".join(states).replace("<h2>", "<h3>").replace("</h2>", "</h3>") + tables[0]
        parts.append(f'''<section aria-labelledby="{anchor}">
<h2 id="{anchor}" tabindex="-1">Case {index}</h2>
<div class="example">{content}</div>
<label for="note-{anchor}">{escape(prompt)}</label>
<textarea id="note-{anchor}" rows="4" autocomplete="off" spellcheck="false"></textarea>
</section>
''')
    # The two withheld cases share an existing authored explanation; give the
    # reviewer the missing-file distinction and both states without relabeling.
    parts.append('''<p class="next"><a href="#explain">I have recorded my interpretation — continue to explanations</a></p>
<section aria-labelledby="explain">
<h2 id="explain" tabindex="-1">Step 2 — Compare with explanations</h2>
<p>Keep your notes above. Open each disclosure with Enter or Space only when ready. These are explanations of the authored teaching cases, not accepted ground truth about any real system.</p>
''')
    parts.append(f'''<details><summary>Reveal case 1 — arithmetic change</summary>
<p>Source: fabricated before.json and aggregate.json (old-to-old and old-to-new teaching summaries).</p>
<p>{escape(explanations[0])}</p>
<p><a href="#note-a">Return to your case 1 notes</a></p></details>
<details><summary>Reveal cases 2 and 3 — withheld differences</summary>
<p>Source: fabricated unavailable.json (one status map omitted) and not-comparable.json (the authored scope-mismatch pair), each compared with before.json.</p>
<p>{escape(explanations[1])}</p>
<p>{escape(explanations[2].splitlines()[0].partition(". ")[0] + ".")} A missing file is refused; this exercise uses a valid unavailable summary.</p>
<p><a href="#note-b">Return to case 2 notes</a> · <a href="#note-c">Return to case 3 notes</a></p></details>
<p>Compare your own wording with these explanations. Could a reader distinguish an established zero, an unavailable count, and a withheld comparison? Revise your note if you wish; there is no submission or score.</p>
<p>These are fabricated recorded-state counts, not findings, authentication, assurance or permission to share. No item-level transitions, equal population, or execution can be inferred from differences between summaries.</p>
<p><a href="#top">Return to beginning</a></p>
</section><footer>Independent offline review / fabricated metadata only</footer>
</main></body></html>
''')
    return "".join(parts).encode("utf-8")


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
