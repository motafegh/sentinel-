"""Build/check a self-contained fabricated browser walkthrough; maintainer only."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RENDERER = ROOT / "agents/scripts/render_report.py"
FIXTURES = ROOT / "agents/tests/fixtures/report_comparison"
PUBLISHED = ROOT / "docs/reviewer-first-look.html"

# Fixed educational navigation and prompts; no report-derived identifiers.
CASES = (
    ("change", "1. A recorded state changed", "Find the comparison state and the changed count. What exactly changed?",
     "One recorded-state pair changed within the admitted input scope. The count does not say that a vulnerability appeared or disappeared, or that a check was authenticated."),
    ("unavailable", "2. A comparison is unavailable", "Can you establish a changed count, even if the other snapshot exists?",
     "No. A status map is unavailable, so all five counts are Not established. This is not a zero-count result."),
    ("not-comparable", "3. A pair cannot be compared", "Find the withheld count and explain why it differs from an unavailable comparison.",
     "Both fabricated maps are available, but their recorded dependency input scopes do not match. The pair is withheld; changed and unchanged are Not established, while the two presence counts are zero."),
)

HEADER = '''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sentinel | Offline reviewer first look</title>
<style>
:root{color-scheme:light;--ink:#202124;--muted:#4e5864;--line:#c5cbd2;--link:#164d83}
*{box-sizing:border-box}body{margin:0;padding:1.5rem;background:#fff;color:var(--ink);font:1rem/1.6 system-ui,sans-serif}
main{max-width:48rem;margin:auto}h1{font-size:clamp(1.7rem,4vw,2.4rem);line-height:1.2}h2{font-size:1.45rem;line-height:1.3}h3{font-size:1.1rem}h4{font-size:1rem}
p{margin:.65rem 0}a{color:var(--link);text-underline-offset:.18em}a:focus-visible,summary:focus-visible,[tabindex]:focus{outline:3px solid #164d83;outline-offset:4px}
nav{border-block:1px solid var(--line);padding:.6rem 0}nav ol{padding-left:1.6rem;margin:.5rem 0}nav li{margin:.3rem 0}
section{padding:1.4rem 0;border-bottom:1px solid var(--line)}.eyebrow{font-weight:600;letter-spacing:.08em;text-transform:uppercase;font-size:.8rem;color:var(--muted)}
.question{font-weight:600}.example{padding:1rem;border:1px solid var(--line);border-radius:.5rem}.example h3{margin-top:0}.example p{font-size:.95rem}
table{border-collapse:collapse;width:100%;margin:.7rem 0}caption{text-align:left;font-weight:bold;margin-bottom:.3rem}th,td{text-align:left;padding:.55rem;border-bottom:1px solid var(--line);overflow-wrap:anywhere}thead th{background:#eee}td{font-variant-numeric:tabular-nums}
details{margin:1rem 0;padding:.6rem 0}summary{cursor:pointer;color:var(--link);font-weight:600}summary:hover{text-decoration:underline}details p{padding-left:1rem;border-left:3px solid var(--line)}
.next{display:flex;flex-wrap:wrap;gap:.6rem 1.5rem}h2[tabindex],h1[tabindex]{scroll-margin-top:1rem}footer{color:var(--muted);font-size:.9rem;padding:1rem 0}
@media(max-width:480px){body{padding:.85rem}.example{padding:.65rem}th,td{padding:.4rem}}
</style>
</head>
<body><main>
<a href="#journey">Skip introduction to the three examples</a>
<header><p class="eyebrow">Sentinel / Fabricated learning examples</p>
<h1 id="top" tabindex="-1">What can a coverage comparison tell you?</h1>
<p>Explore three invented comparisons in about three minutes. Nothing was audited or executed to create these examples. No Python, account, credentials, or network is needed to read this local file.</p>
<p>Read the state and counts first, then open each explanation. All examples use the existing restricted coverage summary, not raw reports.</p></header>
<nav aria-label="Walkthrough steps"><ol>
<li><a href="#change">A recorded state changed</a></li>
<li><a href="#unavailable">A comparison is unavailable</a></li>
<li><a href="#not-comparable">A pair cannot be compared</a></li>
<li><a href="#takeaway">Check your understanding</a></li>
</ol></nav>
<h2 id="journey" tabindex="-1">The three examples</h2>
'''
FOOTER = '''<section aria-labelledby="takeaway">
<h2 id="takeaway" tabindex="-1">Check your understanding</h2>
<p class="question">Which example has an established transition count? Which two have withheld transition counts, and how do you tell them apart?</p>
<details><summary>Reveal the distinction</summary><p>Only the comparable example establishes changed and unchanged counts. Unavailable has no established count population. Not comparable has available maps and a withheld pair, but no admitted transition. Neither unknown nor withheld means zero or safe.</p></details>
<p>These invented counts describe recorded states only. They are not findings, an assurance assessment, an authenticity check or permission to share. No original reports are needed to follow this walkthrough.</p>
<p><a href="#top">Return to the beginning</a></p>
</section><footer>Offline first look / fabricated metadata only</footer>
</main></body></html>
'''


def _summary_content(document: str) -> str:
    """Use the canonical restricted HTML content, adapting headings only."""
    before, marker, content = document.partition("<main>")
    if not marker or not before.endswith("</head><body>") or not content.endswith("</main></body></html>\n"):
        raise ValueError("unsupported canonical summary wrapper")
    content = content.removesuffix("</main></body></html>\n")
    if content.count("<h1>") != 1 or content.count("<h2>") != 1:
        raise ValueError("unsupported canonical summary headings")
    return content.replace("<h1>", "<h3>").replace("</h1>", "</h3>").replace("<h2>", "<h4>").replace("</h2>", "</h4>")


def _generate() -> bytes:
    old, new = (json.loads((FIXTURES / f"fabricated-{side}.json").read_bytes()) for side in ("old", "new"))
    sections = []
    with tempfile.TemporaryDirectory(prefix="sentinel-first-look-") as temporary:
        root = Path(temporary)
        for index, (anchor, heading, prompt, explanation) in enumerate(CASES):
            previous, current = copy.deepcopy(old), copy.deepcopy(new)
            key = "example_scope_mismatch" if anchor == "not-comparable" else "example_changed"
            for report in (previous, current):
                report["tool_status"] = {key: report["tool_status"][key]}
            if anchor == "unavailable":
                previous.pop("tool_status")
            case = root / anchor
            case.mkdir()
            for side, report in (("old", previous), ("new", current)):
                (case / f"{side}.json").write_text(json.dumps(report), encoding="utf-8")
            output = case / "summary.html"
            result = subprocess.run([sys.executable, "-I", "-B", str(RENDERER), "--input", str(case / "new.json"),
                                     "--compare-old", str(case / "old.json"), "--coverage-summary", str(output)],
                                    cwd=root, capture_output=True, timeout=30)
            if result.returncode:
                raise ValueError("canonical fabricated summary generation failed")
            content = _summary_content(output.read_text(encoding="utf-8"))
            following = CASES[index + 1][0] if index + 1 < len(CASES) else "takeaway"
            sections.append(f'<section aria-labelledby="{anchor}">\n<h2 id="{anchor}" tabindex="-1">{heading}</h2>\n'
                            f'<p class="question">{prompt}</p>\n<div class="example">{content}</div>\n'
                            f'<details><summary>Reveal explanation {index + 1}</summary><p>{explanation}</p></details>\n'
                            f'<p class="next"><a href="#{following}">Continue to next step</a><a href="#top">Return to beginning</a></p>\n</section>\n')
    return (HEADER + "".join(sections) + FOOTER).encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="compare generated bytes with committed walkthrough")
    modes.add_argument("--output", type=Path, help="generate to a new .html file in an existing directory")
    args = parser.parse_args(argv)
    try:
        data = _generate()
        if args.check:
            if PUBLISHED.read_bytes() != data:
                raise ValueError("published first-look bytes differ")
            print("First-look bytes match canonical regeneration.")
        else:
            if args.output.suffix.lower() != ".html":
                raise ValueError("select a new .html destination")
            spec = importlib.util.spec_from_file_location("first_look_writer", RENDERER)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module._write_new(args.output, data)
            print("Created requested fabricated first look.")
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        print("First-look generation/check refused; verify fabricated inputs and prerequisites or choose an absent destination.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
