"""Offline first look uses canonical fabricated summaries, not report data."""

import importlib.util
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILDER = ROOT / "tools/build_reviewer_first_look.py"
SPEC = importlib.util.spec_from_file_location("first_look", BUILDER)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class Journey(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []
        self.cells = []
        self.in_cell = False
        self.tables = self.details = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        assert tag not in {"script", "iframe", "img", "link", "object", "embed", "form", "input", "base"}
        assert not any(key.startswith("on") or key in {"src", "srcset", "style", "hidden"} for key in attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids
            self.ids.add(attrs["id"])
        if tag == "a":
            assert attrs["href"].startswith("#")
            self.links.append(attrs["href"][1:])
        if tag == "table": self.tables += 1
        if tag == "details": self.details += 1
        if tag == "td": self.in_cell = True

    def handle_endtag(self, tag):
        if tag == "td": self.in_cell = False

    def handle_data(self, data):
        if self.in_cell: self.cells.append(data)


def test_committed_walkthrough_matches_canonical_regeneration(tmp_path):
    before = MODULE.PUBLISHED.read_bytes()
    generated = MODULE._generate()
    assert generated == before
    document = generated.decode("utf-8")
    parsed = Journey(); parsed.feed(document); parsed.close()
    assert parsed.tables == 3 and parsed.details == 4
    assert set(parsed.links) <= parsed.ids
    assert parsed.cells == ["1", "0", "0", "0", "0"] + ["Not established"] * 5 + ["Not established", "Not established", "0", "0", "1"]
    for state in ("COMPARABLE", "UNAVAILABLE", "NOT_COMPARABLE"):
        assert document.count(f"Comparison state: {state}</h4>") == 1
    assert document.count("This is not a findings report, assurance assessment or sharing approval.") == 3
    for token in ("example_changed", "example_scope_mismatch", "fabricated-change", "input_digest", "output_digest", "contract_address", "Invented metadata; no checks performed.", "url(", "@import", "https://"):
        assert token not in document
    assert MODULE.PUBLISHED.read_bytes() == before


def test_check_refuses_drift_and_output_never_replaces(tmp_path, monkeypatch):
    tampered = tmp_path / "different.html"
    tampered.write_bytes(b"fabricated changed copy")
    monkeypatch.setattr(MODULE, "PUBLISHED", tampered)
    assert MODULE.main(["--check"]) == 2
    assert tampered.read_bytes() == b"fabricated changed copy"
    output = tmp_path / "new.html"
    assert MODULE.main(["--output", str(output)]) == 0
    before = output.read_bytes()
    assert before == (ROOT / "docs/reviewer-first-look.html").read_bytes()
    assert MODULE.main(["--output", str(output)]) == 2
    assert output.read_bytes() == before
    assert set(p.name for p in tmp_path.iterdir()) == {tampered.name, output.name}
