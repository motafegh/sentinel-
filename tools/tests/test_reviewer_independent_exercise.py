"""Standard-library checks using only the committed fabricated aggregates."""
import importlib.util
import json
import re
import sys
import unittest
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("exercise", ROOT / "tools/build_reviewer_independent_exercise.py")
exercise = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exercise)


class Structure(HTMLParser):
    def __init__(self, document):
        super().__init__()
        self.tags = []
        self.feed(document)

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


class ExerciseTests(unittest.TestCase):
    def setUp(self):
        self.data = exercise.generate()
        self.html = self.data.decode("utf-8")

    def test_exact_deterministic_bytes_and_pair_tables(self):
        self.assertEqual(self.data, exercise.generate())
        self.assertEqual(self.data, exercise.PUBLISHED.read_bytes())
        first = json.loads((exercise.SAMPLES / "before.json").read_bytes())
        expected_tables = []
        for _, sample, _ in exercise.CASES:
            pair = exercise.coverage_summary_pair_html(
                first, json.loads((exercise.SAMPLES / f"{sample}.json").read_bytes()))
            expected_tables.extend(re.findall(r"<table>.*?</table>", pair, re.DOTALL))
        self.assertEqual(re.findall(r"<table>.*?</table>", self.html, re.DOTALL), expected_tables)
        self.assertEqual(self.html.count('Second comparison state: COMPARABLE'), 1)
        self.assertEqual(self.html.count('Second comparison state: UNAVAILABLE'), 1)
        self.assertEqual(self.html.count('Second comparison state: NOT_COMPARABLE'), 1)

    def test_offline_note_and_reveal_structure(self):
        tags = Structure(self.html).tags
        ids = [a["id"] for _, a in tags if "id" in a]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual([a["for"] for t, a in tags if t == "label"], ["note-a", "note-b", "note-c"])
        notes = [(i, a) for i, (t, a) in enumerate(tags) if t == "textarea"]
        reveals = [(i, a) for i, (t, a) in enumerate(tags) if t == "details"]
        self.assertEqual(len(notes), 3)
        self.assertEqual(len(reveals), 2)
        self.assertLess(notes[-1][0], reveals[0][0])
        self.assertTrue(all("open" not in a for _, a in reveals))
        self.assertTrue(all("name" not in a and "form" not in a and a["autocomplete"] == "off" for _, a in notes))
        for tag, attrs in tags:
            self.assertNotIn(tag, {"script", "form", "iframe", "link", "img", "object", "embed", "audio", "video"})
            self.assertFalse(any(k.startswith("on") or k in {"src", "srcset", "action", "formaction"} for k in attrs))
            if "href" in attrs:
                self.assertIn(attrs["href"][1:], ids)
                self.assertTrue(attrs["href"].startswith("#"))
        self.assertIn("default-src 'none'", self.html)
        self.assertNotIn("url(", self.html.lower())

    def test_authored_explanations_after_notes(self):
        guide = exercise.GUIDE.read_text(encoding="utf-8")
        from html import escape
        for prefix in ("Both selected summaries are internally COMPARABLE.",
                       "UNAVAILABLE has no established counts."):
            excerpt = escape(exercise._paragraph(guide, prefix))
            self.assertIn(excerpt, self.html)
            self.assertGreater(self.html.index(excerpt), self.html.index('id="explain"'))


if __name__ == "__main__":
    # Generation and checking must never write files or contact a service.
    def guard(event, args):
        if event.startswith("socket.") or event in {"subprocess.Popen", "os.mkdir", "os.remove", "os.rename"}:
            raise AssertionError("unexpected side effect")
        if event == "open" and isinstance(args[2], int):
            import os
            if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                raise AssertionError("unexpected write")
    sys.addaudithook(guard)
    unittest.main()
