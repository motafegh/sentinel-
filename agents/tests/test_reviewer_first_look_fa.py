"""Persian first-look copy keeps canonical evidence and navigation intact."""
import importlib.util
import re
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("first_look", ROOT / "tools/build_reviewer_first_look.py")
BUILDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILDER)


class Journey(HTMLParser):
    def __init__(self, document):
        super().__init__()
        self.ids = set()
        self.links = []
        self.tables = self.details = self.isolates = 0
        self.feed(document)
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        assert tag not in {"script", "iframe", "img", "link", "object", "embed", "form", "input", "base"}
        assert not any(k.startswith("on") or k in {"src", "srcset", "style", "hidden"} for k in attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids
            self.ids.add(attrs["id"])
        if tag == "a":
            assert attrs["href"].startswith("#")
            self.links.append(attrs["href"][1:])
        if tag == "table":
            self.tables += 1
        if tag == "details":
            self.details += 1
        if tag == "bdi":
            assert attrs == {"lang": "en", "dir": "ltr"}
            self.isolates += 1


class PersianFirstLook(unittest.TestCase):
    def test_deterministic_and_exact_canonical_blocks(self):
        english = BUILDER.PUBLISHED.read_bytes()
        persian = BUILDER.PUBLISHED_FA.read_bytes()
        self.assertEqual(BUILDER._generate(), english)
        self.assertEqual(BUILDER._generate("fa"), persian)
        self.assertEqual(BUILDER._generate("fa"), persian)
        en, fa = english.decode(), persian.decode()
        self.assertIn('<html lang="fa" dir="rtl">', fa)
        self.assertEqual(re.findall(r'<div class="example">(.*?)</div>', en, re.S),
                         re.findall(r'<div class="example" lang="en" dir="ltr">(.*?)</div>', fa, re.S))
        self.assertEqual(fa.count('<div class="example" lang="en" dir="ltr">'), 3)
        a, b = Journey(en), Journey(fa)
        self.assertEqual((a.ids, a.links, a.tables, a.details),
                         (b.ids, b.links, b.tables, b.details))
        self.assertEqual((b.tables, b.details), (3, 4))
        self.assertGreater(b.isolates, 10)
        self.assertTrue(set(b.links) <= b.ids)
        for token in ("url(", "@import", "https://", "example_changed", "example_scope_mismatch", "input_digest"):
            self.assertNotIn(token, fa)
        self.assertIn("به معنای صفر نیست", fa)
        self.assertIn("هر دو مجموعهٔ ساختگی در دسترس‌اند", fa)

    def test_selected_output_refuses_replacement(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fa.html"
            self.assertEqual(BUILDER.main(["--language", "fa", "--output", str(path)]), 0)
            before = path.read_bytes()
            self.assertEqual(before, BUILDER.PUBLISHED_FA.read_bytes())
            self.assertEqual(BUILDER.main(["--language", "fa", "--output", str(path)]), 2)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(path.parent.iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
