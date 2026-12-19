import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import collect_documents as c


class CollectionTests(unittest.TestCase):
    def test_documents(self):
        a = dict(url="https://example.org/a", title="A", text="Evidence")
        b = dict(a, url="https://example.org/b")
        docs = c.documents([a, b, a, {}, dict(a, text=" ")], "2026-12-19")
        self.assertEqual(len(docs), 2)
        self.assertEqual(docs, c.documents([b, a], "2026-12-19"))
        self.assertEqual(next(iter(docs.values()))["text"], "Evidence")

    def test_cached_selection(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(c, "search") as search:
            with patch.object(c, "CACHE", Path(tmp)/"cache"), patch.object(c, "DOCS", Path(tmp)/"docs"):
                search.return_value = [dict(url=f"https://example.org/{i}", title="A", text="B")
                                       for i in range(8)]
                c.collect("command")
                c.collect("command")
                search.assert_called_once()
                ids = list(c.documents(search.return_value, "today"))
                with self.assertRaises(ValueError):
                    c.select(ids[:-1])
                c.select(ids)
                self.assertEqual(len(list(c.DOCS.glob("*.json"))), 8)
                with self.assertRaises(ValueError):
                    c.select(ids)
