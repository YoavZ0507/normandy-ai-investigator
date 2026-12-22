"""Offline tests for loading the shared passage collection for GraphRAG."""

import json
import tempfile
import unittest
from pathlib import Path

from investigator.graph_indexing import load_passages


class GraphIndexingTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = directory / "passages.json"
        self.first = {
            "document_id": "doc_a",
            "passage_id": "doc_a_p001",
            "title": "Command",
            "source_url": "https://example.org/command",
            "retrieved_at": "2026-12-19",
            "text": "Colonel Rowan commanded Task Group Indigo.\n",
        }
        self.second = {
            **self.first,
            "document_id": "doc_b",
            "passage_id": "doc_b_p001",
            "title": "Operations",
            "source_url": "https://example.org/operations",
        }
        self.third = {**self.first, "passage_id": "doc_a_p002", "text": "The unit advanced."}

    def test_load_passages_groups_by_document_and_preserves_order_and_metadata(self):
        passages = [self.first, self.second, self.third]
        self.path.write_text(json.dumps({"passages": passages}), encoding="utf-8")
        original = self.path.read_bytes()

        result = load_passages(self.path)

        self.assertEqual(list(result), ["doc_a", "doc_b"])
        self.assertEqual(result, {"doc_a": [self.first, self.third], "doc_b": [self.second]})
        self.assertEqual(self.path.read_bytes(), original)

    def test_load_passages_rejects_invalid_records(self):
        for payload, error in (
            ({"passages": []}, "nonempty list"),
            ({"passages": "invalid"}, "nonempty list"),
            ([], "nonempty list"),
            ({"passages": [self.first, self.first]}, "Duplicate saved passage ID"),
            ({"passages": [{**self.first, "document_id": ""}]}, "missing or invalid fields"),
            ({"passages": [{**self.first, "passage_id": " "}]}, "missing or invalid fields"),
            ({"passages": [{**self.first, "text": None}]}, "missing or invalid fields"),
            ({"passages": [{key: value for key, value in self.first.items() if key != "source_url"}]}, "missing or invalid fields"),
        ):
            with self.subTest(payload=payload):
                self.path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, error):
                    load_passages(self.path)

    def test_load_passages_reports_missing_or_malformed_file(self):
        with self.assertRaises(FileNotFoundError):
            load_passages(self.path)

        self.path.write_text("invalid JSON", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Invalid passage JSON"):
            load_passages(str(self.path))
