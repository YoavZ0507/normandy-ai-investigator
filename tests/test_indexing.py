"""Offline unit tests for the indexing orchestrator."""

import json
import tempfile
import unittest
from pathlib import Path

from investigator.indexing import load_documents


class LoadDocumentsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)
        self.document = {
            "document_id": "doc_example",
            "title": "Example document",
            "source_url": "https://example.org/document",
            "retrieved_at": "2026-12-19",
            "text": "Original document text.\n\nSecond paragraph.",
        }

    def write_document(self, filename, document):
        (self.path / filename).write_text(json.dumps(document), encoding="utf-8")

    def test_loads_multiple_valid_documents(self):
        second = {**self.document, "document_id": "doc_second"}
        self.write_document("first.json", self.document)
        self.write_document("second.json", second)

        self.assertEqual(load_documents(self.path), [self.document, second])

    def test_loads_documents_in_filename_order(self):
        second = {**self.document, "document_id": "doc_second"}
        self.write_document("z.json", self.document)
        self.write_document("a.json", second)

        self.assertEqual(load_documents(self.path), [second, self.document])

    def test_rejects_missing_required_fields(self):
        for field in self.document:
            with self.subTest(field=field):
                incomplete = self.document.copy()
                del incomplete[field]
                self.write_document("document.json", incomplete)

                with self.assertRaisesRegex(ValueError, field):
                    load_documents(self.path)

    def test_rejects_invalid_required_field_values(self):
        for value in ("", "   ", None, 123):
            with self.subTest(value=value):
                self.write_document("document.json", {**self.document, "title": value})

                with self.assertRaisesRegex(ValueError, "title"):
                    load_documents(self.path)

    def test_rejects_invalid_json(self):
        (self.path / "broken.json").write_text("{invalid JSON", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Invalid JSON document"):
            load_documents(self.path)

    def test_rejects_nonobject_json(self):
        self.write_document("document.json", [self.document])

        with self.assertRaisesRegex(ValueError, "JSON object"):
            load_documents(self.path)

    def test_rejects_duplicate_document_ids(self):
        self.write_document("first.json", self.document)
        self.write_document("second.json", {**self.document, "text": "Different text."})

        with self.assertRaisesRegex(ValueError, "Duplicate document ID"):
            load_documents(self.path)

    def test_raises_for_missing_directory(self):
        with self.assertRaises(FileNotFoundError):
            load_documents(self.path / "missing")

    def test_rejects_file_as_directory(self):
        self.write_document("document.json", self.document)

        with self.assertRaises(NotADirectoryError):
            load_documents(self.path / "document.json")

    def test_rejects_empty_directory(self):
        with self.assertRaisesRegex(ValueError, "No JSON documents"):
            load_documents(self.path)

    def test_ignores_nonjson_files(self):
        self.write_document("document.json", self.document)
        (self.path / "notes.txt").write_text("Development notes.", encoding="utf-8")

        self.assertEqual(load_documents(self.path), [self.document])
