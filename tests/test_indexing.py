"""Offline unit tests for the indexing orchestrator."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

import numpy as np

from investigator import indexing
from investigator.chunking import chunk_document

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


class BuildPipelineTests(unittest.TestCase):
    def setUp(self):
        first = {
            "document_id": "doc_a",
            "title": "First document",
            "source_url": "https://example.org/a",
            "retrieved_at": "2026-12-19",
            "text": "First short paragraph.\n\nSecond short paragraph.",
        }
        second = {
            **first,
            "document_id": "doc_b",
            "title": "Second document",
            "source_url": "https://example.org/b",
            "text": "Another short paragraph.",
        }
        self.documents = [first, second]
        self.vectors = [[1.0, 0.0], [0.0, 1.0], [3.0, 4.0]]

    def test_chunks_all_documents_with_requested_parameters(self):
        with (
            patch.object(indexing, "chunk_document", wraps=chunk_document) as chunk,
            patch.object(indexing, "embed_passages", return_value=self.vectors),
        ):
            indexing._build_pipeline(self.documents, chunk_size=3, overlap=0)

        self.assertEqual(chunk.call_args_list, [
            call(self.documents[0], chunk_size=3, overlap=0),
            call(self.documents[1], chunk_size=3, overlap=0),
        ])

    def test_preserves_passage_and_vector_order(self):
        with patch.object(indexing, "embed_passages", return_value=self.vectors) as embed:
            index, passages = indexing._build_pipeline(self.documents, chunk_size=3, overlap=0)

        embed.assert_called_once_with(passages)
        self.assertEqual([p["passage_id"] for p in passages], ["doc_a_p001", "doc_a_p002", "doc_b_p001"])
        self.assertEqual([p["text"] for p in passages], [
            "First short paragraph.", "Second short paragraph.", "Another short paragraph.",
        ])
        for position, vector in enumerate([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]]):
            with self.subTest(position=position):
                np.testing.assert_allclose(index.reconstruct(position), vector, atol=1e-6)

    def test_returns_matching_index_and_passage_counts(self):
        with patch.object(indexing, "embed_passages", return_value=self.vectors):
            index, passages = indexing._build_pipeline(self.documents, chunk_size=3, overlap=0)

        self.assertEqual(index.ntotal, len(passages))
        self.assertEqual(index.ntotal, 3)
        self.assertEqual(index.d, 2)

    def test_rejects_collection_without_passages(self):
        documents = [{**self.documents[0], "text": ""}]
        with patch.object(indexing, "embed_passages") as embed:
            with self.assertRaisesRegex(ValueError, "No passages"):
                indexing._build_pipeline(documents)
        embed.assert_not_called()

    def test_rejects_mismatched_embedding_count_before_indexing(self):
        with (
            patch.object(indexing, "embed_passages", return_value=self.vectors[:1]),
            patch.object(indexing, "build_index") as build,
        ):
            with self.assertRaisesRegex(RuntimeError, "Embedding count"):
                indexing._build_pipeline(self.documents, chunk_size=3, overlap=0)
            build.assert_not_called()

    def test_stops_when_embedding_fails(self):
        with (
            patch.object(indexing, "embed_passages", side_effect=RuntimeError("Embedding service unavailable")),
            patch.object(indexing, "build_index") as build,
        ):
            with self.assertRaisesRegex(RuntimeError, "Embedding service unavailable"):
                indexing._build_pipeline(self.documents, chunk_size=3, overlap=0)
            build.assert_not_called()
