"""Unit tests for hybrid document chunking."""

import unittest

from investigator.chunking import chunk_document


class ChunkDocumentTests(unittest.TestCase):
    def setUp(self):
        self.first = "First paragraph contains five words."
        self.second = "Second paragraph contains five words."
        self.third = "Third paragraph stands alone."
        self.document = {
            "document_id": "doc_example",
            "title": "Example document",
            "source_url": "https://example.org/document",
            "retrieved_at": "2026-12-19",
            "text": f"{self.first}\n\n{self.second}\n\n{self.third}",
        }

    def test_groups_short_paragraphs_within_word_limit(self):
        """Adjacent paragraphs are grouped while their original text is retained."""
        passages = chunk_document(self.document, chunk_size=10, overlap=0)

        self.assertEqual(
            [passage["text"] for passage in passages],
            [f"{self.first}\n\n{self.second}", self.third],
        )

    def test_assigns_stable_sequential_passage_ids(self):
        """The same document and parameters produce the same ordered IDs."""
        passages = chunk_document(self.document, chunk_size=10, overlap=0)
        expected_ids = ["doc_example_p001", "doc_example_p002"]

        self.assertEqual([passage["passage_id"] for passage in passages], expected_ids)

        repeated = chunk_document(self.document, chunk_size=10, overlap=0)
        self.assertEqual([passage["passage_id"] for passage in repeated], expected_ids)

    def test_preserves_source_metadata_for_each_passage(self):
        """Every passage retains the metadata of its parent document."""
        passages = chunk_document(self.document, chunk_size=10, overlap=0)
        keys = ("document_id", "title", "source_url", "retrieved_at")
        expected = {key: self.document[key] for key in keys}

        actual = [{key: passage[key] for key in keys} for passage in passages]
        self.assertEqual(actual, [expected, expected])
