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

    def test_splits_oversized_paragraph_within_word_limit(self):
        """A long paragraph is split into source-text chunks without losing words."""
        document = {**self.document, "text": "one two three four five six seven eight nine"}

        passages = chunk_document(document, chunk_size=4, overlap=0)

        self.assertEqual(
            [passage["text"] for passage in passages],
            ["one two three four", "five six seven eight", "nine"],
        )

    def test_preserves_overlap_in_oversized_paragraph(self):
        """Adjacent chunks of a long paragraph share the requested word overlap."""
        document = {**self.document, "text": "one two three four five six seven eight nine"}

        passages = chunk_document(document, chunk_size=5, overlap=2)

        self.assertEqual(
            [passage["text"] for passage in passages],
            [
                "one two three four five",
                "four five six seven eight",
                "seven eight nine",
            ],
        )

    def test_preserves_overlap_across_paragraph_boundaries(self):
        """Overlap is retained across paragraph breaks when the next paragraph fits."""
        document = {
            **self.document,
            "text": "First paragraph has four.\n\nSecond paragraph has four.",
        }

        passages = chunk_document(document, chunk_size=6, overlap=2)

        self.assertEqual(
            [passage["text"] for passage in passages],
            [
                "First paragraph has four.",
                "has four.\n\nSecond paragraph has four.",
            ],
        )

    def test_rejects_nonpositive_chunk_size(self):
        """Zero and negative chunk sizes are invalid."""
        for chunk_size in (0, -1):
            with self.subTest(chunk_size=chunk_size):
                with self.assertRaises(ValueError):
                    chunk_document(self.document, chunk_size=chunk_size, overlap=0)

    def test_rejects_negative_overlap(self):
        """Overlap cannot contain a negative number of words."""
        with self.assertRaises(ValueError):
            chunk_document(self.document, chunk_size=5, overlap=-1)

    def test_rejects_overlap_at_least_as_large_as_chunk_size(self):
        """An overlap at or above the chunk size prevents forward progress."""
        for overlap in (5, 6):
            with self.subTest(overlap=overlap):
                with self.assertRaises(ValueError):
                    chunk_document(self.document, chunk_size=5, overlap=overlap)

    def test_returns_no_passages_for_empty_document(self):
        """An empty document contains no retrievable passages."""
        document = {**self.document, "text": ""}

        self.assertEqual(chunk_document(document), [])

    def test_returns_no_passages_for_whitespace_only_document(self):
        """Whitespace and blank lines alone do not create a passage."""
        document = {**self.document, "text": "   \t\n\n  "}

        self.assertEqual(chunk_document(document), [])

    def test_preserves_complete_table_rows_when_they_fit(self):
        """An oversized Markdown table is split between complete rows."""
        header = "| Unit | Commander |\n| --- | --- |"
        rows = "| VII Corps | Collins |\n| First Army | Bradley |"
        document = {**self.document, "text": f"{header}\n{rows}"}

        passages = chunk_document(document, chunk_size=12, overlap=0)

        self.assertEqual([passage["text"] for passage in passages], [header, rows])
