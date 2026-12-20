"""Offline unit tests for citation validation and source resolution."""

import unittest

from investigator.citations import resolve_citations


class ResolveCitationsTests(unittest.TestCase):
    def setUp(self):
        self.passages = [
            {
                "passage_id": "doc_001_p001",
                "text": 'The VII Corps advanced toward "Cherbourg".\nThe attack continued.',
                "source_url": "https://example.org/battle",
                "score": 0.91,
            },
            {
                "passage_id": "doc_002_p003",
                "text": "Collins commanded VII Corps.",
                "source_url": "https://example.org/command",
                "score": 0.82,
            },
        ]
        self.first_id = self.passages[0]["passage_id"]
        self.second_id = self.passages[1]["passage_id"]

    def test_resolves_valid_citations_to_source_records(self):
        self.assertEqual(resolve_citations([self.second_id], self.passages), [{
            "passage_id": self.second_id,
            "text": self.passages[1]["text"],
            "source_url": self.passages[1]["source_url"],
        }])

    def test_preserves_exact_saved_passage_text(self):
        citations = resolve_citations([self.first_id, self.second_id], self.passages)
        self.assertEqual([citation["text"] for citation in citations], [
            self.passages[0]["text"], self.passages[1]["text"],
        ])

    def test_returns_correct_source_urls(self):
        citations = resolve_citations([self.second_id, self.first_id], self.passages)
        self.assertEqual([citation["source_url"] for citation in citations], [
            self.passages[1]["source_url"], self.passages[0]["source_url"],
        ])

    def test_preserves_citation_order(self):
        citations = resolve_citations([self.second_id, self.first_id], self.passages)
        self.assertEqual([citation["passage_id"] for citation in citations], [
            self.second_id, self.first_id,
        ])

    def test_removes_duplicate_citations_in_first_occurrence_order(self):
        citations = resolve_citations(
            [self.second_id, self.first_id, self.second_id, self.first_id], self.passages
        )
        self.assertEqual([citation["passage_id"] for citation in citations], [
            self.second_id, self.first_id,
        ])

    def test_rejects_unknown_or_unretrieved_ids(self):
        for ids, passages in (
            (["unknown"], self.passages),
            ([self.first_id, self.second_id], self.passages[:1]),
            ([self.first_id], []),
        ):
            with self.subTest(ids=ids, passages=passages):
                with self.assertRaisesRegex(ValueError, "Cited passage ID was not retrieved"):
                    resolve_citations(ids, passages)

    def test_returns_no_citations_when_ids_are_empty(self):
        for passages in (self.passages, []):
            with self.subTest(passages=passages):
                self.assertEqual(resolve_citations([], passages), [])
