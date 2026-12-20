"""Offline unit tests for ordinary RAG passage retrieval."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from investigator import retrieval


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.question = "Who commanded VII Corps?"
        self.query_vector = [1.0, 0.0]
        self.index = SimpleNamespace(ntotal=3, d=2)
        self.passages = [
            {
                "passage_id": f"doc_{position}_p001",
                "document_id": f"doc_{position}",
                "title": f"Document {position}",
                "source_url": f"https://example.org/{position}",
                "retrieved_at": "2026-12-19",
                "text": f"Source text {position}.",
            }
            for position in range(3)
        ]
        self.matches = [
            {"position": 2, "score": 0.90},
            {"position": 0, "score": 0.75},
        ]
        embed_patch = patch.object(retrieval, "embed_query", return_value=self.query_vector)
        search_patch = patch.object(retrieval, "search", return_value=self.matches)
        self.mock_embed = embed_patch.start()
        self.addCleanup(embed_patch.stop)
        self.mock_search = search_patch.start()
        self.addCleanup(search_patch.stop)

    def test_embeds_the_user_question(self):
        retrieval.retrieve(self.question, self.index, self.passages, top_k=2)

        self.mock_embed.assert_called_once_with(self.question)

    def test_passes_query_vector_and_top_k_to_search(self):
        retrieval.retrieve(self.question, self.index, self.passages, top_k=2)

        self.mock_search.assert_called_once_with(self.index, self.query_vector, top_k=2)

    def test_maps_result_positions_to_passages_in_rank_order(self):
        results = retrieval.retrieve(self.question, self.index, self.passages, top_k=2)

        self.assertEqual(
            [(result["passage_id"], result["text"]) for result in results],
            [(self.passages[i]["passage_id"], self.passages[i]["text"]) for i in (2, 0)],
        )

    def test_preserves_similarity_scores(self):
        results = retrieval.retrieve(self.question, self.index, self.passages, top_k=2)

        self.assertEqual([result["score"] for result in results], [0.90, 0.75])

    def test_preserves_source_metadata(self):
        results = retrieval.retrieve(self.question, self.index, self.passages, top_k=2)
        fields = ("document_id", "title", "source_url", "retrieved_at")

        self.assertEqual(
            [{field: result[field] for field in fields} for result in results],
            [{field: self.passages[i][field] for field in fields} for i in (2, 0)],
        )

    def test_rejects_negative_result_position(self):
        self.mock_search.return_value = [{"position": -1, "score": 0.8}]

        with self.assertRaisesRegex(ValueError, "position"):
            retrieval.retrieve(self.question, self.index, self.passages)

    def test_rejects_result_position_outside_passage_range(self):
        self.mock_search.return_value = [{"position": 5, "score": 0.8}]

        with self.assertRaises((ValueError, IndexError)) as error:
            retrieval.retrieve(self.question, self.index, self.passages)

        self.assertIsInstance(error.exception, ValueError)
        self.assertRegex(str(error.exception), "position")

    def test_rejects_index_passage_count_mismatch_before_embedding(self):
        self.index.ntotal = 4

        with self.assertRaisesRegex(ValueError, "count"):
            retrieval.retrieve(self.question, self.index, self.passages)

        self.mock_embed.assert_not_called()
        self.mock_search.assert_not_called()

    def test_rejects_empty_question_before_embedding(self):
        for question in ("", "  \t\n "):
            with self.subTest(question=question):
                with self.assertRaisesRegex(ValueError, "question"):
                    retrieval.retrieve(question, self.index, self.passages)

        self.mock_embed.assert_not_called()
        self.mock_search.assert_not_called()

    def test_empty_index_returns_no_results_without_embedding(self):
        self.index.ntotal = 0
        self.mock_search.return_value = []

        self.assertEqual(retrieval.retrieve(self.question, self.index, []), [])
        self.mock_embed.assert_not_called()
        self.mock_search.assert_not_called()

    def test_returns_empty_list_when_search_finds_no_matches(self):
        self.mock_search.return_value = []

        self.assertEqual(retrieval.retrieve(self.question, self.index, self.passages), [])

    def test_propagates_embedding_failure_without_searching(self):
        self.mock_embed.side_effect = RuntimeError("Embedding unavailable")

        with self.assertRaisesRegex(RuntimeError, "Embedding unavailable"):
            retrieval.retrieve(self.question, self.index, self.passages)

        self.mock_search.assert_not_called()

    def test_propagates_search_failure(self):
        self.mock_search.side_effect = RuntimeError("Search failed")

        with self.assertRaisesRegex(RuntimeError, "Search failed"):
            retrieval.retrieve(self.question, self.index, self.passages)
