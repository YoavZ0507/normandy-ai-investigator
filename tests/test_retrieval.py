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
