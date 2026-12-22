"""Offline tests for the structured Hybrid retrieval adapter."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from investigator.graph_retrieval import retrieve_graph


class GraphRetrievalTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.data = {
            "entities": [{"entity_name": "Colonel Rowan"}, {"entity_name": "Task Group Indigo"}],
            "relationships": [
                {"src_id": "Colonel Rowan", "tgt_id": "Task Group Indigo", "source_id": "c2"},
                {"src_id": "Task Group Indigo", "tgt_id": "Hill Amber", "source_id": "c1"},
            ],
            "chunks": [{"chunk_id": "c2", "content": "Command"}, {"chunk_id": "c1", "content": "Operation"}],
            "references": [{"reference_id": "1", "file_path": "doc_a.json"}],
        }
        self.metadata = {"query_mode": "hybrid", "keywords": {"low_level": ["Rowan"]}}
        self.client = SimpleNamespace(aquery_data=AsyncMock(return_value={
            "status": "success", "data": self.data, "metadata": self.metadata,
        }))

    async def test_uses_hybrid_parameters_and_preserves_retrieval_order_and_metadata(self):
        result = await retrieve_graph("  Who commanded Task Group Indigo?  ", self.client, top_k=7, chunk_top_k=3)

        self.client.aquery_data.assert_awaited_once()
        args = self.client.aquery_data.call_args
        self.assertEqual(args.args, ("Who commanded Task Group Indigo?",))
        param = args.kwargs["param"]
        self.assertEqual(param.mode, "hybrid")
        self.assertEqual(param.top_k, 7)
        self.assertEqual(param.chunk_top_k, 3)
        self.assertFalse(param.enable_rerank)
        self.assertFalse(param.stream)
        self.assertEqual(result, {**self.data, "metadata": self.metadata})

    async def test_returns_empty_evidence_when_light_rag_finds_no_results(self):
        metadata = {"failure_reason": "no_results", "mode": "hybrid"}
        self.client.aquery_data.return_value = {
            "status": "failure", "message": "Query returned no results", "data": {}, "metadata": metadata,
        }
        result = await retrieve_graph("Unknown question", self.client)
        self.assertEqual(result, {"entities": [], "relationships": [], "chunks": [], "references": [], "metadata": metadata})

    async def test_rejects_invalid_questions_and_limits_before_retrieval(self):
        for question, top_k, chunk_top_k in (
            ("", 5, 5), ("  ", 5, 5), (None, 5, 5), ("Question", 0, 5),
            ("Question", True, 5), ("Question", 5, -1), ("Question", 5, "5"),
        ):
            with self.subTest(question=question, top_k=top_k, chunk_top_k=chunk_top_k):
                with self.assertRaises(ValueError):
                    await retrieve_graph(question, self.client, top_k, chunk_top_k)
        self.client.aquery_data.assert_not_awaited()

    async def test_rejects_malformed_responses(self):
        for response in (
            None, [], {"status": "success", "data": self.data},
            {"status": "unknown", "data": self.data, "metadata": self.metadata},
            {"status": "success", "data": [], "metadata": self.metadata},
            {"status": "success", "data": {**self.data, "chunks": None}, "metadata": self.metadata},
            {"status": "success", "data": {**self.data, "relationships": [None]}, "metadata": self.metadata},
            {"status": "success", "data": {**self.data, "entities": [{}]}, "metadata": self.metadata},
            {"status": "success", "data": {**self.data, "chunks": [{"chunk_id": "", "content": "text"}]}, "metadata": self.metadata},
        ):
            with self.subTest(response=response):
                self.client.aquery_data.return_value = response
                with self.assertRaisesRegex(ValueError, "Invalid LightRAG retrieval"):
                    await retrieve_graph("Question", self.client)

    async def test_reports_failure_other_than_no_results(self):
        self.client.aquery_data.return_value = {
            "status": "failure", "message": "Graph unavailable", "metadata": {"failure_reason": "storage_error"},
        }
        with self.assertRaisesRegex(RuntimeError, "Graph unavailable"):
            await retrieve_graph("Question", self.client)

    async def test_propagates_model_and_storage_errors(self):
        for error in (RuntimeError("OpenRouter unavailable"), OSError("Graph unavailable")):
            with self.subTest(error=type(error).__name__):
                self.client.aquery_data.side_effect = error
                with self.assertRaises(type(error)) as caught:
                    await retrieve_graph("Question", self.client)
                self.assertIs(caught.exception, error)
