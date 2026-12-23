"""Offline tests for the structured Hybrid retrieval adapter."""

import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

from investigator.graph_retrieval import resolve_graph_evidence, retrieve_graph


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


class GraphEvidenceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.first = {
            "passage_id": "doc_a_p001", "document_id": "doc_a", "title": "Command",
            "source_url": "https://example.org/command", "retrieved_at": "2026-12-19",
            "text": "Colonel Rowan commanded  Task Group Indigo.\n",
        }
        self.second = {
            "passage_id": "doc_b_p001", "document_id": "doc_b", "title": "Operations",
            "source_url": "https://example.org/operations", "retrieved_at": "2026-12-19",
            "text": "Task Group Indigo captured Hill Amber.",
        }
        self.originals = [self.first, self.second]
        self.retrieved = {
            "entities": [{"entity_name": "Task Group Indigo"}],
            "relationships": [
                {"src_id": "Colonel Rowan", "tgt_id": "Task Group Indigo", "source_id": "c1<SEP>c2<SEP>c1", "description": "A command relationship."},
                {"src_id": "Task Group Indigo", "tgt_id": "Hill Amber", "source_id": "c2", "description": "A capture relationship."},
            ],
            "chunks": [{"chunk_id": "c1", "content": self.first["text"]}],
            "references": [], "metadata": {"query_mode": "hybrid"},
        }
        self.sources = [
            {"_id": chunk_id, "passage_id": passage["passage_id"], "full_doc_id": passage["document_id"],
             "content": passage["text"], "source_url": passage["source_url"]}
            for chunk_id, passage in (("c1", self.first), ("c2", self.second))
        ]
        self.client = SimpleNamespace(text_chunks=SimpleNamespace(get_by_ids=AsyncMock(return_value=self.sources)))

    async def test_resolves_direct_chunks_and_all_relationship_sources_in_order(self):
        original_retrieval = deepcopy(self.retrieved)
        result = await resolve_graph_evidence(self.retrieved, self.client, self.originals)

        self.client.text_chunks.get_by_ids.assert_awaited_once_with(["c1", "c2"])
        self.assertEqual(result["passages"], self.originals)
        self.assertEqual(result["chunks"][0]["passage_id"], self.first["passage_id"])
        self.assertEqual(result["relationships"][0], {
            **self.retrieved["relationships"][0], "passage_ids": ["doc_a_p001", "doc_b_p001"],
        })
        self.assertEqual(result["relationships"][1]["passage_ids"], ["doc_b_p001"])
        self.assertEqual(result["metadata"], self.retrieved["metadata"])
        self.assertEqual(self.retrieved, original_retrieval)

    async def test_deduplicates_original_passages_even_when_internal_ids_differ(self):
        self.retrieved["chunks"].append({"chunk_id": "c3", "content": self.first["text"]})
        self.client.text_chunks.get_by_ids.return_value = [self.sources[0], {**self.sources[0], "_id": "c3"}, self.sources[1]]
        result = await resolve_graph_evidence(self.retrieved, self.client, self.originals)

        self.client.text_chunks.get_by_ids.assert_awaited_once_with(["c1", "c3", "c2"])
        self.assertEqual(result["passages"], self.originals)
        self.assertEqual([chunk["passage_id"] for chunk in result["chunks"]], ["doc_a_p001", "doc_a_p001"])

    async def test_returns_empty_evidence_without_storage_access(self):
        retrieved = {"entities": [], "relationships": [], "chunks": [], "references": [], "metadata": {}}
        result = await resolve_graph_evidence(retrieved, self.client, self.originals)
        self.assertEqual(result, {**retrieved, "passages": []})
        self.client.text_chunks.get_by_ids.assert_not_awaited()

    async def test_rejects_missing_or_unknown_source_references(self):
        for sources, error in (
            ([self.sources[0]], "unexpected number"),
            ([self.sources[0], None], "Missing or invalid graph source: c2"),
            ([self.sources[0], {**self.sources[1], "passage_id": "unknown"}], "Unknown original passage"),
            ([self.sources[0], {**self.sources[1], "_id": "c3"}], "Missing or invalid graph source"),
        ):
            with self.subTest(error=error):
                self.client.text_chunks.get_by_ids.return_value = sources
                with self.assertRaisesRegex(ValueError, error):
                    await resolve_graph_evidence(self.retrieved, self.client, self.originals)

    async def test_rejects_missing_relationship_provenance(self):
        for source_id in (None, "", "c1<SEP>"):
            with self.subTest(source_id=source_id):
                self.retrieved["relationships"][0]["source_id"] = source_id
                with self.assertRaisesRegex(ValueError, "relationship.*source reference"):
                    await resolve_graph_evidence(self.retrieved, self.client, self.originals)
        self.client.text_chunks.get_by_ids.assert_not_awaited()

    async def test_rejects_source_content_or_metadata_that_differs_from_original(self):
        for field, value in (("content", "Modified text"), ("source_url", "https://example.org/other"), ("full_doc_id", "unknown")):
            with self.subTest(field=field):
                self.client.text_chunks.get_by_ids.return_value = [self.sources[0], {**self.sources[1], field: value}]
                with self.assertRaisesRegex(ValueError, "Graph source does not match original passage: doc_b_p001"):
                    await resolve_graph_evidence(self.retrieved, self.client, self.originals)
