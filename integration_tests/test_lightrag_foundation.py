"""Exercise LightRAG ingestion, persistence, and retrieval with mocked model HTTP.

Run with: .venv/bin/python -m unittest integration_tests.test_lightrag_foundation -v
"""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from threading import Barrier
from unittest.mock import patch
from urllib.error import HTTPError

import faiss

from investigator import embeddings, lightrag_client, llm_client
from investigator.graph_indexing import GRAPH_METADATA_FILENAME, build_or_load_graph, ingest_passages, load_passages
from investigator.graph_retrieval import resolve_graph_evidence, retrieve_graph
from investigator.graph_schema import build_extraction_guidance
from scripts import build_graph, check_live_extraction


PASSAGES = {
    "synthetic_command": "Colonel Rowan commanded Task Group Indigo.",
    "synthetic_operation": "Task Group Indigo captured Hill Amber.",
}
EXTRACTIONS = {
    PASSAGES["synthetic_command"]: (
        "entity<|#|>Colonel Rowan<|#|>PERSON<|#|>Colonel Rowan commanded Task Group Indigo.\n"
        "entity<|#|>Task Group Indigo<|#|>MILITARY_UNIT<|#|>Task Group Indigo was commanded by Colonel Rowan.\n"
        "relation<|#|>Colonel Rowan<|#|>Task Group Indigo<|#|>COMMANDS<|#|>Colonel Rowan commanded Task Group Indigo.\n"
        "<|COMPLETE|>"
    ),
    PASSAGES["synthetic_operation"]: (
        "entity<|#|>Task Group Indigo<|#|>MILITARY_UNIT<|#|>Task Group Indigo captured Hill Amber.\n"
        "entity<|#|>Hill Amber<|#|>LOCATION<|#|>Hill Amber was captured by Task Group Indigo.\n"
        "relation<|#|>Task Group Indigo<|#|>Hill Amber<|#|>CAPTURED<|#|>Task Group Indigo captured Hill Amber.\n"
        "<|COMPLETE|>"
    ),
}
QUESTION = "Which commander led the unit that captured Hill Amber?"
EXPECTED_EDGES = {
    frozenset(("Colonel Rowan", "Task Group Indigo")): ("synthetic_command", "commands"),
    frozenset(("Task Group Indigo", "Hill Amber")): ("synthetic_operation", "captured"),
}


class LightRAGFoundationIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.graph_directory = self.directory / "graph"
        self.documents_dir = self.directory / "documents"
        self.documents_dir.mkdir()
        self.passages_path = self.directory / "passages.json"
        self.passages = []
        for doc_id, text in PASSAGES.items():
            self.add_fixture_passage(doc_id, text)
        self.llm_requests = []
        self.extracted_passages = []
        self.keyword_requests = []
        self.embedding_requests = []
        self.fail_passage = None
        self.enterContext(patch.dict(os.environ, {"OPENROUTER_API_KEY": "integration-test-key"}))
        self.enterContext(patch.object(llm_client, "urlopen", side_effect=self.mock_openrouter))
        self.enterContext(patch.object(embeddings, "urlopen", side_effect=self.mock_ollama))
        # The actual tokenizer must already be cached; the integration must never download it.
        self.enterContext(patch("tiktoken.load.read_file", side_effect=AssertionError("Tokenizer cache required")))

    def add_fixture_passage(self, doc_id, text):
        document = {
            "document_id": doc_id,
            "title": doc_id,
            "source_url": f"https://example.org/{doc_id}",
            "retrieved_at": "2026-12-19",
            "text": text,
        }
        (self.documents_dir / f"{doc_id}.json").write_text(json.dumps(document), encoding="utf-8")
        self.passages.append({**document, "passage_id": f"{doc_id}_p001"})

    def mock_openrouter(self, request, **kwargs):
        self.assertEqual(request.full_url, llm_client.OPENROUTER_URL)
        body = json.loads(request.data)
        self.llm_requests.append(body)
        self.assertEqual(body["model"], "test/model")
        self.assertEqual(body["reasoning"], {"enabled": False})
        messages = body["messages"]
        prompt = messages[-1]["content"]
        self.assertEqual(messages[-1]["role"], "user")

        if "expert keyword extractor" in prompt:
            self.assertIn(QUESTION, prompt)
            self.assertEqual(body["max_tokens"], 256)
            self.assertEqual(body["response_format"], {"type": "json_object"})
            self.keyword_requests.append(prompt)
            content = json.dumps({
                "high_level_keywords": ["command", "capture"],
                "low_level_keywords": ["Hill Amber"],
            })
        else:
            self.assertEqual(messages[0]["role"], "system")
            self.assertIn("Knowledge Graph Specialist", messages[0]["content"])
            self.assertIn(build_extraction_guidance(), messages[0]["content"])
            self.assertEqual(body["max_tokens"], 2048)
            if "Based on the last extraction task" in prompt:
                self.assertEqual([message["role"] for message in messages], [
                    "system", "user", "assistant", "user",
                ])
                content = "<|COMPLETE|>"
            else:
                passage = next((text for text in PASSAGES.values() if text in prompt), None)
                self.assertIsNotNone(passage, "Unexpected extraction input")
                if passage == self.fail_passage:
                    raise HTTPError(llm_client.OPENROUTER_URL, 503, "Test outage", {}, None)
                self.extracted_passages.append(passage)
                content = EXTRACTIONS[passage]

        return io.BytesIO(json.dumps({
            "choices": [{"finish_reason": "stop", "message": {"content": content}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "cost": 0},
        }).encode())

    def mock_ollama(self, request, **kwargs):
        self.assertEqual(request.full_url, embeddings.OLLAMA_EMBED_URL)
        body = json.loads(request.data)
        self.assertEqual(body["model"], embeddings.MODEL_NAME)
        self.assertFalse(body["truncate"])
        inputs = body["input"]
        self.assertTrue(inputs)
        self.embedding_requests.extend(inputs)
        vectors = []
        for text in inputs:
            self.assertTrue(text.startswith((
                "title: none | text: ", "task: question answering | query: ",
            )))
            # Shared lexical features create a deterministic similarity space.
            values = [float(word in text.lower()) for word in (
                "rowan", "indigo", "amber", "command", "captur", "supply", "azure", "depot",
            )]
            self.assertTrue(any(values), f"Unexpected embedding input: {text}")
            vectors.append(values + [0.0] * (embeddings.EMBEDDING_DIMENSIONS - len(values)))
        return io.BytesIO(json.dumps({"embeddings": vectors}).encode())

    def create_client(self):
        return lightrag_client.create_client(
            model="test/model",
            extraction_output_tokens=2048,
            keyword_output_tokens=256,
            working_dir=self.graph_directory,
        )

    async def ingest_fixture(self):
        self.passages_path.write_text(json.dumps({"passages": self.passages}), encoding="utf-8")
        return await ingest_passages(
            load_passages(self.passages_path),
            model="test/model",
            extraction_output_tokens=2048,
            keyword_output_tokens=256,
            documents_dir=self.documents_dir,
            working_dir=self.graph_directory,
        )

    async def build_fixture(self, model="test/model", max_concurrency=1):
        self.passages_path.write_text(json.dumps({"passages": self.passages}), encoding="utf-8")
        return await build_or_load_graph(
            model=model,
            extraction_output_tokens=2048,
            keyword_output_tokens=256,
            passages_path=self.passages_path,
            documents_dir=self.documents_dir,
            working_dir=self.graph_directory,
            max_concurrency=max_concurrency,
        )

    async def test_parallel_graph_build_shares_request_pace_and_runs_both_extraction_passes(self):
        now = [0.0]
        waits = []
        initial_extraction_barrier = Barrier(2, timeout=5)

        def sleep(seconds):
            waits.append(seconds)
            now[0] += seconds

        def overlapping_requests(request, **kwargs):
            prompt = json.loads(request.data)["messages"][-1]["content"]
            if any(passage in prompt for passage in PASSAGES.values()):
                initial_extraction_barrier.wait()
            return self.mock_openrouter(request, **kwargs)

        with (
            patch.object(llm_client, "time") as clock,
            patch.object(llm_client, "urlopen", side_effect=overlapping_requests),
            llm_client.track_requests(8, requests_per_minute=10) as usage,
        ):
            clock.monotonic.side_effect = lambda: now[0]
            clock.sleep.side_effect = sleep
            action, mapping = await self.build_fixture(max_concurrency=10)

        self.assertEqual(action, "built")
        self.assertEqual(len(mapping), 2)
        self.assertEqual(usage.calls, 4)
        self.assertEqual(waits, [6.0, 6.0, 6.0])
        self.assertCountEqual(self.extracted_passages, PASSAGES.values())

    async def test_build_persist_reload_and_retrieve_graph_evidence(self):
        action, mapping = await self.build_fixture()
        self.assertEqual(action, "built")
        self.assertEqual(set(mapping.values()), {passage["passage_id"] for passage in self.passages})

        self.assertCountEqual(self.extracted_passages, PASSAGES.values())
        for filename in (
            "graph_chunk_entity_relation.graphml", "kv_store_text_chunks.json",
        ):
            with self.subTest(artifact=filename):
                self.assertGreater((self.graph_directory / filename).stat().st_size, 0)
        for namespace, expected_count in (("entities", 3), ("relationships", 2), ("chunks", 2)):
            with self.subTest(index=namespace):
                index = faiss.read_index(str(self.graph_directory / f"faiss_index_{namespace}.index"))
                self.assertEqual(index.ntotal, expected_count)
                self.assertEqual(index.d, embeddings.EMBEDDING_DIMENSIONS)

        saved_embedding_count = len(self.embedding_requests)
        saved_llm_count = len(self.llm_requests)
        action, loaded_mapping = await self.build_fixture()
        self.assertEqual(action, "loaded")
        self.assertEqual(loaded_mapping, mapping)
        self.assertEqual(len(self.embedding_requests), saved_embedding_count)
        self.assertEqual(len(self.llm_requests), saved_llm_count)
        second = self.create_client()
        async with lightrag_client.open_client(second) as client:
            self.assertEqual(len(self.embedding_requests), saved_embedding_count)
            self.assertEqual(len(self.llm_requests), saved_llm_count)
            self.assertEqual(len(await client.chunk_entity_relation_graph.get_all_nodes()), 3)
            self.assertEqual(len(await client.chunk_entity_relation_graph.get_all_edges()), 2)
            data = await retrieve_graph(QUESTION, client)
            self.assertEqual(data["metadata"]["query_mode"], "hybrid")
            self.assertEqual({entity["entity_name"]: entity["entity_type"] for entity in data["entities"]}, {
                "Colonel Rowan": "person", "Task Group Indigo": "military_unit", "Hill Amber": "location",
            })
            self.assertCountEqual([chunk["content"] for chunk in data["chunks"]], PASSAGES.values())
            resolved = await resolve_graph_evidence(data, client, self.passages)
            self.assertCountEqual(resolved["passages"], self.passages)
            for relation in resolved["relationships"]:
                doc_id, _ = EXPECTED_EDGES[frozenset((relation["src_id"], relation["tgt_id"]))]
                self.assertEqual(relation["passage_ids"], [f"{doc_id}_p001"])

            retrieved_chunks = {chunk["chunk_id"]: chunk["content"] for chunk in data["chunks"]}
            retrieved_edges = {frozenset((row["src_id"], row["tgt_id"])): row for row in data["relationships"]}
            self.assertEqual(set(retrieved_edges), set(EXPECTED_EDGES))
            for edge, (doc_id, keyword) in EXPECTED_EDGES.items():
                with self.subTest(edge=edge):
                    relation = retrieved_edges[edge]
                    self.assertEqual(relation["keywords"].lower(), keyword)
                    chunk_id = relation["source_id"]
                    self.assertEqual(mapping[chunk_id], f"{doc_id}_p001")
                    self.assertEqual(retrieved_chunks[chunk_id], PASSAGES[doc_id])
                    source = await client.text_chunks.get_by_id(chunk_id)
                    self.assertEqual(source["content"], PASSAGES[doc_id])
                    self.assertEqual(source["full_doc_id"], doc_id)
                    self.assertEqual(source["passage_id"], f"{doc_id}_p001")
                    self.assertEqual(source["source_url"], f"https://example.org/{doc_id}")

        self.assertCountEqual(self.extracted_passages, PASSAGES.values())
        self.assertEqual(len(self.keyword_requests), 1)
        self.assertEqual(len(self.llm_requests), saved_llm_count + 1)
        self.assertTrue(any(text.startswith("task: question answering | query: ") for text in self.embedding_requests))

    async def test_hybrid_retrieval_resolves_multi_hop_evidence_with_distractor(self):
        relevant_passages = self.passages.copy()
        distractor = "Operation Supply established a depot at Port Azure."
        self.add_fixture_passage("synthetic_supply", distractor)
        self.enterContext(patch.dict(PASSAGES, {"synthetic_supply": distractor}))
        self.enterContext(patch.dict(EXTRACTIONS, {distractor: (
            "entity<|#|>Operation Supply<|#|>MILITARY_OPERATION<|#|>Operation Supply established a depot.\n"
            "entity<|#|>Port Azure<|#|>LOCATION<|#|>Port Azure housed a supply depot.\n"
            "relation<|#|>Operation Supply<|#|>Port Azure<|#|>OCCURRED_AT<|#|>Operation Supply established a depot at Port Azure.\n"
            "<|COMPLETE|>"
        )}))
        action, _ = await self.build_fixture()
        self.assertEqual(action, "built")
        self.assertCountEqual(self.extracted_passages, PASSAGES.values())
        self.llm_requests.clear()
        self.embedding_requests.clear()

        async with lightrag_client.open_client(self.create_client()) as client:
            self.assertEqual(len(await client.chunk_entity_relation_graph.get_all_edges()), 3)
            retrieved = await retrieve_graph(QUESTION, client, top_k=2, chunk_top_k=1)
            resolved = await resolve_graph_evidence(retrieved, client, self.passages)

        self.assertEqual(retrieved["metadata"]["query_mode"], "hybrid")
        self.assertEqual({row["entity_name"] for row in retrieved["entities"]}, {
            "Colonel Rowan", "Task Group Indigo", "Hill Amber",
        })
        self.assertCountEqual(
            [frozenset((row["src_id"], row["tgt_id"])) for row in resolved["relationships"]],
            EXPECTED_EDGES,
        )
        self.assertCountEqual(resolved["passages"], relevant_passages)
        self.assertEqual(len(retrieved["chunks"]), 1)
        self.assertEqual(len(resolved["passages"]), 2)
        for relation in resolved["relationships"]:
            doc_id, _ = EXPECTED_EDGES[frozenset((relation["src_id"], relation["tgt_id"]))]
            self.assertEqual(relation["passage_ids"], [f"{doc_id}_p001"])

        self.assertEqual(
            [row["chunk_id"] for row in resolved["chunks"]],
            [row["chunk_id"] for row in retrieved["chunks"]],
        )
        self.assertEqual(
            [(row["src_id"], row["tgt_id"]) for row in resolved["relationships"]],
            [(row["src_id"], row["tgt_id"]) for row in retrieved["relationships"]],
        )
        ordered_ids = [chunk["passage_id"] for chunk in resolved["chunks"]]
        for relation in resolved["relationships"]:
            ordered_ids.extend(relation["passage_ids"])
        self.assertEqual(
            [passage["passage_id"] for passage in resolved["passages"]],
            list(dict.fromkeys(ordered_ids)),
        )
        self.assertEqual(len(self.keyword_requests), 1)
        self.assertEqual(len(self.llm_requests), 1)
        self.assertIn("task: question answering | query: Hill Amber", self.embedding_requests)
        self.assertIn("task: question answering | query: command, capture", self.embedding_requests)

    async def test_resumes_interrupted_build_without_reextracting_completed_document(self):
        self.fail_passage = PASSAGES["synthetic_operation"]
        with self.assertRaisesRegex(RuntimeError, "Graph ingestion failed for document synthetic_operation"):
            await self.build_fixture()
        metadata_path = self.graph_directory / GRAPH_METADATA_FILENAME
        self.assertEqual(json.loads(metadata_path.read_text())["status"], "building")
        self.assertEqual(self.extracted_passages.count(PASSAGES["synthetic_command"]), 1)

        self.fail_passage = None
        action, mapping = await self.build_fixture()
        self.assertEqual(action, "resumed")
        self.assertEqual(set(mapping.values()), {passage["passage_id"] for passage in self.passages})
        self.assertCountEqual(self.extracted_passages, PASSAGES.values())
        self.assertEqual(json.loads(metadata_path.read_text())["status"], "ready")

    async def test_rejects_incompatible_settings_and_missing_artifacts_without_model_calls(self):
        action, _ = await self.build_fixture()
        self.assertEqual(action, "built")
        counts = (len(self.llm_requests), len(self.embedding_requests))
        with self.assertRaisesRegex(ValueError, "Saved graph configuration does not match"):
            await self.build_fixture(model="test/other-model")
        (self.graph_directory / "graph_chunk_entity_relation.graphml").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Missing or empty graph artifact"):
            await self.build_fixture()
        self.assertEqual((len(self.llm_requests), len(self.embedding_requests)), counts)

    async def test_ingestion_preserves_distinct_passage_ids_for_repeated_text(self):
        first = self.passages[0]
        repeated = {**first, "passage_id": f"{first['document_id']}_p002"}
        self.passages.insert(1, repeated)
        document_path = self.documents_dir / f"{first['document_id']}.json"
        document = json.loads(document_path.read_text(encoding="utf-8"))
        document["text"] = f"{first['text']}\n\n{repeated['text']}"
        document_path.write_text(json.dumps(document), encoding="utf-8")

        mapping = await self.ingest_fixture()
        self.assertEqual(len(mapping), 3)
        chunk_ids = {chunk_id for chunk_id, passage_id in mapping.items() if passage_id in {
            first["passage_id"], repeated["passage_id"],
        }}
        self.assertEqual(len(chunk_ids), 2)
        index = faiss.read_index(str(self.graph_directory / "faiss_index_chunks.index"))
        self.assertEqual(index.ntotal, 3)

        async with lightrag_client.open_client(self.create_client()) as client:
            for chunk_id in chunk_ids:
                source = await client.text_chunks.get_by_id(chunk_id)
                self.assertEqual(source["passage_id"], mapping[chunk_id])
                self.assertEqual(source["content"], first["text"])
                self.assertEqual(source["source_url"], first["source_url"])
            edge = await client.chunk_entity_relation_graph.get_edge("Colonel Rowan", "Task Group Indigo")
            self.assertEqual(set(edge["source_id"].split("<SEP>")), chunk_ids)

    async def test_extraction_pilot_script_reports_graph_sources_and_usage(self):
        self.passages_path.write_text(json.dumps({"passages": self.passages}), encoding="utf-8")
        with (
            patch.object(check_live_extraction, "DATA", self.directory),
            patch.object(check_live_extraction, "PASSAGE_IDS", tuple(p["passage_id"] for p in self.passages)),
            patch.object(check_live_extraction, "MODEL", "test/model"),
            redirect_stdout(io.StringIO()) as output,
            llm_client.track_requests(8) as usage,
        ):
            await check_live_extraction.run_pilot(self.directory / "graph_pilot", 2048)

        report = output.getvalue()
        self.assertIn("ENTITIES (3)", report)
        self.assertIn("RELATIONSHIPS (2)", report)
        self.assertIn("Colonel Rowan", report)
        self.assertIn("COMMANDS", report)
        self.assertIn("synthetic_command_p001", report)
        self.assertIn("https://example.org/synthetic_command", report)
        self.assertNotIn("UNRESOLVED", report)
        self.assertEqual(usage.calls, len(self.llm_requests))
        self.assertGreater(usage.calls, 0)
        self.assertEqual(usage.total_tokens, 120 * usage.calls)
        self.assertEqual(usage.cost_reports, usage.calls)
        self.assertEqual(usage.cost, 0)

    async def test_build_graph_script_builds_and_reloads_without_extra_model_calls(self):
        self.passages_path.write_text(json.dumps({"passages": self.passages}), encoding="utf-8")
        original_passages = self.passages_path.read_bytes()
        options = {
            "passages_path": self.passages_path,
            "documents_dir": self.documents_dir,
            "working_dir": self.graph_directory,
            "model": "test/model",
            "extraction_output_tokens": 2048,
            "keyword_output_tokens": 256,
            "max_concurrency": 1,
        }
        with llm_client.track_requests(10) as build_usage:
            built = await build_graph.run_build(**options)

        self.assertEqual({k: v for k, v in built.items() if k != "analytics"}, {
            "action": "built",
            "documents": 2,
            "passages": 2,
            "entities": 3,
            "relationships": 2,
            "referenced_passages": 2,
            "unresolved_sources": 0,
        })
        self.assertEqual(built["analytics"]["approved_entities"], 3)
        self.assertEqual(built["analytics"]["approved_relationships"], 2)
        self.assertEqual(built["analytics"]["isolated_entities"], 0)
        self.assertEqual(build_usage.calls, len(self.llm_requests))
        self.assertEqual(build_usage.succeeded, build_usage.calls)
        self.assertEqual(build_usage.failed, 0)
        self.assertGreater(build_usage.calls, 0)

        saved_llm_count = len(self.llm_requests)
        saved_embedding_count = len(self.embedding_requests)
        with llm_client.track_requests(10) as reload_usage:
            reloaded = await build_graph.run_build(**options)

        self.assertEqual(reloaded, {**built, "action": "loaded"})
        self.assertEqual(reload_usage.calls, 0)
        self.assertEqual(len(self.llm_requests), saved_llm_count)
        self.assertEqual(len(self.embedding_requests), saved_embedding_count)
        self.assertEqual(self.passages_path.read_bytes(), original_passages)
