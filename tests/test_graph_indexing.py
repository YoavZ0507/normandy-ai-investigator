"""Offline tests for loading the shared passage collection for GraphRAG."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from investigator.embeddings import EMBEDDING_DIMENSIONS, MODEL_NAME
from investigator.graph_indexing import (
    GRAPH_METADATA_FILENAME, REQUIRED_GRAPH_FILES, build_or_load_graph, ingest_passages, load_passages,
)
from investigator.graph_schema import build_extraction_guidance


class GraphIndexingTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = directory / "passages.json"
        self.first = {
            "document_id": "doc_a",
            "passage_id": "doc_a_p001",
            "title": "Command",
            "source_url": "https://example.org/command",
            "retrieved_at": "2026-12-19",
            "text": "Colonel Rowan commanded Task Group Indigo.\n",
        }
        self.second = {
            **self.first,
            "document_id": "doc_b",
            "passage_id": "doc_b_p001",
            "title": "Operations",
            "source_url": "https://example.org/operations",
        }
        self.third = {**self.first, "passage_id": "doc_a_p002", "text": "The unit advanced."}

    def test_load_passages_groups_by_document_and_preserves_order_and_metadata(self):
        passages = [self.first, self.second, self.third]
        self.path.write_text(json.dumps({"passages": passages}), encoding="utf-8")
        original = self.path.read_bytes()

        result = load_passages(self.path)

        self.assertEqual(list(result), ["doc_a", "doc_b"])
        self.assertEqual(result, {"doc_a": [self.first, self.third], "doc_b": [self.second]})
        self.assertEqual(self.path.read_bytes(), original)

    def test_load_passages_rejects_invalid_records(self):
        for payload, error in (
            ({"passages": []}, "nonempty list"),
            ({"passages": "invalid"}, "nonempty list"),
            ([], "nonempty list"),
            ({"passages": [self.first, self.first]}, "Duplicate saved passage ID"),
            ({"passages": [{**self.first, "document_id": ""}]}, "missing or invalid fields"),
            ({"passages": [{**self.first, "passage_id": " "}]}, "missing or invalid fields"),
            ({"passages": [{**self.first, "text": None}]}, "missing or invalid fields"),
            ({"passages": [{key: value for key, value in self.first.items() if key != "source_url"}]}, "missing or invalid fields"),
        ):
            with self.subTest(payload=payload):
                self.path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, error):
                    load_passages(self.path)

    def test_load_passages_reports_missing_or_malformed_file(self):
        with self.assertRaises(FileNotFoundError):
            load_passages(self.path)

        self.path.write_text("invalid JSON", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Invalid passage JSON"):
            load_passages(str(self.path))


class GraphIngestionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.document = {
            "document_id": "doc_a",
            "title": "Command",
            "source_url": "https://example.org/command",
            "retrieved_at": "2026-12-19",
            "text": "Colonel Rowan commanded Task Group Indigo.",
        }
        self.passage = {**self.document, "passage_id": "doc_a_p001"}
        self.options = {
            "model": "test/model", "extraction_output_tokens": 2048, "keyword_output_tokens": 256,
        }
        self.enterContext(patch("investigator.graph_indexing.load_documents", return_value=[self.document]))

    async def test_ingest_passages_rejects_invalid_source_data_before_creating_client(self):
        for grouped in (
            {}, {"missing_doc": [self.passage]}, {"doc_a": []},
            {"doc_a": [{**self.passage, "text": "Unknown text"}]},
            {"doc_a": [{**self.passage, "source_url": "https://example.org/other"}]},
            {"doc_a": [self.passage, self.passage]},
        ):
            with self.subTest(grouped=grouped):
                with patch("investigator.graph_indexing.create_client") as constructor:
                    with self.assertRaises(ValueError):
                        await ingest_passages(grouped, **self.options)
                    constructor.assert_not_called()

    async def test_ingest_passages_reports_failed_documents_and_missing_sources(self):
        for status, error in (
            ({"status": "failed"}, "Graph ingestion failed for document doc_a"),
            (None, "Graph ingestion failed for document doc_a"),
            ({"status": "processed", "chunks_list": []}, "Graph chunk count"),
            ({"status": "processed", "chunks_list": ["doc_a-doc_a_p001"]}, "Invalid graph source reference"),
        ):
            with self.subTest(status=status):
                client = SimpleNamespace(
                    working_dir="test-graph",
                    initialize_storages=AsyncMock(),
                    finalize_storages=AsyncMock(),
                    apipeline_enqueue_documents=AsyncMock(return_value="test-track"),
                    apipeline_process_enqueue_documents=AsyncMock(),
                    doc_status=SimpleNamespace(get_by_id=AsyncMock(return_value=status)),
                    text_chunks=SimpleNamespace(get_by_id=AsyncMock(return_value=None)),
                )
                with patch("investigator.graph_indexing.create_client", return_value=client):
                    with self.assertRaisesRegex(RuntimeError, error):
                        await ingest_passages({"doc_a": [self.passage]}, **self.options)
                client.apipeline_enqueue_documents.assert_awaited_once_with(
                    input=[self.document["text"]], ids=["doc_a"], file_paths=["doc_a.json"],
                    process_options="C",
                )
                client.apipeline_process_enqueue_documents.assert_awaited_once()
                client.finalize_storages.assert_awaited_once()


class GraphBuildTests(unittest.IsolatedAsyncioTestCase):
    async def test_build_or_load_graph_rejects_missing_or_invalid_metadata_in_existing_workspace(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        options = {
            "model": "test/model", "extraction_output_tokens": 2048,
            "keyword_output_tokens": 256, "working_dir": directory,
        }
        (directory / "graph_chunk_entity_relation.graphml").write_text("saved graph", encoding="utf-8")
        with (
            patch("investigator.graph_indexing.load_passages", return_value={"doc_a": [{"passage_id": "p001"}]}),
            patch("investigator.graph_indexing.ingest_passages") as ingest,
            patch("investigator.graph_indexing.create_client") as create,
        ):
            with self.assertRaisesRegex(FileNotFoundError, "Graph metadata missing"):
                await build_or_load_graph(**options)
            metadata_path = directory / GRAPH_METADATA_FILENAME
            for invalid in ("invalid JSON", '{"status": "unknown"}'):
                with self.subTest(invalid=invalid):
                    metadata_path.write_text(invalid, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "Invalid graph metadata"):
                        await build_or_load_graph(**options)
            ingest.assert_not_called()
            create.assert_not_called()

    async def test_build_or_load_graph_requires_graph_and_entity_relationship_indexes(self):
        passages = {"doc_a": [{"passage_id": "p001"}]}
        config = {
            "passages_sha256": hashlib.sha256(
                json.dumps(passages, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest(),
            "extraction_model": "test/model",
            "extraction_output_tokens": 2048,
            "schema_sha256": hashlib.sha256(build_extraction_guidance().encode("utf-8")).hexdigest(),
            "embedding_model": MODEL_NAME,
            "embedding_dimensions": EMBEDDING_DIMENSIONS,
        }
        for missing_artifact in (
            "graph_chunk_entity_relation.graphml",
            "faiss_index_entities.index",
            "faiss_index_relationships.index",
        ):
            with self.subTest(phase="reload", missing_artifact=missing_artifact):
                directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
                present = [name for name in REQUIRED_GRAPH_FILES if name != missing_artifact]
                for name in present:
                    (directory / name).write_text("ok", encoding="utf-8")
                (directory / GRAPH_METADATA_FILENAME).write_text(
                    json.dumps({"status": "ready", "config": config, "artifacts": present}),
                    encoding="utf-8",
                )
                with (
                    patch("investigator.graph_indexing.load_passages", return_value=passages),
                    patch("investigator.graph_indexing.ingest_passages") as ingest,
                    patch("investigator.graph_indexing.create_client") as create,
                ):
                    with self.assertRaisesRegex(ValueError, "Invalid graph artifact list"):
                        await build_or_load_graph(
                            model="test/model", extraction_output_tokens=2048,
                            keyword_output_tokens=256, working_dir=directory,
                        )
                    ingest.assert_not_called()
                    create.assert_not_called()

            with self.subTest(phase="build", missing_artifact=missing_artifact):
                directory = Path(self.enterContext(tempfile.TemporaryDirectory()))

                async def fake_ingest(*args, **kwargs):
                    for name in REQUIRED_GRAPH_FILES:
                        if name != missing_artifact:
                            (directory / name).write_text("ok", encoding="utf-8")
                    return {"doc_a-p001": "p001"}

                with (
                    patch("investigator.graph_indexing.load_passages", return_value=passages),
                    patch("investigator.graph_indexing.ingest_passages", side_effect=fake_ingest),
                ):
                    with self.assertRaisesRegex(RuntimeError, "did not persist the required artifacts"):
                        await build_or_load_graph(
                            model="test/model", extraction_output_tokens=2048,
                            keyword_output_tokens=256, working_dir=directory,
                        )
                saved = json.loads((directory / GRAPH_METADATA_FILENAME).read_text(encoding="utf-8"))
                self.assertEqual(saved["status"], "building")
