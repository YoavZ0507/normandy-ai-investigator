"""Offline tests for LightRAG configuration and storage lifecycle."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from lightrag.kg.faiss_impl import FaissVectorDBStorage
from lightrag.kg.networkx_impl import NetworkXStorage
from lightrag.utils import Tokenizer

from investigator import lightrag_client
from investigator.embeddings import EMBEDDING_DIMENSIONS, MODEL_NAME
from investigator.graph_schema import build_extraction_guidance
from investigator.lightrag_embeddings import embed_for_lightrag
from investigator.lightrag_llm import generate_for_lightrag


class ByteTokenizer:
    """Deterministic tokenizer substitute for offline storage tests."""

    def encode(self, content):
        return list(content.encode("utf-8"))

    def decode(self, tokens):
        return bytes(tokens).decode("utf-8")


class LightRAGClientTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.options = {
            "model": "test/model",
            "extraction_output_tokens": 2048,
            "keyword_output_tokens": 256,
            "working_dir": self.directory / "graph",
        }

    def test_create_client_configures_local_storage_and_model_adapters(self):
        with patch.object(lightrag_client, "LightRAG") as constructor:
            self.assertIs(lightrag_client.create_client(**self.options), constructor.return_value)
        options = constructor.call_args.kwargs
        self.assertEqual(options["working_dir"], str(self.options["working_dir"].resolve()))
        self.assertEqual(options["graph_storage"], "NetworkXStorage")
        self.assertEqual(options["vector_storage"], "FaissVectorDBStorage")
        self.assertEqual(options["kv_storage"], "JsonKVStorage")
        self.assertEqual(options["config_storage"], "JsonKVStorage")
        self.assertEqual(options["doc_status_storage"], "JsonDocStatusStorage")
        self.assertEqual(options["addon_params"]["entity_types_guidance"], build_extraction_guidance())
        self.assertIsNone(options["tokenizer"])
        self.assertIs(options["llm_model_func"], generate_for_lightrag)
        self.assertEqual(options["llm_model_name"], "test/model")
        self.assertEqual(options["embedding_func"].embedding_dim, EMBEDDING_DIMENSIONS)
        self.assertEqual(options["embedding_func"].model_name, MODEL_NAME)
        self.assertTrue(options["embedding_func"].supports_asymmetric)
        self.assertIs(options["embedding_func"].func, embed_for_lightrag)
        for role, limit in (("extract", 2048), ("keyword", 256), ("query", 512), ("vlm", 512)):
            with self.subTest(role=role):
                self.assertEqual(options["role_llm_configs"][role]["kwargs"], {
                    "model": "test/model", "output_token_limit": limit,
                })
                self.assertEqual(options["role_llm_configs"][role]["max_async"], 1)
        self.assertEqual(options["embedding_func_max_async"], 1)
        self.assertEqual(options["entity_extract_max_gleaning"], 1)
        self.assertTrue(options["enable_llm_cache"])

    def test_create_client_configures_parallel_extraction_and_cache_control(self):
        with patch.object(lightrag_client, "LightRAG") as constructor:
            lightrag_client.create_client(**self.options, max_concurrency=10, enable_llm_cache=False)
        options = constructor.call_args.kwargs
        self.assertEqual(options["llm_model_max_async"], 10)
        self.assertEqual(options["max_parallel_insert"], 10)
        self.assertEqual(options["entity_extract_max_gleaning"], 1)
        self.assertFalse(options["enable_llm_cache"])
        self.assertFalse(options["enable_llm_cache_for_entity_extract"])
        self.assertTrue(all(role["max_async"] == 10 for role in options["role_llm_configs"].values()))

    def test_rejects_invalid_configuration_before_constructing_client(self):
        for overrides in (
            {"model": " "}, {"extraction_output_tokens": 0},
            {"extraction_output_tokens": True}, {"keyword_output_tokens": -1},
            {"keyword_output_tokens": "512"},
            {"max_concurrency": 0}, {"max_concurrency": True},
            {"enable_llm_cache": "false"}, {"enable_llm_cache": 0},
        ):
            with self.subTest(overrides=overrides):
                with patch.object(lightrag_client, "LightRAG") as constructor:
                    with self.assertRaises(ValueError):
                        lightrag_client.create_client(**(self.options | overrides))
                    constructor.assert_not_called()

    async def test_initializes_and_finalizes_on_success_and_operation_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                client = SimpleNamespace(
                    working_dir=str(self.directory),
                    initialize_storages=AsyncMock(),
                    finalize_storages=AsyncMock(),
                )
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "operation failed"):
                        async with lightrag_client.open_client(client):
                            client.initialize_storages.assert_awaited_once()
                            raise RuntimeError("operation failed")
                else:
                    async with lightrag_client.open_client(client) as opened:
                        self.assertIs(opened, client)
                        client.initialize_storages.assert_awaited_once()
                        client.finalize_storages.assert_not_awaited()
                client.finalize_storages.assert_awaited_once()

    async def test_finalizes_and_propagates_initialization_failure(self):
        client = SimpleNamespace(
            working_dir=str(self.directory),
            initialize_storages=AsyncMock(side_effect=RuntimeError("storage unavailable")),
            finalize_storages=AsyncMock(),
        )
        with self.assertLogs(lightrag_client.logger, level="ERROR"):
            with self.assertRaisesRegex(RuntimeError, "storage unavailable"):
                async with lightrag_client.open_client(client):
                    self.fail("A failed client must not be yielded")
        client.finalize_storages.assert_awaited_once()

    async def test_real_storages_reopen_saved_workspace_without_model_calls(self):
        ordinary_index = self.directory / "vector_index.faiss"
        ordinary_index.write_bytes(b"ordinary index fixture")
        options = self.options | {"tokenizer": Tokenizer("test", ByteTokenizer())}
        cache_key = "hybrid:keywords:test"
        with (
            patch("investigator.llm_client.urlopen", side_effect=AssertionError("Unexpected model call")) as llm,
            patch("investigator.embeddings.urlopen", side_effect=AssertionError("Unexpected embedding call")) as embed,
        ):
            first = lightrag_client.create_client(**options)
            async with lightrag_client.open_client(first) as client:
                self.assertIsInstance(client.chunk_entity_relation_graph, NetworkXStorage)
                for storage in (client.entities_vdb, client.relationships_vdb, client.chunks_vdb):
                    self.assertIsInstance(storage, FaissVectorDBStorage)
                self.assertEqual(client.get_llm_role_config("extract")["model"], "test/model")
                await client.llm_response_cache.upsert({
                    cache_key: {"return": "Saved response", "cache_type": "keywords"},
                })

            config_file = options["working_dir"] / "kv_workspace_config.json"
            self.assertTrue(config_file.is_file())
            saved_config = json.loads(config_file.read_text())
            self.assertTrue(saved_config)

            second = lightrag_client.create_client(**options)
            async with lightrag_client.open_client(second) as client:
                saved_response = await client.llm_response_cache.get_by_id(cache_key)
                self.assertEqual(saved_response["return"], "Saved response")
            self.assertEqual(json.loads(config_file.read_text()), saved_config)
            llm.assert_not_called()
            embed.assert_not_called()
        self.assertEqual(ordinary_index.read_bytes(), b"ordinary index fixture")
