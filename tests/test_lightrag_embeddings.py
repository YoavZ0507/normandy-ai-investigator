"""Offline tests of LightRAG's local embedding adapter."""

import io
import json
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import numpy as np
from lightrag.utils import EmbeddingFunc

from investigator import embeddings, lightrag_embeddings


class LightRAGEmbeddingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.first_vector = [1.0] + [0.0] * 767
        self.second_vector = [0.0, 1.0] + [0.0] * 766

    async def test_document_batch_preserves_order_and_uses_worker_thread(self):
        texts = ["Collins, a corps commander", "Collins commanded VII Corps"]
        vectors = [self.first_vector, self.second_vector]
        event_loop_thread = threading.get_ident()

        def send_in_worker(*args, **kwargs):
            self.assertNotEqual(threading.get_ident(), event_loop_thread)
            return io.BytesIO(json.dumps({"embeddings": vectors}).encode())

        with patch.object(embeddings, "urlopen", side_effect=send_in_worker) as send:
            result = await lightrag_embeddings.embed_for_lightrag(texts)

        send.assert_called_once()
        self.assertEqual(json.loads(send.call_args.args[0].data), {
            "model": embeddings.MODEL_NAME,
            "input": [
                "title: none | text: Collins, a corps commander",
                "title: none | text: Collins commanded VII Corps",
            ],
            "truncate": False,
        })
        self.assertEqual(result.shape, (2, 768))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result, vectors)
        self.assertEqual(texts, ["Collins, a corps commander", "Collins commanded VII Corps"])

    async def test_query_batch_works_through_lightrag_embedding_interface(self):
        adapter = EmbeddingFunc(
            embedding_dim=embeddings.EMBEDDING_DIMENSIONS,
            func=lightrag_embeddings.embed_for_lightrag,
            supports_asymmetric=True,
        )
        for queries, vectors, expected_inputs in (
            ([" Who commanded VII Corps? "], [self.first_vector],
             ["task: question answering | query: Who commanded VII Corps?"]),
            (["Collins", "Cherbourg"], [self.first_vector, self.second_vector],
             ["task: question answering | query: Collins", "task: question answering | query: Cherbourg"]),
        ):
            with self.subTest(queries=queries):
                response = io.BytesIO(json.dumps({"embeddings": vectors}).encode())
                with patch.object(embeddings, "urlopen", return_value=response) as send:
                    result = await adapter(queries, context="query")
                send.assert_called_once()
                self.assertEqual(json.loads(send.call_args.args[0].data)["input"], expected_inputs)
                self.assertEqual(result.shape, (len(queries), 768))
                np.testing.assert_array_equal(result, vectors)

    async def test_empty_batch_returns_empty_matrix_without_transport(self):
        with patch.object(embeddings, "urlopen") as send:
            for context in ("document", "query"):
                with self.subTest(context=context):
                    result = await lightrag_embeddings.embed_for_lightrag([], context=context)
                    self.assertEqual(result.shape, (0, 768))
                    self.assertEqual(result.dtype, np.float32)
        send.assert_not_called()

    async def test_rejects_invalid_inputs_before_transport(self):
        with patch.object(embeddings, "urlopen") as send:
            for texts, context in (
                ("Collins", "document"), ([123], "document"), ([""], "document"),
                (["  "], "query"), (["Collins"], "unknown"),
            ):
                with self.subTest(texts=texts, context=context):
                    with self.assertRaises(ValueError):
                        await lightrag_embeddings.embed_for_lightrag(texts, context=context)
        send.assert_not_called()

    async def test_rejects_invalid_embedding_responses(self):
        for vectors, error in (
            ([], "number of embeddings"),
            ([[1.0, 0.0]], "invalid dimensions"),
            ([[float("nan")] + [0.0] * 767], "invalid numeric value"),
            ([[1e40] + [0.0] * 767], "finite float32"),
        ):
            with self.subTest(error=error):
                response = io.BytesIO(json.dumps({"embeddings": vectors}).encode())
                with patch.object(embeddings, "urlopen", return_value=response):
                    with self.assertRaisesRegex(RuntimeError, error):
                        await lightrag_embeddings.embed_for_lightrag(["Collins"])

    async def test_propagates_ollama_transport_failures(self):
        for failure, error in (
            (URLError("connection refused"), "local Ollama service"),
            (HTTPError(embeddings.OLLAMA_EMBED_URL, 404, "Not Found", {}, None), "HTTP 404"),
        ):
            with self.subTest(error=error):
                with patch.object(embeddings, "urlopen", side_effect=failure):
                    with self.assertRaisesRegex(RuntimeError, error):
                        await lightrag_embeddings.embed_for_lightrag(["Collins"])
