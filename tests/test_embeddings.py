"""Offline unit tests for the shared Ollama embedding request."""

import io
import json
import unittest
from copy import deepcopy
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from investigator import embeddings


class PassageEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.passages = [
            {"passage_id": "doc_001_p001", "title": "Battle of Cherbourg", "text": "The VII Corps advanced."},
            {"passage_id": "doc_002_p001", "title": "Order of Battle", "text": "Collins commanded VII Corps."},
        ]

    def test_embed_passages_formats_document_inputs(self):
        with patch.object(embeddings, "_request_embeddings", return_value=[]) as request:
            embeddings.embed_passages(self.passages)

        request.assert_called_once_with([
            "title: Battle of Cherbourg | text: The VII Corps advanced.",
            "title: Order of Battle | text: Collins commanded VII Corps.",
        ])

    def test_embed_passages_preserves_vector_order(self):
        vectors = [[1.0, 0.0], [0.0, 1.0]]
        with patch.object(embeddings, "_request_embeddings", return_value=vectors):
            self.assertEqual(embeddings.embed_passages(self.passages), vectors)

    def test_embed_passages_handles_empty_input(self):
        with patch.object(embeddings, "_request_embeddings") as request:
            self.assertEqual(embeddings.embed_passages([]), [])
        request.assert_not_called()

    def test_embed_passages_preserves_original_passages(self):
        original = deepcopy(self.passages)
        with patch.object(embeddings, "_request_embeddings", return_value=[]):
            embeddings.embed_passages(self.passages)

        self.assertEqual(self.passages, original)


class QueryEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.vector = [1.0] + [0.0] * 767

    def test_embed_query_formats_question(self):
        with patch.object(embeddings, "_request_embeddings", return_value=[self.vector]) as request:
            embeddings.embed_query("Who commanded the VII Corps?")

        request.assert_called_once_with([
            "task: question answering | query: Who commanded the VII Corps?"
        ])

    def test_embed_query_returns_single_vector(self):
        with patch.object(embeddings, "_request_embeddings", return_value=[self.vector]):
            self.assertEqual(embeddings.embed_query("Example question?"), self.vector)

    def test_embed_query_rejects_empty_question(self):
        with patch.object(embeddings, "_request_embeddings") as request:
            for question in ("", "  \n\t "):
                with self.subTest(question=question):
                    with self.assertRaisesRegex(ValueError, "question must not be empty"):
                        embeddings.embed_query(question)
            request.assert_not_called()


class EmbeddingRequestTests(unittest.TestCase):
    def setUp(self):
        self.first_vector = [1.0] + [0.0] * 767
        self.second_vector = [0.0, 1.0] + [0.0] * 766

    def test_sends_correct_request_and_returns_vectors_in_order(self):
        payload = {"embeddings": [self.first_vector, self.second_vector]}
        with patch.object(embeddings, "urlopen", return_value=io.BytesIO(json.dumps(payload).encode())) as send:
            result = embeddings._request_embeddings(["First input", "Second input"])

        request = send.call_args.args[0]
        self.assertEqual(request.full_url, "http://localhost:11434/api/embed")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(json.loads(request.data), {
            "model": "embeddinggemma-2:270m",
            "input": ["First input", "Second input"],
            "truncate": False,
        })
        self.assertGreater(send.call_args.kwargs["timeout"], 0)
        self.assertEqual(result, [self.first_vector, self.second_vector])

    def test_empty_input_does_not_call_ollama(self):
        with patch.object(embeddings, "urlopen") as send:
            self.assertEqual(embeddings._request_embeddings([]), [])
        send.assert_not_called()

    def test_rejects_wrong_embedding_count(self):
        payload = {"embeddings": [self.first_vector]}
        with patch.object(embeddings, "urlopen", return_value=io.BytesIO(json.dumps(payload).encode())):
            with self.assertRaisesRegex(RuntimeError, "number of embeddings"):
                embeddings._request_embeddings(["First input", "Second input"])

    def test_rejects_wrong_vector_dimensions(self):
        payload = {"embeddings": [[1.0, 0.0]]}
        with patch.object(embeddings, "urlopen", return_value=io.BytesIO(json.dumps(payload).encode())):
            with self.assertRaisesRegex(RuntimeError, "invalid dimensions"):
                embeddings._request_embeddings(["First input"])

    def test_rejects_invalid_vector_values(self):
        for value in ("invalid", float("nan"), float("inf"), True):
            with self.subTest(value=value):
                payload = {"embeddings": [[value] + [0.0] * 767]}
                with patch.object(embeddings, "urlopen", return_value=io.BytesIO(json.dumps(payload).encode())):
                    with self.assertRaisesRegex(RuntimeError, "invalid numeric value"):
                        embeddings._request_embeddings(["First input"])

    def test_rejects_invalid_json(self):
        with patch.object(embeddings, "urlopen", return_value=io.BytesIO(b"not JSON")):
            with self.assertRaisesRegex(RuntimeError, "invalid JSON"):
                embeddings._request_embeddings(["First input"])

    def test_reports_connection_failure(self):
        with patch.object(embeddings, "urlopen", side_effect=URLError("connection refused")):
            with self.assertRaisesRegex(RuntimeError, "local Ollama service"):
                embeddings._request_embeddings(["First input"])

    def test_reports_http_error(self):
        error = HTTPError("http://localhost:11434/api/embed", 404, "Not Found", {}, None)
        with patch.object(embeddings, "urlopen", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "HTTP 404"):
                embeddings._request_embeddings(["First input"])
