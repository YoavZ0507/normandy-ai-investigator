"""Offline unit tests for the shared Ollama embedding request."""

import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from investigator import embeddings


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
