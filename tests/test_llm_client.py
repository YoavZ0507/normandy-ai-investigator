"""Offline tests for the OpenRouter language model client."""

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from investigator import llm_client


class LLMClientTests(unittest.TestCase):
    def setUp(self):
        self.prompt = "Answer using passage doc_001_p001."
        self.model = "test/model"
        self.key = "test-only-key"
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.env_file = Path(directory) / ".env"
        self.enterContext(patch.object(llm_client, "ENV_FILE", self.env_file))
        self.enterContext(patch.dict(os.environ, {"OPENROUTER_API_KEY": self.key}))
        self.send = self.enterContext(patch.object(llm_client, "urlopen"))

    def set_response(self, content):
        payload = {"choices": [{"message": {"content": content}}]}
        self.send.return_value = io.BytesIO(json.dumps(payload).encode())

    def test_sends_prepared_prompt_with_model_and_bounded_request(self):
        self.set_response("Example answer")
        llm_client.generate(self.prompt, self.model)

        self.send.assert_called_once()
        request = self.send.call_args.args[0]
        self.assertEqual(request.full_url, "https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-only-key")
        self.assertEqual(request.get_header("Content-type"), "application/json")
        self.assertEqual(json.loads(request.data), {
            "model": self.model,
            "messages": [{"role": "user", "content": self.prompt}],
            "max_tokens": 512,
        })
        self.assertEqual(self.send.call_args.kwargs["timeout"], 60)

    def test_returns_generated_text_unchanged(self):
        expected = ' {"answer": "Example answer"}\n'
        self.set_response(expected)
        self.assertEqual(llm_client.generate(self.prompt, self.model), expected)

    def test_loads_key_from_local_env_file(self):
        self.env_file.write_text('OPENROUTER_API_KEY="file-test-key"\n')
        self.set_response("Example answer")
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}):
            llm_client.generate(self.prompt, self.model)
        request = self.send.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer file-test-key")

    def test_environment_key_takes_precedence(self):
        self.env_file.write_text("OPENROUTER_API_KEY=file-test-key\n")
        self.set_response("Example answer")
        llm_client.generate(self.prompt, self.model)
        request = self.send.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer test-only-key")

    def test_missing_key_prevents_request(self):
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "OPENROUTER_API_KEY"):
                llm_client.generate(self.prompt, self.model)
        self.send.assert_not_called()

    def test_empty_prompt_prevents_request(self):
        with self.assertRaisesRegex(ValueError, "prompt must not be empty"):
            llm_client.generate(" \n", self.model)
        self.send.assert_not_called()

    def test_empty_model_prevents_request(self):
        with self.assertRaisesRegex(ValueError, "model must not be empty"):
            llm_client.generate(self.prompt, " \n")
        self.send.assert_not_called()

    def test_http_error_reports_status(self):
        self.send.side_effect = HTTPError(llm_client.OPENROUTER_URL, 429, "Rate limit", {}, None)
        with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
            llm_client.generate(self.prompt, self.model)

    def test_connection_error_reports_failure(self):
        self.send.side_effect = URLError("connection refused")
        with self.assertRaisesRegex(RuntimeError, "Could not complete"):
            llm_client.generate(self.prompt, self.model)

    def test_timeout_reports_failure(self):
        self.send.side_effect = TimeoutError("timed out")
        with self.assertRaisesRegex(RuntimeError, "Could not complete"):
            llm_client.generate(self.prompt, self.model)

    def test_invalid_json_is_rejected(self):
        self.send.return_value = io.BytesIO(b"invalid json")
        with self.assertRaisesRegex(RuntimeError, "invalid JSON"):
            llm_client.generate(self.prompt, self.model)

    def test_malformed_response_is_rejected(self):
        for payload in ({}, {"choices": []}, {"choices": [None]}, {"choices": [{}]}):
            with self.subTest(payload=payload):
                self.send.return_value = io.BytesIO(json.dumps(payload).encode())
                with self.assertRaisesRegex(RuntimeError, "unexpected response structure"):
                    llm_client.generate(self.prompt, self.model)

    def test_missing_or_empty_text_is_rejected(self):
        for content in (None, "", "  \n", 5):
            with self.subTest(content=content):
                self.set_response(content)
                with self.assertRaisesRegex(RuntimeError, "no generated text"):
                    llm_client.generate(self.prompt, self.model)

    def test_logs_exclude_key_prompt_and_generated_text(self):
        self.set_response("private generated text")
        with self.assertLogs(llm_client.logger, level="INFO") as logs:
            llm_client.generate(self.prompt, self.model)
        output = "\n".join(logs.output)
        self.assertNotIn(self.key, output)
        self.assertNotIn(self.prompt, output)
        self.assertNotIn("private generated text", output)
        self.assertIn(self.model, output)
        self.assertIn("elapsed=", output)
