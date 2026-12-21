"""Offline tests of LightRAG's OpenRouter adapter."""

import io
import json
import os
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from investigator import lightrag_llm, llm_client


class LightRAGLLMTests(unittest.IsolatedAsyncioTestCase):
    async def test_forwards_chat_options_and_returns_complete_response(self):
        history = [{"role": "assistant", "content": "Previous extraction"}]
        response = '{"entities": []}'
        event_loop_thread = threading.get_ident()

        def generate_in_worker(*args, **kwargs):
            self.assertNotEqual(threading.get_ident(), event_loop_thread)
            return response

        with patch.object(lightrag_llm, "generate", side_effect=generate_in_worker) as generate:
            result = await lightrag_llm.generate_for_lightrag(
                "Extract entities", "Use the military schema", history,
                model="test/model", output_token_limit=2048,
                max_tokens=1024, response_format={"type": "json_object"},
                stream=False, hashing_kv=object(),
            )
        self.assertEqual(result, response)
        generate.assert_called_once_with(
            "Extract entities", "test/model",
            system_prompt="Use the military schema", history_messages=history,
            max_tokens=1024, response_format={"type": "json_object"},
            reject_truncated=True,
        )

    async def test_enforces_role_output_token_limit(self):
        for requested, expected in ((None, 2048), (4096, 2048), (512, 512)):
            with self.subTest(requested=requested):
                with patch.object(lightrag_llm, "generate", return_value="Complete") as generate:
                    await lightrag_llm.generate_for_lightrag(
                        "Extract entities", model="test/model",
                        output_token_limit=2048, max_tokens=requested,
                    )
                self.assertEqual(generate.call_args.kwargs["max_tokens"], expected)

    async def test_rejects_invalid_limits_or_streaming_before_transport(self):
        for role_limit, requested, stream in (
            (0, None, False), (-1, None, False), (True, None, False),
            (1.5, None, False), (2048, 0, False), (2048, -1, False),
            (2048, True, False), (2048, "512", False), (2048, None, True),
        ):
            with self.subTest(role_limit=role_limit, requested=requested, stream=stream):
                with patch.object(lightrag_llm, "generate") as generate:
                    with self.assertRaises(ValueError):
                        await lightrag_llm.generate_for_lightrag(
                            "Extract entities", model="test/model",
                            output_token_limit=role_limit, max_tokens=requested, stream=stream,
                        )
                    generate.assert_not_called()

    async def test_uses_real_client_and_propagates_model_failures(self):
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-only-key"}):
            with patch.object(llm_client, "urlopen") as send:
                send.return_value = io.BytesIO(json.dumps({
                    "choices": [{"finish_reason": "stop", "message": {"content": "Complete extraction"}}],
                }).encode())
                self.assertEqual(await lightrag_llm.generate_for_lightrag(
                    "Extract entities", model="test/model", output_token_limit=2048,
                ), "Complete extraction")
                self.assertEqual(json.loads(send.call_args.args[0].data)["max_tokens"], 2048)

                send.return_value = io.BytesIO(json.dumps({
                    "choices": [{"finish_reason": "length", "message": {"content": "Partial extraction"}}],
                }).encode())
                with self.assertRaisesRegex(RuntimeError, "truncated"):
                    await lightrag_llm.generate_for_lightrag(
                        "Extract entities", model="test/model", output_token_limit=2048,
                    )

                send.return_value = io.BytesIO(b"invalid JSON")
                with self.assertRaisesRegex(RuntimeError, "invalid JSON"):
                    await lightrag_llm.generate_for_lightrag(
                        "Extract entities", model="test/model", output_token_limit=2048,
                    )

                send.side_effect = HTTPError(llm_client.OPENROUTER_URL, 429, "Rate limit", {}, None)
                with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
                    await lightrag_llm.generate_for_lightrag(
                        "Extract entities", model="test/model", output_token_limit=2048,
                    )
