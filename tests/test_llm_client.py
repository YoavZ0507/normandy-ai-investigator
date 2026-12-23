"""Offline tests for the OpenRouter language model client."""

import io
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from investigator import llm_client


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.waits = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.now += seconds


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
            "reasoning": {"enabled": False},
        })
        self.assertEqual(self.send.call_args.kwargs["timeout"], 60)

    def test_returns_generated_text_unchanged(self):
        expected = ' {"answer": "Example answer"}\n'
        self.set_response(expected)
        self.assertEqual(llm_client.generate(self.prompt, self.model), expected)

    def test_tracked_requests_measure_usage_and_enforce_scoped_limit(self):
        payload = {
            "choices": [{"message": {"content": "Example answer"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "cost": 0},
        }
        self.send.return_value = io.BytesIO(json.dumps(payload).encode())
        with llm_client.track_requests(1) as usage:
            self.assertEqual(llm_client.generate(self.prompt, self.model), "Example answer")
            with self.assertRaisesRegex(RuntimeError, "request limit reached"):
                llm_client.generate(self.prompt, self.model)
        self.send.assert_called_once()
        self.assertEqual((usage.calls, usage.usage_reports, usage.cost_reports), (1, 1, 1))
        self.assertEqual((usage.input_tokens, usage.output_tokens, usage.total_tokens, usage.cost), (100, 20, 120, 0))

        self.set_response("Outside experiment")
        self.assertEqual(llm_client.generate(self.prompt, self.model), "Outside experiment")
        self.assertEqual(self.send.call_count, 2)

    def test_parallel_reservations_share_the_rate_limit_and_call_budget(self):
        clock = FakeClock()
        with patch.object(llm_client, "time", clock), llm_client.track_requests(10, requests_per_minute=10) as usage:
            with ThreadPoolExecutor(max_workers=10) as executor:
                list(executor.map(lambda _: usage.reserve_call(), range(10)))
            self.assertEqual(usage.calls, 10)
            self.assertEqual(clock.waits, [6.0] * 9)
            with self.assertRaisesRegex(RuntimeError, "request limit reached"):
                usage.reserve_call()
            self.assertEqual(len(clock.waits), 9)

    def test_rate_limit_counts_failed_http_calls_and_respects_idle_time(self):
        clock = FakeClock()
        self.send.side_effect = HTTPError(llm_client.OPENROUTER_URL, 429, "Rate limit", {}, None)
        with patch.object(llm_client, "time", clock), llm_client.track_requests(3, requests_per_minute=10) as usage:
            with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
                llm_client.generate(self.prompt, self.model)
            clock.now = 2.0
            self.send.side_effect = None
            self.set_response("Second response")
            llm_client.generate(self.prompt, self.model)
            clock.now = 20.0
            self.set_response("Third response")
            llm_client.generate(self.prompt, self.model)
            self.assertEqual(clock.waits, [4.0])
            self.assertEqual(usage.calls, 3)

    def test_rejects_invalid_request_rate_limits(self):
        for rate in (0, -1, True, 1.5, "10"):
            with self.subTest(rate=rate):
                with self.assertRaisesRegex(ValueError, "requests_per_minute"):
                    with llm_client.track_requests(10, requests_per_minute=rate):
                        self.fail("Invalid request rate must be rejected")

    def test_sends_system_instructions_history_and_custom_settings(self):
        self.set_response('{"entities": []}')
        history = [
            {"role": "user", "content": "Extract entities."},
            {"role": "assistant", "content": "Previous extraction"},
        ]
        expected_history = [message.copy() for message in history]
        self.assertEqual(llm_client.generate(
            self.prompt, self.model,
            system_prompt="Extract military entities.",
            history_messages=history,
            max_tokens=2048,
            response_format={"type": "json_object"},
        ), '{"entities": []}')
        body = json.loads(self.send.call_args.args[0].data)
        self.assertEqual(body, {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "Extract military entities."},
                *expected_history,
                {"role": "user", "content": self.prompt},
            ],
            "max_tokens": 2048,
            "reasoning": {"enabled": False},
            "response_format": {"type": "json_object"},
        })
        self.assertEqual(history, expected_history)

    def test_invalid_request_options_prevent_network_call(self):
        for options in (
            {"max_tokens": 0}, {"max_tokens": -1}, {"max_tokens": True},
            {"max_tokens": 1.5}, {"max_tokens": "512"},
            {"system_prompt": 123}, {"history_messages": "history"},
            {"history_messages": [None]}, {"history_messages": [{"role": "user"}]},
            {"history_messages": [{"role": "tool", "content": "text"}]},
            {"history_messages": [{"role": "assistant", "content": 42}]},
            {"response_format": {"type": "unknown"}}, {"response_format": "json"},
        ):
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    llm_client.generate(self.prompt, self.model, **options)
        self.send.assert_not_called()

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

    def test_logs_response_metadata_and_usage(self):
        payload = {
            "id": "gen-test-123",
            "model": self.model,
            "provider": "Test provider",
            "choices": [{"finish_reason": "stop", "message": {"content": "Example answer"}}],
            "usage": {
                "prompt_tokens": 124, "completion_tokens": 24, "total_tokens": 148, "cost": 0,
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
        }
        response = io.BytesIO(json.dumps(payload).encode())
        response.status = 200
        self.send.return_value = response

        with self.assertLogs(llm_client.logger, level="INFO") as logs:
            self.assertEqual(llm_client.generate(self.prompt, self.model), "Example answer")

        output = "\n".join(logs.output)
        for expected in (
            f"prompt_chars={len(self.prompt)}", "max_tokens=512", "timeout=60s", "reasoning_enabled=false", "status=200",
            "generation_id=gen-test-123", f"served_model={self.model}", "provider=Test provider",
            "finish_reason=stop", "response_chars=14", "input_tokens=124", "output_tokens=24", "total_tokens=148", "reasoning_tokens=0", "cost_credits=0",
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, output)

    def test_logs_http_failure_and_elapsed_time(self):
        self.send.side_effect = HTTPError(llm_client.OPENROUTER_URL, 429, "Rate limit", {}, None)
        with self.assertLogs(llm_client.logger, level="ERROR") as logs:
            with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
                llm_client.generate(self.prompt, self.model)
        output = "\n".join(logs.output)
        self.assertIn("HTTP 429", output)
        self.assertIn("elapsed=", output)

    def test_logs_output_limit_warning(self):
        payload = {"choices": [{"finish_reason": "length", "message": {"content": "Partial answer"}}]}
        self.send.return_value = io.BytesIO(json.dumps(payload).encode())

        with self.assertLogs(llm_client.logger, level="WARNING") as logs:
            self.assertEqual(llm_client.generate(self.prompt, self.model), "Partial answer")
        self.assertIn("output-token limit: max_tokens=512", "\n".join(logs.output))

    def test_rejects_truncated_output_when_requested(self):
        payload = {"choices": [{"finish_reason": "length", "message": {"content": "Partial extraction"}}]}
        self.send.return_value = io.BytesIO(json.dumps(payload).encode())
        with self.assertLogs(llm_client.logger, level="WARNING") as logs:
            with self.assertRaisesRegex(RuntimeError, "truncated"):
                llm_client.generate(self.prompt, self.model, max_tokens=2048, reject_truncated=True)
        self.assertIn("output-token limit: max_tokens=2048", "\n".join(logs.output))

    def test_rejects_provider_error_finish_reason(self):
        payload = {
            "provider": "Featherless",
            "choices": [{"finish_reason": "error", "message": {"content": "entity"}}],
        }
        self.send.return_value = io.BytesIO(json.dumps(payload).encode())
        with self.assertLogs(llm_client.logger, level="ERROR") as logs:
            with self.assertRaisesRegex(RuntimeError, "error finish_reason"):
                llm_client.generate(self.prompt, self.model)
        self.assertIn("provider=Featherless", "\n".join(logs.output))

    def test_tracked_requests_collect_provider_latency_and_error_analytics(self):
        ok_payload = {
            "provider": "DeepInfra",
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250, "cost": 0.001},
        }
        err_payload = {
            "provider": "Featherless",
            "choices": [{"finish_reason": "error", "message": {"content": "entity"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 1, "total_tokens": 101, "cost": 0},
        }
        self.send.side_effect = [
            io.BytesIO(json.dumps(ok_payload).encode()),
            io.BytesIO(json.dumps(err_payload).encode()),
            HTTPError(llm_client.OPENROUTER_URL, 429, "Rate limit", {}, None),
        ]
        with llm_client.track_requests(5) as usage:
            self.assertEqual(llm_client.generate(self.prompt, self.model), "ok")
            with self.assertRaisesRegex(RuntimeError, "error finish_reason"):
                llm_client.generate(self.prompt, self.model)
            with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
                llm_client.generate(self.prompt, self.model)

        self.assertEqual((usage.calls, usage.succeeded, usage.failed), (3, 1, 2))
        self.assertEqual(usage.provider_calls, {"DeepInfra": 1, "Featherless": 1})
        self.assertAlmostEqual(usage.provider_costs["DeepInfra"], 0.001)
        self.assertEqual(usage.finish_reasons, {"stop": 1, "error": 1})
        self.assertEqual(usage.error_reasons, {"provider_error": 1, "HTTP 429": 1})
        self.assertEqual(usage.output_token_counts, [50, 1])
        self.assertEqual(len(usage.latencies), 3)

    def test_logs_exclude_system_instructions_and_history(self):
        self.set_response("Example extraction")
        with self.assertLogs(llm_client.logger, level="INFO") as logs:
            llm_client.generate(
                self.prompt, self.model,
                system_prompt="private system instructions",
                history_messages=[{"role": "user", "content": "private history"}],
                max_tokens=2048,
            )
        output = "\n".join(logs.output)
        self.assertNotIn("private system instructions", output)
        self.assertNotIn("private history", output)
        self.assertIn("messages=3", output)
        self.assertIn("max_tokens=2048", output)

    def test_tracked_requests_record_per_call_telemetry_and_slicing(self):
        ok_payload = {
            "id": "gen-1",
            "model": "served/model",
            "provider": "Nvidia",
            "choices": [{"finish_reason": "stop", "message": {"content": "Answer text"}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150, "cost": 0.0},
        }
        err_payload = {
            "id": "gen-2",
            "model": "served/model",
            "provider": "Featherless",
            "choices": [{"finish_reason": "error", "message": {"content": "bad"}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 2, "total_tokens": 52, "cost": 0.0001},
        }
        self.send.side_effect = [
            io.BytesIO(json.dumps(ok_payload).encode()),
            io.BytesIO(json.dumps(err_payload).encode()),
            HTTPError(llm_client.OPENROUTER_URL, 429, "Rate limit", {}, None),
        ]
        with llm_client.track_requests(5) as usage:
            self.assertEqual(usage.record_count(), 0)
            self.assertEqual(llm_client.generate(self.prompt, self.model), "Answer text")
            after_first = usage.record_count()
            self.assertEqual(after_first, 1)
            with self.assertRaisesRegex(RuntimeError, "error finish_reason"):
                llm_client.generate(self.prompt, self.model)
            with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
                llm_client.generate(self.prompt, self.model)

        all_records = usage.records_since(0)
        self.assertEqual(len(all_records), 3)
        self.assertEqual(all_records[0]["generation_id"], "gen-1")
        self.assertEqual(all_records[0]["model"], "served/model")
        self.assertEqual(all_records[0]["provider"], "Nvidia")
        self.assertTrue(all_records[0]["ok"])
        self.assertEqual(
            (all_records[0]["input_tokens"], all_records[0]["output_tokens"], all_records[0]["total_tokens"]),
            (120, 30, 150),
        )
        self.assertEqual(all_records[0]["cost"], 0.0)

        tail = usage.records_since(after_first)
        self.assertEqual(len(tail), 2)
        self.assertFalse(tail[0]["ok"])
        self.assertEqual(tail[0]["error"], "provider_error")
        self.assertEqual(tail[0]["total_tokens"], 52)
        self.assertFalse(tail[1]["ok"])
        self.assertEqual(tail[1]["error"], "HTTP 429")
        self.assertIsNone(tail[1]["total_tokens"])
        self.assertIsNone(tail[1]["cost"])

        tail[0]["provider"] = "mutated"
        self.assertEqual(usage.call_records[1]["provider"], "Featherless")
