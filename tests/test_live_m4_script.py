"""Offline unit tests for the P20.3 live M4 development verification script."""

from contextlib import asynccontextmanager, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from investigator import llm_client
from scripts import check_live_m4


class LiveM4ScriptTests(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.data / "development").mkdir()
        (self.data / "development" / "questions.json").write_text(json.dumps([
            {"question_id": "Q01", "question": "Who commanded VII Corps?"},
            {"question_id": "Q12", "question": "How many shells were fired?"},
        ]), encoding="utf-8")
        (self.data / "passages.json").touch()
        (self.data / "vector_index.faiss").touch()
        self.passage = {
            "passage_id": "doc_a_p001",
            "source_url": "https://example.org/a",
            "text": "Collins commanded VII Corps.",
        }
        self.tokenizer = SimpleNamespace(display_name=lambda: "nvidia/nemotron", is_estimate=False)
        self.enterContext(patch.object(check_live_m4, "DATA", self.data))
        self.enterContext(patch.object(check_live_m4, "load_evidence_tokenizer", return_value=self.tokenizer))
        self.load_index = self.enterContext(patch.object(
            check_live_m4.indexing, "build_or_load_index", return_value=(object(), [self.passage])
        ))
        self.validate_graph = self.enterContext(patch.object(
            check_live_m4.querying, "validate_ready_graph", return_value=[self.passage]
        ))
        self.create_client = self.enterContext(patch.object(
            check_live_m4, "create_client", return_value=object()
        ))

        @asynccontextmanager
        async def fake_open(client):
            yield client

        self.enterContext(patch.object(check_live_m4, "open_client", side_effect=fake_open))
        self.ord_result = {
            "method": "ordinary",
            "answer": "Collins commanded VII Corps.",
            "citations": [self.passage],
            "token_count": 120,
            "token_limit": 2000,
            "tokenizer_name": "nvidia/nemotron",
            "is_estimate": False,
        }
        self.grp_result = {
            "method": "graph",
            "answer": "Collins commanded VII Corps.",
            "citations": [self.passage],
            "token_count": 160,
            "token_limit": 2000,
            "tokenizer_name": "nvidia/nemotron",
            "is_estimate": False,
            "graph_nodes": [{"name": "Collins", "entity_type": "person"}],
            "graph_relationships": [{
                "source": "Collins",
                "target": "VII Corps",
                "keywords": "COMMANDS",
                "description": "Collins commanded VII Corps.",
                "passage_ids": ["doc_a_p001"],
            }],
            "graph_passages": [self.passage],
        }
        self.mock_query = self.enterContext(patch.object(
            check_live_m4.querying, "query", return_value=self.ord_result
        ))
        self.mock_query_graph = self.enterContext(patch.object(
            check_live_m4.querying, "query_graph", new=AsyncMock(return_value=self.grp_result)
        ))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def test_runs_both_methods_tracks_usage_and_saves_report(self):
        report_path = self.data / "out" / "m4_report.json"

        def tracked_ord(*args, **kwargs):
            usage = llm_client._request_usage.get()
            usage.reserve_call()
            usage.record_usage({"prompt_tokens": 500, "completion_tokens": 50, "total_tokens": 550, "cost": 0.0}, provider="NVIDIA")
            usage.record_response(provider="NVIDIA", finish_reason="stop", elapsed=1.5, ok=True)
            return self.ord_result

        self.mock_query.side_effect = tracked_ord
        status = check_live_m4.main(["--questions", "Q01", "--save-report", str(report_path)])

        self.assertEqual(status, 0)
        self.mock_query.assert_called_once()
        self.mock_query_graph.assert_awaited_once()
        out = self.output.getvalue()
        self.assertIn("Status: PASS", out)
        self.assertIn("Answering model: nvidia/nemotron-3.5-super-vl:free", out)
        self.assertIn("tokens=120/2000", out)
        self.assertIn("tokens=160/2000", out)
        self.assertIn("Collins -- [COMMANDS]--> VII Corps", out)
        self.assertIn("OpenRouter calls: 1/16", out)
        saved = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["status"], "PASS")
        self.assertEqual(len(saved["results"]), 1)

    def test_handles_partial_failure_missing_artifacts_and_bad_args(self):
        with self.subTest(case="partial_mode_failure_returns_nonzero"):
            self.mock_query_graph.side_effect = [RuntimeError("HTTP 429"), self.grp_result]
            status = check_live_m4.main([])
            self.assertEqual(status, 1)
            self.assertEqual(self.mock_query.call_count, 2)
            self.assertEqual(self.mock_query_graph.await_count, 2)
            self.assertIn("Status: FAIL", self.output.getvalue())
            self.assertIn("HTTP 429", self.output.getvalue())

        with self.subTest(case="unknown_development_question_rejected"):
            status = check_live_m4.main(["--questions", "Q02"])
            self.assertEqual(status, 1)
            self.assertIn("Unknown development question ID: Q02", self.output.getvalue())

        with self.subTest(case="missing_index_fails_before_querying"):
            self.mock_query.reset_mock()
            (self.data / "vector_index.faiss").unlink()
            status = check_live_m4.main([])
            self.assertEqual(status, 1)
            self.mock_query.assert_not_called()

        with self.subTest(case="invalid_cli_arguments"):
            for argv in (["--model", "  "], ["--max-calls", "0"], ["--token-limit", "-5"], ["--questions", " , "]):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                    check_live_m4.main(argv)
                self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
