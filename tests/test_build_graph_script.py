"""Offline unit tests for the full-corpus graph build script."""

import io
import tempfile
import unittest
from contextlib import asynccontextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from investigator import llm_client
from scripts import build_graph


class FakeGraphClient:
    def __init__(self, nodes, edges):
        self.chunk_entity_relation_graph = SimpleNamespace(
            get_all_nodes=AsyncMock(return_value=nodes),
            get_all_edges=AsyncMock(return_value=edges),
        )


class BuildGraphScriptTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.passages_path = self.directory / "passages.json"
        self.documents_dir = self.directory / "documents"
        self.working_dir = self.directory / "graph"
        self.grouped = {
            "doc_a": [{"passage_id": "doc_a_p001"}],
            "doc_b": [{"passage_id": "doc_b_p001"}],
        }
        self.mapping = {
            "doc_a-doc_a_p001": "doc_a_p001",
            "doc_b-doc_b_p001": "doc_b_p001",
        }
        self.nodes = [
            {"id": "Colonel Rowan", "entity_type": "person", "source_id": "doc_a-doc_a_p001"},
            {"id": "Task Group Indigo", "entity_type": "military_unit", "source_id": "doc_a-doc_a_p001<SEP>doc_b-doc_b_p001"},
        ]
        self.edges = [
            {
                "source": "Colonel Rowan", "target": "Task Group Indigo",
                "keywords": "COMMANDS", "source_id": "doc_a-doc_a_p001",
            },
        ]
        self.enterContext(patch.object(build_graph, "DATA", self.directory))
        self.load = self.enterContext(patch.object(build_graph, "load_passages", return_value=self.grouped))
        self.build = self.enterContext(
            patch.object(build_graph, "build_or_load_graph", new=AsyncMock(return_value=("built", self.mapping)))
        )
        self.create = self.enterContext(
            patch.object(build_graph, "create_client", side_effect=lambda **kwargs: FakeGraphClient(self.nodes, self.edges))
        )

        @asynccontextmanager
        async def fake_open(client):
            yield client

        self.enterContext(patch.object(build_graph, "open_client", side_effect=fake_open))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def test_runs_with_approved_defaults_and_prints_summary(self):
        captured = {}

        async def record_build(**kwargs):
            usage = llm_client._request_usage.get()
            captured["max_calls"] = usage.max_calls
            captured["requests_per_minute"] = usage.requests_per_minute
            usage.reserve_call()
            usage.record_usage(
                {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150, "cost": 0.002},
                provider="DeepInfra",
            )
            usage.record_response(provider="DeepInfra", finish_reason="stop", elapsed=12.5, ok=True)
            return "built", self.mapping

        self.build.side_effect = record_build

        status = build_graph.main([])

        self.assertEqual(status, 0)
        self.assertEqual(build_graph.MODEL, "deepseek/deepseek-v3.2")
        self.assertEqual(captured, {"max_calls": 260, "requests_per_minute": 10})
        self.build.assert_awaited_once_with(
            model=build_graph.MODEL,
            extraction_output_tokens=6144,
            keyword_output_tokens=512,
            passages_path=self.passages_path,
            documents_dir=self.documents_dir,
            working_dir=self.working_dir,
            max_concurrency=10,
        )
        report = self.output.getvalue()
        self.assertIn("Status: SUCCESS", report)
        self.assertIn("Action: BUILT", report)
        self.assertIn("Documents: 2", report)
        self.assertIn("Passages: 2", report)
        self.assertIn("Entities: 2", report)
        self.assertIn("Relationships: 1", report)
        self.assertIn("Referenced passages: 2/2", report)
        self.assertIn("Unresolved sources: 0", report)
        self.assertIn("OpenRouter calls: 1/260", report)
        self.assertIn("Requests per minute limit: 10", report)
        self.assertIn("Max concurrency: 10", report)
        self.assertIn("Reported input/output/total tokens: 120/30/150", report)
        self.assertIn("=== RUN ANALYTICS ===", report)
        self.assertIn("Calls succeeded/failed: 1/0", report)
        self.assertIn("DeepInfra: calls=1 avg=12.50s max=12.50s cost=0.002000", report)
        self.assertIn("=== GRAPH ANALYTICS ===", report)
        self.assertIn("Approved entity types: 2/2 (100.0%)", report)
        self.assertIn("Approved relationship keywords: 1/1 (100.0%)", report)
        self.assertIn("Top connected entities: Colonel Rowan (1), Task Group Indigo (1)", report)

    def test_forwards_custom_cli_arguments(self):
        custom_dir = self.directory / "custom_graph"
        status = build_graph.main([
            "--model", "test/model",
            "--working-dir", str(custom_dir),
            "--extraction-output-tokens", "1024",
            "--keyword-output-tokens", "256",
            "--max-concurrency", "4",
            "--requests-per-minute", "6",
            "--max-calls", "50",
        ])

        self.assertEqual(status, 0)
        self.build.assert_awaited_once_with(
            model="test/model",
            extraction_output_tokens=1024,
            keyword_output_tokens=256,
            passages_path=self.passages_path,
            documents_dir=self.documents_dir,
            working_dir=custom_dir,
            max_concurrency=4,
        )
        report = self.output.getvalue()
        self.assertIn("Model: test/model", report)
        self.assertIn("OpenRouter calls: 0/50", report)
        self.assertIn("Requests per minute limit: 6", report)
        self.assertIn("Max concurrency: 4", report)

    def test_rejects_invalid_cli_arguments_before_building(self):
        for argv in (
            ["--model", "   "],
            ["--max-calls", "0"],
            ["--requests-per-minute", "-1"],
            ["--max-concurrency", "0"],
            ["--extraction-output-tokens", "0"],
            ["--keyword-output-tokens", "-5"],
        ):
            with self.subTest(argv=argv):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                    build_graph.main(argv)
                self.assertEqual(raised.exception.code, 2)
                self.build.assert_not_awaited()

    def test_fails_when_saved_graph_has_no_entities_or_relationships(self):
        for nodes, edges in (([], self.edges), (self.nodes, [])):
            with self.subTest(nodes=len(nodes), edges=len(edges)):
                self.nodes = nodes
                self.edges = edges
                status = build_graph.main([])
                self.assertEqual(status, 1)
                report = self.output.getvalue()
                self.assertIn("Status: FAILED", report)
                self.assertIn("must contain extracted entities and relationships", report)

    def test_fails_when_graph_contains_unresolved_source_reference(self):
        self.edges = [
            {"source": "Colonel Rowan", "target": "Task Group Indigo", "source_id": "unknown-chunk"},
        ]

        status = build_graph.main([])

        self.assertEqual(status, 1)
        report = self.output.getvalue()
        self.assertIn("Status: FAILED", report)
        self.assertIn("Unresolved graph sources: unknown-chunk", report)

    def test_reports_usage_when_graph_build_fails(self):
        async def fail_after_call(**kwargs):
            usage = llm_client._request_usage.get()
            usage.reserve_call()
            raise RuntimeError("OpenRouter generation failed: HTTP 429")

        self.build.side_effect = fail_after_call

        status = build_graph.main(["--max-calls", "10"])

        self.assertEqual(status, 1)
        report = self.output.getvalue()
        self.assertIn("Status: FAILED", report)
        self.assertIn("HTTP 429", report)
        self.assertIn("OpenRouter calls: 1/10", report)
