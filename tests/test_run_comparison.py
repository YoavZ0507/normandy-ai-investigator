"""Offline unit tests for the M5 measured comparison runner (scripts/run_comparison.py)."""

import asyncio
from contextlib import asynccontextmanager, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from investigator import tracing
from investigator.evidence_budget import EvidenceTokenizer
from scripts import run_comparison


class _FakeCompiledTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        return SimpleNamespace(ids=text.split())


def _fake_tokenizer() -> EvidenceTokenizer:
    return EvidenceTokenizer(
        name="test-nemotron-tokenizer",
        revision="rev-1",
        is_estimate=False,
        path=Path("tokenizer.json"),
        _compiled=_FakeCompiledTokenizer(),
    )


class _GuardedDatasetItem:
    def __init__(self, qid: str, question: str, category: str) -> None:
        self.input = {"question_id": qid, "question": question}
        self.metadata = {"category": category, "question_id": qid}

    @property
    def expected_output(self):
        raise AssertionError("expected_output must never be accessed during comparison runs")


class _FakeLangfuseDataset:
    def __init__(self, items: list[_GuardedDatasetItem]) -> None:
        self.items = items
        self.runs: list[dict] = []

    def run_experiment(self, **kwargs):
        self.runs.append(kwargs)
        task = kwargs["task"]
        item_results = []
        for idx, item in enumerate(self.items, start=1):
            output = asyncio.run(task(item=item))
            item_results.append(
                SimpleNamespace(
                    item=item,
                    output=output,
                    trace_id=f"trace-{kwargs['run_name']}-{idx}",
                )
            )
        return SimpleNamespace(
            run_name=kwargs["run_name"],
            experiment_id=f"exp-{kwargs['run_name']}",
            experiment_url=f"https://cloud.langfuse.com/experiments/{kwargs['run_name']}",
            item_results=item_results,
        )


class RunComparisonTests(unittest.TestCase):
    def test_load_saved_ordinary_index_reuses_files_and_validates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.subTest(case="missing_files_raise"):
                with self.assertRaises(FileNotFoundError):
                    run_comparison.load_saved_ordinary_index(root)

            (root / "vector_index.faiss").write_bytes(b"placeholder")
            (root / "passages.json").write_text("[]", encoding="utf-8")

            with self.subTest(case="count_mismatch_rejected"):
                with (
                    patch.object(run_comparison.vector_index, "load_index", return_value=SimpleNamespace(ntotal=2)),
                    patch.object(run_comparison.indexing, "load_saved_passages", return_value=[{"passage_id": "p1"}]),
                ):
                    with self.assertRaisesRegex(ValueError, "does not match"):
                        run_comparison.load_saved_ordinary_index(root)

            with self.subTest(case="matching_index_and_passages_reused"):
                fake_index = SimpleNamespace(ntotal=1)
                fake_passages = [{"passage_id": "p1", "text": "Saved passage."}]
                with (
                    patch.object(run_comparison.vector_index, "load_index", return_value=fake_index),
                    patch.object(run_comparison.indexing, "load_saved_passages", return_value=fake_passages),
                ):
                    loaded_index, loaded_passages = run_comparison.load_saved_ordinary_index(root)
                self.assertIs(loaded_index, fake_index)
                self.assertEqual(loaded_passages, fake_passages)

    def test_run_comparison_executes_both_methods_cache_free_records_failures_and_persists(self):
        real_questions = json.loads(
            (Path(__file__).resolve().parents[1] / "data" / "evaluation" / "questions.json").read_text(encoding="utf-8")
        )
        items = [
            _GuardedDatasetItem(q["question_id"], q["question"], q["category"])
            for q in real_questions
        ]
        fake_dataset = _FakeLangfuseDataset(items)
        fake_lf = MagicMock()
        fake_lf.auth_check.return_value = True
        fake_lf.get_dataset.return_value = fake_dataset

        created_clients: list[dict] = []

        def fake_create_client(**kwargs):
            created_clients.append(kwargs)
            return SimpleNamespace(enable_llm_cache=kwargs["enable_llm_cache"])

        @asynccontextmanager
        async def fake_open_client(client):
            yield client

        def fake_traced_ordinary(**kwargs):
            qid = kwargs["question_id"]
            kwargs["usage"].record_response(
                provider="Nvidia", finish_reason="stop", elapsed=1.1, ok=True,
                model=kwargs["model"], generation_id=f"gen-ord-{qid}",
                input_tokens=1000, output_tokens=50, total_tokens=1050, cost=0.0,
            )
            return {
                "question_id": qid,
                "question": kwargs["question"],
                "category": kwargs["category"],
                "method": "ordinary",
                "status": "ok",
                "error": None,
                "trace_id": None,
                "model": kwargs["model"],
                "answer": f"Ordinary answer for {qid}.",
                "citations": [
                    {
                        "passage_id": "doc_a_p001",
                        "source_url": "https://example.org/a",
                        "text": "Exact saved passage quote.",
                    }
                ],
                "passages_passed_to_model": [{"passage_id": "doc_a_p001", "text": "Exact saved passage quote."}],
                "evidence_tokens": 900,
                "evidence_token_limit": kwargs["token_limit"],
                "tokenizer_name": kwargs["tokenizer"].display_name(),
                "elapsed_seconds": 1.25,
                "llm_calls": 1,
                "retrieval_llm_calls": 0,
                "answering_llm_calls": 1,
                "input_tokens": 1000,
                "output_tokens": 50,
                "total_tokens": 1050,
                "cost_credits": 0.0,
                "usage_complete": True,
                "cost_complete": True,
                "providers": ["Nvidia"],
            }

        async def fake_traced_graph(**kwargs):
            qid = kwargs["question_id"]
            if qid == "Q11":
                kwargs["usage"].record_failure("HTTP 429", 0.5, model=kwargs["model"])
                return {
                    "question_id": qid,
                    "question": kwargs["question"],
                    "category": kwargs["category"],
                    "method": "graph",
                    "status": "failed",
                    "error": "OpenRouter generation failed: HTTP 429",
                    "trace_id": None,
                    "model": kwargs["model"],
                    "answer": None,
                    "citations": [],
                    "passages_passed_to_model": [],
                    "graph_nodes": [],
                    "graph_relationships": [],
                    "evidence_tokens": None,
                    "evidence_token_limit": kwargs["token_limit"],
                    "tokenizer_name": kwargs["tokenizer"].display_name(),
                    "elapsed_seconds": 0.55,
                    "llm_calls": 1,
                    "retrieval_llm_calls": 1,
                    "answering_llm_calls": 0,
                    "input_tokens": None,
                    "output_tokens": None,
                    "total_tokens": None,
                    "cost_credits": None,
                    "usage_complete": False,
                    "cost_complete": False,
                    "providers": [],
                }
            kwargs["usage"].record_response(
                provider="Nvidia", finish_reason="stop", elapsed=0.7, ok=True,
                model=kwargs["model"], generation_id=f"gen-kw-{qid}",
                input_tokens=600, output_tokens=30, total_tokens=630, cost=0.0,
            )
            kwargs["usage"].record_response(
                provider="Nvidia", finish_reason="stop", elapsed=1.3, ok=True,
                model=kwargs["model"], generation_id=f"gen-grp-{qid}",
                input_tokens=1100, output_tokens=60, total_tokens=1160, cost=0.0,
            )
            return {
                "question_id": qid,
                "question": kwargs["question"],
                "category": kwargs["category"],
                "method": "graph",
                "status": "ok",
                "error": None,
                "trace_id": None,
                "model": kwargs["model"],
                "answer": f"Graph answer for {qid}.",
                "citations": [
                    {
                        "passage_id": "doc_b_p002",
                        "source_url": "https://example.org/b",
                        "text": "Exact graph-supported quote.",
                    }
                ],
                "passages_passed_to_model": [{"passage_id": "doc_b_p002", "text": "Exact graph-supported quote."}],
                "graph_nodes": [{"name": "NodeA", "entity_type": "MILITARY_UNIT"}],
                "graph_relationships": [
                    {
                        "source": "NodeA",
                        "target": "NodeB",
                        "keywords": "COMMANDS",
                        "description": "NodeA commanded NodeB.",
                        "passage_ids": ["doc_b_p002"],
                    }
                ],
                "evidence_tokens": 950,
                "evidence_token_limit": kwargs["token_limit"],
                "tokenizer_name": kwargs["tokenizer"].display_name(),
                "elapsed_seconds": 2.40,
                "llm_calls": 2,
                "retrieval_llm_calls": 1,
                "answering_llm_calls": 1,
                "input_tokens": 1700,
                "output_tokens": 90,
                "total_tokens": 1790,
                "cost_credits": 0.0,
                "usage_complete": True,
                "cost_complete": True,
                "providers": ["Nvidia"],
            }

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "comparison_run.json"
            with (
                patch.object(run_comparison, "load_evidence_tokenizer", return_value=_fake_tokenizer()),
                patch.object(run_comparison, "load_saved_ordinary_index", return_value=(object(), [])),
                patch.object(run_comparison.querying, "validate_ready_graph", return_value=[]),
                patch.object(run_comparison, "create_client", side_effect=fake_create_client),
                patch.object(run_comparison, "open_client", side_effect=fake_open_client),
                patch.object(tracing, "run_traced_ordinary_query", side_effect=fake_traced_ordinary),
                patch.object(tracing, "run_traced_graph_query", side_effect=fake_traced_graph),
            ):
                payload = run_comparison.run_comparison(
                    dataset_name="normandy-evaluation-8",
                    run_tag="test-run",
                    output_path=out_path,
                    langfuse_client=fake_lf,
                )

            self.assertTrue(out_path.is_file())
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["results"]), 16)
            self.assertEqual(len(created_clients), 8)
            self.assertTrue(all(c["enable_llm_cache"] is False for c in created_clients))
            self.assertEqual(len(fake_dataset.runs), 2)
            self.assertEqual(fake_dataset.runs[0]["run_name"], "m5-ordinary-test-run")
            self.assertEqual(fake_dataset.runs[1]["run_name"], "m5-graph-test-run")
            self.assertEqual(fake_lf.flush.call_count, 2)

            # Results are ordered by (question_id, method) and carry dataset-linked trace IDs.
            self.assertEqual(saved["results"][0]["question_id"], "Q02")
            self.assertEqual(saved["results"][0]["method"], "ordinary")
            self.assertEqual(saved["results"][1]["question_id"], "Q02")
            self.assertEqual(saved["results"][1]["method"], "graph")
            self.assertTrue(all(row["trace_id"] for row in saved["results"]))

            # Failed row preserved with unavailable metrics marked None.
            failed_rows = [r for r in saved["results"] if r["status"] == "failed"]
            self.assertEqual(len(failed_rows), 1)
            self.assertEqual(failed_rows[0]["question_id"], "Q11")
            self.assertIsNone(failed_rows[0]["total_tokens"])
            self.assertIsNone(failed_rows[0]["cost_credits"])

            # Separate indexing measurements recorded cleanly.
            self.assertEqual(saved["indexing_measurements"]["ordinary"]["total_tokens"], 0)
            self.assertEqual(saved["indexing_measurements"]["graph"]["total_tokens"], 1167403)
            self.assertAlmostEqual(saved["indexing_measurements"]["graph"]["cost_credits"], 0.33930437)

            # Display helpers render answers, quotes, FAILED/N/A, and separate indexing table.
            with redirect_stdout(io.StringIO()) as out:
                run_comparison.print_detailed_results(payload["results"])
                run_comparison.print_summary_tables(payload)
            rendered = out.getvalue()
            self.assertIn("Exact saved passage quote.", rendered)
            self.assertIn("Exact graph-supported quote.", rendered)
            self.assertIn("FAILED", rendered)
            self.assertIn("N/A", rendered)
            self.assertIn("INDEXING MEASUREMENTS (SEPARATE)", rendered)
            self.assertIn("1167403", rendered)

        # Structural check: comparison runner source never mentions expected_answers.json.
        source_text = Path(run_comparison.__file__).read_text(encoding="utf-8")
        self.assertNotIn("expected_answers.json", source_text.split('"""', 2)[-1])

    def test_main_cli_handles_auth_failure_and_validates_args(self):
        with self.subTest(case="auth_failure_returns_nonzero_and_shuts_down"):
            mock_client = MagicMock()
            mock_client.auth_check.return_value = False
            cfg = tracing.LangfuseConfig(
                public_key="pk-test", secret_key="sk-test", base_url="https://cloud.langfuse.com"
            )
            with (
                patch.object(run_comparison, "load_evidence_tokenizer", return_value=_fake_tokenizer()),
                patch.object(run_comparison, "load_saved_ordinary_index", return_value=(object(), [])),
                patch.object(run_comparison.querying, "validate_ready_graph", return_value=[]),
                patch.object(tracing, "load_langfuse_config", return_value=cfg),
                patch.object(tracing, "create_langfuse_client", return_value=mock_client),
                redirect_stdout(io.StringIO()) as out,
            ):
                code = run_comparison.main([])
            self.assertEqual(code, 1)
            mock_client.shutdown.assert_called_once()
            self.assertIn("authentication check failed", out.getvalue())

        with self.subTest(case="invalid_cli_args_rejected"):
            with redirect_stdout(io.StringIO()), patch("sys.stderr", new=io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    run_comparison.main(["--max-calls", "0"])
            self.assertNotEqual(ctx.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
