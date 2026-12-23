"""Offline unit tests for Langfuse config, dataset sync, and traced comparison runners."""

import asyncio
from contextlib import contextmanager, redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from investigator import tracing
from investigator.evidence_budget import EvidenceTokenizer
from investigator.llm_client import RequestUsage
from scripts import sync_langfuse_dataset


class _FakeObservation:
    def __init__(self, record: dict, trace_id: str) -> None:
        self.record = record
        self.trace_id = trace_id

    def update(self, **kwargs) -> "_FakeObservation":
        self.record["updates"].append(kwargs)
        return self


class _FakeLangfuseClient:
    def __init__(self, trace_id: str = "trace-test-001") -> None:
        self.trace_id = trace_id
        self.observations: list[dict] = []
        self._stack: list[str] = []
        self.flush_calls = 0

    @contextmanager
    def start_as_current_observation(self, **kwargs):
        record = {
            **kwargs,
            "parent": self._stack[-1] if self._stack else None,
            "updates": [],
            "trace_id": self.trace_id,
        }
        self.observations.append(record)
        self._stack.append(kwargs["name"])
        try:
            yield _FakeObservation(record, self.trace_id)
        finally:
            self._stack.pop()

    def flush(self) -> None:
        self.flush_calls += 1


class _FakeCompiledTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        return SimpleNamespace(ids=text.split())


def _word_tokenizer() -> EvidenceTokenizer:
    return EvidenceTokenizer(
        name="test-word-tokenizer",
        revision="test-rev",
        is_estimate=False,
        path=Path("tokenizer.json"),
        _compiled=_FakeCompiledTokenizer(),
    )


class LangfuseTracingConfigAndDatasetTests(unittest.TestCase):
    def test_load_langfuse_config_sources_redaction_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                'LANGFUSE_PUBLIC_KEY="pk-lf-from-dotenv"\n'
                "LANGFUSE_SECRET_KEY='sk-lf-from-dotenv'\n"
                "LANGFUSE_HOST=https://us.cloud.langfuse.com/\n",
                encoding="utf-8",
            )

            with self.subTest(case="loads_from_dotenv_and_redacts_repr"):
                with patch.dict(os.environ, {}, clear=True):
                    cfg = tracing.load_langfuse_config(env_file)
                self.assertEqual(cfg.public_key, "pk-lf-from-dotenv")
                self.assertEqual(cfg.secret_key, "sk-lf-from-dotenv")
                self.assertEqual(cfg.base_url, "https://us.cloud.langfuse.com")
                self.assertNotIn("sk-lf-from-dotenv", repr(cfg))
                self.assertNotIn("pk-lf-from-dotenv", repr(cfg))

            with self.subTest(case="env_vars_override_dotenv"):
                with patch.dict(os.environ, {
                    "LANGFUSE_PUBLIC_KEY": "pk-lf-env",
                    "LANGFUSE_SECRET_KEY": "sk-lf-env",
                    "LANGFUSE_BASE_URL": "https://cloud.langfuse.com",
                }, clear=True):
                    cfg = tracing.load_langfuse_config(env_file)
                self.assertEqual(cfg.public_key, "pk-lf-env")
                self.assertEqual(cfg.secret_key, "sk-lf-env")
                self.assertEqual(cfg.base_url, "https://cloud.langfuse.com")

            with self.subTest(case="missing_keys_or_invalid_url_rejected"):
                missing = Path(tmp) / "empty.env"
                missing.write_text("", encoding="utf-8")
                with patch.dict(os.environ, {}, clear=True):
                    with self.assertRaisesRegex(ValueError, "LANGFUSE_PUBLIC_KEY"):
                        tracing.load_langfuse_config(missing)
                with patch.dict(os.environ, {"LANGFUSE_PUBLIC_KEY": "pk-1"}, clear=True):
                    with self.assertRaisesRegex(ValueError, "LANGFUSE_SECRET_KEY"):
                        tracing.load_langfuse_config(missing)
                with patch.dict(os.environ, {
                    "LANGFUSE_PUBLIC_KEY": "pk-1",
                    "LANGFUSE_SECRET_KEY": "sk-1",
                    "LANGFUSE_BASE_URL": "cloud.langfuse.com",
                }, clear=True):
                    with self.assertRaisesRegex(ValueError, "https://"):
                        tracing.load_langfuse_config(missing)

    def test_build_evaluation_dataset_items_real_files_and_validation(self):
        with self.subTest(case="real_evaluation_collection"):
            items = tracing.build_evaluation_dataset_items()
            self.assertEqual(len(items), 8)
            self.assertEqual(len({item["id"] for item in items}), 8)
            for item in items:
                self.assertEqual(set(item["input"].keys()), {"question_id", "question"})
                self.assertNotIn("expected_answer", item["input"])
                self.assertIn("expected_answer", item["expected_output"])
                self.assertIn("supporting_passage_ids", item["expected_output"])
                self.assertIn(item["metadata"]["category"], tracing.EXPECTED_CATEGORIES)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            q_path = root / "questions.json"
            a_path = root / "answers.json"
            q_path.write_text(json.dumps([
                {"question_id": "Q1", "category": "direct", "question": "Q1?"},
            ]), encoding="utf-8")
            a_path.write_text(json.dumps([
                {"question_id": "Q1", "expected_answer": "A1", "supporting_passage_ids": []},
            ]), encoding="utf-8")

            with self.subTest(case="wrong_count_rejected"):
                with self.assertRaisesRegex(ValueError, "Expected 8"):
                    tracing.build_evaluation_dataset_items(q_path, a_path)

            with self.subTest(case="missing_file_rejected"):
                with self.assertRaises(FileNotFoundError):
                    tracing.build_evaluation_dataset_items(root / "missing.json", a_path)

    def test_sync_evaluation_dataset_and_cli_script(self):
        items = [
            {
                "id": "normandy-eval-Q02",
                "question_id": "Q02",
                "input": {"question_id": "Q02", "question": "Example question?"},
                "expected_output": {"expected_answer": "Example answer.", "supporting_passage_ids": ["doc_p001"]},
                "metadata": {"category": "direct", "question_id": "Q02"},
            }
        ]

        with self.subTest(case="sync_creates_dataset_upserts_items_and_flushes"):
            fake_client = MagicMock()
            summary = tracing.sync_evaluation_dataset(fake_client, items, dataset_name="test-ds")
            fake_client.create_dataset.assert_called_once()
            fake_client.create_dataset_item.assert_called_once_with(
                dataset_name="test-ds",
                id="normandy-eval-Q02",
                input=items[0]["input"],
                expected_output=items[0]["expected_output"],
                metadata=items[0]["metadata"],
            )
            fake_client.flush.assert_called_once()
            self.assertEqual(summary["item_count"], 1)

        with self.subTest(case="sync_flushes_even_when_item_upload_fails"):
            failing_client = MagicMock()
            failing_client.create_dataset_item.side_effect = RuntimeError("network error")
            with self.assertRaisesRegex(RuntimeError, "network error"):
                tracing.sync_evaluation_dataset(failing_client, items, dataset_name="test-ds")
            failing_client.flush.assert_called_once()

        with self.subTest(case="cli_script_success_and_auth_failure"):
            cfg = tracing.LangfuseConfig(public_key="pk-test", secret_key="sk-test", base_url="https://cloud.langfuse.com")
            mock_client = MagicMock()
            mock_client.auth_check.return_value = True
            with (
                patch.object(sync_langfuse_dataset, "load_langfuse_config", return_value=cfg),
                patch.object(sync_langfuse_dataset, "build_evaluation_dataset_items", return_value=items),
                patch.object(sync_langfuse_dataset, "create_langfuse_client", return_value=mock_client),
                redirect_stdout(io.StringIO()) as out,
            ):
                status = sync_langfuse_dataset.main(["--dataset-name", "test-ds"])
            self.assertEqual(status, 0)
            mock_client.auth_check.assert_called_once()
            mock_client.shutdown.assert_called_once()
            output = out.getvalue()
            self.assertIn("Status: PASS", output)
            self.assertIn("Items synced: 1", output)
            self.assertNotIn("sk-test", output)
            self.assertNotIn("pk-test", output)

            mock_client.reset_mock()
            mock_client.auth_check.return_value = False
            with (
                patch.object(sync_langfuse_dataset, "load_langfuse_config", return_value=cfg),
                patch.object(sync_langfuse_dataset, "build_evaluation_dataset_items", return_value=items),
                patch.object(sync_langfuse_dataset, "create_langfuse_client", return_value=mock_client),
                redirect_stdout(io.StringIO()) as fail_out,
            ):
                status = sync_langfuse_dataset.main([])
            self.assertEqual(status, 1)
            mock_client.shutdown.assert_called_once()
            self.assertIn("Status: FAIL", fail_out.getvalue())


class TracedComparisonRunnerTests(unittest.TestCase):
    def setUp(self):
        self.passages = [
            {
                "passage_id": "doc_a_p001",
                "doc_id": "doc_a",
                "title": "Overlord Overview",
                "source_url": "https://example.org/overlord",
                "retrieved_at": "2026-12-20",
                "text": "General Omar Bradley commanded the US First Army in Normandy.",
                "score": 0.91,
            },
        ]
        self.tokenizer = _word_tokenizer()

    def test_aggregate_call_usage_complete_empty_and_missing_fields(self):
        with self.subTest(case="empty_records_mark_unavailable"):
            agg = tracing.aggregate_call_usage([])
            self.assertEqual(agg["llm_calls"], 0)
            self.assertFalse(agg["usage_complete"])
            self.assertFalse(agg["cost_complete"])
            self.assertIsNone(agg["total_tokens"])
            self.assertIsNone(agg["cost_credits"])

        with self.subTest(case="complete_multi_call_aggregation"):
            agg = tracing.aggregate_call_usage([
                {
                    "ok": True, "provider": "Nvidia", "model": "m1",
                    "input_tokens": 600, "output_tokens": 40, "total_tokens": 640, "cost": 0.00012,
                },
                {
                    "ok": True, "provider": "DeepInfra", "model": "m1",
                    "input_tokens": 1200, "output_tokens": 80, "total_tokens": 1280, "cost": 0.00028,
                },
            ])
            self.assertEqual(agg["llm_calls"], 2)
            self.assertEqual(agg["succeeded_calls"], 2)
            self.assertEqual(agg["failed_calls"], 0)
            self.assertTrue(agg["usage_complete"])
            self.assertTrue(agg["cost_complete"])
            self.assertEqual(
                (agg["input_tokens"], agg["output_tokens"], agg["total_tokens"]),
                (1800, 120, 1920),
            )
            self.assertAlmostEqual(agg["cost_credits"], 0.0004)
            self.assertEqual(agg["providers"], ["DeepInfra", "Nvidia"])

        with self.subTest(case="partial_missing_usage_or_cost_returns_none"):
            agg = tracing.aggregate_call_usage([
                {
                    "ok": True, "provider": "Nvidia", "model": "m1",
                    "input_tokens": 600, "output_tokens": 40, "total_tokens": 640, "cost": 0.0,
                },
                {
                    "ok": False, "provider": "unknown", "model": "m1",
                    "input_tokens": None, "output_tokens": None, "total_tokens": None, "cost": None,
                },
            ])
            self.assertEqual((agg["llm_calls"], agg["succeeded_calls"], agg["failed_calls"]), (2, 1, 1))
            self.assertFalse(agg["usage_complete"])
            self.assertFalse(agg["cost_complete"])
            self.assertIsNone(agg["total_tokens"])
            self.assertIsNone(agg["cost_credits"])

    def test_run_traced_ordinary_query_success_and_failure(self):
        with self.subTest(case="success_records_retriever_passages_and_generation_usage"):
            fake_lf = _FakeLangfuseClient(trace_id="trace-ord-1")
            usage = RequestUsage(max_calls=5)

            def fake_answer(question, budgeted, model):
                usage.record_response(
                    provider="Nvidia", finish_reason="stop", elapsed=1.25, ok=True,
                    model=model, generation_id="gen-ord-1",
                    input_tokens=1500, output_tokens=60, total_tokens=1560, cost=0.0,
                    prompt_chars=5000, response_chars=180,
                )
                return {
                    "answer": "Omar Bradley commanded the US First Army.",
                    "citation_ids": ["doc_a_p001"],
                }

            with (
                patch.object(tracing, "retrieve", return_value=self.passages),
                patch.object(tracing, "answer_question", side_effect=fake_answer),
            ):
                result = tracing.run_traced_ordinary_query(
                    question_id="Q02",
                    question="Who commanded the US First Army?",
                    category="direct",
                    index=object(),
                    passages=self.passages,
                    model="nvidia/nemotron-3.5-super-vl:free",
                    tokenizer=self.tokenizer,
                    langfuse_client=fake_lf,
                    usage=usage,
                )

            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["trace_id"], "trace-ord-1")
            self.assertEqual(result["total_tokens"], 1560)
            self.assertEqual(result["cost_credits"], 0.0)
            self.assertEqual(result["llm_calls"], 1)
            self.assertEqual(len(result["citations"]), 1)
            self.assertEqual(result["passages_passed_to_model"][0]["passage_id"], "doc_a_p001")

            by_name = {obs["name"]: obs for obs in fake_lf.observations}
            self.assertEqual(set(by_name), {"ordinary_rag_query", "ordinary_retrieval", "answer_generation"})
            self.assertEqual(by_name["ordinary_retrieval"]["parent"], "ordinary_rag_query")
            self.assertEqual(by_name["ordinary_retrieval"]["as_type"], "retriever")
            passed_in_span = by_name["ordinary_retrieval"]["updates"][0]["output"]["passages_passed_to_model"]
            self.assertEqual(passed_in_span[0]["text"], self.passages[0]["text"])
            self.assertEqual(by_name["answer_generation"]["parent"], "ordinary_rag_query")
            self.assertEqual(by_name["answer_generation"]["as_type"], "generation")
            self.assertEqual(by_name["answer_generation"]["usage_details"], {"input": 1500, "output": 60, "total": 1560})
            self.assertEqual(by_name["answer_generation"]["cost_details"], {"total": 0.0})

        with self.subTest(case="failure_is_captured_with_error_level_and_unavailable_usage"):
            fake_lf = _FakeLangfuseClient(trace_id="trace-ord-fail")
            usage = RequestUsage(max_calls=5)

            def failing_answer(question, budgeted, model):
                usage.record_failure("HTTP 429", 0.5, model=model, prompt_chars=5000)
                raise RuntimeError("OpenRouter generation failed: HTTP 429")

            with (
                patch.object(tracing, "retrieve", return_value=self.passages),
                patch.object(tracing, "answer_question", side_effect=failing_answer),
            ):
                result = tracing.run_traced_ordinary_query(
                    question_id="Q02",
                    question="Who commanded the US First Army?",
                    category="direct",
                    index=object(),
                    passages=self.passages,
                    model="nvidia/nemotron-3.5-super-vl:free",
                    tokenizer=self.tokenizer,
                    langfuse_client=fake_lf,
                    usage=usage,
                )

            self.assertEqual(result["status"], "failed")
            self.assertIn("HTTP 429", result["error"])
            self.assertIsNone(result["answer"])
            self.assertIsNone(result["total_tokens"])
            self.assertIsNone(result["cost_credits"])
            by_name = {obs["name"]: obs for obs in fake_lf.observations}
            self.assertEqual(by_name["ordinary_rag_query"]["updates"][-1]["level"], "ERROR")
            self.assertEqual(by_name["answer_generation"]["level"], "ERROR")

    def test_run_traced_graph_query_cache_guard_tracing_and_failure(self):
        with self.subTest(case="rejects_cache_enabled_lightrag_client"):
            fake_lf = _FakeLangfuseClient()
            cached_client = SimpleNamespace(enable_llm_cache=True)
            with self.assertRaisesRegex(ValueError, "enable_llm_cache=False"):
                asyncio.run(tracing.run_traced_graph_query(
                    question_id="Q02",
                    question="Question?",
                    category="direct",
                    client=cached_client,
                    passages=self.passages,
                    model="nvidia/nemotron-3.5-super-vl:free",
                    tokenizer=self.tokenizer,
                    langfuse_client=fake_lf,
                ))

        with self.subTest(case="success_aggregates_retrieval_and_answering_llm_calls"):
            fake_lf = _FakeLangfuseClient(trace_id="trace-graph-1")
            usage = RequestUsage(max_calls=5)
            uncached_client = SimpleNamespace(enable_llm_cache=False)

            async def fake_retrieve_graph(question, client, top_k=5, chunk_top_k=5):
                usage.record_response(
                    provider="Nvidia", finish_reason="stop", elapsed=0.8, ok=True,
                    model="nvidia/nemotron-3.5-super-vl:free", generation_id="gen-kw-1",
                    input_tokens=650, output_tokens=30, total_tokens=680, cost=0.0001,
                    prompt_chars=2800, response_chars=90,
                )
                return {"entities": [], "relationships": [], "chunks": []}

            resolved_payload = {
                "entities": [{"entity_name": "Omar Bradley", "entity_type": "PERSON"}],
                "relationships": [
                    {
                        "source": "Omar Bradley",
                        "target": "US First Army",
                        "keywords": "commanded",
                        "description": "Omar Bradley commanded the US First Army.",
                        "passage_ids": ["doc_a_p001"],
                    }
                ],
                "passages": self.passages,
            }

            def fake_answer(question, budgeted, model):
                usage.record_response(
                    provider="Nvidia", finish_reason="stop", elapsed=1.4, ok=True,
                    model=model, generation_id="gen-ans-1",
                    input_tokens=1600, output_tokens=70, total_tokens=1670, cost=0.0002,
                    prompt_chars=6000, response_chars=200,
                )
                return {
                    "answer": "Omar Bradley commanded the US First Army.",
                    "citation_ids": ["doc_a_p001"],
                }

            with (
                patch.object(tracing, "retrieve_graph", side_effect=fake_retrieve_graph),
                patch.object(tracing, "resolve_graph_evidence", new=AsyncMock(return_value=resolved_payload)),
                patch.object(tracing, "answer_question", side_effect=fake_answer),
            ):
                result = asyncio.run(tracing.run_traced_graph_query(
                    question_id="Q02",
                    question="Who commanded the US First Army?",
                    category="direct",
                    client=uncached_client,
                    passages=self.passages,
                    model="nvidia/nemotron-3.5-super-vl:free",
                    tokenizer=self.tokenizer,
                    langfuse_client=fake_lf,
                    usage=usage,
                ))

            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["trace_id"], "trace-graph-1")
            self.assertEqual((result["llm_calls"], result["retrieval_llm_calls"], result["answering_llm_calls"]), (2, 1, 1))
            self.assertEqual((result["input_tokens"], result["output_tokens"], result["total_tokens"]), (2250, 100, 2350))
            self.assertAlmostEqual(result["cost_credits"], 0.0003)

            by_name = {obs["name"]: obs for obs in fake_lf.observations}
            self.assertEqual(
                set(by_name),
                {"graph_rag_query", "graph_retrieval", "retrieval_keyword_extraction", "answer_generation"},
            )
            self.assertEqual(by_name["retrieval_keyword_extraction"]["parent"], "graph_retrieval")
            self.assertEqual(by_name["retrieval_keyword_extraction"]["as_type"], "generation")
            self.assertEqual(by_name["retrieval_keyword_extraction"]["usage_details"]["total"], 680)
            self.assertEqual(by_name["answer_generation"]["parent"], "graph_rag_query")
            self.assertEqual(by_name["answer_generation"]["usage_details"]["total"], 1670)
            ret_output = by_name["graph_retrieval"]["updates"][0]["output"]
            self.assertEqual(ret_output["passages_passed_to_model"][0]["passage_id"], "doc_a_p001")
            self.assertEqual(len(ret_output["relationships_passed_to_model"]), 1)

        with self.subTest(case="retrieval_failure_marks_error_and_preserves_failed_row"):
            fake_lf = _FakeLangfuseClient(trace_id="trace-graph-fail")
            usage = RequestUsage(max_calls=5)
            uncached_client = SimpleNamespace(enable_llm_cache=False)

            async def failing_retrieve(question, client, top_k=5, chunk_top_k=5):
                usage.record_failure("HTTP 503", 0.4, model="nvidia/nemotron-3.5-super-vl:free")
                raise RuntimeError("OpenRouter generation failed: HTTP 503")

            with patch.object(tracing, "retrieve_graph", side_effect=failing_retrieve):
                result = asyncio.run(tracing.run_traced_graph_query(
                    question_id="Q08",
                    question="Conflicting question?",
                    category="unclear_conflicting",
                    client=uncached_client,
                    passages=self.passages,
                    model="nvidia/nemotron-3.5-super-vl:free",
                    tokenizer=self.tokenizer,
                    langfuse_client=fake_lf,
                    usage=usage,
                ))

            self.assertEqual(result["status"], "failed")
            self.assertIn("HTTP 503", result["error"])
            self.assertIsNone(result["total_tokens"])
            self.assertIsNone(result["cost_credits"])
            by_name = {obs["name"]: obs for obs in fake_lf.observations}
            self.assertEqual(by_name["graph_retrieval"]["updates"][-1]["level"], "ERROR")
            self.assertEqual(by_name["retrieval_keyword_extraction"]["level"], "ERROR")
            self.assertEqual(by_name["graph_rag_query"]["updates"][-1]["level"], "ERROR")

    def test_run_langfuse_dataset_experiment_excludes_expected_output_and_flushes(self):
        class GuardedDatasetItem:
            def __init__(self, qid: str, question: str, category: str) -> None:
                self.input = {"question_id": qid, "question": question}
                self.metadata = {"category": category}

            @property
            def expected_output(self):
                raise AssertionError("expected_output must never be read during experiment execution")

        items = [
            GuardedDatasetItem("Q05", "Second question?", "multi_document"),
            GuardedDatasetItem("Q02", "First question?", "direct"),
        ]
        captured_calls: list[tuple[str, str, str]] = []
        run_kwargs_seen: dict = {}

        class FakeDataset:
            def run_experiment(self, **kwargs):
                run_kwargs_seen.update(kwargs)
                task = kwargs["task"]
                item_results = []
                for idx, item in enumerate(items, start=1):
                    out = asyncio.run(task(item=item))
                    item_results.append(SimpleNamespace(item=item, output=out, trace_id=f"trace-{idx}"))
                return SimpleNamespace(
                    run_name=kwargs["run_name"],
                    experiment_id="exp-1",
                    experiment_url="https://cloud.langfuse.com/experiments/exp-1",
                    item_results=item_results,
                )

        fake_client = MagicMock()
        fake_client.get_dataset.return_value = FakeDataset()

        def execute_item(qid: str, question: str, category: str) -> dict:
            captured_calls.append((qid, question, category))
            return {"question_id": qid, "question": question, "category": category, "status": "ok"}

        summary = tracing.run_langfuse_dataset_experiment(
            langfuse_client=fake_client,
            dataset_name="normandy-evaluation-8",
            experiment_name="Ordinary RAG",
            run_name="m5-ordinary-run-1",
            description="Ordinary RAG M5 run",
            execute_item=execute_item,
            metadata={"method": "ordinary"},
        )

        self.assertEqual(run_kwargs_seen["max_concurrency"], 1)
        self.assertEqual(captured_calls, [
            ("Q05", "Second question?", "multi_document"),
            ("Q02", "First question?", "direct"),
        ])
        self.assertEqual([row["question_id"] for row in summary["results"]], ["Q02", "Q05"])
        self.assertEqual(summary["results"][0]["trace_id"], "trace-2")
        self.assertEqual(summary["experiment_url"], "https://cloud.langfuse.com/experiments/exp-1")
        fake_client.flush.assert_called_once()

        with self.subTest(case="flushes_even_if_experiment_raises"):
            failing_dataset = MagicMock()
            failing_dataset.run_experiment.side_effect = RuntimeError("langfuse error")
            fake_client.reset_mock()
            fake_client.get_dataset.return_value = failing_dataset
            with self.assertRaisesRegex(RuntimeError, "langfuse error"):
                tracing.run_langfuse_dataset_experiment(
                    langfuse_client=fake_client,
                    dataset_name="normandy-evaluation-8",
                    experiment_name="Ordinary RAG",
                    run_name="m5-ordinary-fail",
                    description="fail test",
                    execute_item=execute_item,
                )
            fake_client.flush.assert_called_once()


if __name__ == "__main__":
    unittest.main()
