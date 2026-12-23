"""Offline unit tests for M5 human judgment, Langfuse scoring, and report generation."""

import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from scripts import score_comparison


def _sample_run_payload() -> dict:
    return {
        "run_tag": "20261223-test",
        "dataset_name": "normandy-evaluation-8",
        "langfuse_base_url": "https://cloud.langfuse.com",
        "settings": {
            "model": "nvidia/nemotron-3.5-super-vl:free",
            "token_limit": 2000,
            "tokenizer_name": "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
            "top_k": 5,
            "chunk_top_k": 5,
        },
        "experiments": {
            "ordinary": {"run_name": "m5-ordinary-test"},
            "graph": {"run_name": "m5-graph-test"},
        },
        "indexing_measurements": {
            "ordinary": {
                "method": "Ordinary RAG",
                "documents": 12,
                "passages": 110,
                "elapsed_seconds": 7.11,
                "embedding_model": "Ollama embeddinggemma-2:270m",
                "llm_model": None,
                "llm_calls_ok": 0,
                "llm_calls_failed": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cost_credits": 0.0,
                "reload_elapsed_seconds": 0.01,
            },
            "graph": {
                "method": "GraphRAG",
                "documents": 12,
                "passages": 110,
                "elapsed_seconds": 1480.67,
                "embedding_model": "Ollama embeddinggemma-2:270m",
                "llm_model": "deepseek/deepseek-v3.2",
                "llm_calls_ok": 292,
                "llm_calls_failed": 3,
                "input_tokens": 907925,
                "output_tokens": 259478,
                "total_tokens": 1167403,
                "cost_credits": 0.33930437,
                "reload_elapsed_seconds": 0.35,
            },
        },
        "results": [
            {
                "question_id": "Q02",
                "question": "Which three divisions attacked Caen?",
                "category": "direct",
                "method": "ordinary",
                "status": "ok",
                "error": None,
                "trace_id": "trace-q02-ord",
                "answer": "3rd Canadian, 59th Staffordshire, and 3rd British divisions.",
                "citations": [
                    {
                        "passage_id": "doc_a93c234a396b_p004",
                        "source_url": "https://example.org/charnwood",
                        "text": "The attack was carried out by 3rd Canadian, 59th Staffordshire, and 3rd Division.",
                    }
                ],
                "elapsed_seconds": 6.38,
                "llm_calls": 1,
                "input_tokens": 1650,
                "output_tokens": 51,
                "total_tokens": 1701,
                "cost_credits": 0.0,
            },
            {
                "question_id": "Q02",
                "question": "Which three divisions attacked Caen?",
                "category": "direct",
                "method": "graph",
                "status": "failed",
                "error": "HTTP 429",
                "trace_id": "trace-q02-grp",
                "answer": None,
                "citations": [],
                "graph_relationships": [],
                "elapsed_seconds": 0.85,
                "llm_calls": 1,
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
                "cost_credits": None,
            },
        ],
    }


def _sample_expected() -> list[dict]:
    return [
        {
            "question_id": "Q02",
            "expected_answer": "3rd Canadian, 59th Staffordshire, and 3rd British divisions.",
            "supporting_passage_ids": ["doc_a93c234a396b_p004"],
        }
    ]


class ScoreComparisonTests(unittest.TestCase):
    def test_script_has_zero_llm_or_retrieval_imports(self):
        source = Path(score_comparison.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        forbidden = {"llm_client", "answering", "querying", "lightrag_client", "retrieval", "graph_retrieval"}
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.update(alias.name.split("."))
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imported.update(node.module.split("."))
                for alias in node.names:
                    imported.add(alias.name)
        self.assertEqual(imported & forbidden, set())

    def test_loaders_and_saved_judgments_validation(self):
        with self.subTest(case="loads_real_expected_answers"):
            expected = score_comparison.load_expected_answers(score_comparison.DEFAULT_EXPECTED_PATH)
            self.assertEqual(len(expected), 8)
            self.assertIn("Q02", expected)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.subTest(case="missing_run_raises"):
                with self.assertRaises(FileNotFoundError):
                    score_comparison.load_comparison_run(root / "missing.json")

            bad_judgments = root / "bad_judgments.json"
            bad_judgments.write_text(
                json.dumps({"judgments": {"Q02:ordinary": {"answer_correctness": "great", "citation_support": "supported"}}}),
                encoding="utf-8",
            )
            with self.subTest(case="invalid_stored_label_rejected"):
                with self.assertRaisesRegex(ValueError, "Invalid answer_correctness"):
                    score_comparison.load_saved_judgments(bad_judgments)

    def test_interactive_collect_pause_and_resume_displays_full_cited_text(self):
        run_payload = _sample_run_payload()
        expected_by_id = {"Q02": _sample_expected()[0]}

        with tempfile.TemporaryDirectory() as tmp:
            judgments_path = Path(tmp) / "judgments.json"

            # Session 1: invalid input retry, judge row 1, then quit on row 2.
            session1_inputs = iter(["9", "1", "1", "Exact match with p004", "q"])
            with redirect_stdout(io.StringIO()) as out1:
                judgments1, complete1 = score_comparison.collect_judgments(
                    run_payload,
                    expected_by_id,
                    {},
                    judgments_path,
                    input_fn=lambda _: next(session1_inputs),
                )
            self.assertFalse(complete1)
            self.assertEqual(list(judgments1.keys()), ["Q02:ordinary"])
            self.assertEqual(judgments1["Q02:ordinary"]["answer_correctness"], "correct")
            self.assertEqual(judgments1["Q02:ordinary"]["citation_support"], "supported")
            rendered1 = out1.getvalue()
            self.assertIn("The attack was carried out by 3rd Canadian", rendered1)
            self.assertIn("Expected Answer (Reference):", rendered1)
            self.assertIn("Invalid selection", rendered1)
            self.assertTrue(judgments_path.is_file())

            # Session 2: resumes automatically at row 2 only.
            reloaded = score_comparison.load_saved_judgments(judgments_path)
            session2_inputs = iter(["3", "3", "Rate limited"])
            with redirect_stdout(io.StringIO()) as out2:
                judgments2, complete2 = score_comparison.collect_judgments(
                    run_payload,
                    expected_by_id,
                    reloaded,
                    judgments_path,
                    input_fn=lambda _: next(session2_inputs),
                )
            self.assertTrue(complete2)
            self.assertEqual(set(judgments2.keys()), {"Q02:ordinary", "Q02:graph"})
            self.assertEqual(judgments2["Q02:graph"]["answer_correctness"], "incorrect")
            self.assertEqual(judgments2["Q02:graph"]["citation_support"], "no citations (n/a)")
            self.assertIn("Model Answer: FAILED (HTTP 429)", out2.getvalue())

    def test_sync_judgments_to_langfuse_idempotent_and_flushes(self):
        run_payload = _sample_run_payload()
        judgments = {
            "Q02:ordinary": {
                "question_id": "Q02", "method": "ordinary", "trace_id": "trace-q02-ord",
                "answer_correctness": "correct", "citation_support": "supported", "note": "Good | verified",
            },
            "Q02:graph": {
                "question_id": "Q02", "method": "graph", "trace_id": None,
                "answer_correctness": "incorrect", "citation_support": "no citations (n/a)", "note": "",
            },
        }
        # Remove trace_id on row 2 to test missing-trace skip too.
        rows = [dict(run_payload["results"][0]), {**run_payload["results"][1], "trace_id": None}]

        with self.subTest(case="uploads_two_idempotent_scores_and_skips_missing_trace"):
            fake_lf = MagicMock()
            summary = score_comparison.sync_judgments_to_langfuse(fake_lf, rows, judgments)
            self.assertEqual(summary, {"traces_scored": 1, "scores_uploaded": 2, "skipped_missing_trace": 1})
            self.assertEqual(fake_lf.create_score.call_count, 2)
            first_kwargs = fake_lf.create_score.call_args_list[0].kwargs
            second_kwargs = fake_lf.create_score.call_args_list[1].kwargs
            self.assertEqual(first_kwargs["name"], "answer_correctness")
            self.assertEqual(first_kwargs["score_id"], "trace-q02-ord:answer_correctness")
            self.assertEqual(first_kwargs["data_type"], "CATEGORICAL")
            self.assertEqual(first_kwargs["value"], "correct")
            self.assertEqual(second_kwargs["name"], "citation_support")
            self.assertEqual(second_kwargs["score_id"], "trace-q02-ord:citation_support")
            fake_lf.flush.assert_called_once()

        with self.subTest(case="flushes_even_if_upload_raises"):
            failing_lf = MagicMock()
            failing_lf.create_score.side_effect = RuntimeError("network")
            with self.assertRaisesRegex(RuntimeError, "network"):
                score_comparison.sync_judgments_to_langfuse(failing_lf, rows, judgments)
            failing_lf.flush.assert_called_once()

    def test_main_render_only_generates_report_with_failed_row_na_and_separate_indexing(self):
        run_payload = _sample_run_payload()
        expected = _sample_expected()
        judgments_doc = {
            "run_tag": "20261223-test",
            "judgments": {
                "Q02:ordinary": {
                    "question_id": "Q02", "method": "ordinary", "trace_id": "trace-q02-ord",
                    "answer_correctness": "correct", "citation_support": "supported", "note": "Verified | clean",
                },
                "Q02:graph": {
                    "question_id": "Q02", "method": "graph", "trace_id": "trace-q02-grp",
                    "answer_correctness": "incorrect", "citation_support": "no citations (n/a)", "note": "Rate limit",
                },
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_path = root / "run.json"
            exp_path = root / "expected.json"
            judg_path = root / "judgments.json"
            report_path = root / "COMPARISON.md"
            run_path.write_text(json.dumps(run_payload), encoding="utf-8")
            exp_path.write_text(json.dumps(expected), encoding="utf-8")
            judg_path.write_text(json.dumps(judgments_doc), encoding="utf-8")

            fake_lf = MagicMock()
            fake_lf.auth_check.return_value = True
            with redirect_stdout(io.StringIO()) as out:
                code = score_comparison.main(
                    [
                        "--run-file", str(run_path),
                        "--expected-file", str(exp_path),
                        "--judgments-file", str(judg_path),
                        "--report-file", str(report_path),
                        "--render-only",
                    ],
                    langfuse_client=fake_lf,
                )
            self.assertEqual(code, 0)
            fake_lf.auth_check.assert_called_once()
            self.assertEqual(fake_lf.create_score.call_count, 4)
            fake_lf.flush.assert_called_once()

            md = report_path.read_text(encoding="utf-8")
            self.assertIn("| Q02 | direct | Ordinary RAG | OK | correct | supported | 6.38 | 1 | 1,650 / 51 / 1,701 | 0.000000 | Verified \\| clean |", md)
            self.assertIn("| Q02 | direct | GraphRAG | FAILED | incorrect | no citations (n/a) | 0.85 | 1 | N/A | N/A | Failed: HTTP 429; Rate limit |", md)
            self.assertIn("## Method Summary", md)
            self.assertIn("## Indexing Measurements (Recorded Separately)", md)
            self.assertIn("907,925 / 259,478 / 1,167,403", md)
            self.assertIn("JUDGED COMPARISON TABLE", out.getvalue())

            with self.subTest(case="render_only_fails_when_judgments_incomplete"):
                incomplete_path = root / "incomplete.json"
                incomplete_path.write_text(json.dumps({"judgments": {}}), encoding="utf-8")
                with redirect_stdout(io.StringIO()) as fail_out:
                    fail_code = score_comparison.main(
                        [
                            "--run-file", str(run_path),
                            "--expected-file", str(exp_path),
                            "--judgments-file", str(incomplete_path),
                            "--report-file", str(report_path),
                            "--render-only",
                            "--skip-langfuse",
                        ]
                    )
                self.assertEqual(fail_code, 1)
                self.assertIn("missing 2 judgment(s)", fail_out.getvalue())


if __name__ == "__main__":
    unittest.main()
