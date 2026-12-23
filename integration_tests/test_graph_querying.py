"""Offline integration tests for GraphRAG querying modules (P20.1) and dual-method CLI (P20.2).

Run with: .venv/bin/python -m unittest integration_tests.test_graph_querying -v
"""

import asyncio
from contextlib import contextmanager, redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from investigator import (
    answering,
    embeddings,
    graph_indexing,
    indexing,
    lightrag_client,
    llm_client,
    querying,
    tracing,
)
from investigator.evidence_budget import EVIDENCE_TOKEN_LIMIT, TOKENIZER_NAME, load_evidence_tokenizer


DATA = Path(__file__).resolve().parents[1] / "data"

SYNTHETIC_PASSAGES = {
    "synthetic_command": "Colonel Rowan commanded Task Group Indigo.",
    "synthetic_operation": "Task Group Indigo captured Hill Amber.",
    "synthetic_distractor": "Task Group Slate guarded Supply Depot Azure.",
}
SYNTHETIC_EXTRACTIONS = {
    SYNTHETIC_PASSAGES["synthetic_command"]: (
        "entity<|#|>Colonel Rowan<|#|>PERSON<|#|>Colonel Rowan commanded Task Group Indigo.\n"
        "entity<|#|>Task Group Indigo<|#|>MILITARY_UNIT<|#|>Task Group Indigo was commanded by Colonel Rowan.\n"
        "relation<|#|>Colonel Rowan<|#|>Task Group Indigo<|#|>COMMANDS<|#|>Colonel Rowan commanded Task Group Indigo.\n"
        "<|COMPLETE|>"
    ),
    SYNTHETIC_PASSAGES["synthetic_operation"]: (
        "entity<|#|>Task Group Indigo<|#|>MILITARY_UNIT<|#|>Task Group Indigo captured Hill Amber.\n"
        "entity<|#|>Hill Amber<|#|>LOCATION<|#|>Hill Amber was captured by Task Group Indigo.\n"
        "relation<|#|>Task Group Indigo<|#|>Hill Amber<|#|>CAPTURED<|#|>Task Group Indigo captured Hill Amber.\n"
        "<|COMPLETE|>"
    ),
    SYNTHETIC_PASSAGES["synthetic_distractor"]: (
        "entity<|#|>Task Group Slate<|#|>MILITARY_UNIT<|#|>Task Group Slate guarded Supply Depot Azure.\n"
        "entity<|#|>Supply Depot Azure<|#|>LOCATION<|#|>Supply Depot Azure was guarded by Task Group Slate.\n"
        "relation<|#|>Task Group Slate<|#|>Supply Depot Azure<|#|>DEFENDED<|#|>Task Group Slate guarded Supply Depot Azure.\n"
        "<|COMPLETE|>"
    ),
}
SYNTHETIC_QUESTION = "Which commander led the unit that captured Hill Amber?"


def _split_answering_prompt(prompt: str) -> tuple[str, str, str, dict]:
    instructions, rest = prompt.split("\n\nQuestion:\n", 1)
    question, raw_evidence = rest.split("\n\nEvidence (JSON):\n", 1)
    return instructions, question, raw_evidence, json.loads(raw_evidence)


class GraphQueryingModulesIntegrationTests(unittest.IsolatedAsyncioTestCase):
    """P20.1: Exercise graph retrieval, provenance mapping, evidence budget, answering, and citations."""

    async def asyncSetUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.documents_dir = self.directory / "documents"
        self.documents_dir.mkdir()
        self.passages_path = self.directory / "passages.json"
        self.graph_dir = self.directory / "graph"
        self.model = "test/model"
        self.passages = []
        for doc_id, text in SYNTHETIC_PASSAGES.items():
            doc = {
                "document_id": doc_id,
                "title": doc_id,
                "source_url": f"https://example.org/{doc_id}",
                "retrieved_at": "2026-12-23",
                "text": text,
            }
            (self.documents_dir / f"{doc_id}.json").write_text(json.dumps(doc), encoding="utf-8")
            self.passages.append({**doc, "passage_id": f"{doc_id}_p001"})
        self.passages_path.write_text(json.dumps({"passages": self.passages}), encoding="utf-8")

        self.tokenizer = load_evidence_tokenizer()
        self.keyword_override = None
        self.answer_override = None
        self.answer_http_error = False
        self.keyword_requests = []
        self.answer_requests = []

        self.enterContext(patch.dict(os.environ, {"OPENROUTER_API_KEY": "integration-test-key"}))
        self.enterContext(patch.object(llm_client, "urlopen", side_effect=self.mock_openrouter))
        self.enterContext(patch.object(embeddings, "urlopen", side_effect=self.mock_ollama))
        self.enterContext(patch("tiktoken.load.read_file", side_effect=AssertionError("Tokenizer cache required")))

        action, _ = await graph_indexing.build_or_load_graph(
            model=self.model,
            extraction_output_tokens=2048,
            keyword_output_tokens=512,
            passages_path=self.passages_path,
            documents_dir=self.documents_dir,
            working_dir=self.graph_dir,
        )
        self.assertEqual(action, "built")

    def mock_ollama(self, request, **kwargs):
        body = json.loads(request.data)
        vectors = []
        for text in body["input"]:
            low = text.lower()
            features = [float(word in low) for word in (
                "rowan", "indigo", "amber", "command", "captur", "slate", "azure", "supply",
            )]
            features.append(float(not any(features)))
            vectors.append(features + [0.0] * (embeddings.EMBEDDING_DIMENSIONS - len(features)))
        return io.BytesIO(json.dumps({"embeddings": vectors}).encode("utf-8"))

    def mock_openrouter(self, request, **kwargs):
        body = json.loads(request.data)
        messages = body["messages"]
        prompt = messages[-1]["content"]

        if "expert keyword extractor" in prompt:
            self.keyword_requests.append(prompt)
            payload = self.keyword_override if self.keyword_override is not None else {
                "high_level_keywords": ["command", "capture"],
                "low_level_keywords": ["Hill Amber"],
            }
            content = json.dumps(payload)
        elif messages[0]["role"] == "system" and "Knowledge Graph Specialist" in messages[0]["content"]:
            if "Based on the last extraction task" in prompt:
                content = "<|COMPLETE|>"
            else:
                passage = next(text for text in SYNTHETIC_PASSAGES.values() if text in prompt)
                content = SYNTHETIC_EXTRACTIONS[passage]
        else:
            self.answer_requests.append((body["model"], prompt))
            if self.answer_http_error:
                raise HTTPError(llm_client.OPENROUTER_URL, 503, "Model outage", {}, None)
            if isinstance(self.answer_override, str):
                content = self.answer_override
            elif callable(self.answer_override):
                content = json.dumps(self.answer_override(prompt))
            elif self.answer_override is not None:
                content = json.dumps(self.answer_override)
            else:
                content = json.dumps({
                    "answer": "Colonel Rowan commanded Task Group Indigo, which captured Hill Amber.",
                    "citation_ids": ["synthetic_command_p001", "synthetic_operation_p001"],
                })

        return io.BytesIO(json.dumps({
            "choices": [{"finish_reason": "stop", "message": {"content": content}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "cost": 0},
        }).encode("utf-8"))

    def open_saved_client(self):
        return lightrag_client.open_client(
            lightrag_client.create_client(
                model=self.model,
                extraction_output_tokens=2048,
                keyword_output_tokens=512,
                working_dir=self.graph_dir,
            )
        )

    async def test_multi_hop_graph_query_resolves_evidence_budget_and_citations(self):
        async with self.open_saved_client() as client:
            with redirect_stdout(io.StringIO()) as out:
                result = await querying.query_graph(
                    SYNTHETIC_QUESTION,
                    client,
                    self.passages,
                    self.model,
                    top_k=2,
                    chunk_top_k=1,
                    tokenizer=self.tokenizer,
                    token_limit=EVIDENCE_TOKEN_LIMIT,
                )
                querying.display_result(result)

        self.assertEqual(len(self.keyword_requests), 1)
        self.assertEqual(len(self.answer_requests), 1)
        served_model, prompt = self.answer_requests[0]
        self.assertEqual(served_model, self.model)
        instructions, question, raw_evidence, evidence = _split_answering_prompt(prompt)
        self.assertEqual(instructions, answering.FIXED_ANSWER_INSTRUCTIONS)
        self.assertEqual(question, SYNTHETIC_QUESTION)
        self.assertEqual(self.tokenizer.count_tokens(raw_evidence), result["token_count"])
        self.assertLessEqual(result["token_count"], EVIDENCE_TOKEN_LIMIT)
        self.assertEqual(result["tokenizer_name"], TOKENIZER_NAME)
        self.assertFalse(result["is_estimate"])

        self.assertEqual(
            {p["passage_id"] for p in evidence["passages"]},
            {"synthetic_command_p001", "synthetic_operation_p001"},
        )
        self.assertNotIn("synthetic_distractor_p001", raw_evidence)
        self.assertEqual(len(evidence["relationships"]), 2)
        self.assertEqual(
            [c["passage_id"] for c in result["citations"]],
            ["synthetic_command_p001", "synthetic_operation_p001"],
        )

        displayed = out.getvalue()
        self.assertIn(f"Evidence tokens: {result['token_count']}/{EVIDENCE_TOKEN_LIMIT} ({TOKENIZER_NAME})", displayed)
        self.assertIn("Graph evidence used:", displayed)
        self.assertIn("Colonel Rowan", displayed)
        self.assertIn("Task Group Indigo", displayed)
        self.assertIn("Hill Amber", displayed)
        self.assertIn("Supporting passage IDs:", displayed)
        self.assertIn("Graph supporting passages:", displayed)
        self.assertIn("https://example.org/synthetic_command", displayed)
        self.assertIn("https://example.org/synthetic_operation", displayed)
        self.assertNotIn("synthetic_distractor", displayed)

    async def test_rejects_out_of_budget_and_unknown_citations(self):
        async with self.open_saved_client() as client:
            # First run with normal budget to inspect the two returned relationships.
            full = await querying.query_graph(
                SYNTHETIC_QUESTION, client, self.passages, self.model,
                top_k=2, chunk_top_k=1, tokenizer=self.tokenizer, token_limit=EVIDENCE_TOKEN_LIMIT,
            )
            self.assertEqual(len(full["graph_passages"]), 2)
            kept_pid = full["graph_passages"][0]["passage_id"]
            dropped_pid = full["graph_passages"][1]["passage_id"]

            # Compute an exact tight limit fitting only the first relationship and its passage.
            from investigator.evidence_budget import serialize_evidence
            first_rel = next(r for r in full["graph_relationships"] if kept_pid in r["passage_ids"])
            tight_limit = self.tokenizer.count_tokens(
                serialize_evidence([full["graph_passages"][0]], [first_rel])
            )

            with self.subTest(case="out_of_budget_citation_rejected"):
                self.answer_override = {
                    "answer": "Cited excluded passage.",
                    "citation_ids": [dropped_pid],
                }
                with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "was not retrieved"):
                    await querying.query_graph(
                        SYNTHETIC_QUESTION, client, self.passages, self.model,
                        top_k=2, chunk_top_k=1, tokenizer=self.tokenizer, token_limit=tight_limit,
                    )

            with self.subTest(case="unknown_citation_rejected"):
                self.answer_override = {
                    "answer": "Cited unknown passage.",
                    "citation_ids": ["nonexistent_p999"],
                }
                with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "was not retrieved"):
                    await querying.query_graph(
                        SYNTHETIC_QUESTION, client, self.passages, self.model,
                        top_k=2, chunk_top_k=1, tokenizer=self.tokenizer, token_limit=EVIDENCE_TOKEN_LIMIT,
                    )

    async def test_handles_no_evidence_and_propagates_errors(self):
        async with self.open_saved_client() as client:
            with self.subTest(case="no_results_empty_evidence"):
                self.keyword_override = {"high_level_keywords": [], "low_level_keywords": []}
                self.answer_override = {"answer": "No supporting evidence was retrieved.", "citation_ids": []}
                with redirect_stdout(io.StringIO()) as out:
                    result = await querying.query_graph(
                        "Unrelated question?", client, self.passages, self.model,
                        top_k=2, chunk_top_k=1, tokenizer=self.tokenizer,
                    )
                    querying.display_result(result)
                self.assertEqual(result["citations"], [])
                self.assertEqual(result["graph_relationships"], [])
                self.assertIn("No graph relationships retrieved.", out.getvalue())
                self.assertIn("No supporting passages.", out.getvalue())

            with self.subTest(case="malformed_model_json"):
                self.keyword_override = None
                self.answer_override = "not valid json"
                with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "not valid JSON"):
                    await querying.query_graph(
                        SYNTHETIC_QUESTION, client, self.passages, self.model,
                        top_k=2, chunk_top_k=1, tokenizer=self.tokenizer,
                    )

            with self.subTest(case="http_error_propagation"):
                self.answer_override = None
                self.answer_http_error = True
                with redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
                    await querying.query_graph(
                        SYNTHETIC_QUESTION, client, self.passages, self.model,
                        top_k=2, chunk_top_k=1, tokenizer=self.tokenizer,
                    )


class WholeSystemDualMethodIntegrationTests(unittest.TestCase):
    """P20.2: Build temporary Ordinary + Graph indexes from real Normandy docs and run both CLI modes."""

    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.documents_dir = self.directory / "documents"
        self.documents_dir.mkdir()
        self.output_dir = self.directory / "index"
        self.graph_dir = self.directory / "graph"
        self.model = querying.DEFAULT_MODEL

        # Copy two real Normandy documents supporting development questions Q01, Q04, and Q12.
        for filename in ("doc_5ed8eb60733e.json", "doc_bd9131230a06.json"):
            shutil.copy2(DATA / "documents" / filename, self.documents_dir / filename)

        dev_questions = json.loads((DATA / "development/questions.json").read_text(encoding="utf-8"))
        self.questions = {item["question_id"]: item["question"] for item in dev_questions}
        self.q01 = self.questions["Q01"]
        self.q04 = self.questions["Q04"]
        self.q12 = self.questions["Q12"]
        self.eval_answers = [
            item["expected_answer"]
            for item in json.loads((DATA / "evaluation/expected_answers.json").read_text(encoding="utf-8"))
        ]

        self.tokenizer = load_evidence_tokenizer()
        self.captured_answers: list[tuple[str, str]] = []
        self.inject_bad_citation_question = "Trigger recoverable citation failure?"

        self.enterContext(patch.dict(os.environ, {"OPENROUTER_API_KEY": "integration-test-key"}))
        self.enterContext(patch.object(llm_client, "urlopen", side_effect=self.mock_openrouter))
        self.enterContext(patch.object(embeddings, "urlopen", side_effect=self.mock_ollama))
        self.enterContext(patch("tiktoken.load.read_file", side_effect=AssertionError("Tokenizer cache required")))

    def mock_ollama(self, request, **kwargs):
        body = json.loads(request.data)
        vectors = []
        for text in body["input"]:
            low = text.lower()
            features = [
                float("collins" in low or "vii corps" in low),
                float("wyche" in low or "79th" in low),
                float("314th" in low or "roule" in low),
                float("navy" in low or "bombard" in low or "shells" in low),
                float("cherbourg" in low),
            ]
            if not any(features):
                features[-1] = 0.5
            vectors.append(features + [0.0] * (embeddings.EMBEDDING_DIMENSIONS - len(features)))
        return io.BytesIO(json.dumps({"embeddings": vectors}).encode("utf-8"))

    def mock_openrouter(self, request, **kwargs):
        body = json.loads(request.data)
        messages = body["messages"]
        prompt = messages[-1]["content"]

        if "expert keyword extractor" in prompt:
            if self.q01 in prompt:
                kw = {"high_level_keywords": ["VII Corps", "Cherbourg"], "low_level_keywords": ["Collins", "VII Corps"]}
            elif self.q04 in prompt:
                kw = {"high_level_keywords": ["79th Infantry Division", "Fort du Roule"], "low_level_keywords": ["314th Infantry Regiment", "Wyche"]}
            elif self.q12 in prompt:
                kw = {"high_level_keywords": ["US Navy", "bombardment"], "low_level_keywords": ["Fort du Roule"]}
            else:
                kw = {"high_level_keywords": ["VII Corps"], "low_level_keywords": ["Collins"]}
            content = json.dumps(kw)
        elif messages[0]["role"] == "system" and "Knowledge Graph Specialist" in messages[0]["content"]:
            if "Based on the last extraction task" in prompt:
                content = "<|COMPLETE|>"
            else:
                lines = []
                low = prompt.lower()
                if "collins" in low and "vii corps" in low:
                    lines.extend([
                        "entity<|#|>J. Lawton Collins<|#|>PERSON<|#|>Major General J. Lawton Collins commanded VII Corps.",
                        "entity<|#|>VII Corps<|#|>MILITARY_UNIT<|#|>US VII Corps captured Cherbourg.",
                        "relation<|#|>J. Lawton Collins<|#|>VII Corps<|#|>COMMANDS<|#|>Major General J. Lawton Collins commanded VII Corps.",
                    ])
                if "wyche" in low and "79th" in low:
                    lines.extend([
                        "entity<|#|>Ira T. Wyche<|#|>PERSON<|#|>Major General Ira T. Wyche commanded the 79th Infantry Division.",
                        "entity<|#|>79th Infantry Division<|#|>MILITARY_UNIT<|#|>79th Infantry Division was commanded by Ira T. Wyche.",
                        "relation<|#|>Ira T. Wyche<|#|>79th Infantry Division<|#|>COMMANDS<|#|>Ira T. Wyche commanded the 79th Infantry Division.",
                    ])
                if "314th" in low and "roule" in low:
                    lines.extend([
                        "entity<|#|>314th Infantry Regiment<|#|>MILITARY_UNIT<|#|>314th Infantry Regiment of the 79th Infantry Division assaulted Fort du Roule.",
                        "entity<|#|>79th Infantry Division<|#|>MILITARY_UNIT<|#|>79th Infantry Division included the 314th Infantry Regiment.",
                        "relation<|#|>314th Infantry Regiment<|#|>79th Infantry Division<|#|>SUBORDINATE_TO<|#|>314th Infantry Regiment belonged to the 79th Infantry Division and attacked Fort du Roule.",
                    ])
                lines.append("<|COMPLETE|>")
                content = "\n".join(lines)
        else:
            self.captured_answers.append((body["model"], prompt))
            _, question, _, evidence = _split_answering_prompt(prompt)
            available_ids = [p["passage_id"] for p in evidence["passages"]]
            if question == self.inject_bad_citation_question:
                response_obj = {"answer": "Bad citation.", "citation_ids": ["not_in_budget_p999"]}
            elif question == self.q01:
                chosen = [pid for pid in ("doc_bd9131230a06_p002", "doc_5ed8eb60733e_p002") if pid in available_ids]
                response_obj = {
                    "answer": "Major General J. Lawton Collins commanded VII Corps.",
                    "citation_ids": chosen or available_ids[:1],
                }
            elif question == self.q04:
                chosen = [pid for pid in ("doc_5ed8eb60733e_p002", "doc_bd9131230a06_p003") if pid in available_ids]
                response_obj = {
                    "answer": "Major General Ira T. Wyche commanded the 79th Infantry Division.",
                    "citation_ids": chosen or available_ids[:1],
                }
            else:
                response_obj = {
                    "answer": "The supplied passages do not state how many shells the US Navy fired.",
                    "citation_ids": [],
                }
            content = json.dumps(response_obj)

        return io.BytesIO(json.dumps({
            "choices": [{"finish_reason": "stop", "message": {"content": content}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 25, "total_tokens": 145, "cost": 0},
        }).encode("utf-8"))

    def test_both_cli_methods_share_contract_budget_and_provenance(self):
        # 1. Build Ordinary RAG index and GraphRAG from the same two real Normandy documents.
        _, passages = indexing.build_or_load_index(
            documents_dir=self.documents_dir,
            output_dir=self.output_dir,
        )
        self.assertEqual(len(passages), 11)
        passages_path = self.output_dir / indexing.PASSAGES_FILENAME

        build_action, _ = asyncio.run(
            graph_indexing.build_or_load_graph(
                model=self.model,
                extraction_output_tokens=6144,
                keyword_output_tokens=512,
                passages_path=passages_path,
                documents_dir=self.documents_dir,
                working_dir=self.graph_dir,
            )
        )
        self.assertEqual(build_action, "built")
        reload_action, _ = asyncio.run(
            graph_indexing.build_or_load_graph(
                model=self.model,
                extraction_output_tokens=6144,
                keyword_output_tokens=512,
                passages_path=passages_path,
                documents_dir=self.documents_dir,
                working_dir=self.graph_dir,
            )
        )
        self.assertEqual(reload_action, "loaded")

        base_args = [
            "--documents-dir", str(self.documents_dir),
            "--output-dir", str(self.output_dir),
            "--graph-dir", str(self.graph_dir),
            "--model", self.model,
            "--top-k", "3",
        ]

        # 2. Run interactive CLI choosing Ordinary RAG (choice 1).
        self.captured_answers.clear()
        with patch("builtins.input", side_effect=["1", self.q01, self.q04, self.q12, "exit"]):
            with redirect_stdout(io.StringIO()) as ord_out:
                status_ord = querying.main(base_args)
        self.assertEqual(status_ord, 0)
        ordinary_prompts = list(self.captured_answers)
        ordinary_output = ord_out.getvalue()

        # 3. Run interactive CLI choosing GraphRAG (choice 2), including a recoverable citation error.
        self.captured_answers.clear()
        with patch(
            "builtins.input",
            side_effect=["2", self.q01, self.inject_bad_citation_question, self.q04, self.q12, "exit"],
        ):
            with redirect_stdout(io.StringIO()) as grp_out:
                status_grp = querying.main(base_args)
        self.assertEqual(status_grp, 0)
        graph_prompts = list(self.captured_answers)
        graph_output = grp_out.getvalue()

        # 4. Also verify explicit --method flag works without interactive prompt.
        with patch("builtins.input", side_effect=["exit"]):
            with redirect_stdout(io.StringIO()) as flag_out:
                self.assertEqual(querying.main([*base_args, "--method", "graph"]), 0)
        self.assertNotIn("Select retrieval method:", flag_out.getvalue())
        self.assertIn("Method: GraphRAG", flag_out.getvalue())

        # 5. Verify shared answering model, identical fixed instructions, and <= 2,000 token budget in BOTH modes.
        self.assertEqual(len(ordinary_prompts), 3)
        self.assertEqual(len(graph_prompts), 4)
        for label, prompt_list in (("ordinary", ordinary_prompts), ("graph", graph_prompts)):
            for served_model, prompt in prompt_list:
                with self.subTest(mode=label):
                    self.assertEqual(served_model, self.model)
                    instructions, _, raw_evidence, _ = _split_answering_prompt(prompt)
                    self.assertEqual(instructions, answering.FIXED_ANSWER_INSTRUCTIONS)
                    self.assertLessEqual(self.tokenizer.count_tokens(raw_evidence), EVIDENCE_TOKEN_LIMIT)
                    for secret_eval in self.eval_answers:
                        self.assertNotIn(secret_eval, prompt)

        # 6. Verify Ordinary RAG CLI output.
        self.assertIn("Method: Ordinary RAG", ordinary_output)
        self.assertIn(f"Tokenizer: {TOKENIZER_NAME}", ordinary_output)
        self.assertEqual(ordinary_output.count("Evidence tokens:"), 3)
        self.assertIn("Major General J. Lawton Collins", ordinary_output)
        self.assertIn("Major General Ira T. Wyche", ordinary_output)
        self.assertIn("No supporting passages.", ordinary_output)
        self.assertIn("Goodbye.", ordinary_output)

        # 7. Verify GraphRAG CLI output, inspectable provenance, and error recovery.
        self.assertIn("Method: GraphRAG", graph_output)
        self.assertIn(f"Tokenizer: {TOKENIZER_NAME}", graph_output)
        self.assertEqual(graph_output.count("Evidence tokens:"), 3)
        self.assertIn("Query failed: Cited passage ID was not retrieved: not_in_budget_p999", graph_output)
        self.assertIn("Graph evidence used:", graph_output)
        self.assertIn("Nodes:", graph_output)
        self.assertIn("Relationships:", graph_output)
        self.assertIn("Supporting passage IDs:", graph_output)
        self.assertIn("Graph supporting passages:", graph_output)
        self.assertIn("Ira T. Wyche", graph_output)
        self.assertIn("79th Infantry Division", graph_output)
        self.assertIn("314th Infantry Regiment", graph_output)
        self.assertIn("Goodbye.", graph_output)

    def test_traced_dual_method_cache_disabled_and_worker_telemetry(self):
        """Verify real FAISS + real LightRAG(enable_llm_cache=False) under Langfuse tracing."""
        class FakeObs:
            def __init__(self, rec: dict, tid: str) -> None:
                self.rec = rec
                self.trace_id = tid

            def update(self, **kwargs) -> "FakeObs":
                self.rec["updates"].append(kwargs)
                return self

        class FakeLangfuse:
            def __init__(self, tid: str) -> None:
                self.tid = tid
                self.observations: list[dict] = []
                self._stack: list[str] = []

            @contextmanager
            def start_as_current_observation(self, **kwargs):
                rec = {**kwargs, "parent": self._stack[-1] if self._stack else None, "updates": []}
                self.observations.append(rec)
                self._stack.append(kwargs["name"])
                try:
                    yield FakeObs(rec, self.tid)
                finally:
                    self._stack.pop()

        index, passages = indexing.build_or_load_index(
            documents_dir=self.documents_dir,
            output_dir=self.output_dir,
        )
        passages_path = self.output_dir / indexing.PASSAGES_FILENAME
        asyncio.run(
            graph_indexing.build_or_load_graph(
                model=self.model,
                extraction_output_tokens=6144,
                keyword_output_tokens=512,
                passages_path=passages_path,
                documents_dir=self.documents_dir,
                working_dir=self.graph_dir,
            )
        )

        # Reject cache-enabled real LightRAG client.
        cached_client = lightrag_client.create_client(
            model=self.model,
            extraction_output_tokens=6144,
            keyword_output_tokens=512,
            working_dir=self.graph_dir,
            enable_llm_cache=True,
        )
        with self.assertRaisesRegex(ValueError, "enable_llm_cache=False"):
            asyncio.run(tracing.run_traced_graph_query(
                question_id="Q04",
                question=self.q04,
                category="multi_document",
                client=cached_client,
                passages=passages,
                model=self.model,
                tokenizer=self.tokenizer,
                langfuse_client=FakeLangfuse("trace-rejected"),
            ))

        self.captured_answers.clear()
        with llm_client.track_requests(20) as usage:
            ord_lf = FakeLangfuse("trace-ord-int")
            ord_row = tracing.run_traced_ordinary_query(
                question_id="Q04",
                question=self.q04,
                category="multi_document",
                index=index,
                passages=passages,
                model=self.model,
                tokenizer=self.tokenizer,
                langfuse_client=ord_lf,
                top_k=3,
                usage=usage,
            )

            async def run_two_graph_queries():
                uncached_client = lightrag_client.create_client(
                    model=self.model,
                    extraction_output_tokens=6144,
                    keyword_output_tokens=512,
                    working_dir=self.graph_dir,
                    enable_llm_cache=False,
                )
                async with lightrag_client.open_client(uncached_client):
                    lf_1 = FakeLangfuse("trace-grp-1")
                    row_1 = await tracing.run_traced_graph_query(
                        question_id="Q04",
                        question=self.q04,
                        category="multi_document",
                        client=uncached_client,
                        passages=passages,
                        model=self.model,
                        tokenizer=self.tokenizer,
                        langfuse_client=lf_1,
                        top_k=3,
                        chunk_top_k=3,
                        usage=usage,
                    )
                    lf_2 = FakeLangfuse("trace-grp-2")
                    row_2 = await tracing.run_traced_graph_query(
                        question_id="Q04",
                        question=self.q04,
                        category="multi_document",
                        client=uncached_client,
                        passages=passages,
                        model=self.model,
                        tokenizer=self.tokenizer,
                        langfuse_client=lf_2,
                        top_k=3,
                        chunk_top_k=3,
                        usage=usage,
                    )
                    return lf_1, row_1, lf_2, row_2

            grp_lf_1, grp_row_1, grp_lf_2, grp_row_2 = asyncio.run(run_two_graph_queries())

        self.assertEqual(ord_row["status"], "ok")
        self.assertEqual((ord_row["llm_calls"], ord_row["retrieval_llm_calls"], ord_row["answering_llm_calls"]), (1, 0, 1))
        self.assertEqual(ord_row["total_tokens"], 145)
        self.assertTrue(ord_row["passages_passed_to_model"])

        for label, lf, row in (("run1", grp_lf_1, grp_row_1), ("run2_uncached", grp_lf_2, grp_row_2)):
            with self.subTest(graph_run=label):
                self.assertEqual(row["status"], "ok")
                self.assertEqual((row["llm_calls"], row["retrieval_llm_calls"], row["answering_llm_calls"]), (2, 1, 1))
                self.assertEqual(row["total_tokens"], 290)
                self.assertEqual(row["cost_credits"], 0.0)
                self.assertTrue(row["passages_passed_to_model"])
                by_name = {obs["name"]: obs for obs in lf.observations}
                self.assertEqual(
                    set(by_name),
                    {"graph_rag_query", "graph_retrieval", "retrieval_keyword_extraction", "answer_generation"},
                )
                self.assertEqual(by_name["retrieval_keyword_extraction"]["parent"], "graph_retrieval")
                self.assertEqual(by_name["retrieval_keyword_extraction"]["usage_details"]["total"], 145)
                self.assertEqual(by_name["answer_generation"]["usage_details"]["total"], 145)

        for _, prompt in self.captured_answers:
            for secret_eval in self.eval_answers:
                self.assertNotIn(secret_eval, prompt)


if __name__ == "__main__":
    unittest.main()
