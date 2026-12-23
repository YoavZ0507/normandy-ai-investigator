"""Offline unit tests for shared Ordinary RAG / GraphRAG querying and interactive CLI."""

from contextlib import asynccontextmanager, redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, call, patch

from investigator import querying
from investigator.embeddings import EMBEDDING_DIMENSIONS, MODEL_NAME
from investigator.evidence_budget import BudgetedEvidence, EVIDENCE_TOKEN_LIMIT
from investigator.graph_indexing import GRAPH_METADATA_FILENAME, REQUIRED_GRAPH_FILES


def make_budgeted(
    passages,
    *,
    relationships=None,
    token_count=42,
    token_limit=EVIDENCE_TOKEN_LIMIT,
    tokenizer_name="test/tokenizer",
    is_estimate=False,
):
    return BudgetedEvidence(
        passages=passages,
        relationships=relationships or [],
        serialized_evidence='{"passages": []}',
        token_count=token_count,
        token_limit=token_limit,
        tokenizer_name=tokenizer_name,
        is_estimate=is_estimate,
    )


class ValidateReadyGraphTests(unittest.TestCase):
    def test_validates_ready_graph_and_rejects_invalid_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            passages_path = root / "passages.json"
            graph_dir = root / "graph"
            graph_dir.mkdir()
            passages = [{
                "passage_id": "doc_a_p001",
                "document_id": "doc_a",
                "title": "Report A",
                "source_url": "https://example.org/a",
                "retrieved_at": "2026-12-20",
                "text": "Collins commanded VII Corps.",
            }]
            passages_path.write_text(json.dumps({"passages": passages}), encoding="utf-8")
            grouped = {"doc_a": passages}
            passages_sha = hashlib.sha256(
                json.dumps(grouped, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()

            for filename in REQUIRED_GRAPH_FILES:
                (graph_dir / filename).write_text("ok", encoding="utf-8")
            valid_metadata = {
                "status": "ready",
                "config": {
                    "passages_sha256": passages_sha,
                    "embedding_model": MODEL_NAME,
                    "embedding_dimensions": EMBEDDING_DIMENSIONS,
                },
                "artifacts": list(REQUIRED_GRAPH_FILES),
            }
            meta_path = graph_dir / GRAPH_METADATA_FILENAME
            meta_path.write_text(json.dumps(valid_metadata), encoding="utf-8")

            with self.subTest(case="ready_graph_valid"):
                loaded = querying.validate_ready_graph(graph_dir, passages_path)
                self.assertEqual(loaded, passages)

            with self.subTest(case="not_ready_rejected"):
                meta_path.write_text(json.dumps({**valid_metadata, "status": "building"}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "not ready"):
                    querying.validate_ready_graph(graph_dir, passages_path)

            with self.subTest(case="mismatched_passages_hash_rejected"):
                bad_config = {**valid_metadata["config"], "passages_sha256": "wrong"}
                meta_path.write_text(json.dumps({**valid_metadata, "config": bad_config}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "does not match"):
                    querying.validate_ready_graph(graph_dir, passages_path)

            with self.subTest(case="missing_artifact_rejected"):
                meta_path.write_text(json.dumps(valid_metadata), encoding="utf-8")
                (graph_dir / REQUIRED_GRAPH_FILES[0]).unlink()
                with self.assertRaisesRegex(FileNotFoundError, "Missing or empty graph artifact"):
                    querying.validate_ready_graph(graph_dir, passages_path)

            with self.subTest(case="missing_metadata_rejected"):
                meta_path.unlink()
                with self.assertRaisesRegex(FileNotFoundError, "metadata not found"):
                    querying.validate_ready_graph(graph_dir, passages_path)


class QueryOrchestrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.question = "Who commanded VII Corps?"
        self.index = SimpleNamespace(ntotal=2)
        self.passages = [
            {
                "passage_id": "doc_001_p001",
                "document_id": "doc_001",
                "title": "Command Report",
                "text": "Collins commanded VII Corps.",
                "source_url": "https://example.org/command",
            },
            {
                "passage_id": "doc_002_p001",
                "document_id": "doc_002",
                "title": "Cherbourg Report",
                "text": "VII Corps captured Cherbourg.",
                "source_url": "https://example.org/cherbourg",
            },
        ]
        self.retrieved = [{**self.passages[0], "score": 0.9}]
        self.budgeted_ordinary = make_budgeted([self.passages[0]], token_count=38)
        self.model = "test/model"
        self.answer = {"answer": "Collins commanded VII Corps.", "citation_ids": ["doc_001_p001"]}
        self.citations = [self.passages[0]]
        self.tokenizer = SimpleNamespace(display_name=lambda: "test/tokenizer", is_estimate=False)

        self.retrieval = self.enterContext(patch.object(querying, "retrieve", return_value=self.retrieved))
        self.select_ordinary = self.enterContext(
            patch.object(querying, "select_ordinary_evidence", return_value=self.budgeted_ordinary)
        )
        self.answering = self.enterContext(patch.object(querying, "answer_question", return_value=self.answer))
        self.resolver = self.enterContext(patch.object(querying, "resolve_citations", return_value=self.citations))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def test_ordinary_query_orchestrates_budget_answering_citations_and_errors(self):
        result = querying.query(
            self.question, self.index, self.passages, self.model,
            top_k=2, tokenizer=self.tokenizer, token_limit=1500,
        )
        self.retrieval.assert_called_once_with(self.question, self.index, self.passages, top_k=2)
        self.select_ordinary.assert_called_once_with(self.retrieved, tokenizer=self.tokenizer, token_limit=1500)
        self.answering.assert_called_once_with(self.question, self.budgeted_ordinary, self.model)
        self.resolver.assert_called_once_with(self.answer["citation_ids"], self.budgeted_ordinary.passages)
        self.assertEqual(result, {
            "method": "ordinary",
            "answer": self.answer["answer"],
            "citations": self.citations,
            "token_count": 38,
            "token_limit": EVIDENCE_TOKEN_LIMIT,
            "tokenizer_name": "test/tokenizer",
            "is_estimate": False,
        })
        self.assertIn("Retrieving relevant passages...", self.output.getvalue())
        self.assertIn("Generating answer...", self.output.getvalue())

        with self.subTest(case="propagates_retrieval_error"):
            self.answering.reset_mock()
            self.resolver.reset_mock()
            self.retrieval.side_effect = RuntimeError("retrieval failed")
            with self.assertRaisesRegex(RuntimeError, "retrieval failed"):
                querying.query(self.question, self.index, self.passages, self.model)
            self.answering.assert_not_called()
            self.resolver.assert_not_called()

        with self.subTest(case="propagates_answering_and_citation_errors"):
            self.retrieval.side_effect = None
            self.answering.side_effect = ValueError("invalid JSON")
            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                querying.query(self.question, self.index, self.passages, self.model)
            self.resolver.assert_not_called()

            self.answering.side_effect = None
            self.resolver.side_effect = ValueError("citation was not retrieved")
            with self.assertRaisesRegex(ValueError, "citation was not retrieved"):
                querying.query(self.question, self.index, self.passages, self.model)

    async def test_graph_query_orchestrates_hybrid_retrieval_budget_and_provenance(self):
        client = object()
        retrieved_raw = {"entities": [], "relationships": [], "chunks": [], "references": [], "metadata": {}}
        rel = {
            "source": "J. Lawton Collins",
            "target": "VII Corps",
            "keywords": "COMMANDS",
            "description": "Collins commanded VII Corps.",
            "passage_ids": ["doc_001_p001"],
        }
        resolved = {
            "entities": [
                {"entity_name": "J. Lawton Collins", "entity_type": "person"},
                {"entity_name": "VII Corps", "entity_type": "military_unit"},
            ],
            "relationships": [rel],
            "chunks": [{"passage_id": "doc_001_p001"}],
            "passages": [self.passages[0]],
        }
        budgeted_graph = make_budgeted([self.passages[0]], relationships=[rel], token_count=75)

        with (
            patch.object(querying, "retrieve_graph", new=AsyncMock(return_value=retrieved_raw)) as mock_ret,
            patch.object(querying, "resolve_graph_evidence", new=AsyncMock(return_value=resolved)) as mock_res,
            patch.object(querying, "select_graph_evidence", return_value=budgeted_graph) as mock_sel,
        ):
            result = await querying.query_graph(
                self.question, client, self.passages, self.model,
                top_k=4, chunk_top_k=3, tokenizer=self.tokenizer, token_limit=1800,
            )

        mock_ret.assert_awaited_once_with(self.question, client, top_k=4, chunk_top_k=3)
        mock_res.assert_awaited_once_with(retrieved_raw, client, self.passages)
        mock_sel.assert_called_once_with(resolved, tokenizer=self.tokenizer, token_limit=1800)
        self.answering.assert_called_once_with(self.question, budgeted_graph, self.model)
        self.resolver.assert_called_once_with(self.answer["citation_ids"], budgeted_graph.passages)
        self.assertEqual(result["method"], "graph")
        self.assertEqual(result["token_count"], 75)
        self.assertEqual(result["graph_nodes"], [
            {"name": "J. Lawton Collins", "entity_type": "person"},
            {"name": "VII Corps", "entity_type": "military_unit"},
        ])
        self.assertEqual(result["graph_relationships"], [rel])
        self.assertEqual(result["graph_passages"], [self.passages[0]])
        self.assertIn("Retrieving graph entities, relationships, and passages...", self.output.getvalue())


class SelectMethodAndDisplayTests(unittest.TestCase):
    def test_select_method_handles_choices_retries_and_exit(self):
        cases = [
            (["1"], "ordinary"),
            (["ordinary"], "ordinary"),
            (["2"], "graph"),
            (["GraphRAG"], "graph"),
            (["bad", "2"], "graph"),
            (["exit"], None),
        ]
        for inputs, expected in cases:
            with self.subTest(inputs=inputs):
                with patch("builtins.input", side_effect=inputs), redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(querying.select_method(), expected)
                if inputs[0] == "bad":
                    self.assertIn("Invalid choice", out.getvalue())

        with self.subTest(case="eof"):
            with patch("builtins.input", side_effect=EOFError), redirect_stdout(io.StringIO()):
                self.assertIsNone(querying.select_method())

    def test_display_result_for_ordinary_and_graph_modes(self):
        with self.subTest(case="ordinary_with_citations_and_token_budget"):
            result = {
                "method": "ordinary",
                "answer": "Collins commanded VII Corps.",
                "token_count": 312,
                "token_limit": 2000,
                "tokenizer_name": "nvidia/nemotron (estimate)",
                "citations": [{
                    "passage_id": "doc_001_p001",
                    "text": 'The VII Corps advanced toward "Cherbourg".\nThe attack continued.',
                    "source_url": "https://example.org/command",
                }],
            }
            with redirect_stdout(io.StringIO()) as out:
                querying.display_result(result)
            displayed = out.getvalue()
            self.assertIn("Evidence tokens: 312/2000 (nvidia/nemotron (estimate))", displayed)
            self.assertIn(result["answer"], displayed)
            self.assertIn("Passage ID: doc_001_p001", displayed)
            self.assertIn("Source URL: https://example.org/command", displayed)
            self.assertNotIn("Graph evidence used:", displayed)

        with self.subTest(case="graph_with_relationships_and_supporting_passages"):
            result = {
                "method": "graph",
                "answer": "Collins commanded VII Corps.",
                "token_count": 410,
                "token_limit": 2000,
                "tokenizer_name": "nvidia/nemotron",
                "graph_nodes": [
                    {"name": "J. Lawton Collins", "entity_type": "person"},
                    {"name": "VII Corps", "entity_type": "military_unit"},
                ],
                "graph_relationships": [{
                    "source": "J. Lawton Collins",
                    "target": "VII Corps",
                    "keywords": "COMMANDS",
                    "description": "Collins commanded VII Corps in June 1944.",
                    "passage_ids": ["doc_001_p001"],
                }],
                "graph_passages": [{
                    "passage_id": "doc_001_p001",
                    "source_url": "https://example.org/command",
                    "text": "Collins commanded VII Corps.",
                }],
                "citations": [{
                    "passage_id": "doc_001_p001",
                    "source_url": "https://example.org/command",
                    "text": "Collins commanded VII Corps.",
                }],
            }
            with redirect_stdout(io.StringIO()) as out:
                querying.display_result(result)
            displayed = out.getvalue()
            self.assertIn("Evidence tokens: 410/2000 (nvidia/nemotron)", displayed)
            self.assertIn("Graph evidence used:", displayed)
            self.assertIn("Nodes: J. Lawton Collins (person), VII Corps (military_unit)", displayed)
            self.assertIn("J. Lawton Collins -- [COMMANDS]--> VII Corps: Collins commanded VII Corps in June 1944.", displayed)
            self.assertIn("Supporting passage IDs: doc_001_p001", displayed)
            self.assertIn("Graph supporting passages:", displayed)

        with self.subTest(case="graph_without_evidence"):
            result = {
                "method": "graph",
                "answer": "No supporting evidence found.",
                "token_count": 6,
                "token_limit": 2000,
                "tokenizer_name": "nvidia/nemotron",
                "graph_nodes": [],
                "graph_relationships": [],
                "graph_passages": [],
                "citations": [],
            }
            with redirect_stdout(io.StringIO()) as out:
                querying.display_result(result)
            displayed = out.getvalue()
            self.assertIn("Nodes: None.", displayed)
            self.assertIn("No graph relationships retrieved.", displayed)
            self.assertIn("No supporting passages.", displayed)


class MainCliTests(unittest.TestCase):
    def setUp(self):
        self.index = SimpleNamespace(ntotal=1)
        self.passages = [{"passage_id": "doc_001_p001", "text": "Evidence.", "source_url": "https://example.org/1"}]
        self.tokenizer = SimpleNamespace(display_name=lambda: "nvidia/nemotron", is_estimate=False)
        self.result = {
            "method": "ordinary",
            "answer": "Example answer",
            "citations": [],
            "token_count": 20,
            "token_limit": 2000,
            "tokenizer_name": "nvidia/nemotron",
            "is_estimate": False,
        }
        self.load_tok = self.enterContext(patch.object(querying, "load_evidence_tokenizer", return_value=self.tokenizer))
        self.load_index = self.enterContext(patch.object(
            querying, "build_or_load_index", return_value=(self.index, self.passages)
        ))
        self.validate_graph = self.enterContext(patch.object(
            querying, "validate_ready_graph", return_value=self.passages
        ))
        self.fake_client = object()
        self.create_client = self.enterContext(patch.object(
            querying, "create_client", return_value=self.fake_client
        ))

        @asynccontextmanager
        async def fake_open(client):
            yield client

        self.open_client = self.enterContext(patch.object(querying, "open_client", side_effect=fake_open))
        self.query = self.enterContext(patch.object(querying, "query", return_value=self.result))
        self.query_graph = self.enterContext(
            patch.object(querying, "query_graph", new=AsyncMock(return_value={**self.result, "method": "graph"}))
        )
        self.display = self.enterContext(patch.object(querying, "display_result"))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def test_ordinary_cli_session_via_argument_and_interactive_choice(self):
        with patch("builtins.input", side_effect=["  ", "First question?", "Second question?", "exit"]):
            status = querying.main(["--method", "ordinary", "--model", "test/model", "--top-k", "2"])

        self.assertEqual(status, 0)
        self.load_index.assert_called_once_with(
            documents_dir="data/documents", output_dir="data", chunk_size=250, overlap=40,
        )
        self.validate_graph.assert_not_called()
        self.assertEqual(self.query.call_args_list, [
            call("First question?", self.index, self.passages, "test/model", top_k=2, tokenizer=self.tokenizer, token_limit=2000),
            call("Second question?", self.index, self.passages, "test/model", top_k=2, tokenizer=self.tokenizer, token_limit=2000),
        ])
        out = self.output.getvalue()
        self.assertIn("Method: Ordinary RAG", out)
        self.assertIn("Model: test/model", out)
        self.assertIn("Tokenizer: nvidia/nemotron", out)
        self.assertIn("Please enter a question.", out)
        self.assertIn("Goodbye.", out)

        with self.subTest(case="interactive_choice_1_and_error_recovery"):
            self.query.reset_mock()
            self.query.side_effect = [ValueError("invalid citation"), self.result]
            with patch("builtins.input", side_effect=["1", "Bad?", "Good?", "quit"]):
                status = querying.main([])
            self.assertEqual(status, 0)
            self.assertEqual(self.query.call_count, 2)
            self.assertIn("Query failed: invalid citation", self.output.getvalue())

    def test_graph_cli_session_via_interactive_choice_and_argument(self):
        with patch("builtins.input", side_effect=["2", "First graph?", "Second graph?", "exit"]):
            status = querying.main([
                "--model", "test/answering", "--keyword-model", "test/keyword",
                "--graph-dir", "custom/graph", "--top-k", "4", "--chunk-top-k", "3", "--token-limit", "1500",
            ])

        self.assertEqual(status, 0)
        self.load_index.assert_not_called()
        self.validate_graph.assert_called_once_with("custom/graph", Path("data") / "passages.json")
        self.create_client.assert_called_once_with(
            model="test/keyword",
            extraction_output_tokens=querying.DEFAULT_EXTRACTION_OUTPUT_TOKENS,
            keyword_output_tokens=querying.DEFAULT_KEYWORD_OUTPUT_TOKENS,
            working_dir="custom/graph",
        )
        self.assertEqual(self.query_graph.await_count, 2)
        self.query_graph.assert_any_await(
            "First graph?", self.fake_client, self.passages, "test/answering",
            top_k=4, chunk_top_k=3, tokenizer=self.tokenizer, token_limit=1500,
        )
        out = self.output.getvalue()
        self.assertIn("Method: GraphRAG", out)
        self.assertIn("Model: test/answering", out)
        self.assertIn("Tokenizer: nvidia/nemotron", out)

        with self.subTest(case="graph_argument_error_recovery"):
            self.query_graph.reset_mock()
            self.query_graph.side_effect = [RuntimeError("keyword failure"), {**self.result, "method": "graph"}]
            with patch("builtins.input", side_effect=["Fail?", "Ok?", "exit"]):
                status = querying.main(["--method", "graph"])
            self.assertEqual(status, 0)
            self.assertEqual(self.query_graph.await_count, 2)
            self.assertIn("Query failed: keyword failure", self.output.getvalue())

    def test_cli_exit_init_errors_and_invalid_arguments(self):
        with self.subTest(case="exit_at_method_prompt"):
            with patch("builtins.input", return_value="exit"):
                status = querying.main([])
            self.assertEqual(status, 0)
            self.load_index.assert_not_called()
            self.validate_graph.assert_not_called()

        with self.subTest(case="graph_initialization_error"):
            self.validate_graph.side_effect = FileNotFoundError("Saved graph metadata not found")
            status = querying.main(["--method", "graph"])
            self.assertEqual(status, 1)
            self.assertIn("Could not initialize querying: Saved graph metadata not found", self.output.getvalue())

        with self.subTest(case="ordinary_initialization_error"):
            self.load_index.side_effect = FileNotFoundError("Index missing")
            status = querying.main(["--method", "ordinary"])
            self.assertEqual(status, 1)
            self.assertIn("Could not initialize querying: Index missing", self.output.getvalue())

        with self.subTest(case="invalid_cli_flags"):
            for argv in (
                ["--top-k", "0"],
                ["--chunk-top-k", "0"],
                ["--token-limit", "-1"],
                ["--model", "   "],
                ["--keyword-model", "  "],
            ):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                    querying.main(argv)
                self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
