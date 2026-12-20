"""Offline unit tests for querying orchestration and the interactive CLI."""

import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import call, patch

from investigator import querying


class QueryTests(unittest.TestCase):
    def setUp(self):
        self.question = "Who commanded VII Corps?"
        self.index = SimpleNamespace(ntotal=2)
        self.passages = [{
            "passage_id": "doc_001_p001",
            "text": "Collins commanded VII Corps.",
            "source_url": "https://example.org/command",
        }]
        self.retrieved = [{**self.passages[0], "score": 0.9}]
        self.model = "test/model"
        self.answer = {"answer": "Collins commanded VII Corps.", "citation_ids": ["doc_001_p001"]}
        self.citations = self.passages.copy()
        self.retrieval = self.enterContext(patch.object(querying, "retrieve", return_value=self.retrieved))
        self.answering = self.enterContext(patch.object(querying, "answer_question", return_value=self.answer))
        self.resolver = self.enterContext(patch.object(querying, "resolve_citations", return_value=self.citations))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def test_retrieves_with_requested_question_index_and_top_k(self):
        querying.query(self.question, self.index, self.passages, self.model, top_k=2)
        self.retrieval.assert_called_once_with(self.question, self.index, self.passages, top_k=2)

    def test_passes_only_retrieved_evidence_to_answering(self):
        querying.query(self.question, self.index, self.passages, self.model)
        self.answering.assert_called_once_with(self.question, self.retrieved, self.model)

    def test_resolves_model_citations_against_retrieved_evidence(self):
        querying.query(self.question, self.index, self.passages, self.model)
        self.resolver.assert_called_once_with(self.answer["citation_ids"], self.retrieved)

    def test_returns_answer_and_resolved_citations(self):
        result = querying.query(self.question, self.index, self.passages, self.model)
        self.assertEqual(result, {"answer": self.answer["answer"], "citations": self.citations})

    def test_reports_retrieval_and_answering_progress(self):
        querying.query(self.question, self.index, self.passages, self.model)
        output = self.output.getvalue()
        self.assertIn("Retrieving relevant passages...", output)
        self.assertIn("Generating answer...", output)

    def test_propagates_retrieval_error_without_answering(self):
        self.retrieval.side_effect = RuntimeError("retrieval failed")
        with self.assertRaisesRegex(RuntimeError, "retrieval failed"):
            querying.query(self.question, self.index, self.passages, self.model)
        self.answering.assert_not_called()
        self.resolver.assert_not_called()

    def test_propagates_answering_error_without_resolving_citations(self):
        self.answering.side_effect = ValueError("invalid JSON")
        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            querying.query(self.question, self.index, self.passages, self.model)
        self.resolver.assert_not_called()

    def test_propagates_invalid_citation_error(self):
        self.resolver.side_effect = ValueError("citation was not retrieved")
        with self.assertRaisesRegex(ValueError, "citation was not retrieved"):
            querying.query(self.question, self.index, self.passages, self.model)


class DisplayResultTests(unittest.TestCase):
    def test_displays_answer_exact_quote_id_and_url(self):
        result = {
            "answer": "Collins commanded VII Corps.",
            "citations": [{
                "passage_id": "doc_001_p001",
                "text": 'The VII Corps advanced toward "Cherbourg".\nThe attack continued.',
                "source_url": "https://example.org/command",
            }],
        }
        with redirect_stdout(io.StringIO()) as output:
            querying.display_result(result)

        displayed = output.getvalue()
        self.assertIn(result["answer"], displayed)
        self.assertIn(result["citations"][0]["text"], displayed)
        self.assertIn("Passage ID: doc_001_p001", displayed)
        self.assertIn("Source URL: https://example.org/command", displayed)

    def test_displays_answer_without_supporting_passages(self):
        result = {"answer": "The date is unavailable.", "citations": []}
        with redirect_stdout(io.StringIO()) as output:
            querying.display_result(result)

        self.assertIn("The date is unavailable.", output.getvalue())
        self.assertIn("No supporting passages.", output.getvalue())


class MainTests(unittest.TestCase):
    def setUp(self):
        self.index = SimpleNamespace(ntotal=1)
        self.passages = [{"passage_id": "doc_001_p001", "text": "Evidence."}]
        self.result = {"answer": "Example answer", "citations": []}
        self.load_index = self.enterContext(patch.object(
            querying, "build_or_load_index", return_value=(self.index, self.passages)
        ))
        self.query = self.enterContext(patch.object(querying, "query", return_value=self.result))
        self.display = self.enterContext(patch.object(querying, "display_result"))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def test_loads_index_once_and_handles_multiple_questions(self):
        with patch("builtins.input", side_effect=["First question?", "Second question?", "exit"]):
            status = querying.main(["--model", "test/model", "--top-k", "2"])

        self.assertEqual(status, 0)
        self.load_index.assert_called_once_with(
            documents_dir="data/documents", output_dir="data", chunk_size=250, overlap=40,
        )
        self.assertEqual(self.query.call_args_list, [
            call("First question?", self.index, self.passages, "test/model", top_k=2),
            call("Second question?", self.index, self.passages, "test/model", top_k=2),
        ])
        self.assertEqual(self.display.call_args_list, [call(self.result), call(self.result)])
        self.assertIn("Method: Ordinary RAG", self.output.getvalue())
        self.assertIn("Model: test/model", self.output.getvalue())

    def test_ignores_empty_questions(self):
        with patch("builtins.input", side_effect=["  ", "Question?", "exit"]):
            querying.main([])

        self.query.assert_called_once_with(
            "Question?", self.index, self.passages, querying.DEFAULT_MODEL, top_k=5,
        )
        self.assertIn("Please enter a question.", self.output.getvalue())

    def test_continues_after_query_error(self):
        self.query.side_effect = [ValueError("invalid citation"), self.result]
        with patch("builtins.input", side_effect=["First question?", "Second question?", "exit"]):
            status = querying.main([])

        self.assertEqual(status, 0)
        self.assertEqual(self.query.call_count, 2)
        self.display.assert_called_once_with(self.result)
        self.assertIn("Query failed: invalid citation", self.output.getvalue())

    def test_exits_without_querying(self):
        with patch("builtins.input", return_value="QUIT"):
            status = querying.main([])

        self.assertEqual(status, 0)
        self.query.assert_not_called()
        self.assertIn("Goodbye.", self.output.getvalue())

    def test_exits_on_end_of_input(self):
        with patch("builtins.input", side_effect=EOFError):
            status = querying.main([])

        self.assertEqual(status, 0)
        self.query.assert_not_called()

    def test_reports_index_initialization_error(self):
        self.load_index.side_effect = FileNotFoundError("Index missing")
        with patch("builtins.input") as user_input:
            status = querying.main([])

        self.assertEqual(status, 1)
        user_input.assert_not_called()
        self.query.assert_not_called()
        self.assertIn("Could not initialize querying: Index missing", self.output.getvalue())
