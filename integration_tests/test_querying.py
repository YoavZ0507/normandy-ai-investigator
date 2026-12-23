"""Exercise the complete CLI against a saved FAISS index with mocked model APIs.

Run with: .venv/bin/python -m integration_tests.test_querying -v
"""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from investigator import embeddings, llm_client, querying
from investigator.indexing import build_or_load_index


class QueryingIntegrationTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.documents_dir = directory / "documents"
        self.output_dir = directory / "index"
        self.documents_dir.mkdir()
        self.command_document = {
            "document_id": "synthetic_a",
            "title": "Indigo Command Report",
            "source_url": "https://example.org/indigo",
            "retrieved_at": "2026-12-20",
            "text": "Task Group Indigo was commanded by Colonel Rowan.",
        }
        self.unrelated_document = {
            "document_id": "synthetic_b",
            "title": "Amber Operations Report",
            "source_url": "https://example.org/amber",
            "retrieved_at": "2026-12-20",
            "text": "Task Group Amber protected the harbor entrance.",
        }
        for document in (self.command_document, self.unrelated_document):
            (self.documents_dir / f"{document['document_id']}.json").write_text(
                json.dumps(document), encoding="utf-8"
            )

        self.supported_question = "Who commanded Task Group Indigo?"
        self.missing_question = "When was Task Group Indigo established?"
        self.invalid_citation_question = "Identify the commander of Task Group Indigo."
        self.model = "test/model"
        self.supported_answer = "Colonel Rowan commanded Task Group Indigo."
        self.missing_answer = "The supplied passage does not state the establishment date."
        self.expected_passage_id = "synthetic_a_p001"
        self.embedding_requests = []
        self.answer_requests = []

        self.enterContext(patch.dict(os.environ, {"OPENROUTER_API_KEY": "integration-test-key"}))
        self.enterContext(patch.object(embeddings, "urlopen", side_effect=self.fake_ollama))
        self.enterContext(patch.object(llm_client, "urlopen", side_effect=self.fake_openrouter))
        build_or_load_index(self.documents_dir, self.output_dir)
        self.embedding_requests_after_build = len(self.embedding_requests)

    def fake_ollama(self, request, **kwargs):
        body = json.loads(request.data)
        self.embedding_requests.append(body)
        first = [1.0, 0.0] + [0.0] * (embeddings.EMBEDDING_DIMENSIONS - 2)
        second = [0.0, 1.0] + [0.0] * (embeddings.EMBEDDING_DIMENSIONS - 2)
        vectors = {
            f"title: {self.command_document['title']} | text: {self.command_document['text']}": first,
            f"title: {self.unrelated_document['title']} | text: {self.unrelated_document['text']}": second,
            f"task: question answering | query: {self.supported_question}": first,
            f"task: question answering | query: {self.missing_question}": first,
            f"task: question answering | query: {self.invalid_citation_question}": first,
        }
        response = {"embeddings": [vectors[item] for item in body["input"]]}
        return io.BytesIO(json.dumps(response).encode("utf-8"))

    def fake_openrouter(self, request, **kwargs):
        body = json.loads(request.data)
        prompt = body["messages"][0]["content"]
        _, rest = prompt.split("\n\nQuestion:\n", 1)
        question, raw_evidence = rest.split("\n\nEvidence (JSON):\n", 1)
        data = {"question": question, **json.loads(raw_evidence)}
        self.answer_requests.append((body["model"], data))
        responses = {
            self.supported_question: {"answer": self.supported_answer, "citation_ids": [self.expected_passage_id]},
            self.missing_question: {"answer": self.missing_answer, "citation_ids": []},
            self.invalid_citation_question: {"answer": "Unsupported answer.", "citation_ids": ["synthetic_b_p001"]},
        }
        content = json.dumps(responses[data["question"]])
        response = {"choices": [{"message": {"content": content}}]}
        return io.BytesIO(json.dumps(response).encode("utf-8"))

    def run_session(self, questions):
        with patch("builtins.input", side_effect=[*questions, "exit"]):
            with redirect_stdout(io.StringIO()) as output:
                status = querying.main([
                    "--method", "ordinary",
                    "--documents-dir", str(self.documents_dir),
                    "--output-dir", str(self.output_dir),
                    "--model", self.model,
                    "--top-k", "1",
                ])
        return status, output.getvalue()

    def test_answers_multiple_questions_with_exact_evidence_and_exits(self):
        status, output = self.run_session([self.supported_question, self.missing_question])

        self.assertEqual(status, 0)
        self.assertEqual(self.embedding_requests_after_build, 1)
        self.assertEqual(len(self.embedding_requests), 3)
        self.assertEqual(len(self.answer_requests), 2)
        for (model, data), question in zip(self.answer_requests, [self.supported_question, self.missing_question], strict=True):
            with self.subTest(question=question):
                self.assertEqual(model, self.model)
                self.assertEqual(data["question"], question)
                self.assertEqual(data["passages"], [{
                    "passage_id": self.expected_passage_id,
                    "title": self.command_document["title"],
                    "text": self.command_document["text"],
                }])
        self.assertIn("Method: Ordinary RAG", output)
        self.assertIn(f"Model: {self.model}", output)
        self.assertIn("Tokenizer:", output)
        self.assertEqual(output.count("Evidence tokens:"), 2)
        self.assertEqual(output.count("Retrieving relevant passages..."), 2)
        self.assertEqual(output.count("Generating answer..."), 2)
        self.assertIn(self.supported_answer, output)
        self.assertIn(self.command_document["text"], output)
        self.assertIn(f"Passage ID: {self.expected_passage_id}", output)
        self.assertIn(f"Source URL: {self.command_document['source_url']}", output)
        self.assertNotIn(self.unrelated_document["source_url"], output)
        self.assertIn(self.missing_answer, output)
        self.assertIn("No supporting passages.", output)
        self.assertIn("Goodbye.", output)

    def test_rejects_citation_outside_retrieval_and_continues_session(self):
        status, output = self.run_session([self.invalid_citation_question, self.supported_question])

        self.assertEqual(status, 0)
        self.assertEqual(len(self.answer_requests), 2)
        self.assertIn("Query failed: Cited passage ID was not retrieved", output)
        self.assertNotIn("Unsupported answer.", output)
        self.assertNotIn(self.unrelated_document["source_url"], output)
        self.assertIn(self.supported_answer, output)
        self.assertIn("Goodbye.", output)


if __name__ == "__main__":
    unittest.main()
