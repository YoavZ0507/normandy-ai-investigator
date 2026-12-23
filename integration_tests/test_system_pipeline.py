"""Test the Normandy document-to-CLI workflow with mocked model APIs.

Run with: .venv/bin/python -m integration_tests.test_system_pipeline -v
"""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from investigator import embeddings, indexing, llm_client, querying
from investigator.vector_index import load_index


DATA = Path(__file__).resolve().parents[1] / "data"

# The expected evidence was checked against the fixed Normandy collection.
CASES = {
    "Q01": {
        "retrieved_ids": ["doc_bd9131230a06_p002", "doc_5ed8eb60733e_p002"],
        "answer": "Major General J. Lawton Collins commanded the US VII Corps.",
        "citation_ids": ["doc_bd9131230a06_p002", "doc_5ed8eb60733e_p002"],
    },
    "Q04": {
        "retrieved_ids": ["doc_bd9131230a06_p003", "doc_5ed8eb60733e_p002"],
        "answer": "Major General Ira T. Wyche commanded the 79th Infantry Division, whose 314th Infantry Regiment assaulted Fort du Roule.",
        "citation_ids": ["doc_bd9131230a06_p003", "doc_5ed8eb60733e_p002"],
    },
    "Q07": {
        "retrieved_ids": ["doc_5f32f19a71db_p003", "doc_a93c234a396b_p001"],
        "answer": "One source says Caen fell into Allied hands, while the more specific account says only its northern half was captured. The sources do not establish capture of the entire city.",
        "citation_ids": ["doc_5f32f19a71db_p003", "doc_a93c234a396b_p001"],
    },
    "Q12": {
        "retrieved_ids": ["doc_bd9131230a06_p003", "doc_bd9131230a06_p002"],
        "answer": "The passages describe the naval bombardment but do not provide the number of shells fired.",
        "citation_ids": [],
    },
}


class NormandySystemIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.output_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.reference_passages = json.loads((DATA / "passages.json").read_text(encoding="utf-8"))["passages"]
        self.passages_by_id = {passage["passage_id"]: passage for passage in self.reference_passages}
        self.positions = {passage["passage_id"]: position for position, passage in enumerate(self.reference_passages)}
        questions = json.loads((DATA / "development/questions.json").read_text(encoding="utf-8"))
        self.questions = {item["question_id"]: item["question"] for item in questions}
        self.cases_by_question = {self.questions[question_id]: case for question_id, case in CASES.items()}
        self.embedding_requests = []
        self.answer_requests = []
        self.enterContext(patch.dict(os.environ, {"OPENROUTER_API_KEY": "integration-test-key"}))
        self.enterContext(patch.object(embeddings, "urlopen", side_effect=self.mock_ollama))
        self.enterContext(patch.object(llm_client, "urlopen", side_effect=self.mock_openrouter))

    def mock_ollama(self, request, **kwargs):
        body = json.loads(request.data)
        self.embedding_requests.append(body)
        inputs = body["input"]
        if inputs[0].startswith("title: "):
            expected = [f"title: {passage['title']} | text: {passage['text']}" for passage in self.reference_passages]
            self.assertEqual(inputs, expected)
            self.assertLessEqual(len(inputs), embeddings.EMBEDDING_DIMENSIONS)
            vectors = []
            for position in range(len(inputs)):
                vector = [0.0] * embeddings.EMBEDDING_DIMENSIONS
                vector[position] = 1.0
                vectors.append(vector)
        else:
            self.assertEqual(len(inputs), 1)
            question = inputs[0].removeprefix("task: question answering | query: ")
            case = self.cases_by_question[question]
            vector = [0.0] * embeddings.EMBEDDING_DIMENSIONS
            for rank, passage_id in enumerate(case["retrieved_ids"], start=1):
                vector[self.positions[passage_id]] = 1.0 / rank
            vectors = [vector]

        return io.BytesIO(json.dumps({"embeddings": vectors}).encode("utf-8"))

    def mock_openrouter(self, request, **kwargs):
        body = json.loads(request.data)
        prompt = body["messages"][0]["content"]
        _, rest = prompt.split("\n\nQuestion:\n", 1)
        question, raw_evidence = rest.split("\n\nEvidence (JSON):\n", 1)
        data = {"question": question, **json.loads(raw_evidence)}
        self.answer_requests.append((body["model"], data))
        case = self.cases_by_question[data["question"]]
        content = json.dumps({"answer": case["answer"], "citation_ids": case["citation_ids"]})
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8"))

    def test_indexes_real_documents_and_answers_all_development_questions(self):
        common_args = ["--documents-dir", str(DATA / "documents"), "--output-dir", str(self.output_dir)]
        with redirect_stdout(io.StringIO()) as indexing_output:
            self.assertEqual(indexing.main(common_args), 0)

        self.assertIn("Action: BUILT", indexing_output.getvalue())
        self.assertEqual(len(self.embedding_requests), 1)
        saved = json.loads((self.output_dir / "passages.json").read_text(encoding="utf-8"))["passages"]
        self.assertEqual(saved, self.reference_passages)
        self.assertEqual(len(saved), 110)
        self.assertEqual(len({passage["document_id"] for passage in saved}), 12)
        index = load_index(self.output_dir / "vector_index.faiss")
        self.assertEqual(index.ntotal, len(saved))
        self.assertEqual(index.d, embeddings.EMBEDDING_DIMENSIONS)

        questions = [self.questions[question_id] for question_id in CASES]
        with patch("builtins.input", side_effect=[*questions, "exit"]):
            with redirect_stdout(io.StringIO()) as querying_output:
                self.assertEqual(querying.main([*common_args, "--method", "ordinary", "--top-k", "2"]), 0)

        output = querying_output.getvalue()
        self.assertNotIn("Query failed", output)
        self.assertIn("Method: Ordinary RAG", output)
        self.assertIn(f"Model: {querying.DEFAULT_MODEL}", output)
        self.assertIn("Tokenizer:", output)
        self.assertEqual(output.count("Evidence tokens:"), len(questions))
        self.assertIn("Goodbye.", output)
        self.assertEqual(output.count("Generating answer..."), len(questions))
        self.assertEqual(len(self.embedding_requests), 1 + len(questions))
        self.assertEqual(len(self.answer_requests), len(questions))
        query_inputs = [request["input"] for request in self.embedding_requests[1:]]
        self.assertEqual(query_inputs, [[f"task: question answering | query: {question}"] for question in questions])

        saved_by_id = {passage["passage_id"]: passage for passage in saved}
        sessions = output.split("Retrieving relevant passages...")[1:]
        self.assertEqual(len(sessions), len(questions))
        for question_id, (model, prompt), displayed in zip(CASES, self.answer_requests, sessions, strict=True):
            with self.subTest(question_id=question_id):
                case = CASES[question_id]
                expected_evidence = [
                    {field: saved_by_id[passage_id][field] for field in ("passage_id", "title", "text")}
                    for passage_id in case["retrieved_ids"]
                ]
                self.assertEqual(model, querying.DEFAULT_MODEL)
                self.assertEqual(prompt, {"question": self.questions[question_id], "passages": expected_evidence})
                self.assertIn(case["answer"], displayed)
                self.assertEqual(displayed.count("Passage ID: "), len(case["citation_ids"]))
                for passage_id in case["citation_ids"]:
                    passage = saved_by_id[passage_id]
                    self.assertIn(f"Passage ID: {passage_id}", displayed)
                    self.assertIn(f"Source URL: {passage['source_url']}", displayed)
                    self.assertIn(passage["text"], displayed)
                if not case["citation_ids"]:
                    self.assertIn("No supporting passages.", displayed)


if __name__ == "__main__":
    unittest.main()
