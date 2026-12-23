"""Exercise querying modules with a prepared FAISS index and mocked model APIs.

Run with: .venv/bin/python -m integration_tests.test_querying_modules -v
"""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from investigator import embeddings, llm_client, querying
from investigator.vector_index import build_index


class QueryingModulesIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.passages = [
            {
                "passage_id": "fixture_a_p001",
                "title": "Indigo Command Report",
                "text": "Task Group Indigo was commanded by Colonel Rowan.",
                "source_url": "https://example.org/indigo",
            },
            {
                "passage_id": "fixture_b_p001",
                "title": "Amber Operations Report",
                "text": "Task Group Amber protected the harbor entrance.",
                "source_url": "https://example.org/amber",
            },
        ]
        first_vector = [1.0, 0.0] + [0.0] * (embeddings.EMBEDDING_DIMENSIONS - 2)
        second_vector = [0.0, 1.0] + [0.0] * (embeddings.EMBEDDING_DIMENSIONS - 2)
        self.index = build_index([first_vector, second_vector])
        self.model = "test/model"
        self.enterContext(patch.dict(os.environ, {"OPENROUTER_API_KEY": "integration-test-key"}))
        self.ollama = self.enterContext(patch.object(embeddings, "urlopen"))
        self.openrouter = self.enterContext(patch.object(llm_client, "urlopen"))
        self.ollama.return_value = io.BytesIO(json.dumps({"embeddings": [first_vector]}).encode())
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def set_model_response(self, content):
        payload = {"choices": [{"message": {"content": content}}]}
        self.openrouter.return_value = io.BytesIO(json.dumps(payload).encode())

    def test_supported_answer_flows_through_all_querying_modules(self):
        question = "Who commanded Task Group Indigo?"
        answer = "Colonel Rowan commanded Task Group Indigo."
        self.set_model_response(json.dumps({"answer": answer, "citation_ids": ["fixture_a_p001"]}))

        result = querying.query(question, self.index, self.passages, self.model, top_k=1)
        querying.display_result(result)

        self.ollama.assert_called_once()
        embedding_request = json.loads(self.ollama.call_args.args[0].data)
        self.assertEqual(embedding_request["input"], [f"task: question answering | query: {question}"])
        self.openrouter.assert_called_once()
        request = json.loads(self.openrouter.call_args.args[0].data)
        self.assertEqual(request["model"], self.model)
        prompt = request["messages"][0]["content"]
        _, rest = prompt.split("\n\nQuestion:\n", 1)
        prompt_question, raw_evidence = rest.split("\n\nEvidence (JSON):\n", 1)
        evidence = {"question": prompt_question, **json.loads(raw_evidence)}
        self.assertEqual(evidence, {"question": question, "passages": [{
            "passage_id": "fixture_a_p001",
            "title": self.passages[0]["title"],
            "text": self.passages[0]["text"],
        }]})
        self.assertEqual(result["method"], "ordinary")
        self.assertEqual(result["answer"], answer)
        self.assertEqual(result["citations"], [{
            "passage_id": "fixture_a_p001",
            "text": self.passages[0]["text"],
            "source_url": self.passages[0]["source_url"],
        }])
        self.assertLessEqual(result["token_count"], 2000)
        self.assertIn("Evidence tokens:", self.output.getvalue())
        displayed = self.output.getvalue()
        self.assertIn(answer, displayed)
        self.assertIn(self.passages[0]["text"], displayed)
        self.assertIn(self.passages[0]["source_url"], displayed)
        self.assertNotIn(self.passages[1]["source_url"], displayed)

    def test_missing_information_returns_answer_without_evidence(self):
        answer = "The establishment date is not stated in the passage."
        self.set_model_response(json.dumps({"answer": answer, "citation_ids": []}))
        result = querying.query("When was Indigo established?", self.index, self.passages, self.model, top_k=1)
        querying.display_result(result)

        self.assertEqual(result["answer"], answer)
        self.assertEqual(result["citations"], [])
        self.assertLessEqual(result["token_count"], 2000)
        self.assertIn("No supporting passages.", self.output.getvalue())

    def test_rejects_model_citation_outside_retrieved_evidence(self):
        self.set_model_response(json.dumps({"answer": "Unsupported answer.", "citation_ids": ["fixture_b_p001"]}))

        with self.assertRaisesRegex(ValueError, "Cited passage ID was not retrieved"):
            querying.query("Who commanded Indigo?", self.index, self.passages, self.model, top_k=1)

    def test_rejects_malformed_model_response(self):
        self.set_model_response("not JSON")

        with self.assertRaisesRegex(ValueError, "not valid JSON"):
            querying.query("Who commanded Indigo?", self.index, self.passages, self.model, top_k=1)


if __name__ == "__main__":
    unittest.main()
