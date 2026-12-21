"""Integration tests for ordinary retrieval against the saved Normandy index.

Requires local Ollama and the previously generated index artifacts.
Run with: .venv/bin/python -m integration_tests.test_retrieval -v
"""

import json
import logging
import math
import unittest
from pathlib import Path

from investigator.indexing import build_or_load_index, load_documents
from investigator.retrieval import retrieve


logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


class RetrievalIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for filename in ("passages.json", "vector_index.faiss"):
            if not (DATA / filename).is_file():
                raise FileNotFoundError(f"Build the Normandy index before testing: {filename}")

        cls.index, cls.passages = build_or_load_index(
            documents_dir=DATA / "documents", output_dir=DATA
        )
        cls.documents = {
            document["document_id"]: document
            for document in load_documents(DATA / "documents")
        }
        questions = json.loads((DATA / "development/questions.json").read_text(encoding="utf-8"))
        cls.question = next(question["question"] for question in questions if question["question_id"] == "Q01")
        cls.results = retrieve(cls.question, cls.index, cls.passages, top_k=5)
        logger.info("Development question: %s", cls.question)
        for rank, result in enumerate(cls.results, start=1):
            logger.info(
                "Rank %d: %s score=%.6f source=%s",
                rank, result["passage_id"], result["score"], result["source_url"],
            )

    def test_returns_five_ranked_passages(self):
        self.assertEqual(len(self.results), 5)
        scores = [result["score"] for result in self.results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(math.isfinite(score) and -1.000001 <= score <= 1.000001 for score in scores))

    def test_results_match_saved_passage_metadata(self):
        saved = {passage["passage_id"]: passage for passage in self.passages}
        for result in self.results:
            with self.subTest(passage_id=result["passage_id"]):
                self.assertIn(result["passage_id"], saved)
                for key, value in saved[result["passage_id"]].items():
                    self.assertEqual(result[key], value)

    def test_results_contain_exact_original_source_text(self):
        for result in self.results:
            with self.subTest(passage_id=result["passage_id"]):
                original = self.documents[result["document_id"]]
                self.assertIn(result["text"], original["text"])
                self.assertEqual(result["source_url"], original["source_url"])

    def test_top_five_contains_supporting_evidence(self):
        supporting = [
            result for result in self.results
            if "collins" in result["text"].lower()
            and "vii corps" in result["text"].lower()
        ]
        self.assertTrue(supporting, "No retrieved passage links Collins to VII Corps")
        logger.info("Supporting passage: %s", supporting[0]["passage_id"])


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    unittest.main()
