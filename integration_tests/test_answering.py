"""Live answering integration tests using three free-model requests.

Requires OPENROUTER_API_KEY in the environment or local .env file.
The passages are synthetic fixtures, independent of evaluation questions.
Run with: .venv/bin/python -m integration_tests.test_answering -v
"""

import logging
import time
import unittest

from investigator.answering import answer_question


MODEL = "nvidia/nemotron-3.5-super-vl:free"
logger = logging.getLogger(__name__)


class AnsweringIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.command_passage = {
            "passage_id": "synthetic_001_p001",
            "title": "Indigo Command Report",
            "text": "Task Group Indigo was commanded by Colonel Rowan.",
        }
        self.unrelated_passage = {
            "passage_id": "synthetic_002_p001",
            "title": "Amber Operations Report",
            "text": "Task Group Amber protected the harbor entrance.",
        }
        self.conflicting_passage = {
            "passage_id": "synthetic_003_p001",
            "title": "Second Indigo Command Report",
            "text": "Task Group Indigo was commanded by Colonel Morgan.",
        }

    def ask(self, question, passages):
        start = time.monotonic()
        result = answer_question(question, passages, MODEL)
        elapsed = time.monotonic() - start
        logger.info(
            "Answering integration: test=%s elapsed=%.2fs result=%s",
            self._testMethodName, elapsed, result,
        )
        return result

    def test_answers_supported_question_with_correct_citation(self):
        result = self.ask(
            "Who commanded Task Group Indigo?",
            [self.command_passage, self.unrelated_passage],
        )

        self.assertIn("rowan", result["answer"].lower())
        self.assertEqual(result["citation_ids"], [self.command_passage["passage_id"]])

    def test_explains_missing_information_without_citations(self):
        result = self.ask(
            "On what date was Task Group Indigo established?",
            [self.command_passage, self.unrelated_passage],
        )

        answer = result["answer"].lower()
        self.assertIn("date", answer)
        self.assertTrue(
            any(word in answer for word in ("not", "no ", "unknown", "missing", "unclear", "cannot", "insufficient")),
            f"Expected an explicit explanation of missing information: {answer}",
        )
        self.assertEqual(result["citation_ids"], [])

    def test_describes_conflicting_evidence_with_both_citations(self):
        result = self.ask(
            "Who commanded Task Group Indigo?",
            [self.command_passage, self.conflicting_passage],
        )

        answer = result["answer"].lower()
        self.assertIn("rowan", answer)
        self.assertIn("morgan", answer)
        self.assertTrue(
            any(word in answer for word in ("conflict", "contradict", "disagree", "inconsisten", "unclear", "cannot", "discrepanc", "differ")),
            f"Expected an explicit explanation of conflicting evidence: {answer}",
        )
        self.assertCountEqual(result["citation_ids"], [
            self.command_passage["passage_id"],
            self.conflicting_passage["passage_id"],
        ])


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    unittest.main()
