"""Live OpenRouter integration test using one free-model request.

Requires OPENROUTER_API_KEY in the environment or local .env file.
Run with: .venv/bin/python -m integration_tests.test_llm_client -v
"""

import logging
import time
import unittest

from investigator.llm_client import generate


MODEL = "nvidia/nemotron-3.5-super-vl:free"
PROMPT = (
    "The operation code is BLUE.\n"
    "What is the operation code?\n"
    "Return only the code."
)
logger = logging.getLogger(__name__)


class LLMClientIntegrationTests(unittest.TestCase):
    def test_generates_expected_answer_with_free_model(self):
        start = time.monotonic()
        answer = generate(PROMPT, MODEL)
        elapsed = time.monotonic() - start

        logger.info("OpenRouter integration response: elapsed=%.2fs", elapsed)
        self.assertIsInstance(answer, str)
        self.assertEqual(answer.strip(), "BLUE")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    unittest.main()
