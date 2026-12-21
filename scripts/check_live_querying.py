"""Run one live Normandy development question through the Ordinary RAG pipeline.

Run from the repository: .venv/bin/python -m scripts.check_live_querying
Requires the existing saved index, local Ollama, and OPENROUTER_API_KEY.
"""

import json
import logging
import time
from pathlib import Path

from investigator import indexing, querying


DATA = Path(__file__).resolve().parents[1] / "data"
QUESTION_ID = "Q01"
MODEL = "nvidia/nemotron-3.5-super-vl:free"
logger = logging.getLogger(__name__)


def main() -> int:
    """Verify a real answer and display its resolved source evidence."""
    start = time.monotonic()
    try:
        for filename in (indexing.PASSAGES_FILENAME, indexing.INDEX_FILENAME):
            if not (DATA / filename).is_file():
                raise FileNotFoundError(f"Saved index artifact missing: {filename}. Run indexing first.")

        questions = json.loads((DATA / "development/questions.json").read_text(encoding="utf-8"))
        question = next((item["question"] for item in questions if item["question_id"] == QUESTION_ID), None)
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Development question {QUESTION_ID} is missing or empty")
        index, passages = indexing.build_or_load_index(DATA / "documents", DATA)

        print("Method: Ordinary RAG")
        print(f"Model: {MODEL}")
        print(f"Saved passages: {len(passages)}")
        print(f"Development question {QUESTION_ID}: {question}")

        result = querying.query(question, index, passages, MODEL)
        querying.display_result(result)

        if "collins" not in result["answer"].casefold():
            raise ValueError("Expected the answer to identify Collins as the commander")
        if not any(
            "collins" in citation["text"].casefold() and "vii corps" in citation["text"].casefold()
            for citation in result["citations"]
        ):
            raise ValueError("No validated citation connects Collins to VII Corps")

    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        logger.error("Live querying check failed: %s", exc)
        print("\nStatus: FAIL")
        print(f"Reason: {exc}")
        print(f"Elapsed: {time.monotonic() - start:.2f}s")
        return 1

    print("\nStatus: PASS")
    print(f"Elapsed: {time.monotonic() - start:.2f}s")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raise SystemExit(main())
