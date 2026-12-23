"""Langfuse configuration and evaluation dataset synchronization for M5."""

from collections import Counter
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

from langfuse import Langfuse


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
DEFAULT_DATASET_NAME = "normandy-evaluation-8"
DEFAULT_BASE_URL = "https://cloud.langfuse.com"
EXPECTED_CATEGORIES = frozenset({"direct", "multi_document", "unclear_conflicting", "missing"})
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LangfuseConfig:
    """Validated Langfuse connection settings with redacted secret representation."""

    public_key: str = field(repr=False)
    secret_key: str = field(repr=False)
    base_url: str


def _read_dotenv(path: Path) -> dict[str, str]:
    """Read key=value pairs from a local .env file without mutating os.environ."""
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, raw_value = stripped.split("=", 1)
        cleaned_key = key.strip()
        cleaned_value = raw_value.strip()
        if len(cleaned_value) >= 2 and cleaned_value[0] == cleaned_value[-1] and cleaned_value[0] in ("'", '"'):
            cleaned_value = cleaned_value[1:-1]
        if cleaned_key:
            values[cleaned_key] = cleaned_value
    return values


def load_langfuse_config(env_path: str | Path = ENV_FILE) -> LangfuseConfig:
    """Load Langfuse credentials from environment variables or a local .env file."""
    dotenv_values = _read_dotenv(Path(env_path))

    def get_setting(name: str) -> str:
        return (os.environ.get(name) or dotenv_values.get(name) or "").strip()

    public_key = get_setting("LANGFUSE_PUBLIC_KEY")
    secret_key = get_setting("LANGFUSE_SECRET_KEY")
    base_url = get_setting("LANGFUSE_BASE_URL") or get_setting("LANGFUSE_HOST") or DEFAULT_BASE_URL

    if not public_key:
        raise ValueError("LANGFUSE_PUBLIC_KEY is required in the environment or .env")
    if not secret_key:
        raise ValueError("LANGFUSE_SECRET_KEY is required in the environment or .env")
    if not base_url.startswith(("https://", "http://")):
        raise ValueError("LANGFUSE_BASE_URL must start with https:// or http://")

    return LangfuseConfig(
        public_key=public_key,
        secret_key=secret_key,
        base_url=base_url.rstrip("/"),
    )


def create_langfuse_client(
    config: LangfuseConfig | None = None,
    *,
    env_path: str | Path = ENV_FILE,
) -> Langfuse:
    """Create a configured Langfuse client without logging secret credentials."""
    active = config if config is not None else load_langfuse_config(env_path=env_path)
    logger.info("Configuring Langfuse client: base_url=%s", active.base_url)
    return Langfuse(
        public_key=active.public_key,
        secret_key=active.secret_key,
        base_url=active.base_url,
    )


def build_evaluation_dataset_items(
    questions_path: str | Path = DATA_DIR / "evaluation" / "questions.json",
    expected_answers_path: str | Path = DATA_DIR / "evaluation" / "expected_answers.json",
) -> list[dict[str, Any]]:
    """Build validated Langfuse dataset items from the held-out evaluation files."""
    q_path = Path(questions_path)
    a_path = Path(expected_answers_path)
    if not q_path.is_file():
        raise FileNotFoundError(f"Evaluation questions file not found: {q_path}")
    if not a_path.is_file():
        raise FileNotFoundError(f"Expected answers file not found: {a_path}")

    questions = json.loads(q_path.read_text(encoding="utf-8"))
    answers = json.loads(a_path.read_text(encoding="utf-8"))
    if not isinstance(questions, list) or not isinstance(answers, list):
        raise ValueError("Evaluation questions and expected answers must be JSON lists")
    if len(questions) != 8 or len(answers) != 8:
        raise ValueError(
            f"Expected 8 evaluation questions and 8 expected answers (got {len(questions)} and {len(answers)})"
        )

    answers_by_id: dict[str, dict[str, Any]] = {}
    for entry in answers:
        if not isinstance(entry, dict):
            raise ValueError("Each expected answer entry must be a JSON object")
        qid = entry.get("question_id")
        expected_answer = entry.get("expected_answer")
        supporting_ids = entry.get("supporting_passage_ids")
        if (
            not isinstance(qid, str) or not qid.strip()
            or not isinstance(expected_answer, str) or not expected_answer.strip()
            or not isinstance(supporting_ids, list)
            or not all(isinstance(pid, str) and pid.strip() for pid in supporting_ids)
        ):
            raise ValueError(f"Invalid expected answer entry: {qid!r}")
        if qid in answers_by_id:
            raise ValueError(f"Duplicate expected answer question_id: {qid}")
        answers_by_id[qid] = {
            "expected_answer": expected_answer.strip(),
            "supporting_passage_ids": [pid.strip() for pid in supporting_ids],
        }

    items: list[dict[str, Any]] = []
    seen_qids: set[str] = set()
    categories: Counter[str] = Counter()
    for entry in questions:
        if not isinstance(entry, dict):
            raise ValueError("Each evaluation question entry must be a JSON object")
        qid = entry.get("question_id")
        question_text = entry.get("question")
        category = entry.get("category")
        if (
            not isinstance(qid, str) or not qid.strip()
            or not isinstance(question_text, str) or not question_text.strip()
            or not isinstance(category, str) or category not in EXPECTED_CATEGORIES
        ):
            raise ValueError(f"Invalid evaluation question entry: {qid!r}")
        if qid in seen_qids:
            raise ValueError(f"Duplicate evaluation question_id: {qid}")
        if qid not in answers_by_id:
            raise ValueError(f"Missing expected answer for question_id: {qid}")
        seen_qids.add(qid)
        categories[category] += 1

        items.append({
            "id": f"normandy-eval-{qid}",
            "question_id": qid,
            "input": {"question_id": qid, "question": question_text.strip()},
            "expected_output": answers_by_id[qid],
            "metadata": {"category": category, "question_id": qid},
        })

    if set(categories) != EXPECTED_CATEGORIES or any(count != 2 for count in categories.values()):
        raise ValueError(f"Expected 2 questions per evaluation category, got {dict(categories)}")

    logger.info("Built evaluation dataset items: count=%d categories=%s", len(items), dict(categories))
    return items


def sync_evaluation_dataset(
    client: Any,
    items: list[dict[str, Any]],
    *,
    dataset_name: str = DEFAULT_DATASET_NAME,
    description: str = "Held-out 8-question Normandy Campaign evaluation dataset for Ordinary RAG vs GraphRAG (M5).",
) -> dict[str, Any]:
    """Create or update the Langfuse evaluation dataset and upsert its items idempotently."""
    if not isinstance(dataset_name, str) or not dataset_name.strip():
        raise ValueError("dataset_name must not be empty")
    if not items:
        raise ValueError("items must not be empty")

    start = time.monotonic()
    logger.info("Syncing Langfuse dataset: name=%s items=%d", dataset_name, len(items))
    try:
        client.create_dataset(
            name=dataset_name,
            description=description,
            metadata={"project": "normandy-campaign-ex1", "item_count": len(items)},
        )
        for item in items:
            client.create_dataset_item(
                dataset_name=dataset_name,
                id=item["id"],
                input=item["input"],
                expected_output=item["expected_output"],
                metadata=item["metadata"],
            )
    finally:
        client.flush()

    elapsed = time.monotonic() - start
    logger.info("Synced Langfuse dataset: name=%s items=%d elapsed=%.2fs", dataset_name, len(items), elapsed)
    return {
        "dataset_name": dataset_name,
        "item_count": len(items),
        "question_ids": [item["question_id"] for item in items],
        "elapsed": round(elapsed, 2),
    }
