"""Verify Langfuse authentication and sync the 8-question evaluation dataset (P21.3).

Run from the repository with: .venv/bin/python -m scripts.sync_langfuse_dataset
Requires LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, and LANGFUSE_BASE_URL in the environment or .env.
Makes zero OpenRouter or Ollama calls.
"""

import argparse
import logging
from pathlib import Path
import time

from investigator.tracing import (
    DATA_DIR,
    DEFAULT_DATASET_NAME,
    build_evaluation_dataset_items,
    create_langfuse_client,
    load_langfuse_config,
    sync_evaluation_dataset,
)


logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    """Authenticate with Langfuse and upload the held-out 8-question evaluation dataset."""
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="Offline tests: .venv/bin/python -m unittest discover -s tests -v",
    )
    parser.add_argument(
        "--dataset-name", default=DEFAULT_DATASET_NAME,
        help="Target Langfuse dataset name",
    )
    parser.add_argument(
        "--questions-path", type=Path, default=DATA_DIR / "evaluation" / "questions.json",
        help="Held-out evaluation questions JSON path",
    )
    parser.add_argument(
        "--expected-answers-path", type=Path, default=DATA_DIR / "evaluation" / "expected_answers.json",
        help="Held-out expected answers JSON path",
    )
    args = parser.parse_args(argv)
    if not args.dataset_name.strip():
        parser.error("--dataset-name must not be empty")

    start = time.monotonic()
    client = None
    try:
        config = load_langfuse_config()
        items = build_evaluation_dataset_items(args.questions_path, args.expected_answers_path)
        client = create_langfuse_client(config)
        if not client.auth_check():
            raise RuntimeError("Langfuse authentication check failed; verify keys and LANGFUSE_BASE_URL")
        summary = sync_evaluation_dataset(client, items, dataset_name=args.dataset_name)
    except Exception as exc:
        logger.error("Langfuse dataset sync failed: %s", exc)
        print("\n=== LANGFUSE DATASET SYNC ===")
        print("Status: FAIL")
        print(f"Error: {exc}")
        print(f"Elapsed: {time.monotonic() - start:.2f}s")
        print("=============================")
        return 1
    finally:
        if client is not None:
            client.shutdown()

    print("\n=== LANGFUSE DATASET SYNC ===")
    print("Status: PASS")
    print(f"Base URL: {config.base_url}")
    print(f"Dataset: {summary['dataset_name']}")
    print(f"Items synced: {summary['item_count']}")
    print(f"Question IDs: {', '.join(summary['question_ids'])}")
    print(f"Elapsed: {time.monotonic() - start:.2f}s")
    print("=============================")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raise SystemExit(main())
