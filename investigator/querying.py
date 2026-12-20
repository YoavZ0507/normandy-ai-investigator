"""Run the interactive Ordinary RAG querying workflow."""

import argparse
import logging
import time

import faiss

from investigator.answering import answer_question
from investigator.citations import resolve_citations
from investigator.indexing import build_or_load_index
from investigator.retrieval import retrieve


DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"
logger = logging.getLogger(__name__)


def query(
    question: str,
    index: faiss.IndexFlatIP,
    passages: list[dict[str, str]],
    model: str,
    top_k: int = 5,
) -> dict[str, str | list[dict[str, str | float]]]:
    """Retrieve evidence, generate an answer, and resolve its citations."""
    start = time.monotonic()
    print("Retrieving relevant passages...")
    logger.info("Retrieval started: top_k=%d", top_k)
    retrieved = retrieve(question, index, passages, top_k=top_k)

    print("Generating answer...")
    logger.info("Answer generation started: model=%s passages=%d", model, len(retrieved))
    response = answer_question(question, retrieved, model)
    citations = resolve_citations(response["citation_ids"], retrieved)

    logger.info("Query completed: citations=%d elapsed=%.2fs", len(citations), time.monotonic() - start)
    return {"answer": response["answer"], "citations": citations}


def display_result(result: dict[str, str | list[dict[str, str | float]]]) -> None:
    """Display the answer and exact saved source evidence."""
    print("\nAnswer:")
    print(result["answer"])
    print("\nSupporting passages:")

    citations = result["citations"]
    if not citations:
        print("No supporting passages.")
        return

    for citation in citations:
        print(f"\nPassage ID: {citation['passage_id']}")
        print(f"Source URL: {citation['source_url']}")
        print("Quote:")
        print(citation["text"])


def main(argv: list[str] | None = None) -> int:
    """Load the index once and answer questions until the user exits."""
    parser = argparse.ArgumentParser(
        description="Answer questions about the collection using Ordinary RAG.",
        epilog="Offline tests: .venv/bin/python -m unittest discover -s tests -v",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenRouter answering model ID")
    parser.add_argument("--top-k", type=int, default=5, help="Number of passages to retrieve")
    parser.add_argument("--documents-dir", default="data/documents", help="Source JSON document directory")
    parser.add_argument("--output-dir", default="data", help="Directory for the persisted index and passages")
    parser.add_argument("--chunk-size", type=int, default=250, help="Maximum words per passage")
    parser.add_argument("--overlap", type=int, default=40, help="Overlapping words per passage")
    args = parser.parse_args(argv)
    if args.top_k <= 0:
        parser.error("--top-k must be a positive integer")
    if not args.model.strip():
        parser.error("--model must not be empty")

    try:
        index, passages = build_or_load_index(
            documents_dir=args.documents_dir,
            output_dir=args.output_dir,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        logger.error("Could not initialize querying: %s", exc)
        print(f"Could not initialize querying: {exc}")
        return 1

    print("Method: Ordinary RAG")
    print(f"Model: {args.model}")
    logger.info("Querying started: method=ordinary_rag model=%s passages=%d", args.model, len(passages))

    while True:
        try:
            question = input("\nQuestion (or 'exit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if question.lower() in ("exit", "quit"):
            break
        if not question:
            print("Please enter a question.")
            continue

        try:
            result = query(question, index, passages, args.model, top_k=args.top_k)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.error("Query failed: %s", exc)
            print(f"Query failed: {exc}")
            continue
        display_result(result)

    logger.info("Querying session ended")
    print("Goodbye.")
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    raise SystemExit(main())
