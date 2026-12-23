"""Run the interactive Ordinary RAG and GraphRAG querying workflows."""

import argparse
import asyncio
import hashlib
import json
import logging
from pathlib import Path
import time
from typing import Any

import faiss
from lightrag import LightRAG

from investigator.answering import answer_question
from investigator.citations import resolve_citations
from investigator.embeddings import EMBEDDING_DIMENSIONS, MODEL_NAME
from investigator.evidence_budget import (
    EVIDENCE_TOKEN_LIMIT,
    EvidenceTokenizer,
    load_evidence_tokenizer,
    select_graph_evidence,
    select_ordinary_evidence,
)
from investigator.graph_indexing import (
    GRAPH_METADATA_FILENAME,
    REQUIRED_GRAPH_FILES,
    load_passages,
)
from investigator.graph_retrieval import resolve_graph_evidence, retrieve_graph
from investigator.indexing import PASSAGES_FILENAME, build_or_load_index, load_saved_passages
from investigator.lightrag_client import GRAPH_DIR, create_client, open_client
from investigator.retrieval import retrieve


DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"
DEFAULT_GRAPH_DIR = GRAPH_DIR
DEFAULT_EXTRACTION_OUTPUT_TOKENS = 6144
DEFAULT_KEYWORD_OUTPUT_TOKENS = 512
METHOD_LABELS = {
    "ordinary": "Ordinary RAG",
    "graph": "GraphRAG",
}
logger = logging.getLogger(__name__)


def validate_ready_graph(
    working_dir: str | Path = DEFAULT_GRAPH_DIR,
    passages_path: str | Path = Path("data") / PASSAGES_FILENAME,
) -> list[dict[str, str]]:
    """Verify a persisted GraphRAG workspace is ready and matches the saved passages."""
    passages = load_saved_passages(passages_path)
    grouped = load_passages(passages_path)
    expected_sha256 = hashlib.sha256(
        json.dumps(grouped, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    directory = Path(working_dir)
    metadata_path = directory / GRAPH_METADATA_FILENAME
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Saved graph metadata not found: {metadata_path}")

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f"Invalid graph metadata: {metadata_path}") from exc

    if not isinstance(metadata, dict) or metadata.get("status") != "ready":
        raise ValueError(f"Saved graph is not ready: {metadata_path}")

    config = metadata.get("config")
    if (
        not isinstance(config, dict)
        or config.get("passages_sha256") != expected_sha256
        or config.get("embedding_model") != MODEL_NAME
        or config.get("embedding_dimensions") != EMBEDDING_DIMENSIONS
    ):
        raise ValueError("Saved graph configuration does not match the current passages or embedding settings")

    artifacts = metadata.get("artifacts")
    if (
        not isinstance(artifacts, list)
        or any(not isinstance(name, str) or not name or Path(name).name != name for name in artifacts)
        or not set(REQUIRED_GRAPH_FILES).issubset(artifacts)
    ):
        raise ValueError("Invalid graph artifact list")

    for filename in artifacts:
        artifact = directory / filename
        if not artifact.is_file() or artifact.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty graph artifact: {artifact}")

    logger.info("Validated ready graph: directory=%s passages=%d", directory, len(passages))
    return passages


def query(
    question: str,
    index: faiss.IndexFlatIP,
    passages: list[dict[str, str]],
    model: str,
    top_k: int = 5,
    *,
    tokenizer: EvidenceTokenizer | None = None,
    token_limit: int = EVIDENCE_TOKEN_LIMIT,
) -> dict[str, Any]:
    """Retrieve ordinary RAG evidence under the shared budget and resolve citations."""
    start = time.monotonic()
    print("Retrieving relevant passages...")
    logger.info("Retrieval started: method=ordinary top_k=%d", top_k)
    retrieved = retrieve(question, index, passages, top_k=top_k)
    budgeted = select_ordinary_evidence(retrieved, tokenizer=tokenizer, token_limit=token_limit)

    print("Generating answer...")
    logger.info(
        "Answer generation started: method=ordinary model=%s passages=%d tokens=%d/%d",
        model, len(budgeted.passages), budgeted.token_count, budgeted.token_limit,
    )
    response = answer_question(question, budgeted, model)
    citations = resolve_citations(response["citation_ids"], budgeted.passages)

    logger.info(
        "Query completed: method=ordinary citations=%d tokens=%d/%d elapsed=%.2fs",
        len(citations), budgeted.token_count, budgeted.token_limit, time.monotonic() - start,
    )
    return {
        "method": "ordinary",
        "answer": response["answer"],
        "citations": citations,
        "token_count": budgeted.token_count,
        "token_limit": budgeted.token_limit,
        "tokenizer_name": budgeted.tokenizer_name,
        "is_estimate": budgeted.is_estimate,
    }


async def query_graph(
    question: str,
    client: LightRAG,
    passages: list[dict[str, str]],
    model: str,
    top_k: int = 5,
    chunk_top_k: int = 5,
    *,
    tokenizer: EvidenceTokenizer | None = None,
    token_limit: int = EVIDENCE_TOKEN_LIMIT,
) -> dict[str, Any]:
    """Retrieve GraphRAG evidence under the shared budget and resolve citations."""
    start = time.monotonic()
    print("Retrieving graph entities, relationships, and passages...")
    logger.info("Retrieval started: method=graph top_k=%d chunk_top_k=%d", top_k, chunk_top_k)
    retrieved = await retrieve_graph(question, client, top_k=top_k, chunk_top_k=chunk_top_k)
    resolved = await resolve_graph_evidence(retrieved, client, passages)
    budgeted = select_graph_evidence(resolved, tokenizer=tokenizer, token_limit=token_limit)

    print("Generating answer...")
    logger.info(
        "Answer generation started: method=graph model=%s relationships=%d passages=%d tokens=%d/%d",
        model, len(budgeted.relationships), len(budgeted.passages),
        budgeted.token_count, budgeted.token_limit,
    )
    response = answer_question(question, budgeted, model)
    citations = resolve_citations(response["citation_ids"], budgeted.passages)

    entities_by_name = {
        entity["entity_name"]: entity for entity in resolved.get("entities", [])
    }
    node_names: list[str] = []
    for relationship in budgeted.relationships:
        for name in (relationship["source"], relationship["target"]):
            if name not in node_names:
                node_names.append(name)
    if not node_names:
        for entity in resolved.get("entities", []):
            name = entity["entity_name"]
            if name not in node_names:
                node_names.append(name)
    graph_nodes = [
        {"name": name, "entity_type": str(entities_by_name.get(name, {}).get("entity_type", ""))}
        for name in node_names
    ]

    budgeted_by_id = {passage["passage_id"]: passage for passage in budgeted.passages}
    graph_passages: list[dict[str, Any]] = []
    seen_graph_pids: set[str] = set()
    for relationship in budgeted.relationships:
        for pid in relationship["passage_ids"]:
            if pid not in seen_graph_pids and pid in budgeted_by_id:
                seen_graph_pids.add(pid)
                graph_passages.append(budgeted_by_id[pid])

    logger.info(
        "Query completed: method=graph relationships=%d citations=%d tokens=%d/%d elapsed=%.2fs",
        len(budgeted.relationships), len(citations), budgeted.token_count,
        budgeted.token_limit, time.monotonic() - start,
    )
    return {
        "method": "graph",
        "answer": response["answer"],
        "citations": citations,
        "token_count": budgeted.token_count,
        "token_limit": budgeted.token_limit,
        "tokenizer_name": budgeted.tokenizer_name,
        "is_estimate": budgeted.is_estimate,
        "graph_nodes": graph_nodes,
        "graph_relationships": budgeted.relationships,
        "graph_passages": graph_passages,
    }


def select_method() -> str | None:
    """Interactively ask the user to choose Ordinary RAG, GraphRAG, or exit."""
    print("Select retrieval method:")
    print("1. Ordinary RAG")
    print("2. GraphRAG")
    while True:
        try:
            choice = input("Choice (1/2, or 'exit'): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None

        if choice in ("exit", "quit"):
            return None
        if choice in ("1", "ordinary", "ordinary rag"):
            return "ordinary"
        if choice in ("2", "graph", "graphrag"):
            return "graph"
        print("Invalid choice. Enter 1 for Ordinary RAG, 2 for GraphRAG, or 'exit'.")


def display_result(result: dict[str, Any]) -> None:
    """Display evidence token usage, the answer, graph provenance, and exact source citations."""
    if "token_count" in result and "tokenizer_name" in result:
        limit = result.get("token_limit", EVIDENCE_TOKEN_LIMIT)
        print(f"\nEvidence tokens: {result['token_count']}/{limit} ({result['tokenizer_name']})")

    print("\nAnswer:")
    print(result["answer"])

    if result.get("method") == "graph":
        print("\nGraph evidence used:")
        nodes = result.get("graph_nodes") or []
        if nodes:
            formatted_nodes = ", ".join(
                f"{node['name']} ({node['entity_type']})" if node.get("entity_type") else node["name"]
                for node in nodes
            )
            print(f"Nodes: {formatted_nodes}")
        else:
            print("Nodes: None.")

        relationships = result.get("graph_relationships") or []
        if relationships:
            print("Relationships:")
            for relationship in relationships:
                keywords = relationship.get("keywords", "")
                label = f" [{keywords}]" if keywords else ""
                description = relationship.get("description", "")
                print(
                    f"- {relationship['source']} --{label}--> {relationship['target']}: {description}"
                )
                print(f"  Supporting passage IDs: {', '.join(relationship['passage_ids'])}")
        else:
            print("Relationships: No graph relationships retrieved.")

        graph_passages = result.get("graph_passages") or []
        if graph_passages:
            print("\nGraph supporting passages:")
            for passage in graph_passages:
                print(f"\nPassage ID: {passage['passage_id']}")
                print(f"Source URL: {passage['source_url']}")
                print("Text:")
                print(passage["text"])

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


async def _run_graph_session(
    client: LightRAG,
    passages: list[dict[str, str]],
    args: argparse.Namespace,
    tokenizer: EvidenceTokenizer,
) -> None:
    """Open the saved graph workspace once and answer interactive GraphRAG questions."""
    async with open_client(client):
        print(f"Method: {METHOD_LABELS['graph']}")
        print(f"Model: {args.model}")
        print(f"Tokenizer: {tokenizer.display_name()}")
        logger.info(
            "Querying started: method=graph model=%s passages=%d tokenizer=%s",
            args.model, len(passages), tokenizer.display_name(),
        )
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
                result = await query_graph(
                    question,
                    client,
                    passages,
                    args.model,
                    top_k=args.top_k,
                    chunk_top_k=args.chunk_top_k,
                    tokenizer=tokenizer,
                    token_limit=args.token_limit,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                logger.error("Query failed: %s", exc)
                print(f"Query failed: {exc}")
                continue
            display_result(result)


def main(argv: list[str] | None = None) -> int:
    """Select a retrieval method, load its artifacts once, and answer questions until exit."""
    parser = argparse.ArgumentParser(
        description="Answer questions about the collection using Ordinary RAG or GraphRAG.",
        epilog="Offline tests: .venv/bin/python -m unittest discover -s tests -v",
    )
    parser.add_argument(
        "--method", choices=("ordinary", "graph"), default=None,
        help="Retrieval method ('ordinary' or 'graph'); prompts interactively if omitted",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenRouter answering model ID")
    parser.add_argument(
        "--keyword-model", default=None,
        help="Optional OpenRouter model ID for LightRAG keyword extraction (defaults to --model)",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of passages or graph items to retrieve")
    parser.add_argument("--chunk-top-k", type=int, default=5, help="Number of direct graph chunks to retrieve")
    parser.add_argument(
        "--token-limit", type=int, default=EVIDENCE_TOKEN_LIMIT,
        help="Maximum serialized evidence tokens sent to the answering model",
    )
    parser.add_argument("--documents-dir", default="data/documents", help="Source JSON document directory")
    parser.add_argument("--output-dir", default="data", help="Directory for the persisted index and passages")
    parser.add_argument("--graph-dir", default=str(DEFAULT_GRAPH_DIR), help="Persisted LightRAG graph directory")
    parser.add_argument("--chunk-size", type=int, default=250, help="Maximum words per passage")
    parser.add_argument("--overlap", type=int, default=40, help="Overlapping words per passage")
    args = parser.parse_args(argv)

    for flag, value in (
        ("--top-k", args.top_k),
        ("--chunk-top-k", args.chunk_top_k),
        ("--token-limit", args.token_limit),
    ):
        if value <= 0:
            parser.error(f"{flag} must be a positive integer")
    if not args.model.strip():
        parser.error("--model must not be empty")
    if args.keyword_model is not None and not args.keyword_model.strip():
        parser.error("--keyword-model must not be empty")

    method = args.method if args.method is not None else select_method()
    if method is None:
        logger.info("Querying session ended before method selection")
        print("Goodbye.")
        return 0

    try:
        tokenizer = load_evidence_tokenizer()
        if method == "ordinary":
            index, passages = build_or_load_index(
                documents_dir=args.documents_dir,
                output_dir=args.output_dir,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
            )
        else:
            passages_path = Path(args.output_dir) / PASSAGES_FILENAME
            passages = validate_ready_graph(args.graph_dir, passages_path)
            keyword_model = args.keyword_model or args.model
            client = create_client(
                model=keyword_model,
                extraction_output_tokens=DEFAULT_EXTRACTION_OUTPUT_TOKENS,
                keyword_output_tokens=DEFAULT_KEYWORD_OUTPUT_TOKENS,
                working_dir=args.graph_dir,
            )
    except (OSError, RuntimeError, ValueError) as exc:
        logger.error("Could not initialize querying: %s", exc)
        print(f"Could not initialize querying: {exc}")
        return 1

    if method == "graph":
        try:
            asyncio.run(_run_graph_session(client, passages, args, tokenizer))
        except (OSError, RuntimeError, ValueError) as exc:
            logger.error("Could not initialize querying: %s", exc)
            print(f"Could not initialize querying: {exc}")
            return 1
        logger.info("Querying session ended")
        print("Goodbye.")
        return 0

    print(f"Method: {METHOD_LABELS['ordinary']}")
    print(f"Model: {args.model}")
    print(f"Tokenizer: {tokenizer.display_name()}")
    logger.info(
        "Querying started: method=ordinary model=%s passages=%d tokenizer=%s",
        args.model, len(passages), tokenizer.display_name(),
    )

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
            result = query(
                question,
                index,
                passages,
                args.model,
                top_k=args.top_k,
                tokenizer=tokenizer,
                token_limit=args.token_limit,
            )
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
