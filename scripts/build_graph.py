"""Build, resume, or reload the full Normandy LightRAG knowledge graph.

Run from the repository with: .venv/bin/python -m scripts.build_graph
Requires data/passages.json, data/documents/, local Ollama, and OPENROUTER_API_KEY.
"""

import argparse
import asyncio
import logging
import time
from pathlib import Path

from lightrag.constants import GRAPH_FIELD_SEP

from investigator.graph_indexing import build_or_load_graph, load_passages
from investigator.lightrag_client import create_client, open_client
from investigator.llm_client import track_requests


DATA = Path(__file__).resolve().parents[1] / "data"
MODEL = "nvidia/nemotron-3.5-super-vl:free"
DEFAULT_EXTRACTION_OUTPUT_TOKENS = 2048
DEFAULT_KEYWORD_OUTPUT_TOKENS = 512
DEFAULT_MAX_CONCURRENCY = 10
DEFAULT_REQUESTS_PER_MINUTE = 10
DEFAULT_MAX_CALLS = 260
logger = logging.getLogger(__name__)


async def run_build(
    *,
    passages_path: Path,
    documents_dir: Path,
    working_dir: Path,
    model: str,
    extraction_output_tokens: int,
    keyword_output_tokens: int,
    max_concurrency: int,
) -> dict[str, str | int]:
    """Build or load the persisted graph and verify its nodes, edges, and provenance."""
    passages_by_document = load_passages(passages_path)
    logger.info(
        "Full graph build started: model=%s working_dir=%s documents=%d max_concurrency=%d",
        model, working_dir, len(passages_by_document), max_concurrency,
    )
    action, mapping = await build_or_load_graph(
        model=model,
        extraction_output_tokens=extraction_output_tokens,
        keyword_output_tokens=keyword_output_tokens,
        passages_path=passages_path,
        documents_dir=documents_dir,
        working_dir=working_dir,
        max_concurrency=max_concurrency,
    )

    async with open_client(
        create_client(
            model=model,
            extraction_output_tokens=extraction_output_tokens,
            keyword_output_tokens=keyword_output_tokens,
            working_dir=working_dir,
        )
    ) as client:
        graph = client.chunk_entity_relation_graph
        nodes = await graph.get_all_nodes()
        edges = await graph.get_all_edges()

    if not nodes or not edges:
        raise RuntimeError(
            f"Saved graph must contain extracted entities and relationships (entities={len(nodes)}, relationships={len(edges)})"
        )

    referenced: set[str] = set()
    unresolved: set[str] = set()
    for record in nodes + edges:
        for source_id in record.get("source_id", "").split(GRAPH_FIELD_SEP):
            if source_id in mapping:
                referenced.add(mapping[source_id])
            else:
                unresolved.add(source_id)
    if unresolved:
        raise RuntimeError(f"Unresolved graph sources: {', '.join(sorted(unresolved))}")

    summary: dict[str, str | int] = {
        "action": action,
        "documents": len(passages_by_document),
        "passages": len(mapping),
        "entities": len(nodes),
        "relationships": len(edges),
        "referenced_passages": len(referenced),
        "unresolved_sources": 0,
    }
    logger.info(
        "Full graph build verified: action=%s documents=%d passages=%d entities=%d relationships=%d referenced_passages=%d",
        action, summary["documents"], summary["passages"], summary["entities"],
        summary["relationships"], summary["referenced_passages"],
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    """Run the bounded full-corpus graph build from the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="Offline tests: .venv/bin/python -m unittest discover -s tests -v",
    )
    parser.add_argument("--model", default=MODEL, help="OpenRouter extraction model ID")
    parser.add_argument(
        "--passages-path", type=Path, default=DATA / "passages.json",
        help="Saved Ordinary RAG passages file",
    )
    parser.add_argument(
        "--documents-dir", type=Path, default=DATA / "documents",
        help="Fixed source JSON document directory",
    )
    parser.add_argument(
        "--working-dir", type=Path, default=DATA / "graph",
        help="Target LightRAG graph workspace directory",
    )
    parser.add_argument(
        "--extraction-output-tokens", type=int, default=DEFAULT_EXTRACTION_OUTPUT_TOKENS,
        help="Maximum output tokens per extraction request",
    )
    parser.add_argument(
        "--keyword-output-tokens", type=int, default=DEFAULT_KEYWORD_OUTPUT_TOKENS,
        help="Maximum output tokens per keyword request",
    )
    parser.add_argument(
        "--max-concurrency", type=int, default=DEFAULT_MAX_CONCURRENCY,
        help="Maximum concurrent LightRAG LLM and document tasks",
    )
    parser.add_argument(
        "--requests-per-minute", type=int, default=DEFAULT_REQUESTS_PER_MINUTE,
        help="Maximum OpenRouter request starts per minute",
    )
    parser.add_argument(
        "--max-calls", type=int, default=DEFAULT_MAX_CALLS,
        help="Maximum OpenRouter calls allowed in this invocation",
    )
    args = parser.parse_args(argv)

    if not args.model.strip():
        parser.error("--model must not be empty")
    for flag, value in (
        ("--extraction-output-tokens", args.extraction_output_tokens),
        ("--keyword-output-tokens", args.keyword_output_tokens),
        ("--max-concurrency", args.max_concurrency),
        ("--requests-per-minute", args.requests_per_minute),
        ("--max-calls", args.max_calls),
    ):
        if value <= 0:
            parser.error(f"{flag} must be a positive integer")

    start = time.monotonic()
    summary: dict[str, str | int] | None = None
    error: str | None = None
    with track_requests(args.max_calls, requests_per_minute=args.requests_per_minute) as usage:
        try:
            summary = asyncio.run(
                run_build(
                    passages_path=args.passages_path,
                    documents_dir=args.documents_dir,
                    working_dir=args.working_dir,
                    model=args.model,
                    extraction_output_tokens=args.extraction_output_tokens,
                    keyword_output_tokens=args.keyword_output_tokens,
                    max_concurrency=args.max_concurrency,
                )
            )
        except Exception as exc:
            logger.error("Full graph build failed: %s", exc)
            error = str(exc)

    print("\n=== GRAPH BUILD SUMMARY ===")
    print(f"Status: {'SUCCESS' if summary is not None else 'FAILED'}")
    print(f"Model: {args.model}")
    print(f"Working dir: {args.working_dir}")
    if summary is not None:
        print(f"Action: {str(summary['action']).upper()}")
        print(f"Documents: {summary['documents']}")
        print(f"Passages: {summary['passages']}")
        print(f"Entities: {summary['entities']}")
        print(f"Relationships: {summary['relationships']}")
        print(f"Referenced passages: {summary['referenced_passages']}/{summary['passages']}")
        print(f"Unresolved sources: {summary['unresolved_sources']}")
    else:
        print(f"Error: {error}")
    print(f"OpenRouter calls: {usage.calls}/{usage.max_calls}")
    print(f"Requests per minute limit: {args.requests_per_minute}")
    print(f"Max concurrency: {args.max_concurrency}")
    print(f"Reported input/output/total tokens: {usage.input_tokens}/{usage.output_tokens}/{usage.total_tokens}")
    print(f"Token usage reports: {usage.usage_reports}/{usage.calls}")
    print(f"Reported cost: {usage.cost:.8f} credits ({usage.cost_reports}/{usage.calls} calls reported cost)")
    print(f"Elapsed: {time.monotonic() - start:.2f}s")
    print("===========================")
    return 0 if summary is not None else 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raise SystemExit(main())
