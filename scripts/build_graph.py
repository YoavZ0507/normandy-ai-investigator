"""Build, resume, or reload the full Normandy LightRAG knowledge graph with analytics.

Run from the repository with: .venv/bin/python -m scripts.build_graph
Requires data/passages.json, data/documents/, local Ollama, and OPENROUTER_API_KEY.
"""

import argparse
import asyncio
from collections import Counter
import logging
import statistics
import time
from pathlib import Path
from typing import Any

from lightrag.constants import GRAPH_FIELD_SEP

from investigator.graph_indexing import build_or_load_graph, load_passages
from investigator.graph_schema import ENTITY_TYPES, RELATIONSHIP_TYPES
from investigator.lightrag_client import create_client, open_client
from investigator.llm_client import RequestUsage, track_requests


DATA = Path(__file__).resolve().parents[1] / "data"
MODEL = "nvidia/nemotron-3.5-super-vl:free"
DEFAULT_EXTRACTION_OUTPUT_TOKENS = 2048
DEFAULT_KEYWORD_OUTPUT_TOKENS = 512
DEFAULT_MAX_CONCURRENCY = 10
DEFAULT_REQUESTS_PER_MINUTE = 10
DEFAULT_MAX_CALLS = 260
APPROVED_ENTITY_TYPES = frozenset(name.lower() for name in ENTITY_TYPES)
APPROVED_RELATIONSHIP_KEYWORDS = frozenset(name.lower() for name in RELATIONSHIP_TYPES)
logger = logging.getLogger(__name__)


def analyze_graph(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    mapping: dict[str, str],
) -> dict[str, Any]:
    """Compute schema compliance, coverage, and connectivity analytics for the built graph."""
    entity_types: Counter[str] = Counter()
    approved_entities = 0
    degrees: Counter[str] = Counter()
    referenced: set[str] = set()
    unresolved: set[str] = set()

    for node in nodes:
        node_id = str(node.get("id", ""))
        degrees.setdefault(node_id, 0)
        raw_type = str(node.get("entity_type", "unknown")).strip().lower() or "unknown"
        entity_types[raw_type.upper()] += 1
        if raw_type in APPROVED_ENTITY_TYPES:
            approved_entities += 1
        for source_id in str(node.get("source_id", "")).split(GRAPH_FIELD_SEP):
            if source_id in mapping:
                referenced.add(mapping[source_id])
            else:
                unresolved.add(source_id)

    relationship_keywords: Counter[str] = Counter()
    approved_relationships = 0
    for edge in edges:
        src = str(edge.get("source", ""))
        tgt = str(edge.get("target", ""))
        if src:
            degrees[src] += 1
        if tgt:
            degrees[tgt] += 1
        keywords = [
            kw.strip().lower()
            for kw in str(edge.get("keywords", "")).split(",")
            if kw.strip()
        ]
        if keywords and all(kw in APPROVED_RELATIONSHIP_KEYWORDS for kw in keywords):
            approved_relationships += 1
        for kw in keywords:
            relationship_keywords[kw.upper()] += 1
        for source_id in str(edge.get("source_id", "")).split(GRAPH_FIELD_SEP):
            if source_id in mapping:
                referenced.add(mapping[source_id])
            else:
                unresolved.add(source_id)

    isolated_entities = sum(1 for deg in degrees.values() if deg == 0)
    avg_degree = (2 * len(edges) / len(nodes)) if nodes else 0.0
    top_entities = [
        (name, deg)
        for name, deg in sorted(degrees.items(), key=lambda item: (-item[1], item[0]))[:10]
    ]
    all_passage_ids = set(mapping.values())
    unreferenced_passages = sorted(all_passage_ids - referenced)

    return {
        "approved_entities": approved_entities,
        "approved_relationships": approved_relationships,
        "entity_types": dict(entity_types.most_common()),
        "relationship_keywords": dict(relationship_keywords.most_common(12)),
        "isolated_entities": isolated_entities,
        "avg_degree": avg_degree,
        "top_entities": top_entities,
        "referenced_passages": len(referenced),
        "unreferenced_passages": unreferenced_passages,
        "unresolved_sources": sorted(unresolved),
    }


def _print_analytics(summary: dict[str, Any] | None, usage: RequestUsage) -> None:
    """Print run-level OpenRouter analytics and graph quality/connectivity analytics."""
    print("\n=== RUN ANALYTICS ===")
    print(f"Calls succeeded/failed: {usage.succeeded}/{usage.failed} (total reserved: {usage.calls})")
    if usage.finish_reasons:
        reasons = ", ".join(f"{k}={v}" for k, v in sorted(usage.finish_reasons.items()))
        print(f"Finish reasons: {reasons}")
    if usage.error_reasons:
        errors = ", ".join(f"{k}={v}" for k, v in sorted(usage.error_reasons.items()))
        print(f"Errors: {errors}")
    if usage.latencies:
        print(
            f"Call latency (s): min={min(usage.latencies):.2f} "
            f"median={statistics.median(usage.latencies):.2f} "
            f"avg={statistics.mean(usage.latencies):.2f} "
            f"max={max(usage.latencies):.2f}"
        )
    if usage.input_token_counts and usage.output_token_counts:
        print(
            f"Input tokens/call: avg={statistics.mean(usage.input_token_counts):.0f} "
            f"max={max(usage.input_token_counts)}"
        )
        print(
            f"Output tokens/call: avg={statistics.mean(usage.output_token_counts):.0f} "
            f"median={statistics.median(usage.output_token_counts):.0f} "
            f"max={max(usage.output_token_counts)}"
        )
    if usage.provider_calls:
        print("Providers:")
        for provider, count in sorted(usage.provider_calls.items(), key=lambda item: (-item[1], item[0])):
            times = usage.provider_latencies.get(provider, [])
            avg_t = statistics.mean(times) if times else 0.0
            max_t = max(times) if times else 0.0
            cost = usage.provider_costs.get(provider, 0.0)
            print(f"  - {provider}: calls={count} avg={avg_t:.2f}s max={max_t:.2f}s cost={cost:.6f}")

    if summary is not None and "analytics" in summary:
        analytics = summary["analytics"]
        entities = int(summary["entities"])
        relationships = int(summary["relationships"])
        ent_pct = (100.0 * analytics["approved_entities"] / entities) if entities else 0.0
        rel_pct = (100.0 * analytics["approved_relationships"] / relationships) if relationships else 0.0
        print("\n=== GRAPH ANALYTICS ===")
        print(f"Approved entity types: {analytics['approved_entities']}/{entities} ({ent_pct:.1f}%)")
        print(f"Approved relationship keywords: {analytics['approved_relationships']}/{relationships} ({rel_pct:.1f}%)")
        print(f"Average degree: {analytics['avg_degree']:.2f} | Isolated entities: {analytics['isolated_entities']}")
        if analytics["entity_types"]:
            dist = ", ".join(f"{k}={v}" for k, v in analytics["entity_types"].items())
            print(f"Entity type distribution: {dist}")
        if analytics["relationship_keywords"]:
            top_kw = ", ".join(f"{k}={v}" for k, v in analytics["relationship_keywords"].items())
            print(f"Top relationship keywords: {top_kw}")
        if analytics["top_entities"]:
            hubs = ", ".join(f"{name} ({deg})" for name, deg in analytics["top_entities"])
            print(f"Top connected entities: {hubs}")
        unreferenced = analytics["unreferenced_passages"]
        print(f"Unreferenced passages: {len(unreferenced)}")
        if unreferenced:
            preview = ", ".join(unreferenced[:10])
            suffix = " ..." if len(unreferenced) > 10 else ""
            print(f"  Sample unreferenced: {preview}{suffix}")


async def run_build(
    *,
    passages_path: Path,
    documents_dir: Path,
    working_dir: Path,
    model: str,
    extraction_output_tokens: int,
    keyword_output_tokens: int,
    max_concurrency: int,
) -> dict[str, Any]:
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

    analytics = analyze_graph(nodes, edges, mapping)
    if analytics["unresolved_sources"]:
        raise RuntimeError(f"Unresolved graph sources: {', '.join(analytics['unresolved_sources'])}")

    summary: dict[str, Any] = {
        "action": action,
        "documents": len(passages_by_document),
        "passages": len(mapping),
        "entities": len(nodes),
        "relationships": len(edges),
        "referenced_passages": analytics["referenced_passages"],
        "unresolved_sources": 0,
        "analytics": analytics,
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
    summary: dict[str, Any] | None = None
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
    _print_analytics(summary, usage)
    return 0 if summary is not None else 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raise SystemExit(main())
