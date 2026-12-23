"""Run the measured M5 Ordinary RAG vs. GraphRAG comparison on the 8 evaluation questions.

Run from the repository root with:
    .venv/bin/python -m scripts.run_comparison

Reuses persisted data/vector_index.faiss, data/passages.json, and data/graph/ with
application-level LLM caching disabled (enable_llm_cache=False), traces every query
under the Langfuse evaluation dataset, displays answers and exact citations, records
indexing measurements separately, and saves raw results for P24 human scoring.
Never opens or reads data/evaluation/expected_answers.json.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

from investigator import indexing, querying, tracing, vector_index
from investigator.evidence_budget import EVIDENCE_TOKEN_LIMIT, load_evidence_tokenizer
from investigator.lightrag_client import GRAPH_DIR, create_client, open_client
from investigator.llm_client import RequestUsage, track_requests


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_OUTPUT_PATH = DATA_DIR / "evaluation" / "comparison_run.json"
DEFAULT_DATASET_NAME = tracing.DEFAULT_DATASET_NAME
DEFAULT_MODEL = querying.DEFAULT_MODEL
DEFAULT_TOP_K = 5
DEFAULT_CHUNK_TOP_K = 5
DEFAULT_TOKEN_LIMIT = EVIDENCE_TOKEN_LIMIT
DEFAULT_MAX_CALLS = 32
DEFAULT_REQUESTS_PER_MINUTE = 10
logger = logging.getLogger(__name__)


# Separately measured corpus indexing costs and durations (M5-09).
INDEXING_MEASUREMENTS: dict[str, dict[str, Any]] = {
    "ordinary": {
        "method": "Ordinary RAG",
        "documents": 12,
        "passages": 110,
        "elapsed_seconds": 7.11,
        "embedding_model": "Ollama embeddinggemma-2:270m (local, 768d)",
        "llm_model": None,
        "llm_calls_ok": 0,
        "llm_calls_failed": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cost_credits": 0.0,
        "reload_elapsed_seconds": 0.01,
        "notes": "Persisted FAISS IndexFlatIP (110 vectors) reused without recomputing embeddings.",
    },
    "graph": {
        "method": "GraphRAG",
        "documents": 12,
        "passages": 110,
        "elapsed_seconds": 1480.67,
        "embedding_model": "Ollama embeddinggemma-2:270m (local, 768d)",
        "llm_model": "deepseek/deepseek-v3.2",
        "llm_calls_ok": 292,
        "llm_calls_failed": 3,
        "input_tokens": 907925,
        "output_tokens": 259478,
        "total_tokens": 1167403,
        "cost_credits": 0.33930437,
        "reload_elapsed_seconds": 0.35,
        "notes": (
            "Two-wave LightRAG build (Wave 1: 1,148.39s, 191 ok / 3 HTTP 504; "
            "Wave 2: 332.28s, 101 ok / 0 failed); 1,435 entities, 1,889 relationships, "
            "110/110 referenced passages, 0 unresolved sources; reused with enable_llm_cache=False."
        ),
    },
}


def load_saved_ordinary_index(data_dir: Path) -> tuple[Any, list[dict[str, str]]]:
    """Load persisted Ordinary RAG FAISS index and passages without rebuilding."""
    index_path = data_dir / indexing.INDEX_FILENAME
    passages_path = data_dir / indexing.PASSAGES_FILENAME
    if not index_path.is_file():
        raise FileNotFoundError(f"Saved FAISS index not found: {index_path}")
    if not passages_path.is_file():
        raise FileNotFoundError(f"Saved passages file not found: {passages_path}")

    index = vector_index.load_index(index_path)
    passages = indexing.load_saved_passages(passages_path)
    if index.ntotal != len(passages):
        raise ValueError(
            f"Saved FAISS vector count ({index.ntotal}) does not match saved passages ({len(passages)})"
        )
    logger.info("Reused saved Ordinary RAG index: directory=%s passages=%d", data_dir, len(passages))
    return index, passages


def _format_optional(value: Any, *, precision: int | None = None, suffix: str = "") -> str:
    if value is None:
        return "N/A"
    if precision is not None:
        return f"{float(value):.{precision}f}{suffix}"
    return f"{value}{suffix}"


def _sort_comparison_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    method_order = {"ordinary": 0, "graph": 1}
    return sorted(
        rows,
        key=lambda row: (str(row.get("question_id", "")), method_order.get(str(row.get("method", "")), 9)),
    )


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def print_detailed_results(rows: list[dict[str, Any]]) -> None:
    """Display each answer, graph provenance (when applicable), and exact citations (M5-05)."""
    print("\n================ DETAILED ANSWERS AND CITATIONS ================")
    for row in rows:
        method_label = querying.METHOD_LABELS.get(str(row.get("method")), str(row.get("method")))
        print(
            f"\n--- {row.get('question_id')} [{row.get('category')}] | {method_label} | "
            f"status={str(row.get('status', 'unknown')).upper()} ---"
        )
        print(f"Question: {row.get('question')}")
        print(
            f"Trace ID: {_format_optional(row.get('trace_id'))} | "
            f"Elapsed: {_format_optional(row.get('elapsed_seconds'), precision=2, suffix='s')} | "
            f"Tokens: {_format_optional(row.get('total_tokens'))} | "
            f"Cost: {_format_optional(row.get('cost_credits'), precision=6)}"
        )

        if row.get("status") != "ok":
            print(f"Error: {row.get('error') or 'Unknown failure'}")
            continue

        print(
            f"Evidence tokens: {_format_optional(row.get('evidence_tokens'))}/"
            f"{_format_optional(row.get('evidence_token_limit'))} ({row.get('tokenizer_name')})"
        )
        print("Answer:")
        print(row.get("answer") or "")

        if row.get("method") == "graph":
            nodes = row.get("graph_nodes") or []
            relationships = row.get("graph_relationships") or []
            print(f"Graph evidence: {len(nodes)} nodes, {len(relationships)} relationships")
            for rel in relationships:
                label = f" [{rel['keywords']}]" if rel.get("keywords") else ""
                pids = ", ".join(rel.get("passage_ids") or [])
                print(f"  - {rel['source']} --{label}--> {rel['target']} (passages: {pids})")

        citations = row.get("citations") or []
        print("Supporting passages:")
        if not citations:
            print("  No supporting passages.")
        else:
            for citation in citations:
                print(f"  Passage ID: {citation['passage_id']}")
                print(f"  Source URL: {citation['source_url']}")
                print(f"  Quote: {citation['text']}")


def print_summary_tables(payload: dict[str, Any]) -> None:
    """Print the 16-row query table (including failures/N/A) and separate indexing table."""
    rows = payload["results"]
    print("\n================ QUERY MEASUREMENTS (16 RUNS) ================")
    header = (
        f"{'QID':<5} {'Category':<20} {'Method':<12} {'Status':<7} "
        f"{'Elapsed':>8} {'Calls':>5} {'InTok':>7} {'OutTok':>7} {'TotTok':>7} "
        f"{'Cost':>10} {'Cites':>5}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        method_label = querying.METHOD_LABELS.get(str(row.get("method")), str(row.get("method")))
        status_label = str(row.get("status", "unknown")).upper()
        print(
            f"{str(row.get('question_id', 'N/A')):<5} "
            f"{str(row.get('category', 'N/A')):<20} "
            f"{method_label:<12} "
            f"{status_label:<7} "
            f"{_format_optional(row.get('elapsed_seconds'), precision=2, suffix='s'):>8} "
            f"{_format_optional(row.get('llm_calls')):>5} "
            f"{_format_optional(row.get('input_tokens')):>7} "
            f"{_format_optional(row.get('output_tokens')):>7} "
            f"{_format_optional(row.get('total_tokens')):>7} "
            f"{_format_optional(row.get('cost_credits'), precision=6):>10} "
            f"{len(row.get('citations') or []):>5}"
        )

    print("\n================ INDEXING MEASUREMENTS (SEPARATE) ================")
    idx_header = (
        f"{'Method':<14} {'Docs':>4} {'Passages':>8} {'Elapsed':>10} "
        f"{'LLM Calls':>10} {'Total Tok':>11} {'Cost':>10} {'Reload':>8}"
    )
    print(idx_header)
    print("-" * len(idx_header))
    for entry in payload["indexing_measurements"].values():
        calls_str = f"{entry['llm_calls_ok']}/{entry['llm_calls_ok'] + entry['llm_calls_failed']}"
        print(
            f"{entry['method']:<14} "
            f"{entry['documents']:>4} "
            f"{entry['passages']:>8} "
            f"{entry['elapsed_seconds']:>9.2f}s "
            f"{calls_str:>10} "
            f"{entry['total_tokens']:>11} "
            f"{entry['cost_credits']:>10.6f} "
            f"{entry['reload_elapsed_seconds']:>7.2f}s"
        )

    summary = payload["openrouter_summary"]
    exps = payload["experiments"]
    print("\n================ COMPARISON RUN SUMMARY ================")
    print(f"Run tag: {payload['run_tag']}")
    print(f"Dataset: {payload['dataset_name']} ({payload['langfuse_base_url']})")
    print(f"Model: {payload['settings']['model']} (reasoning=false, cache=disabled, history=none)")
    print(f"Ordinary RAG Langfuse run: {exps['ordinary']['run_name']} ({exps['ordinary'].get('experiment_url') or 'N/A'})")
    print(f"GraphRAG Langfuse run:     {exps['graph']['run_name']} ({exps['graph'].get('experiment_url') or 'N/A'})")
    print(
        f"OpenRouter calls: {summary['calls']}/{payload['settings']['max_calls']} "
        f"(succeeded={summary['succeeded']}, failed={summary['failed']})"
    )
    print(
        f"OpenRouter tokens: input={summary['input_tokens']} output={summary['output_tokens']} "
        f"total={summary['total_tokens']} cost_credits={summary['cost_credits']:.8f}"
    )
    print(f"Results saved to: {payload['output_path']}")
    print("========================================================")


def run_comparison(
    *,
    dataset_name: str = DEFAULT_DATASET_NAME,
    run_tag: str | None = None,
    model: str = DEFAULT_MODEL,
    top_k: int = DEFAULT_TOP_K,
    chunk_top_k: int = DEFAULT_CHUNK_TOP_K,
    token_limit: int = DEFAULT_TOKEN_LIMIT,
    max_calls: int = DEFAULT_MAX_CALLS,
    requests_per_minute: int = DEFAULT_REQUESTS_PER_MINUTE,
    data_dir: Path = DATA_DIR,
    graph_dir: Path = GRAPH_DIR,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    langfuse_client: Any | None = None,
    langfuse_base_url: str | None = None,
) -> dict[str, Any]:
    """Execute Ordinary RAG and GraphRAG across the 8 Langfuse evaluation dataset items."""
    active_tag = run_tag or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    tokenizer = load_evidence_tokenizer()
    index, ordinary_passages = load_saved_ordinary_index(data_dir)
    passages_path = data_dir / indexing.PASSAGES_FILENAME
    graph_passages = querying.validate_ready_graph(graph_dir, passages_path)

    owns_client = langfuse_client is None
    if owns_client:
        cfg = tracing.load_langfuse_config()
        resolved_base_url = cfg.base_url
        active_langfuse = tracing.create_langfuse_client(cfg)
    else:
        resolved_base_url = langfuse_base_url or tracing.DEFAULT_BASE_URL
        active_langfuse = langfuse_client

    overall_start = time.monotonic()
    shared_metadata = {
        "model": model,
        "reasoning_enabled": False,
        "top_k": top_k,
        "chunk_top_k": chunk_top_k,
        "token_limit": token_limit,
        "tokenizer_name": tokenizer.display_name(),
        "conversation_history": False,
        "llm_cache_enabled": False,
        "run_tag": active_tag,
    }

    try:
        if not active_langfuse.auth_check():
            raise RuntimeError(
                "Langfuse authentication check failed; verify LANGFUSE_PUBLIC_KEY, "
                "LANGFUSE_SECRET_KEY, and LANGFUSE_BASE_URL"
            )

        with track_requests(
            max_calls=max_calls, requests_per_minute=requests_per_minute
        ) as usage:
            def _execute_ordinary(qid: str, question: str, category: str) -> dict[str, Any]:
                logger.info("Running Ordinary RAG comparison item: question_id=%s", qid)
                return tracing.run_traced_ordinary_query(
                    question_id=qid,
                    question=question,
                    category=category,
                    index=index,
                    passages=ordinary_passages,
                    model=model,
                    tokenizer=tokenizer,
                    langfuse_client=active_langfuse,
                    top_k=top_k,
                    token_limit=token_limit,
                    usage=usage,
                )

            ordinary_exp = tracing.run_langfuse_dataset_experiment(
                langfuse_client=active_langfuse,
                dataset_name=dataset_name,
                experiment_name="Ordinary RAG (M5)",
                run_name=f"m5-ordinary-{active_tag}",
                description=(
                    f"Measured Ordinary RAG run on {dataset_name} "
                    f"(model={model}, token_limit={token_limit}, cache=disabled)."
                ),
                execute_item=_execute_ordinary,
                metadata={**shared_metadata, "method": "ordinary"},
            )

            async def _execute_graph(qid: str, question: str, category: str) -> dict[str, Any]:
                logger.info("Running GraphRAG comparison item: question_id=%s", qid)
                client = create_client(
                    model=model,
                    extraction_output_tokens=querying.DEFAULT_EXTRACTION_OUTPUT_TOKENS,
                    keyword_output_tokens=querying.DEFAULT_KEYWORD_OUTPUT_TOKENS,
                    working_dir=graph_dir,
                    max_concurrency=1,
                    enable_llm_cache=False,
                )
                async with open_client(client):
                    return await tracing.run_traced_graph_query(
                        question_id=qid,
                        question=question,
                        category=category,
                        client=client,
                        passages=graph_passages,
                        model=model,
                        tokenizer=tokenizer,
                        langfuse_client=active_langfuse,
                        top_k=top_k,
                        chunk_top_k=chunk_top_k,
                        token_limit=token_limit,
                        usage=usage,
                    )

            graph_exp = tracing.run_langfuse_dataset_experiment(
                langfuse_client=active_langfuse,
                dataset_name=dataset_name,
                experiment_name="GraphRAG (M5)",
                run_name=f"m5-graph-{active_tag}",
                description=(
                    f"Measured GraphRAG run on {dataset_name} "
                    f"(model={model}, token_limit={token_limit}, cache=disabled)."
                ),
                execute_item=_execute_graph,
                metadata={**shared_metadata, "method": "graph"},
            )
    finally:
        if owns_client:
            active_langfuse.shutdown()

    combined_rows = _sort_comparison_rows(
        list(ordinary_exp["results"]) + list(graph_exp["results"])
    )
    payload: dict[str, Any] = {
        "run_tag": active_tag,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": dataset_name,
        "langfuse_base_url": resolved_base_url,
        "output_path": str(output_path),
        "elapsed_seconds": round(time.monotonic() - overall_start, 2),
        "settings": {
            **shared_metadata,
            "keyword_model": model,
            "is_estimate": tokenizer.is_estimate,
            "max_calls": max_calls,
            "requests_per_minute": requests_per_minute,
        },
        "experiments": {
            "ordinary": {
                "experiment_name": ordinary_exp["experiment_name"],
                "run_name": ordinary_exp["run_name"],
                "experiment_id": ordinary_exp.get("experiment_id"),
                "experiment_url": ordinary_exp.get("experiment_url"),
                "elapsed_seconds": ordinary_exp.get("elapsed_seconds"),
            },
            "graph": {
                "experiment_name": graph_exp["experiment_name"],
                "run_name": graph_exp["run_name"],
                "experiment_id": graph_exp.get("experiment_id"),
                "experiment_url": graph_exp.get("experiment_url"),
                "elapsed_seconds": graph_exp.get("elapsed_seconds"),
            },
        },
        "indexing_measurements": INDEXING_MEASUREMENTS,
        "openrouter_summary": _summarize_openrouter_usage(usage),
        "results": combined_rows,
    }
    _write_json_atomic(output_path, payload)
    logger.info(
        "Comparison run finished: rows=%d ok=%d failed=%d saved=%s elapsed=%.2fs",
        len(combined_rows),
        sum(1 for row in combined_rows if row.get("status") == "ok"),
        sum(1 for row in combined_rows if row.get("status") != "ok"),
        output_path,
        payload["elapsed_seconds"],
    )
    return payload


def _summarize_openrouter_usage(usage: RequestUsage) -> dict[str, Any]:
    return {
        "calls": usage.calls,
        "succeeded": usage.succeeded,
        "failed": usage.failed,
        "usage_reports": usage.usage_reports,
        "cost_reports": usage.cost_reports,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens,
        "cost_credits": round(usage.cost, 8),
        "provider_calls": dict(usage.provider_calls),
        "finish_reasons": dict(usage.finish_reasons),
        "error_reasons": dict(usage.error_reasons),
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the measured M5 comparison for Ordinary RAG and GraphRAG in Langfuse.",
        epilog="Offline tests: .venv/bin/python -m unittest tests.test_run_comparison -v",
    )
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME, help="Langfuse evaluation dataset name")
    parser.add_argument("--run-tag", default=None, help="Optional run tag suffix for Langfuse run names")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Shared OpenRouter model for both methods")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Top-K retrieval parameter")
    parser.add_argument("--chunk-top-k", type=int, default=DEFAULT_CHUNK_TOP_K, help="GraphRAG chunk_top_k parameter")
    parser.add_argument("--token-limit", type=int, default=DEFAULT_TOKEN_LIMIT, help="Shared evidence token limit")
    parser.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS, help="Maximum total OpenRouter requests")
    parser.add_argument(
        "--requests-per-minute",
        type=int,
        default=DEFAULT_REQUESTS_PER_MINUTE,
        help="OpenRouter request pacing limit",
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Directory containing saved FAISS index and passages")
    parser.add_argument("--graph-dir", type=Path, default=GRAPH_DIR, help="Directory containing saved LightRAG graph")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Path to write comparison results JSON")
    args = parser.parse_args(argv)

    for flag, value in (
        ("--top-k", args.top_k),
        ("--chunk-top-k", args.chunk_top_k),
        ("--token-limit", args.token_limit),
        ("--max-calls", args.max_calls),
        ("--requests-per-minute", args.requests_per_minute),
    ):
        if value <= 0:
            parser.error(f"{flag} must be a positive integer")
    if not args.model.strip():
        parser.error("--model must not be empty")
    if not args.dataset_name.strip():
        parser.error("--dataset-name must not be empty")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        payload = run_comparison(
            dataset_name=args.dataset_name,
            run_tag=args.run_tag,
            model=args.model,
            top_k=args.top_k,
            chunk_top_k=args.chunk_top_k,
            token_limit=args.token_limit,
            max_calls=args.max_calls,
            requests_per_minute=args.requests_per_minute,
            data_dir=args.data_dir,
            graph_dir=args.graph_dir,
            output_path=args.output,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        logger.error("Comparison run failed: %s", exc)
        print(f"Comparison run failed: {exc}")
        return 1

    print_detailed_results(payload["results"])
    print_summary_tables(payload)
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    raise SystemExit(main())
