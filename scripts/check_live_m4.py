"""Run a bounded live M4 development comparison for Ordinary RAG and GraphRAG.

Run from the repository with: .venv/bin/python -m scripts.check_live_m4
Requires persisted data/vector_index.faiss, data/passages.json, data/graph/,
local Ollama, and OPENROUTER_API_KEY. Uses data/development/questions.json only.
"""

import argparse
import asyncio
import json
import logging
from pathlib import Path
import statistics
import time
from typing import Any

from investigator import indexing, querying
from investigator.evidence_budget import EVIDENCE_TOKEN_LIMIT, load_evidence_tokenizer
from investigator.lightrag_client import create_client, open_client
from investigator.llm_client import RequestUsage, track_requests


DATA = Path(__file__).resolve().parents[1] / "data"
DEFAULT_MODEL = querying.DEFAULT_MODEL
DEFAULT_TOP_K = 5
DEFAULT_CHUNK_TOP_K = 5
DEFAULT_TOKEN_LIMIT = EVIDENCE_TOKEN_LIMIT
DEFAULT_MAX_CALLS = 16
DEFAULT_REQUESTS_PER_MINUTE = 10
logger = logging.getLogger(__name__)


def load_development_questions(
    path: Path,
    selected_ids: list[str] | None = None,
) -> list[dict[str, str]]:
    """Load development questions only (never held-out evaluation questions)."""
    if not path.is_file():
        raise FileNotFoundError(f"Development questions file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Development questions file must contain a nonempty list: {path}")

    questions: list[dict[str, str]] = []
    by_id: dict[str, dict[str, str]] = {}
    for item in raw:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("question_id"), str)
            or not item["question_id"].strip()
            or not isinstance(item.get("question"), str)
            or not item["question"].strip()
        ):
            raise ValueError(f"Invalid development question entry in {path}")
        record = {"question_id": item["question_id"].strip(), "question": item["question"].strip()}
        questions.append(record)
        by_id[record["question_id"]] = record

    if selected_ids is None:
        return questions

    filtered: list[dict[str, str]] = []
    for qid in selected_ids:
        if qid not in by_id:
            raise ValueError(f"Unknown development question ID: {qid}")
        filtered.append(by_id[qid])
    return filtered


def _summarize_mode_result(result: dict[str, Any], elapsed: float) -> dict[str, Any]:
    """Extract comparable metrics and inspectable provenance from a query result."""
    token_count = int(result["token_count"])
    token_limit = int(result["token_limit"])
    if token_count > token_limit:
        raise ValueError(f"Evidence token count ({token_count}) exceeded limit ({token_limit})")

    citations = result["citations"]
    summary: dict[str, Any] = {
        "status": "OK",
        "elapsed": round(elapsed, 2),
        "token_count": token_count,
        "token_limit": token_limit,
        "tokenizer_name": result["tokenizer_name"],
        "is_estimate": bool(result["is_estimate"]),
        "answer": result["answer"],
        "citation_ids": [c["passage_id"] for c in citations],
        "citation_urls": [c["source_url"] for c in citations],
    }
    if result.get("method") == "graph":
        relationships = result.get("graph_relationships") or []
        graph_passages = result.get("graph_passages") or []
        graph_passage_ids = {p["passage_id"] for p in graph_passages}
        for rel in relationships:
            if not rel.get("passage_ids") or not set(rel["passage_ids"]).issubset(graph_passage_ids):
                raise ValueError("Graph relationship references a passage missing from graph_passages")
        summary["graph_nodes_count"] = len(result.get("graph_nodes") or [])
        summary["graph_relationships_count"] = len(relationships)
        summary["graph_passages_count"] = len(graph_passages)
        summary["graph_relationships"] = [
            {
                "source": rel["source"],
                "target": rel["target"],
                "keywords": rel.get("keywords", ""),
                "passage_ids": rel["passage_ids"],
            }
            for rel in relationships
        ]
    return summary


async def run_verification(
    *,
    data_dir: Path,
    model: str,
    keyword_model: str,
    top_k: int,
    chunk_top_k: int,
    token_limit: int,
    selected_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Run Ordinary RAG and GraphRAG on the same development questions."""
    for filename in (indexing.PASSAGES_FILENAME, indexing.INDEX_FILENAME):
        if not (data_dir / filename).is_file():
            raise FileNotFoundError(f"Saved index artifact missing: {data_dir / filename}")

    questions = load_development_questions(data_dir / "development" / "questions.json", selected_ids)
    tokenizer = load_evidence_tokenizer()
    index, passages = indexing.build_or_load_index(data_dir / "documents", data_dir)
    graph_dir = data_dir / "graph"
    graph_passages = querying.validate_ready_graph(graph_dir, data_dir / indexing.PASSAGES_FILENAME)

    client = create_client(
        model=keyword_model,
        extraction_output_tokens=querying.DEFAULT_EXTRACTION_OUTPUT_TOKENS,
        keyword_output_tokens=querying.DEFAULT_KEYWORD_OUTPUT_TOKENS,
        working_dir=graph_dir,
    )

    records: list[dict[str, Any]] = []
    async with open_client(client):
        for item in questions:
            qid = item["question_id"]
            question = item["question"]
            print(f"\n--- {qid}: {question} ---")
            entry: dict[str, Any] = {"question_id": qid, "question": question}

            print("[Ordinary RAG]")
            ord_start = time.monotonic()
            try:
                ord_res = querying.query(
                    question,
                    index,
                    passages,
                    model,
                    top_k=top_k,
                    tokenizer=tokenizer,
                    token_limit=token_limit,
                )
                entry["ordinary"] = _summarize_mode_result(ord_res, time.monotonic() - ord_start)
            except Exception as exc:
                logger.error("Ordinary RAG failed for %s: %s", qid, exc)
                entry["ordinary"] = {
                    "status": "FAIL",
                    "error": str(exc),
                    "elapsed": round(time.monotonic() - ord_start, 2),
                }

            print("[GraphRAG]")
            grp_start = time.monotonic()
            try:
                grp_res = await querying.query_graph(
                    question,
                    client,
                    graph_passages,
                    model,
                    top_k=top_k,
                    chunk_top_k=chunk_top_k,
                    tokenizer=tokenizer,
                    token_limit=token_limit,
                )
                entry["graph"] = _summarize_mode_result(grp_res, time.monotonic() - grp_start)
            except Exception as exc:
                logger.error("GraphRAG failed for %s: %s", qid, exc)
                entry["graph"] = {
                    "status": "FAIL",
                    "error": str(exc),
                    "elapsed": round(time.monotonic() - grp_start, 2),
                }

            records.append(entry)

    all_ok = all(
        rec["ordinary"]["status"] == "OK" and rec["graph"]["status"] == "OK"
        for rec in records
    )
    return {
        "status": "PASS" if all_ok else "FAIL",
        "model": model,
        "keyword_model": keyword_model,
        "tokenizer_name": tokenizer.display_name(),
        "is_estimate": tokenizer.is_estimate,
        "top_k": top_k,
        "chunk_top_k": chunk_top_k,
        "token_limit": token_limit,
        "results": records,
    }


def _print_report(report: dict[str, Any] | None, usage: RequestUsage, elapsed: float, error: str | None) -> None:
    """Print detailed per-question comparison and OpenRouter usage analytics."""
    print("\n========================================================")
    print("=== M4 LIVE DEVELOPMENT VERIFICATION (P20.3) SUMMARY ===")
    print("========================================================")
    if report is None:
        print("Status: FAIL")
        print(f"Error: {error}")
    else:
        print(f"Status: {report['status']}")
        print(f"Answering model: {report['model']}")
        print(f"Graph keyword model: {report['keyword_model']}")
        print(f"Shared tokenizer: {report['tokenizer_name']} (estimate={report['is_estimate']})")
        print(
            f"Settings: top_k={report['top_k']} chunk_top_k={report['chunk_top_k']} "
            f"token_limit={report['token_limit']}"
        )

        for rec in report["results"]:
            print(f"\n[{rec['question_id']}] {rec['question']}")
            ord_r = rec["ordinary"]
            grp_r = rec["graph"]
            if ord_r["status"] == "OK":
                print(
                    f"  Ordinary RAG: OK | tokens={ord_r['token_count']}/{ord_r['token_limit']} "
                    f"| citations={ord_r['citation_ids']} | time={ord_r['elapsed']:.2f}s"
                )
                print(f"    Answer: {ord_r['answer']}")
            else:
                print(f"  Ordinary RAG: FAIL ({ord_r['elapsed']:.2f}s) | {ord_r['error']}")

            if grp_r["status"] == "OK":
                print(
                    f"  GraphRAG:     OK | tokens={grp_r['token_count']}/{grp_r['token_limit']} "
                    f"| nodes={grp_r['graph_nodes_count']} rels={grp_r['graph_relationships_count']} "
                    f"graph_passages={grp_r['graph_passages_count']} "
                    f"| citations={grp_r['citation_ids']} | time={grp_r['elapsed']:.2f}s"
                )
                print(f"    Answer: {grp_r['answer']}")
                for rel in grp_r["graph_relationships"][:5]:
                    kw = f" [{rel['keywords']}]" if rel["keywords"] else ""
                    print(f"    Rel: {rel['source']} --{kw}--> {rel['target']} (passages={rel['passage_ids']})")
            else:
                print(f"  GraphRAG:     FAIL ({grp_r['elapsed']:.2f}s) | {grp_r['error']}")

    print("\n=== OPENROUTER USAGE & ANALYTICS ===")
    print(f"OpenRouter calls: {usage.calls}/{usage.max_calls} (succeeded={usage.succeeded}, failed={usage.failed})")
    print(f"Reported input/output/total tokens: {usage.input_tokens}/{usage.output_tokens}/{usage.total_tokens}")
    print(f"Reported cost: {usage.cost:.8f} credits ({usage.cost_reports}/{usage.calls} calls reported cost)")
    if usage.finish_reasons:
        print("Finish reasons: " + ", ".join(f"{k}={v}" for k, v in sorted(usage.finish_reasons.items())))
    if usage.error_reasons:
        print("Errors: " + ", ".join(f"{k}={v}" for k, v in sorted(usage.error_reasons.items())))
    if usage.latencies:
        print(
            f"Call latency (s): min={min(usage.latencies):.2f} "
            f"median={statistics.median(usage.latencies):.2f} "
            f"avg={statistics.mean(usage.latencies):.2f} max={max(usage.latencies):.2f}"
        )
    if usage.provider_calls:
        print("Providers:")
        for provider, count in sorted(usage.provider_calls.items(), key=lambda item: (-item[1], item[0])):
            times = usage.provider_latencies.get(provider, [])
            avg_t = statistics.mean(times) if times else 0.0
            cost = usage.provider_costs.get(provider, 0.0)
            print(f"  - {provider}: calls={count} avg={avg_t:.2f}s cost={cost:.6f}")
    print(f"Total elapsed: {elapsed:.2f}s")
    print("========================================================")


def main(argv: list[str] | None = None) -> int:
    """Run the live M4 development-question comparison from the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="Offline tests: .venv/bin/python -m unittest discover -s tests -v",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Shared OpenRouter answering model ID")
    parser.add_argument(
        "--keyword-model", default=None,
        help="Optional OpenRouter model ID for LightRAG keyword extraction (defaults to --model)",
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Top-K retrieval items per mode")
    parser.add_argument("--chunk-top-k", type=int, default=DEFAULT_CHUNK_TOP_K, help="Top-K direct graph chunks")
    parser.add_argument("--token-limit", type=int, default=DEFAULT_TOKEN_LIMIT, help="Shared evidence token limit")
    parser.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS, help="Hard cap on OpenRouter calls")
    parser.add_argument(
        "--requests-per-minute", type=int, default=DEFAULT_REQUESTS_PER_MINUTE,
        help="Maximum OpenRouter request starts per minute",
    )
    parser.add_argument(
        "--questions", default=None,
        help="Optional comma-separated development question IDs (e.g. Q01,Q04); defaults to all development questions",
    )
    parser.add_argument(
        "--save-report", type=Path, default=None,
        help="Optional JSON file path to save the structured comparison report",
    )
    args = parser.parse_args(argv)

    if not args.model.strip():
        parser.error("--model must not be empty")
    if args.keyword_model is not None and not args.keyword_model.strip():
        parser.error("--keyword-model must not be empty")
    for flag, value in (
        ("--top-k", args.top_k),
        ("--chunk-top-k", args.chunk_top_k),
        ("--token-limit", args.token_limit),
        ("--max-calls", args.max_calls),
        ("--requests-per-minute", args.requests_per_minute),
    ):
        if value <= 0:
            parser.error(f"{flag} must be a positive integer")

    selected_ids: list[str] | None = None
    if args.questions is not None:
        selected_ids = [qid.strip() for qid in args.questions.split(",") if qid.strip()]
        if not selected_ids:
            parser.error("--questions must contain at least one question ID")

    keyword_model = args.keyword_model or args.model
    start = time.monotonic()
    report: dict[str, Any] | None = None
    error: str | None = None
    with track_requests(args.max_calls, requests_per_minute=args.requests_per_minute) as usage:
        try:
            report = asyncio.run(
                run_verification(
                    data_dir=DATA,
                    model=args.model,
                    keyword_model=keyword_model,
                    top_k=args.top_k,
                    chunk_top_k=args.chunk_top_k,
                    token_limit=args.token_limit,
                    selected_ids=selected_ids,
                )
            )
        except Exception as exc:
            logger.error("Live M4 verification failed: %s", exc)
            error = str(exc)

    elapsed = time.monotonic() - start
    _print_report(report, usage, elapsed, error)

    if args.save_report is not None and report is not None:
        args.save_report.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            **report,
            "usage": {
                "calls": usage.calls,
                "max_calls": usage.max_calls,
                "succeeded": usage.succeeded,
                "failed": usage.failed,
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "total_tokens": usage.total_tokens,
                "cost": usage.cost,
            },
            "elapsed": round(elapsed, 2),
        }
        args.save_report.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved report to: {args.save_report}")

    return 0 if report is not None and report["status"] == "PASS" else 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raise SystemExit(main())
