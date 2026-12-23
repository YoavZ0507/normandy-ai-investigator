"""Langfuse configuration, dataset sync, and traced comparison runners for M5."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
import inspect
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

from langfuse import Langfuse

from investigator.answering import answer_question
from investigator.citations import resolve_citations
from investigator.evidence_budget import (
    EVIDENCE_TOKEN_LIMIT,
    EvidenceTokenizer,
    select_graph_evidence,
    select_ordinary_evidence,
)
from investigator.graph_retrieval import resolve_graph_evidence, retrieve_graph
from investigator.llm_client import RequestUsage
from investigator.retrieval import retrieve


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


def _is_non_negative_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def _is_non_negative_number(value: Any) -> bool:
    return type(value) in (int, float) and value >= 0


def aggregate_call_usage(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate token counts and cost across one or more OpenRouter call records.

    Returns ``None`` for token or cost totals whenever no calls occurred or any
    call is missing that measurement so unavailable metrics are marked explicitly.
    """
    llm_calls = len(records)
    succeeded_calls = sum(1 for record in records if record.get("ok") is True)
    failed_calls = llm_calls - succeeded_calls
    usage_complete = bool(records) and all(
        _is_non_negative_int(record.get("input_tokens"))
        and _is_non_negative_int(record.get("output_tokens"))
        and _is_non_negative_int(record.get("total_tokens"))
        for record in records
    )
    cost_complete = bool(records) and all(
        _is_non_negative_number(record.get("cost")) for record in records
    )

    input_tokens = sum(int(record["input_tokens"]) for record in records) if usage_complete else None
    output_tokens = sum(int(record["output_tokens"]) for record in records) if usage_complete else None
    total_tokens = sum(int(record["total_tokens"]) for record in records) if usage_complete else None
    cost_credits = (
        round(sum(float(record["cost"]) for record in records), 8) if cost_complete else None
    )

    providers = sorted({
        str(record["provider"])
        for record in records
        if isinstance(record.get("provider"), str)
        and record["provider"].strip()
        and record["provider"] != "unknown"
    })
    models = list(dict.fromkeys(
        str(record["model"])
        for record in records
        if isinstance(record.get("model"), str) and record["model"].strip()
    ))

    return {
        "llm_calls": llm_calls,
        "succeeded_calls": succeeded_calls,
        "failed_calls": failed_calls,
        "usage_complete": usage_complete,
        "cost_complete": cost_complete,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "cost_credits": cost_credits,
        "providers": providers,
        "models": models,
    }


def _serialize_passed_passages(passages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Serialize the exact evidence passages passed to the answering model."""
    return [
        {
            "passage_id": str(passage["passage_id"]),
            "source_url": str(passage.get("source_url", "")),
            "title": str(passage.get("title", "")),
            "text": str(passage["text"]),
        }
        for passage in passages
    ]


def _extract_graph_display_evidence(
    resolved: dict[str, Any],
    budgeted_relationships: list[dict[str, Any]],
    budgeted_passages: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Build node and graph-supporting passage lists matching interactive GraphRAG output."""
    entities_by_name = {
        entity["entity_name"]: entity for entity in resolved.get("entities", [])
    }
    node_names: list[str] = []
    for relationship in budgeted_relationships:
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

    budgeted_by_id = {passage["passage_id"]: passage for passage in budgeted_passages}
    graph_passages: list[dict[str, Any]] = []
    seen_graph_pids: set[str] = set()
    for relationship in budgeted_relationships:
        for pid in relationship["passage_ids"]:
            if pid not in seen_graph_pids and pid in budgeted_by_id:
                seen_graph_pids.add(pid)
                graph_passages.append(budgeted_by_id[pid])
    return graph_nodes, graph_passages


def _build_generation_usage_and_cost(
    record: dict[str, Any],
) -> tuple[dict[str, int] | None, dict[str, float] | None]:
    """Convert one OpenRouter call record into Langfuse usage_details and cost_details."""
    usage_details: dict[str, int] | None = None
    if (
        _is_non_negative_int(record.get("input_tokens"))
        and _is_non_negative_int(record.get("output_tokens"))
        and _is_non_negative_int(record.get("total_tokens"))
    ):
        usage_details = {
            "input": int(record["input_tokens"]),
            "output": int(record["output_tokens"]),
            "total": int(record["total_tokens"]),
        }

    cost_details: dict[str, float] | None = None
    if _is_non_negative_number(record.get("cost")):
        cost_details = {"total": float(record["cost"])}
    return usage_details, cost_details


def _record_generation_observations(
    langfuse_client: Any,
    name: str,
    records: list[dict[str, Any]],
    *,
    input_payload: Any = None,
    output_payload: Any = None,
    fallback_model: str | None = None,
) -> None:
    """Record one Langfuse generation observation per captured LLM call."""
    if not records:
        return
    multiple = len(records) > 1
    for idx, record in enumerate(records, start=1):
        obs_name = f"{name}_{idx}" if multiple else name
        usage_details, cost_details = _build_generation_usage_and_cost(record)
        ok = record.get("ok") is True
        with langfuse_client.start_as_current_observation(
            name=obs_name,
            as_type="generation",
            model=record.get("model") or fallback_model,
            input=input_payload,
            output=output_payload if ok else None,
            usage_details=usage_details,
            cost_details=cost_details,
            level="DEFAULT" if ok else "ERROR",
            status_message=None if ok else str(record.get("error") or "LLM call failed"),
            metadata={
                "provider": record.get("provider"),
                "generation_id": record.get("generation_id"),
                "finish_reason": record.get("finish_reason"),
                "elapsed_seconds": round(float(record["elapsed"]), 3)
                if _is_non_negative_number(record.get("elapsed"))
                else None,
                "ok": ok,
                "prompt_chars": record.get("prompt_chars"),
                "response_chars": record.get("response_chars"),
            },
        ):
            pass


def run_traced_ordinary_query(
    *,
    question_id: str,
    question: str,
    category: str,
    index: Any,
    passages: list[dict[str, str]],
    model: str,
    tokenizer: EvidenceTokenizer,
    langfuse_client: Any,
    top_k: int = 5,
    token_limit: int = EVIDENCE_TOKEN_LIMIT,
    usage: RequestUsage | None = None,
) -> dict[str, Any]:
    """Run one Ordinary RAG query with full Langfuse tracing and measurement."""
    start = time.monotonic()
    start_record_idx = usage.record_count() if usage is not None else 0
    logged_up_to = start_record_idx
    passages_passed: list[dict[str, str]] = []
    evidence_tokens: int | None = None

    with langfuse_client.start_as_current_observation(
        name="ordinary_rag_query",
        as_type="span",
        input={"question_id": question_id, "question": question, "category": category},
        metadata={
            "method": "ordinary",
            "model": model,
            "top_k": top_k,
            "token_limit": token_limit,
            "tokenizer_name": tokenizer.display_name(),
            "conversation_history": False,
            "llm_cache_enabled": False,
        },
    ) as root_span:
        trace_id = getattr(root_span, "trace_id", None)
        try:
            with langfuse_client.start_as_current_observation(
                name="ordinary_retrieval",
                as_type="retriever",
                input={"question": question, "top_k": top_k, "token_limit": token_limit},
            ) as retrieval_span:
                try:
                    retrieved = retrieve(question, index, passages, top_k=top_k)
                    budgeted = select_ordinary_evidence(
                        retrieved, tokenizer=tokenizer, token_limit=token_limit
                    )
                except Exception as retrieval_exc:
                    retrieval_span.update(level="ERROR", status_message=str(retrieval_exc))
                    raise
                passages_passed = _serialize_passed_passages(budgeted.passages)
                evidence_tokens = budgeted.token_count
                retrieval_span.update(
                    output={
                        "passages_passed_to_model": passages_passed,
                        "retrieved_candidates": len(retrieved),
                        "selected_passages": len(passages_passed),
                        "evidence_tokens": budgeted.token_count,
                        "evidence_token_limit": budgeted.token_limit,
                        "tokenizer_name": budgeted.tokenizer_name,
                    }
                )

            answer_start_idx = usage.record_count() if usage is not None else 0
            response = answer_question(question, budgeted, model)
            citations = resolve_citations(response["citation_ids"], budgeted.passages)

            answer_records = usage.records_since(answer_start_idx) if usage is not None else []
            logged_up_to = usage.record_count() if usage is not None else 0
            answer_input = {
                "question": question,
                "passages_passed_to_model": passages_passed,
                "evidence_tokens": budgeted.token_count,
            }
            answer_output = {
                "answer": response["answer"],
                "citation_ids": response["citation_ids"],
                "resolved_citation_ids": [citation["passage_id"] for citation in citations],
            }
            if answer_records:
                _record_generation_observations(
                    langfuse_client,
                    "answer_generation",
                    answer_records,
                    input_payload=answer_input,
                    output_payload=answer_output,
                    fallback_model=model,
                )
            else:
                with langfuse_client.start_as_current_observation(
                    name="answer_generation",
                    as_type="generation",
                    model=model,
                    input=answer_input,
                    output=answer_output,
                ):
                    pass

            elapsed = round(time.monotonic() - start, 3)
            all_records = usage.records_since(start_record_idx) if usage is not None else []
            aggregated = aggregate_call_usage(all_records)
            root_span.update(
                output={
                    "status": "ok",
                    "answer": response["answer"],
                    "citations": citations,
                    "elapsed_seconds": elapsed,
                    "evidence_tokens": budgeted.token_count,
                    "usage": aggregated,
                }
            )
            logger.info(
                "Traced query completed: method=ordinary question_id=%s citations=%d "
                "tokens=%s cost=%s elapsed=%.2fs trace_id=%s",
                question_id, len(citations), aggregated["total_tokens"],
                aggregated["cost_credits"], elapsed, trace_id,
            )
            return {
                "question_id": question_id,
                "question": question,
                "category": category,
                "method": "ordinary",
                "status": "ok",
                "error": None,
                "trace_id": trace_id,
                "model": model,
                "answer": response["answer"],
                "citations": citations,
                "passages_passed_to_model": passages_passed,
                "evidence_tokens": budgeted.token_count,
                "evidence_token_limit": budgeted.token_limit,
                "tokenizer_name": budgeted.tokenizer_name,
                "elapsed_seconds": elapsed,
                "llm_calls": aggregated["llm_calls"],
                "retrieval_llm_calls": 0,
                "answering_llm_calls": len(answer_records),
                "input_tokens": aggregated["input_tokens"],
                "output_tokens": aggregated["output_tokens"],
                "total_tokens": aggregated["total_tokens"],
                "cost_credits": aggregated["cost_credits"],
                "usage_complete": aggregated["usage_complete"],
                "cost_complete": aggregated["cost_complete"],
                "providers": aggregated["providers"],
            }
        except Exception as exc:
            elapsed = round(time.monotonic() - start, 3)
            unlogged = usage.records_since(logged_up_to) if usage is not None else []
            if unlogged:
                _record_generation_observations(
                    langfuse_client,
                    "answer_generation",
                    unlogged,
                    input_payload={
                        "question": question,
                        "passages_passed_to_model": passages_passed,
                        "evidence_tokens": evidence_tokens,
                    },
                    fallback_model=model,
                )
            all_records = usage.records_since(start_record_idx) if usage is not None else []
            aggregated = aggregate_call_usage(all_records)
            root_span.update(
                level="ERROR",
                status_message=str(exc),
                output={
                    "status": "failed",
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "elapsed_seconds": elapsed,
                    "usage": aggregated,
                },
            )
            logger.error(
                "Traced query failed: method=ordinary question_id=%s error=%s elapsed=%.2fs trace_id=%s",
                question_id, exc, elapsed, trace_id,
            )
            return {
                "question_id": question_id,
                "question": question,
                "category": category,
                "method": "ordinary",
                "status": "failed",
                "error": str(exc),
                "trace_id": trace_id,
                "model": model,
                "answer": None,
                "citations": [],
                "passages_passed_to_model": passages_passed,
                "evidence_tokens": evidence_tokens,
                "evidence_token_limit": token_limit,
                "tokenizer_name": tokenizer.display_name(),
                "elapsed_seconds": elapsed,
                "llm_calls": aggregated["llm_calls"],
                "retrieval_llm_calls": 0,
                "answering_llm_calls": aggregated["llm_calls"],
                "input_tokens": aggregated["input_tokens"],
                "output_tokens": aggregated["output_tokens"],
                "total_tokens": aggregated["total_tokens"],
                "cost_credits": aggregated["cost_credits"],
                "usage_complete": aggregated["usage_complete"],
                "cost_complete": aggregated["cost_complete"],
                "providers": aggregated["providers"],
            }


async def run_traced_graph_query(
    *,
    question_id: str,
    question: str,
    category: str,
    client: Any,
    passages: list[dict[str, str]],
    model: str,
    tokenizer: EvidenceTokenizer,
    langfuse_client: Any,
    top_k: int = 5,
    chunk_top_k: int = 5,
    token_limit: int = EVIDENCE_TOKEN_LIMIT,
    usage: RequestUsage | None = None,
) -> dict[str, Any]:
    """Run one GraphRAG query with cache disabled, full Langfuse tracing, and measurement."""
    if getattr(client, "enable_llm_cache", True) is not False:
        raise ValueError(
            "GraphRAG measured runs require enable_llm_cache=False on the LightRAG client"
        )

    start = time.monotonic()
    start_record_idx = usage.record_count() if usage is not None else 0
    logged_up_to = start_record_idx
    retrieval_records: list[dict[str, Any]] = []
    passages_passed: list[dict[str, str]] = []
    graph_nodes: list[dict[str, str]] = []
    graph_relationships: list[dict[str, Any]] = []
    graph_passages: list[dict[str, Any]] = []
    evidence_tokens: int | None = None

    with langfuse_client.start_as_current_observation(
        name="graph_rag_query",
        as_type="span",
        input={"question_id": question_id, "question": question, "category": category},
        metadata={
            "method": "graph",
            "model": model,
            "top_k": top_k,
            "chunk_top_k": chunk_top_k,
            "token_limit": token_limit,
            "tokenizer_name": tokenizer.display_name(),
            "conversation_history": False,
            "llm_cache_enabled": False,
        },
    ) as root_span:
        trace_id = getattr(root_span, "trace_id", None)
        try:
            with langfuse_client.start_as_current_observation(
                name="graph_retrieval",
                as_type="retriever",
                input={
                    "question": question,
                    "top_k": top_k,
                    "chunk_top_k": chunk_top_k,
                    "token_limit": token_limit,
                },
            ) as retrieval_span:
                retrieval_start_idx = usage.record_count() if usage is not None else 0
                try:
                    retrieved = await retrieve_graph(
                        question, client, top_k=top_k, chunk_top_k=chunk_top_k
                    )
                    resolved = await resolve_graph_evidence(retrieved, client, passages)
                    budgeted = select_graph_evidence(
                        resolved, tokenizer=tokenizer, token_limit=token_limit
                    )
                except Exception as retrieval_exc:
                    retrieval_span.update(level="ERROR", status_message=str(retrieval_exc))
                    raise
                finally:
                    retrieval_records = (
                        usage.records_since(retrieval_start_idx) if usage is not None else []
                    )
                    logged_up_to = usage.record_count() if usage is not None else 0
                    if retrieval_records:
                        _record_generation_observations(
                            langfuse_client,
                            "retrieval_keyword_extraction",
                            retrieval_records,
                            input_payload={"question": question},
                            fallback_model=model,
                        )

                passages_passed = _serialize_passed_passages(budgeted.passages)
                evidence_tokens = budgeted.token_count
                graph_relationships = budgeted.relationships
                graph_nodes, graph_passages = _extract_graph_display_evidence(
                    resolved, budgeted.relationships, budgeted.passages
                )
                retrieval_span.update(
                    output={
                        "passages_passed_to_model": passages_passed,
                        "relationships_passed_to_model": graph_relationships,
                        "graph_nodes": graph_nodes,
                        "selected_passages": len(passages_passed),
                        "selected_relationships": len(graph_relationships),
                        "evidence_tokens": budgeted.token_count,
                        "evidence_token_limit": budgeted.token_limit,
                        "tokenizer_name": budgeted.tokenizer_name,
                        "retrieval_usage": aggregate_call_usage(retrieval_records),
                    }
                )

            answer_start_idx = usage.record_count() if usage is not None else 0
            response = answer_question(question, budgeted, model)
            citations = resolve_citations(response["citation_ids"], budgeted.passages)

            answer_records = usage.records_since(answer_start_idx) if usage is not None else []
            logged_up_to = usage.record_count() if usage is not None else 0
            answer_input = {
                "question": question,
                "passages_passed_to_model": passages_passed,
                "relationships_passed_to_model": graph_relationships,
                "evidence_tokens": budgeted.token_count,
            }
            answer_output = {
                "answer": response["answer"],
                "citation_ids": response["citation_ids"],
                "resolved_citation_ids": [citation["passage_id"] for citation in citations],
            }
            if answer_records:
                _record_generation_observations(
                    langfuse_client,
                    "answer_generation",
                    answer_records,
                    input_payload=answer_input,
                    output_payload=answer_output,
                    fallback_model=model,
                )
            else:
                with langfuse_client.start_as_current_observation(
                    name="answer_generation",
                    as_type="generation",
                    model=model,
                    input=answer_input,
                    output=answer_output,
                ):
                    pass

            elapsed = round(time.monotonic() - start, 3)
            all_records = usage.records_since(start_record_idx) if usage is not None else []
            aggregated = aggregate_call_usage(all_records)
            retrieval_usage = aggregate_call_usage(retrieval_records)
            answering_usage = aggregate_call_usage(answer_records)

            root_span.update(
                output={
                    "status": "ok",
                    "answer": response["answer"],
                    "citations": citations,
                    "graph_nodes": graph_nodes,
                    "graph_relationships": graph_relationships,
                    "elapsed_seconds": elapsed,
                    "evidence_tokens": budgeted.token_count,
                    "usage": aggregated,
                    "retrieval_usage": retrieval_usage,
                    "answering_usage": answering_usage,
                }
            )
            logger.info(
                "Traced query completed: method=graph question_id=%s relationships=%d "
                "citations=%d calls=%d tokens=%s cost=%s elapsed=%.2fs trace_id=%s",
                question_id, len(graph_relationships), len(citations),
                aggregated["llm_calls"], aggregated["total_tokens"],
                aggregated["cost_credits"], elapsed, trace_id,
            )
            return {
                "question_id": question_id,
                "question": question,
                "category": category,
                "method": "graph",
                "status": "ok",
                "error": None,
                "trace_id": trace_id,
                "model": model,
                "answer": response["answer"],
                "citations": citations,
                "passages_passed_to_model": passages_passed,
                "graph_nodes": graph_nodes,
                "graph_relationships": graph_relationships,
                "graph_passages": graph_passages,
                "evidence_tokens": budgeted.token_count,
                "evidence_token_limit": budgeted.token_limit,
                "tokenizer_name": budgeted.tokenizer_name,
                "elapsed_seconds": elapsed,
                "llm_calls": aggregated["llm_calls"],
                "retrieval_llm_calls": len(retrieval_records),
                "answering_llm_calls": len(answer_records),
                "input_tokens": aggregated["input_tokens"],
                "output_tokens": aggregated["output_tokens"],
                "total_tokens": aggregated["total_tokens"],
                "cost_credits": aggregated["cost_credits"],
                "usage_complete": aggregated["usage_complete"],
                "cost_complete": aggregated["cost_complete"],
                "providers": aggregated["providers"],
                "retrieval_usage": retrieval_usage,
                "answering_usage": answering_usage,
            }
        except Exception as exc:
            elapsed = round(time.monotonic() - start, 3)
            unlogged = usage.records_since(logged_up_to) if usage is not None else []
            if unlogged:
                _record_generation_observations(
                    langfuse_client,
                    "answer_generation",
                    unlogged,
                    input_payload={
                        "question": question,
                        "passages_passed_to_model": passages_passed,
                        "relationships_passed_to_model": graph_relationships,
                        "evidence_tokens": evidence_tokens,
                    },
                    fallback_model=model,
                )
            all_records = usage.records_since(start_record_idx) if usage is not None else []
            aggregated = aggregate_call_usage(all_records)
            root_span.update(
                level="ERROR",
                status_message=str(exc),
                output={
                    "status": "failed",
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "elapsed_seconds": elapsed,
                    "usage": aggregated,
                },
            )
            logger.error(
                "Traced query failed: method=graph question_id=%s error=%s elapsed=%.2fs trace_id=%s",
                question_id, exc, elapsed, trace_id,
            )
            return {
                "question_id": question_id,
                "question": question,
                "category": category,
                "method": "graph",
                "status": "failed",
                "error": str(exc),
                "trace_id": trace_id,
                "model": model,
                "answer": None,
                "citations": [],
                "passages_passed_to_model": passages_passed,
                "graph_nodes": graph_nodes,
                "graph_relationships": graph_relationships,
                "graph_passages": graph_passages,
                "evidence_tokens": evidence_tokens,
                "evidence_token_limit": token_limit,
                "tokenizer_name": tokenizer.display_name(),
                "elapsed_seconds": elapsed,
                "llm_calls": aggregated["llm_calls"],
                "retrieval_llm_calls": len(retrieval_records),
                "answering_llm_calls": max(0, aggregated["llm_calls"] - len(retrieval_records)),
                "input_tokens": aggregated["input_tokens"],
                "output_tokens": aggregated["output_tokens"],
                "total_tokens": aggregated["total_tokens"],
                "cost_credits": aggregated["cost_credits"],
                "usage_complete": aggregated["usage_complete"],
                "cost_complete": aggregated["cost_complete"],
                "providers": aggregated["providers"],
            }


def run_langfuse_dataset_experiment(
    *,
    langfuse_client: Any,
    dataset_name: str,
    experiment_name: str,
    run_name: str,
    description: str,
    execute_item: Callable[[str, str, str], Any],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one dataset-linked Langfuse experiment without exposing expected answers.

    Each dataset item passes only ``question_id``, ``question``, and ``category``
    to ``execute_item``; ``expected_output`` is never read or forwarded.
    """
    if not isinstance(dataset_name, str) or not dataset_name.strip():
        raise ValueError("dataset_name must not be empty")
    if not isinstance(experiment_name, str) or not experiment_name.strip():
        raise ValueError("experiment_name must not be empty")
    if not isinstance(run_name, str) or not run_name.strip():
        raise ValueError("run_name must not be empty")

    dataset = langfuse_client.get_dataset(dataset_name)

    async def _task(*, item: Any, **_: Any) -> dict[str, Any]:
        item_input = item.get("input") if isinstance(item, dict) else getattr(item, "input", None)
        item_meta = item.get("metadata") if isinstance(item, dict) else getattr(item, "metadata", None)
        if not isinstance(item_input, dict):
            raise ValueError("Langfuse dataset item is missing a dict input")
        question_id = str(item_input["question_id"])
        question = str(item_input["question"])
        category = str((item_meta or {}).get("category", ""))

        outcome = execute_item(question_id, question, category)
        if inspect.isawaitable(outcome):
            outcome = await outcome
        if not isinstance(outcome, dict):
            raise ValueError("execute_item must return a result dictionary")
        return outcome

    start = time.monotonic()
    logger.info(
        "Starting Langfuse dataset experiment: dataset=%s experiment=%s run_name=%s",
        dataset_name, experiment_name, run_name,
    )
    try:
        experiment_result = dataset.run_experiment(
            name=experiment_name,
            run_name=run_name,
            description=description,
            task=_task,
            max_concurrency=1,
            metadata=metadata,
        )
    finally:
        langfuse_client.flush()

    rows: list[dict[str, Any]] = []
    for item_result in getattr(experiment_result, "item_results", []) or []:
        output = getattr(item_result, "output", None)
        row = dict(output) if isinstance(output, dict) else {"status": "failed", "output": output}
        if not row.get("trace_id") and getattr(item_result, "trace_id", None):
            row["trace_id"] = item_result.trace_id
        rows.append(row)
    rows.sort(key=lambda r: str(r.get("question_id", "")))

    elapsed = round(time.monotonic() - start, 2)
    logger.info(
        "Completed Langfuse dataset experiment: dataset=%s run_name=%s items=%d elapsed=%.2fs",
        dataset_name, run_name, len(rows), elapsed,
    )
    return {
        "dataset_name": dataset_name,
        "experiment_name": experiment_name,
        "run_name": getattr(experiment_result, "run_name", run_name),
        "experiment_id": getattr(experiment_result, "experiment_id", None),
        "experiment_url": getattr(experiment_result, "experiment_url", None),
        "elapsed_seconds": elapsed,
        "results": rows,
    }
