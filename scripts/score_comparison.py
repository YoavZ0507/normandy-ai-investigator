"""Interactive M5 human judgment, Langfuse score sync, and comparison report generator.

Run from the repository root with:
    .venv/bin/python -m scripts.score_comparison

Performs zero LLM imports or calls. Displays each of the 16 saved comparison results
alongside its full cited passage texts and data/evaluation/expected_answers.json,
records the user's answer-correctness and citation-support judgments incrementally
with resume support, uploads idempotent CATEGORICAL scores to Langfuse on each
trace_id, and generates the 16-row comparison table plus separate indexing table in
docs/COMPARISON.md.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from typing import Any, Callable

from investigator import tracing


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DOCS_DIR = ROOT_DIR / "docs"
DEFAULT_RUN_PATH = DATA_DIR / "evaluation" / "comparison_run.json"
DEFAULT_EXPECTED_PATH = DATA_DIR / "evaluation" / "expected_answers.json"
DEFAULT_JUDGMENTS_PATH = DATA_DIR / "evaluation" / "comparison_judgments.json"
DEFAULT_REPORT_PATH = DOCS_DIR / "COMPARISON.md"

ANSWER_CORRECTNESS_CHOICES: tuple[str, ...] = ("correct", "partly correct", "incorrect")
CITATION_SUPPORT_CHOICES: tuple[str, ...] = ("supported", "not supported", "no citations (n/a)")
METHOD_LABELS: dict[str, str] = {
    "ordinary": "Ordinary RAG",
    "graph": "GraphRAG",
}
logger = logging.getLogger(__name__)


def judgment_key(question_id: str, method: str) -> str:
    """Return the stable key for one (question_id, method) evaluation row."""
    return f"{question_id}:{method}"


def load_comparison_run(path: Path) -> dict[str, Any]:
    """Load and validate the saved P23 comparison run artifact."""
    if not path.is_file():
        raise FileNotFoundError(f"Comparison run file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Comparison run file must contain a JSON object: {path}")
    results = payload.get("results")
    if not isinstance(results, list) or not results:
        raise ValueError(f"Comparison run file must contain a non-empty 'results' list: {path}")
    if not isinstance(payload.get("indexing_measurements"), dict):
        raise ValueError(f"Comparison run file is missing 'indexing_measurements': {path}")
    logger.info("Loaded comparison run: path=%s rows=%d", path, len(results))
    return payload


def load_expected_answers(path: Path) -> dict[str, dict[str, Any]]:
    """Load expected answers indexed by question_id for human judging only."""
    if not path.is_file():
        raise FileNotFoundError(f"Expected answers file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Expected answers file must contain a non-empty JSON list: {path}")

    by_id: dict[str, dict[str, Any]] = {}
    for entry in raw:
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
        if qid in by_id:
            raise ValueError(f"Duplicate expected answer question_id: {qid}")
        by_id[qid] = {
            "question_id": qid.strip(),
            "expected_answer": expected_answer.strip(),
            "supporting_passage_ids": [pid.strip() for pid in supporting_ids],
        }
    logger.info("Loaded expected answers for human review: path=%s count=%d", path, len(by_id))
    return by_id


def load_saved_judgments(path: Path) -> dict[str, dict[str, Any]]:
    """Load previously saved judgments if present, validating stored labels."""
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("judgments"), dict):
        raise ValueError(f"Invalid judgments file structure: {path}")

    validated: dict[str, dict[str, Any]] = {}
    for key, entry in raw["judgments"].items():
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid judgment record for {key!r}")
        correctness = entry.get("answer_correctness")
        support = entry.get("citation_support")
        if correctness not in ANSWER_CORRECTNESS_CHOICES:
            raise ValueError(f"Invalid answer_correctness for {key!r}: {correctness!r}")
        if support not in CITATION_SUPPORT_CHOICES:
            raise ValueError(f"Invalid citation_support for {key!r}: {support!r}")
        validated[key] = dict(entry)
    logger.info("Loaded saved judgments: path=%s count=%d", path, len(validated))
    return validated


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def save_judgments(
    path: Path,
    run_payload: dict[str, Any],
    judgments: dict[str, dict[str, Any]],
) -> None:
    """Persist human judgments atomically so sessions can resume safely."""
    document = {
        "run_tag": run_payload.get("run_tag"),
        "dataset_name": run_payload.get("dataset_name"),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "judgments": judgments,
    }
    _write_text_atomic(path, json.dumps(document, indent=2, ensure_ascii=False) + "\n")


def _format_optional(value: Any, *, precision: int | None = None, suffix: str = "") -> str:
    if value is None:
        return "N/A"
    if precision is not None:
        return f"{float(value):.{precision}f}{suffix}"
    return f"{value}{suffix}"


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def display_item_for_judgment(
    row: dict[str, Any],
    expected: dict[str, Any],
    *,
    index: int,
    total: int,
) -> None:
    """Display one result with full cited passage texts alongside the expected answer."""
    qid = str(row.get("question_id", ""))
    method = str(row.get("method", ""))
    method_label = METHOD_LABELS.get(method, method)
    status_label = str(row.get("status", "unknown")).upper()

    print("\n" + "=" * 78)
    print(f"[{index}/{total}] {qid} ({row.get('category')}) — {method_label} | Status: {status_label}")
    print(
        f"Elapsed: {_format_optional(row.get('elapsed_seconds'), precision=2, suffix='s')} | "
        f"Calls: {_format_optional(row.get('llm_calls'))} | "
        f"Tokens: {_format_optional(row.get('total_tokens'))} "
        f"(in={_format_optional(row.get('input_tokens'))}, out={_format_optional(row.get('output_tokens'))}) | "
        f"Cost: {_format_optional(row.get('cost_credits'), precision=6)}"
    )
    print(f"Trace ID: {_format_optional(row.get('trace_id'))}")
    print("-" * 78)
    print(f"Question:\n  {row.get('question')}")

    if row.get("status") != "ok":
        print(f"\nModel Answer: FAILED ({row.get('error') or 'Unknown error'})")
    else:
        print(f"\nModel Answer:\n  {row.get('answer') or ''}")

    citations = row.get("citations") or []
    print(f"\nCited Passages (FULL TEXT, count={len(citations)}):")
    if not citations:
        print("  None (0 citations).")
    else:
        for c_idx, citation in enumerate(citations, start=1):
            print(f"\n  [{c_idx}] Passage ID: {citation['passage_id']}")
            print(f"      Source URL: {citation['source_url']}")
            print("      Full Text:")
            for line in str(citation["text"]).splitlines():
                print(f"        {line}")

    if method == "graph":
        relationships = row.get("graph_relationships") or []
        print(f"\nGraph Relationships Used ({len(relationships)}):")
        if not relationships:
            print("  None.")
        else:
            for rel in relationships:
                kw = f" [{rel['keywords']}]" if rel.get("keywords") else ""
                pids = ", ".join(rel.get("passage_ids") or [])
                print(f"  - {rel['source']} --{kw}--> {rel['target']} ({pids})")

    print("\n" + "-" * 78)
    print("Expected Answer (Reference):")
    print(f"  {expected['expected_answer']}")
    expected_pids = ", ".join(expected["supporting_passage_ids"]) or "None (missing information)"
    print(f"Expected Supporting Passage IDs: {expected_pids}")
    print("=" * 78)


def _prompt_choice(
    prompt_label: str,
    choices: tuple[str, ...],
    *,
    existing_value: str | None = None,
    input_fn: Callable[[str], str] = input,
) -> str | None:
    numbered = ", ".join(f"{idx}={label}" for idx, label in enumerate(choices, start=1))
    current_hint = f" [current: {existing_value}]" if existing_value else ""
    lookup = {str(idx): label for idx, label in enumerate(choices, start=1)}
    for label in choices:
        lookup[label.lower()] = label

    while True:
        try:
            raw = input_fn(f"{prompt_label} ({numbered}, q=save & quit){current_hint}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None

        if not raw and existing_value in choices:
            return existing_value
        low = raw.lower()
        if low in ("q", "quit", "exit"):
            return None
        if low in lookup:
            return lookup[low]
        print(f"Invalid selection. Enter 1..{len(choices)}, the exact label, or 'q' to save and quit.")


def prompt_judgment(
    row: dict[str, Any],
    existing: dict[str, Any] | None = None,
    *,
    input_fn: Callable[[str], str] = input,
) -> dict[str, Any] | None:
    """Prompt the user for answer correctness, citation support, and an optional note."""
    existing_correctness = existing.get("answer_correctness") if existing else None
    existing_support = existing.get("citation_support") if existing else None
    existing_note = existing.get("note", "") if existing else ""

    correctness = _prompt_choice(
        "Answer correctness",
        ANSWER_CORRECTNESS_CHOICES,
        existing_value=existing_correctness,
        input_fn=input_fn,
    )
    if correctness is None:
        return None

    support = _prompt_choice(
        "Citation support",
        CITATION_SUPPORT_CHOICES,
        existing_value=existing_support,
        input_fn=input_fn,
    )
    if support is None:
        return None

    note_hint = f" [Enter keeps: {existing_note}]" if existing_note else " (Enter to skip)"
    try:
        raw_note = input_fn(f"Optional short note{note_hint}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    note = raw_note if raw_note else existing_note

    return {
        "question_id": str(row["question_id"]),
        "method": str(row["method"]),
        "category": str(row.get("category", "")),
        "trace_id": row.get("trace_id"),
        "answer_correctness": correctness,
        "citation_support": support,
        "note": note,
        "judged_at": datetime.now(timezone.utc).isoformat(),
    }


def collect_judgments(
    run_payload: dict[str, Any],
    expected_by_id: dict[str, dict[str, Any]],
    existing_judgments: dict[str, dict[str, Any]],
    judgments_path: Path,
    *,
    rejudge: bool = False,
    input_fn: Callable[[str], str] = input,
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Interactively collect judgments for all unjudged rows with atomic save after each item."""
    rows = run_payload["results"]
    judgments = {k: dict(v) for k, v in existing_judgments.items()}
    total = len(rows)

    for idx, row in enumerate(rows, start=1):
        qid = str(row["question_id"])
        method = str(row["method"])
        key = judgment_key(qid, method)
        if not rejudge and key in judgments:
            continue
        if qid not in expected_by_id:
            raise ValueError(f"Missing expected answer for question_id: {qid}")

        display_item_for_judgment(row, expected_by_id[qid], index=idx, total=total)
        entry = prompt_judgment(row, existing=judgments.get(key), input_fn=input_fn)
        if entry is None:
            print(f"Paused at {qid} ({method}). Saved {len(judgments)}/{total} judgments to {judgments_path}.")
            return judgments, False

        judgments[key] = entry
        save_judgments(judgments_path, run_payload, judgments)
        logger.info(
            "Saved judgment: key=%s correctness=%s citation_support=%s",
            key, entry["answer_correctness"], entry["citation_support"],
        )

    complete = all(judgment_key(str(r["question_id"]), str(r["method"])) in judgments for r in rows)
    return judgments, complete


def sync_judgments_to_langfuse(
    langfuse_client: Any,
    rows: list[dict[str, Any]],
    judgments: dict[str, dict[str, Any]],
) -> dict[str, int]:
    """Upload answer_correctness and citation_support CATEGORICAL scores idempotently."""
    traces_scored = 0
    scores_uploaded = 0
    skipped_missing_trace = 0
    try:
        for row in rows:
            qid = str(row["question_id"])
            method = str(row["method"])
            key = judgment_key(qid, method)
            entry = judgments.get(key)
            if entry is None:
                continue
            trace_id = row.get("trace_id") or entry.get("trace_id")
            if not isinstance(trace_id, str) or not trace_id.strip():
                skipped_missing_trace += 1
                logger.warning("Skipping Langfuse score upload without trace_id: key=%s", key)
                continue

            comment = entry.get("note") or None
            meta = {
                "question_id": qid,
                "method": method,
                "category": str(row.get("category", "")),
                "status": str(row.get("status", "")),
            }
            for metric_name in ("answer_correctness", "citation_support"):
                langfuse_client.create_score(
                    name=metric_name,
                    value=entry[metric_name],
                    trace_id=trace_id,
                    score_id=f"{trace_id}:{metric_name}",
                    data_type="CATEGORICAL",
                    comment=comment,
                    metadata=meta,
                )
                scores_uploaded += 1
            traces_scored += 1
    finally:
        langfuse_client.flush()

    logger.info(
        "Synced Langfuse scores: traces_scored=%d scores_uploaded=%d skipped=%d",
        traces_scored, scores_uploaded, skipped_missing_trace,
    )
    return {
        "traces_scored": traces_scored,
        "scores_uploaded": scores_uploaded,
        "skipped_missing_trace": skipped_missing_trace,
    }


def _summarize_method(
    rows: list[dict[str, Any]],
    judgments: dict[str, dict[str, Any]],
    method: str,
) -> dict[str, Any]:
    method_rows = [r for r in rows if r.get("method") == method]
    ok_rows = [r for r in method_rows if r.get("status") == "ok"]
    elapsed_vals = [float(r["elapsed_seconds"]) for r in method_rows if r.get("elapsed_seconds") is not None]
    token_vals = [int(r["total_tokens"]) for r in method_rows if r.get("total_tokens") is not None]
    cost_vals = [float(r["cost_credits"]) for r in method_rows if r.get("cost_credits") is not None]

    correctness_counts = {label: 0 for label in ANSWER_CORRECTNESS_CHOICES}
    support_counts = {label: 0 for label in CITATION_SUPPORT_CHOICES}
    for row in method_rows:
        entry = judgments.get(judgment_key(str(row["question_id"]), method))
        if entry:
            correctness_counts[entry["answer_correctness"]] += 1
            support_counts[entry["citation_support"]] += 1

    return {
        "method_label": METHOD_LABELS.get(method, method),
        "total_runs": len(method_rows),
        "ok_runs": len(ok_rows),
        "failed_runs": len(method_rows) - len(ok_rows),
        "correctness": correctness_counts,
        "support": support_counts,
        "avg_elapsed": round(sum(elapsed_vals) / len(elapsed_vals), 2) if elapsed_vals else None,
        "total_tokens": sum(token_vals) if len(token_vals) == len(method_rows) and token_vals else None,
        "avg_tokens": round(sum(token_vals) / len(token_vals), 1) if token_vals else None,
        "total_cost": round(sum(cost_vals), 8) if len(cost_vals) == len(method_rows) and cost_vals else None,
    }


def render_comparison_markdown(
    run_payload: dict[str, Any],
    judgments: dict[str, dict[str, Any]],
) -> str:
    """Render the complete 16-row comparison table, method summary, and separate indexing table."""
    settings = run_payload.get("settings") or {}
    exps = run_payload.get("experiments") or {}
    rows = run_payload["results"]
    indexing_map = run_payload["indexing_measurements"]

    lines: list[str] = [
        "# Ordinary RAG vs. GraphRAG — M5 Comparison Report",
        "",
        "## Experimental Conditions",
        "",
        f"- **Run tag:** `{run_payload.get('run_tag', 'N/A')}`",
        f"- **Langfuse dataset:** `{run_payload.get('dataset_name', 'N/A')}` ({run_payload.get('langfuse_base_url', 'N/A')})",
        f"- **Shared answering and keyword model:** `{settings.get('model', 'N/A')}` (`reasoning=false`)",
        f"- **Shared evidence budget:** `{settings.get('token_limit', 2000)}` tokens using `{settings.get('tokenizer_name', 'N/A')}`",
        f"- **Retrieval settings:** `top_k={settings.get('top_k', 5)}`, `chunk_top_k={settings.get('chunk_top_k', 5)}`, conversation history disabled (`False`), application/LLM caches disabled (`enable_llm_cache=False`)",
        f"- **Langfuse Ordinary RAG run:** `{exps.get('ordinary', {}).get('run_name', 'N/A')}`",
        f"- **Langfuse GraphRAG run:** `{exps.get('graph', {}).get('run_name', 'N/A')}`",
        "",
        "## Query Comparison Results (16 Runs)",
        "",
        "One row per `(question, method)` measured end-to-end from retrieval through final answer generation (including GraphRAG keyword-extraction LLM calls). Unavailable measurements are marked `N/A`.",
        "",
        "| Question | Category | Method | Status | Answer Correctness | Citation Support | Elapsed (s) | LLM Calls | Input / Output / Total Tokens | Cost (credits) | Notes |",
        "|---|---|---|---|---|---|---:|---:|---|---:|---|",
    ]

    for row in rows:
        qid = str(row.get("question_id", "N/A"))
        category = str(row.get("category", "N/A"))
        method = str(row.get("method", ""))
        method_label = METHOD_LABELS.get(method, method)
        status_label = str(row.get("status", "unknown")).upper()
        entry = judgments.get(judgment_key(qid, method))
        correctness = entry["answer_correctness"] if entry else "N/A"
        support = entry["citation_support"] if entry else "N/A"
        note = entry.get("note", "") if entry else ""
        if status_label != "OK" and row.get("error"):
            err_prefix = f"Failed: {row['error']}"
            note = f"{err_prefix}; {note}" if note else err_prefix

        if (
            row.get("input_tokens") is not None
            and row.get("output_tokens") is not None
            and row.get("total_tokens") is not None
        ):
            tokens_cell = f"{row['input_tokens']:,} / {row['output_tokens']:,} / {row['total_tokens']:,}"
        else:
            tokens_cell = "N/A"

        lines.append(
            f"| {qid} | {category} | {method_label} | {status_label} | "
            f"{correctness} | {support} | "
            f"{_format_optional(row.get('elapsed_seconds'), precision=2)} | "
            f"{_format_optional(row.get('llm_calls'))} | "
            f"{tokens_cell} | "
            f"{_format_optional(row.get('cost_credits'), precision=6)} | "
            f"{_escape_md_cell(note) or '—'} |"
        )

    ord_sum = _summarize_method(rows, judgments, "ordinary")
    grp_sum = _summarize_method(rows, judgments, "graph")

    lines.extend([
        "",
        "## Method Summary",
        "",
        "| Method | Runs OK / Total | Correct | Partly Correct | Incorrect | Citations Supported | Citations Not Supported | No Citations (N/A) | Avg Elapsed (s) | Avg Tokens / Query | Total Query Cost (credits) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for s in (ord_sum, grp_sum):
        lines.append(
            f"| {s['method_label']} | {s['ok_runs']}/{s['total_runs']} | "
            f"{s['correctness']['correct']} | {s['correctness']['partly correct']} | {s['correctness']['incorrect']} | "
            f"{s['support']['supported']} | {s['support']['not supported']} | {s['support']['no citations (n/a)']} | "
            f"{_format_optional(s['avg_elapsed'], precision=2)} | "
            f"{_format_optional(s['avg_tokens'], precision=1)} | "
            f"{_format_optional(s['total_cost'], precision=6)} |"
        )

    lines.extend([
        "",
        "## Indexing Measurements (Recorded Separately)",
        "",
        "Corpus indexing was executed once from the fixed 12-document Normandy collection (`110` passages) and persisted to disk; query runs above reused these saved artifacts without rebuilding.",
        "",
        "| Method | Docs | Passages | Build Elapsed (s) | Embedding Model | Extraction LLM | LLM Calls (ok/total) | Input / Output / Total Tokens | Indexing Cost (credits) | Reload Elapsed (s) |",
        "|---|---:|---:|---:|---|---|---:|---|---:|---:|",
    ])
    for key in ("ordinary", "graph"):
        idx_entry = indexing_map.get(key)
        if not isinstance(idx_entry, dict):
            continue
        ok_calls = int(idx_entry.get("llm_calls_ok", 0))
        fail_calls = int(idx_entry.get("llm_calls_failed", 0))
        in_tok = int(idx_entry.get("input_tokens", 0))
        out_tok = int(idx_entry.get("output_tokens", 0))
        tot_tok = int(idx_entry.get("total_tokens", 0))
        lines.append(
            f"| {idx_entry['method']} | {idx_entry['documents']} | {idx_entry['passages']} | "
            f"{float(idx_entry['elapsed_seconds']):.2f} | "
            f"`{idx_entry['embedding_model']}` | "
            f"{'`' + idx_entry['llm_model'] + '`' if idx_entry.get('llm_model') else 'None'} | "
            f"{ok_calls}/{ok_calls + fail_calls} | "
            f"{in_tok:,} / {out_tok:,} / {tot_tok:,} | "
            f"{float(idx_entry['cost_credits']):.6f} | "
            f"{float(idx_entry['reload_elapsed_seconds']):.2f} |"
        )

    lines.extend([
        "",
        "## Comparative Analysis and Failure Modes",
        "",
        "_Pending P25 category-level analysis._",
        "",
    ])
    return "\n".join(lines)


def print_comparison_table(
    run_payload: dict[str, Any],
    judgments: dict[str, dict[str, Any]],
) -> None:
    """Display the 16-row judged comparison table and separate indexing table on stdout."""
    rows = run_payload["results"]
    print("\n================ JUDGED COMPARISON TABLE (16 RUNS) ================")
    header = (
        f"{'QID':<5} {'Method':<12} {'Status':<7} {'Correctness':<15} "
        f"{'Citations':<19} {'Elapsed':>8} {'Calls':>5} {'TotTok':>7} {'Cost':>10}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        qid = str(row.get("question_id", "N/A"))
        method = str(row.get("method", ""))
        entry = judgments.get(judgment_key(qid, method))
        print(
            f"{qid:<5} "
            f"{METHOD_LABELS.get(method, method):<12} "
            f"{str(row.get('status', 'unknown')).upper():<7} "
            f"{(entry['answer_correctness'] if entry else 'N/A'):<15} "
            f"{(entry['citation_support'] if entry else 'N/A'):<19} "
            f"{_format_optional(row.get('elapsed_seconds'), precision=2, suffix='s'):>8} "
            f"{_format_optional(row.get('llm_calls')):>5} "
            f"{_format_optional(row.get('total_tokens')):>7} "
            f"{_format_optional(row.get('cost_credits'), precision=6):>10}"
        )

    print("\n================ INDEXING MEASUREMENTS (SEPARATE) ================")
    for key in ("ordinary", "graph"):
        entry = run_payload["indexing_measurements"].get(key)
        if not isinstance(entry, dict):
            continue
        calls_str = f"{entry['llm_calls_ok']}/{entry['llm_calls_ok'] + entry['llm_calls_failed']}"
        print(
            f"{entry['method']:<14} | build={entry['elapsed_seconds']:.2f}s | "
            f"reload={entry['reload_elapsed_seconds']:.2f}s | "
            f"calls={calls_str} | tokens={entry['total_tokens']:,} | "
            f"cost={entry['cost_credits']:.6f}"
        )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Judge the 16 M5 comparison results, upload Langfuse scores, and generate docs/COMPARISON.md.",
        epilog="Offline tests: .venv/bin/python -m unittest tests.test_score_comparison -v",
    )
    parser.add_argument("--run-file", type=Path, default=DEFAULT_RUN_PATH, help="Saved P23 comparison_run.json path")
    parser.add_argument("--expected-file", type=Path, default=DEFAULT_EXPECTED_PATH, help="Held-out expected_answers.json path")
    parser.add_argument("--judgments-file", type=Path, default=DEFAULT_JUDGMENTS_PATH, help="Path to save/resume judgments JSON")
    parser.add_argument("--report-file", type=Path, default=DEFAULT_REPORT_PATH, help="Output Markdown report path")
    parser.add_argument("--rejudge", action="store_true", help="Re-prompt all 16 items instead of resuming")
    parser.add_argument("--render-only", action="store_true", help="Skip prompts and sync/render existing judgments")
    parser.add_argument("--skip-langfuse", action="store_true", help="Skip uploading scores to Langfuse Cloud")
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None,
    *,
    input_fn: Callable[[str], str] = input,
    langfuse_client: Any | None = None,
) -> int:
    args = _parse_args(argv)
    try:
        run_payload = load_comparison_run(args.run_file)
        expected_by_id = load_expected_answers(args.expected_file)
        existing_judgments = load_saved_judgments(args.judgments_file)
    except (OSError, ValueError) as exc:
        logger.error("Could not load comparison artifacts: %s", exc)
        print(f"Could not load comparison artifacts: {exc}")
        return 1

    if args.render_only:
        judgments = existing_judgments
        rows = run_payload["results"]
        complete = all(judgment_key(str(r["question_id"]), str(r["method"])) in judgments for r in rows)
        if not complete:
            missing = [
                judgment_key(str(r["question_id"]), str(r["method"]))
                for r in rows
                if judgment_key(str(r["question_id"]), str(r["method"])) not in judgments
            ]
            print(f"Cannot render complete report: missing {len(missing)} judgment(s): {', '.join(missing)}")
            return 1
    else:
        try:
            judgments, complete = collect_judgments(
                run_payload,
                expected_by_id,
                existing_judgments,
                args.judgments_file,
                rejudge=args.rejudge,
                input_fn=input_fn,
            )
        except (OSError, ValueError) as exc:
            logger.error("Judgment session failed: %s", exc)
            print(f"Judgment session failed: {exc}")
            return 1
        if not complete:
            print("Run again to resume remaining judgments. Langfuse sync and report generation skipped until complete.")
            return 0

    if not args.skip_langfuse:
        owns_client = langfuse_client is None
        client = langfuse_client
        try:
            if owns_client:
                cfg = tracing.load_langfuse_config()
                client = tracing.create_langfuse_client(cfg)
            if not client.auth_check():
                raise RuntimeError("Langfuse authentication check failed; verify keys and LANGFUSE_BASE_URL")
            sync_summary = sync_judgments_to_langfuse(client, run_payload["results"], judgments)
            print(
                f"\nLangfuse scores synced: {sync_summary['scores_uploaded']} scores across "
                f"{sync_summary['traces_scored']} traces (skipped={sync_summary['skipped_missing_trace']})."
            )
        except (OSError, RuntimeError, ValueError) as exc:
            logger.error("Langfuse score sync failed: %s", exc)
            print(f"Langfuse score sync failed: {exc}")
            return 1
        finally:
            if owns_client and client is not None:
                client.shutdown()

    markdown = render_comparison_markdown(run_payload, judgments)
    _write_text_atomic(args.report_file, markdown)
    print_comparison_table(run_payload, judgments)
    print(f"\nSaved judgments: {args.judgments_file}")
    print(f"Generated report: {args.report_file}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    raise SystemExit(main())
