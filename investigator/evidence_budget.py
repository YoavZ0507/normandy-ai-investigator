"""Shared tokenizer loading, serialization, and 2,000-token evidence budgeting."""

from dataclasses import dataclass, field
from functools import lru_cache
import json
import logging
from pathlib import Path
import time
from typing import Any

from tokenizers import Tokenizer


EVIDENCE_TOKEN_LIMIT = 2000
TOKENIZER_NAME = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"
TOKENIZER_REVISION = "fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe"
DEFAULT_TOKENIZER_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "tokenizers"
    / "nemotron-3.5-super-vl"
    / "tokenizer.json"
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvidenceTokenizer:
    """Compiled local tokenizer and metadata used for shared evidence accounting."""

    name: str
    revision: str
    is_estimate: bool
    path: Path
    _compiled: Any = field(repr=False, compare=False)

    def count_tokens(self, text: str) -> int:
        """Return exact token count for serialized evidence text without special tokens."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text:
            return 0
        return len(self._compiled.encode(text, add_special_tokens=False).ids)

    def display_name(self) -> str:
        """Return the tokenizer label shown to users, marking estimates explicitly."""
        return f"{self.name} (estimate)" if self.is_estimate else self.name


@dataclass(frozen=True)
class BudgetedEvidence:
    """Final serialized evidence selected under the shared token allowance."""

    passages: list[dict[str, Any]]
    relationships: list[dict[str, Any]]
    serialized_evidence: str
    token_count: int
    token_limit: int
    tokenizer_name: str
    is_estimate: bool


@lru_cache(maxsize=4)
def _compile_tokenizer_file(resolved_path: str) -> Any:
    """Load and compile a local Hugging Face tokenizer.json file."""
    loaded = Tokenizer.from_file(resolved_path)
    return loaded.compile() if hasattr(loaded, "compile") else loaded


def load_evidence_tokenizer(
    path: str | Path = DEFAULT_TOKENIZER_PATH,
    *,
    name: str = TOKENIZER_NAME,
    revision: str = TOKENIZER_REVISION,
    is_estimate: bool = False,
) -> EvidenceTokenizer:
    """Load the local shared evidence tokenizer without network access."""
    resolved = Path(path).resolve()
    if not resolved.is_file():
        logger.error("Evidence tokenizer file not found: path=%s", resolved)
        raise FileNotFoundError(f"Evidence tokenizer file not found: {resolved}")

    start = time.monotonic()
    try:
        compiled = _compile_tokenizer_file(str(resolved))
    except Exception as exc:
        logger.error("Failed to load evidence tokenizer: path=%s error=%s", resolved, exc)
        raise ValueError(f"Invalid evidence tokenizer file: {resolved}") from exc

    logger.info(
        "Loaded evidence tokenizer: name=%s revision=%s estimate=%s path=%s elapsed=%.2fs",
        name, revision, is_estimate, resolved, time.monotonic() - start,
    )
    return EvidenceTokenizer(
        name=name,
        revision=revision,
        is_estimate=is_estimate,
        path=resolved,
        _compiled=compiled,
    )


def count_evidence_tokens(text: str, tokenizer: EvidenceTokenizer | None = None) -> int:
    """Count tokens in serialized evidence using the shared evidence tokenizer."""
    active = tokenizer if tokenizer is not None else load_evidence_tokenizer()
    return active.count_tokens(text)


def _validate_token_limit(token_limit: int) -> None:
    if type(token_limit) is not int or token_limit <= 0:
        raise ValueError("token_limit must be a positive integer")


def _normalize_relationship(relationship: dict[str, Any]) -> dict[str, Any]:
    """Extract approved graph relationship fields for evidence serialization."""
    source = relationship.get("source", relationship.get("src_id"))
    target = relationship.get("target", relationship.get("tgt_id"))
    if not isinstance(source, str) or not source.strip() or not isinstance(target, str) or not target.strip():
        raise ValueError("Graph relationship must include nonempty source and target entities")

    raw_passage_ids = relationship.get("passage_ids")
    if not isinstance(raw_passage_ids, list) or not all(
        isinstance(pid, str) and pid.strip() for pid in raw_passage_ids
    ):
        raise ValueError("Graph relationship must include valid passage_ids")

    keywords = relationship.get("keywords", "")
    description = relationship.get("description", "")
    return {
        "source": source.strip(),
        "target": target.strip(),
        "keywords": str(keywords).strip() if keywords is not None else "",
        "description": str(description).strip() if description is not None else "",
        "passage_ids": list(dict.fromkeys(pid.strip() for pid in raw_passage_ids)),
    }


def serialize_evidence(
    passages: list[dict[str, Any]],
    relationships: list[dict[str, Any]] | None = None,
) -> str:
    """Serialize approved evidence fields into the exact JSON sent to the model."""
    serialized_passages = [
        {
            "passage_id": passage["passage_id"],
            "title": passage["title"],
            "text": passage["text"],
        }
        for passage in passages
    ]
    payload: dict[str, Any] = {}
    if relationships:
        payload["relationships"] = [_normalize_relationship(rel) for rel in relationships]
    payload["passages"] = serialized_passages
    return json.dumps(payload, ensure_ascii=False, indent=2)


def select_ordinary_evidence(
    passages: list[dict[str, Any]],
    *,
    tokenizer: EvidenceTokenizer | None = None,
    token_limit: int = EVIDENCE_TOKEN_LIMIT,
) -> BudgetedEvidence:
    """Select complete Ordinary RAG passages in relevance order within the token limit."""
    _validate_token_limit(token_limit)
    active = tokenizer if tokenizer is not None else load_evidence_tokenizer()

    if passages and all("score" in passage for passage in passages):
        ordered = sorted(
            passages,
            key=lambda passage: (-float(passage["score"]), str(passage["passage_id"])),
        )
    else:
        ordered = list(passages)

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    serialized = serialize_evidence(selected)
    tokens = active.count_tokens(serialized)
    if tokens > token_limit:
        raise ValueError("token_limit is too small for serialized evidence container")

    for passage in ordered:
        passage_id = passage["passage_id"]
        if passage_id in seen_ids:
            continue
        seen_ids.add(passage_id)
        trial_passages = [*selected, dict(passage)]
        trial_serialized = serialize_evidence(trial_passages)
        trial_tokens = active.count_tokens(trial_serialized)
        if trial_tokens <= token_limit:
            selected = trial_passages
            serialized = trial_serialized
            tokens = trial_tokens

    logger.info(
        "Selected ordinary evidence: candidates=%d selected=%d tokens=%d/%d tokenizer=%s",
        len(passages), len(selected), tokens, token_limit, active.display_name(),
    )
    return BudgetedEvidence(
        passages=selected,
        relationships=[],
        serialized_evidence=serialized,
        token_count=tokens,
        token_limit=token_limit,
        tokenizer_name=active.display_name(),
        is_estimate=active.is_estimate,
    )


def select_graph_evidence(
    resolved_graph: dict[str, Any],
    *,
    tokenizer: EvidenceTokenizer | None = None,
    token_limit: int = EVIDENCE_TOKEN_LIMIT,
) -> BudgetedEvidence:
    """Select graph relationships with supporting passages and direct chunks within the token limit."""
    _validate_token_limit(token_limit)
    if not isinstance(resolved_graph, dict):
        raise ValueError("resolved_graph must be a dictionary")
    active = tokenizer if tokenizer is not None else load_evidence_tokenizer()

    passages_by_id: dict[str, dict[str, Any]] = {}
    for passage in resolved_graph.get("passages", []):
        passage_id = passage["passage_id"]
        if passage_id not in passages_by_id:
            passages_by_id[passage_id] = dict(passage)

    raw_relationships = resolved_graph.get("relationships", [])
    raw_chunks = resolved_graph.get("chunks", [])

    selected_passages: list[dict[str, Any]] = []
    selected_passage_ids: set[str] = set()
    selected_relationships: list[dict[str, Any]] = []
    serialized = serialize_evidence(selected_passages)
    tokens = active.count_tokens(serialized)
    if tokens > token_limit:
        raise ValueError("token_limit is too small for serialized evidence container")

    # Stage 1: relationships in LightRAG retrieval order, paired with supporting original passages.
    for raw_rel in raw_relationships:
        rel = _normalize_relationship(raw_rel)
        rel_pids = rel["passage_ids"]
        for pid in rel_pids:
            if pid not in passages_by_id:
                raise ValueError(f"Graph relationship references unknown passage: {pid}")

        missing_pids = [pid for pid in rel_pids if pid not in selected_passage_ids]
        full_passages = [*selected_passages, *(passages_by_id[pid] for pid in missing_pids)]
        full_relationships = [*selected_relationships, rel]
        full_serialized = serialize_evidence(full_passages, full_relationships)
        full_tokens = active.count_tokens(full_serialized)
        if full_tokens <= token_limit and rel_pids:
            selected_passages = full_passages
            selected_passage_ids.update(missing_pids)
            selected_relationships = full_relationships
            serialized = full_serialized
            tokens = full_tokens
            continue

        # Hub or tight-budget fallback: add as many supporting passages as fit (at least one).
        added_pids: list[str] = []
        for pid in missing_pids:
            included_for_rel = [
                candidate_pid
                for candidate_pid in rel_pids
                if candidate_pid in selected_passage_ids or candidate_pid in added_pids or candidate_pid == pid
            ]
            trial_rel = {**rel, "passage_ids": included_for_rel}
            trial_passages = [
                *selected_passages,
                *(passages_by_id[added_pid] for added_pid in added_pids),
                passages_by_id[pid],
            ]
            trial_serialized = serialize_evidence(trial_passages, [*selected_relationships, trial_rel])
            if active.count_tokens(trial_serialized) <= token_limit:
                added_pids.append(pid)

        final_rel_pids = [
            pid for pid in rel_pids if pid in selected_passage_ids or pid in added_pids
        ]
        if not final_rel_pids:
            continue

        final_rel = {**rel, "passage_ids": final_rel_pids}
        trial_passages = [*selected_passages, *(passages_by_id[pid] for pid in added_pids)]
        trial_relationships = [*selected_relationships, final_rel]
        trial_serialized = serialize_evidence(trial_passages, trial_relationships)
        trial_tokens = active.count_tokens(trial_serialized)
        if trial_tokens <= token_limit:
            selected_passages = trial_passages
            selected_passage_ids.update(added_pids)
            selected_relationships = trial_relationships
            serialized = trial_serialized
            tokens = trial_tokens

    # Stage 2: direct retrieved chunks in LightRAG order, deduplicated, using Skip on overflow.
    for chunk in raw_chunks:
        passage_id = chunk.get("passage_id")
        if not isinstance(passage_id, str) or passage_id not in passages_by_id:
            raise ValueError(f"Retrieved graph chunk references unknown passage: {passage_id}")
        if passage_id in selected_passage_ids:
            continue
        trial_passages = [*selected_passages, passages_by_id[passage_id]]
        trial_serialized = serialize_evidence(trial_passages, selected_relationships or None)
        trial_tokens = active.count_tokens(trial_serialized)
        if trial_tokens <= token_limit:
            selected_passages = trial_passages
            selected_passage_ids.add(passage_id)
            serialized = trial_serialized
            tokens = trial_tokens

    logger.info(
        "Selected graph evidence: candidate_relationships=%d selected_relationships=%d "
        "candidate_chunks=%d selected_passages=%d tokens=%d/%d tokenizer=%s",
        len(raw_relationships),
        len(selected_relationships),
        len(raw_chunks),
        len(selected_passages),
        tokens,
        token_limit,
        active.display_name(),
    )
    return BudgetedEvidence(
        passages=selected_passages,
        relationships=selected_relationships,
        serialized_evidence=serialized,
        token_count=tokens,
        token_limit=token_limit,
        tokenizer_name=active.display_name(),
        is_estimate=active.is_estimate,
    )
