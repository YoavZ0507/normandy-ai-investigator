"""Retrieve structured Hybrid evidence from an initialized LightRAG client."""

import logging
import time
from typing import Any

from lightrag import LightRAG, QueryParam
from lightrag.constants import GRAPH_FIELD_SEP


logger = logging.getLogger(__name__)
_EVIDENCE_FIELDS = {
    "entities": ("entity_name",),
    "relationships": ("src_id", "tgt_id"),
    "chunks": ("chunk_id", "content"),
    "references": ("reference_id",),
}


async def retrieve_graph(
    question: str,
    client: LightRAG,
    top_k: int = 5,
    chunk_top_k: int = 5,
) -> dict[str, Any]:
    """Return the retrieved graph evidence in LightRAG's original order."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must not be empty")
    for name, value in (("top_k", top_k), ("chunk_top_k", chunk_top_k)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    start = time.monotonic()
    logger.info("Hybrid graph retrieval started: top_k=%d chunk_top_k=%d", top_k, chunk_top_k)
    try:
        response = await client.aquery_data(
            question.strip(),
            param=QueryParam(mode="hybrid", top_k=top_k, chunk_top_k=chunk_top_k, enable_rerank=False),
        )
        if not isinstance(response, dict) or not isinstance(response.get("metadata"), dict):
            raise ValueError("Invalid LightRAG retrieval response")
        metadata = response["metadata"]
        status = response.get("status")
        if status == "failure":
            if metadata.get("failure_reason") != "no_results":
                message = response.get("message")
                raise RuntimeError(f"LightRAG retrieval failed: {message or 'unknown failure'}")
            data = {field: [] for field in _EVIDENCE_FIELDS}
        elif status == "success":
            data = response.get("data")
        else:
            raise ValueError("Invalid LightRAG retrieval status")

        if not isinstance(data, dict):
            raise ValueError("Invalid LightRAG retrieval data")
        result = {}
        for field, required_fields in _EVIDENCE_FIELDS.items():
            records = data.get(field)
            if not isinstance(records, list) or any(
                not isinstance(record, dict) or any(
                    not isinstance(record.get(key), str) or not record[key].strip()
                    for key in required_fields
                )
                for record in records
            ):
                raise ValueError(f"Invalid LightRAG retrieval field: {field}")
            result[field] = records
        result["metadata"] = metadata
    except Exception as exc:
        logger.error("Hybrid graph retrieval failed: %s elapsed=%.2fs", type(exc).__name__, time.monotonic() - start)
        raise

    logger.info(
        "Hybrid graph retrieval completed: entities=%d relationships=%d chunks=%d elapsed=%.2fs",
        len(result["entities"]), len(result["relationships"]), len(result["chunks"]), time.monotonic() - start,
    )
    return result


async def resolve_graph_evidence(
    retrieved: dict[str, Any],
    client: LightRAG,
    passages: list[dict[str, str]],
) -> dict[str, Any]:
    """Resolve retrieved chunks and relationship sources to exact saved passages."""
    start = time.monotonic()
    try:
        by_id = {passage["passage_id"]: passage for passage in passages}
        if len(by_id) != len(passages):
            raise ValueError("Duplicate original passage ID")

        chunk_ids = [chunk["chunk_id"] for chunk in retrieved["chunks"]]
        relationship_sources = []
        for relationship in retrieved["relationships"]:
            source_id = relationship.get("source_id")
            if not isinstance(source_id, str) or not source_id.strip():
                raise ValueError("Graph relationship is missing source references")
            ids = [chunk_id.strip() for chunk_id in source_id.split(GRAPH_FIELD_SEP)]
            if not all(ids):
                raise ValueError("Invalid graph relationship source reference")
            relationship_sources.append(ids)
            chunk_ids.extend(ids)
        chunk_ids = list(dict.fromkeys(chunk_ids))

        sources = await client.text_chunks.get_by_ids(chunk_ids) if chunk_ids else []
        if not isinstance(sources, list) or len(sources) != len(chunk_ids):
            raise ValueError("Graph source lookup returned an unexpected number of records")

        chunk_to_passage: dict[str, str] = {}
        resolved_passages: dict[str, dict[str, str]] = {}
        for chunk_id, source in zip(chunk_ids, sources, strict=True):
            if not isinstance(source, dict) or source.get("_id", chunk_id) != chunk_id:
                raise ValueError(f"Missing or invalid graph source: {chunk_id}")
            passage_id = source.get("passage_id")
            original = by_id.get(passage_id) if isinstance(passage_id, str) else None
            if original is None:
                raise ValueError(f"Unknown original passage for graph source: {chunk_id}")
            if (
                source.get("content") != original["text"]
                or source.get("full_doc_id") != original["document_id"]
                or source.get("source_url") != original["source_url"]
            ):
                raise ValueError(f"Graph source does not match original passage: {passage_id}")
            chunk_to_passage[chunk_id] = passage_id
            resolved_passages.setdefault(passage_id, dict(original))

        result = {
            **retrieved,
            "chunks": [
                {**chunk, "passage_id": chunk_to_passage[chunk["chunk_id"]]}
                for chunk in retrieved["chunks"]
            ],
            "relationships": [
                {**relationship, "passage_ids": list(dict.fromkeys(chunk_to_passage[chunk_id] for chunk_id in ids))}
                for relationship, ids in zip(retrieved["relationships"], relationship_sources, strict=True)
            ],
            "passages": list(resolved_passages.values()),
        }
    except Exception as exc:
        logger.error("Graph evidence resolution failed: %s elapsed=%.2fs", type(exc).__name__, time.monotonic() - start)
        raise

    logger.info(
        "Graph evidence resolved: internal_chunks=%d original_passages=%d relationships=%d elapsed=%.2fs",
        len(chunk_ids), len(result["passages"]), len(result["relationships"]), time.monotonic() - start,
    )
    return result
