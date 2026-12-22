"""Retrieve structured Hybrid evidence from an initialized LightRAG client."""

import logging
import time
from typing import Any

from lightrag import LightRAG, QueryParam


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
