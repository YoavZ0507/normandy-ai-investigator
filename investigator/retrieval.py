"""Retrieve ranked source passages using ordinary vector-based RAG."""

import logging

import faiss

from investigator.embeddings import embed_query
from investigator.vector_index import search


logger = logging.getLogger(__name__)


def retrieve(
    question: str,
    index: faiss.IndexFlatIP,
    passages: list[dict[str, str]],
    top_k: int = 5,
) -> list[dict[str, str | float]]:
    """Return ranked source passages with their metadata and similarity scores."""
    if not question.strip():
        raise ValueError("question must not be empty")
    if index.ntotal != len(passages):
        raise ValueError("Index vector count does not match passage count")
    if index.ntotal == 0:
        logger.info("Retrieved no passages: index is empty")
        return []

    query_vector = embed_query(question)
    matches = search(index, query_vector, top_k=top_k)
    results = _resolve_matches(matches, passages)
    logger.info("Retrieved passages: requested=%d returned=%d", top_k, len(results))
    return results


def _resolve_matches(
    matches: list[dict[str, int | float]],
    passages: list[dict[str, str]],
) -> list[dict[str, str | float]]:
    """Resolve ranked FAISS positions to source passages and similarity scores."""
    results: list[dict[str, str | float]] = []
    for match in matches:
        position = match["position"]
        if not isinstance(position, int) or not 0 <= position < len(passages):
            raise ValueError(f"Invalid passage position: {position}")

        passage = passages[position]
        results.append({**passage, "score": match["score"]})

    return results
