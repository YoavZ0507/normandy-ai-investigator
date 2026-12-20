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
    query_vector = embed_query(question)
    matches = search(index, query_vector, top_k=top_k)
    results = []

    for match in matches:
        passage = passages[match["position"]]
        results.append({**passage, "score": match["score"]})

    logger.info("Retrieved passages: requested=%d returned=%d", top_k, len(results))
    return results
