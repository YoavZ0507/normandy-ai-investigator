"""Retrieve ranked source passages using ordinary vector-based RAG."""

import faiss

from investigator.embeddings import embed_query
from investigator.vector_index import search


def retrieve(
    question: str,
    index: faiss.IndexFlatIP,
    passages: list[dict[str, str]],
    top_k: int = 5,
) -> list[dict[str, str | float]]:
    """Return ranked source passages with their metadata and similarity scores."""
    return []
