"""Adapt LightRAG text batches to the local Ollama embedding service."""

import asyncio

import numpy as np

from investigator.embeddings import EMBEDDING_DIMENSIONS, request_embeddings


async def embed_for_lightrag(
    texts: list[str], context: str = "document"
) -> np.ndarray:
    """Encode indexed content or search queries in their original order."""
    if context not in ("document", "query"):
        raise ValueError("context must be document or query")
    if not isinstance(texts, list) or not all(
        isinstance(text, str) and text.strip() for text in texts
    ):
        raise ValueError("texts must be a list of nonempty strings")
    if not texts:
        return np.empty((0, EMBEDDING_DIMENSIONS), dtype=np.float32)

    if context == "query":
        inputs = [f"task: question answering | query: {text.strip()}" for text in texts]
    else:
        inputs = [f"title: none | text: {text}" for text in texts]

    vectors = await asyncio.to_thread(request_embeddings, inputs)
    with np.errstate(over="ignore"):
        result = np.asarray(vectors, dtype=np.float32)
    if not np.isfinite(result).all():
        raise RuntimeError("Ollama embedding values must be finite float32 numbers")
    return result
