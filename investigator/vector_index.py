"""Build an exact cosine-similarity vector index with FAISS."""

import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import faiss
import numpy as np


logger = logging.getLogger(__name__)


def build_index(vectors: list[list[float]] | np.ndarray) -> faiss.IndexFlatIP:
    """Build an exact inner-product index over L2-normalized input vectors."""
    matrix = _normalize_vectors(vectors)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    logger.info("Built FAISS index: vectors=%d dimensions=%d", index.ntotal, index.d)
    return index


def search(
    index: faiss.IndexFlatIP,
    query_vector: list[float] | np.ndarray,
    top_k: int = 5,
) -> list[dict[str, int | float]]:
    """Return the highest-scoring vector positions and cosine similarities."""
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    query = _normalize_vectors([query_vector])
    if query.shape[1] != index.d:
        raise ValueError("Query vector dimensions must match the index")

    count = min(top_k, index.ntotal)
    if count == 0:
        return []

    scores, positions = index.search(query, count)
    return [
        {"position": int(position), "score": float(score)}
        for position, score in zip(positions[0], scores[0])
    ]


def save_index(index: faiss.IndexFlatIP, path: str | Path) -> None:
    """Save a FAISS index to disk, replacing the destination after a successful write."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with NamedTemporaryFile(dir=destination.parent, suffix=".faiss", delete=False) as file:
        temporary_path = Path(file.name)

    try:
        faiss.write_index(index, str(temporary_path))
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)

    logger.info("Saved FAISS index: path=%s vectors=%d", destination, index.ntotal)


def load_index(path: str | Path) -> faiss.IndexFlatIP:
    """Load a saved FAISS index and verify its type."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"FAISS index file not found: {source}")
    if not source.is_file():
        raise ValueError(f"FAISS index path must be a file: {source}")

    try:
        index = faiss.read_index(str(source))
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(f"Could not load FAISS index: {source}") from exc

    if not isinstance(index, faiss.IndexFlatIP):
        raise ValueError("Expected a FAISS IndexFlatIP index")

    logger.info("Loaded FAISS index: path=%s vectors=%d dimensions=%d", source, index.ntotal, index.d)
    return index


def _normalize_vectors(vectors: list[list[float]] | np.ndarray) -> np.ndarray:
    """Validate vectors and return a normalized float32 matrix without modifying input."""
    try:
        matrix = np.array(vectors, dtype=np.float32, order="C", copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("Vectors must have equal dimensions and numeric values") from exc

    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("Provide at least one nonempty vector")
    if not np.isfinite(matrix).all():
        raise ValueError("Vectors must contain only finite values")
    if np.any(np.all(matrix == 0, axis=1)):
        raise ValueError("Zero vectors cannot be normalized for cosine similarity")

    faiss.normalize_L2(matrix)
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1.0):
        raise ValueError("Vectors could not be normalized")

    return matrix
