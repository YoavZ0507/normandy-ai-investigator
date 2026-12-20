"""Coordinate document indexing and loading of persisted retrieval artifacts."""

import json
import logging
import time
from pathlib import Path

import faiss

from investigator.chunking import chunk_document
from investigator.embeddings import embed_passages
from investigator.vector_index import build_index


logger = logging.getLogger(__name__)
DOCUMENT_FIELDS = ("document_id", "title", "source_url", "retrieved_at", "text")


def load_documents(documents_dir: str | Path) -> list[dict[str, str]]:
    """Load and validate source JSON documents in deterministic filename order."""
    directory = Path(documents_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Document directory not found: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Expected a document directory: {directory}")

    paths = sorted(path for path in directory.glob("*.json") if path.is_file())
    if not paths:
        raise ValueError(f"No JSON documents found in {directory}")

    documents: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeError) as exc:
            raise ValueError(f"Invalid JSON document: {path.name}") from exc

        if not isinstance(data, dict):
            raise ValueError(f"Document must be a JSON object: {path.name}")

        for field in DOCUMENT_FIELDS:
            value = data.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Missing or invalid field '{field}' in {path.name}")

        document_id = data["document_id"]
        if document_id in seen_ids:
            raise ValueError(f"Duplicate document ID: {document_id}")
        seen_ids.add(document_id)
        documents.append({field: data[field] for field in DOCUMENT_FIELDS})

    logger.info("Loaded source documents: directory=%s count=%d", directory, len(documents))
    return documents


def _build_pipeline(
    documents: list[dict[str, str]],
    chunk_size: int = 250,
    overlap: int = 40,
) -> tuple[faiss.IndexFlatIP, list[dict[str, str]]]:
    """Build an index and its ordered passage collection in memory."""
    start = time.monotonic()
    passages: list[dict[str, str]] = []
    for document in documents:
        passages.extend(chunk_document(document, chunk_size=chunk_size, overlap=overlap))

    if not passages:
        raise ValueError("No passages available for indexing")
    logger.info(
        "Chunking completed: documents=%d passages=%d elapsed=%.2fs",
        len(documents), len(passages), time.monotonic() - start,
    )

    start = time.monotonic()
    vectors = embed_passages(passages)
    if len(vectors) != len(passages):
        raise RuntimeError("Embedding count does not match passage count")
    logger.info(
        "Embedding completed: vectors=%d elapsed=%.2fs",
        len(vectors), time.monotonic() - start,
    )

    start = time.monotonic()
    index = build_index(vectors)
    logger.info(
        "Index construction completed: vectors=%d elapsed=%.2fs",
        index.ntotal, time.monotonic() - start,
    )
    return index, passages
