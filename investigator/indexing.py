"""Coordinate document indexing and loading of persisted retrieval artifacts."""

import json
import logging
from pathlib import Path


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
