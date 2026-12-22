"""Prepare the shared saved passages for graph indexing."""

import logging
from pathlib import Path

from investigator.indexing import PASSAGES_FILENAME, load_saved_passages


logger = logging.getLogger(__name__)


def load_passages(
    path: str | Path = Path("data") / PASSAGES_FILENAME,
) -> dict[str, list[dict[str, str]]]:
    """Load validated passages grouped by document, preserving their saved order."""
    passages = load_saved_passages(path)
    grouped: dict[str, list[dict[str, str]]] = {}
    for passage in passages:
        grouped.setdefault(passage["document_id"], []).append(passage)

    logger.info("Loaded graph passages: path=%s documents=%d passages=%d", path, len(grouped), len(passages))
    return grouped
