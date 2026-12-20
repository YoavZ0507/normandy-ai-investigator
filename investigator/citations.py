"""Resolve cited passage IDs to exact retrieved source evidence."""

import logging


logger = logging.getLogger(__name__)


def resolve_citations(
    citation_ids: list[str], passages: list[dict[str, str | float]]
) -> list[dict[str, str | float]]:
    """Validate citations and return their original text and source URLs in order."""
    passages_by_id = {passage["passage_id"]: passage for passage in passages}
    citations = []

    for passage_id in dict.fromkeys(citation_ids):
        if passage_id not in passages_by_id:
            logger.error("Citation ID is outside the retrieved evidence")
            raise ValueError(f"Cited passage ID was not retrieved: {passage_id}")

        passage = passages_by_id[passage_id]
        citations.append({
            "passage_id": passage_id,
            "text": passage["text"],
            "source_url": passage["source_url"],
        })

    logger.info("Resolved citations: requested=%d unique=%d", len(citation_ids), len(citations))
    return citations
