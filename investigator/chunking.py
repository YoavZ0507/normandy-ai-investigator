"""Split source documents into passages with stable IDs and metadata."""


def chunk_document(
    document: dict[str, str],
    chunk_size: int = 250,
    overlap: int = 40,
) -> list[dict[str, str]]:
    """Return ordered passages for the given document."""
    return []
