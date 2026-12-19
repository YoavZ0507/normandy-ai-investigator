"""Split source documents into passages with stable IDs and metadata."""

import re
from bisect import bisect_right


def chunk_document(
    document: dict[str, str],
    chunk_size: int = 250,
    overlap: int = 40,
) -> list[dict[str, str]]:
    """Return ordered passages for the given document."""
    text = document["text"]
    words = list(re.finditer(r"\S+", text))
    paragraph_break = re.compile(r"\r?\n[ \t]*\r?\n")
    paragraph_ends = [
        position
        for position in range(1, len(words))
        if paragraph_break.search(text[words[position - 1].end():words[position].start()])
    ]
    paragraph_ends.append(len(words))

    chunks: list[str] = []
    previous_start = 0
    next_word = 0

    while next_word < len(words):
        overlap_size = max(
            0, min(overlap, next_word - previous_start, chunk_size - 1)
        )
        chunk_start = next_word - overlap_size

        # Keep the next paragraph intact when it fits by reducing the overlap.
        if next_word in paragraph_ends:
            next_paragraph_end = paragraph_ends[bisect_right(paragraph_ends, next_word)]
            if next_paragraph_end - next_word <= chunk_size:
                chunk_start = max(chunk_start, next_paragraph_end - chunk_size)

        limit = min(chunk_start + chunk_size, len(words))
        boundary = bisect_right(paragraph_ends, limit) - 1

        # Prefer a paragraph boundary, otherwise split an oversized paragraph.
        if boundary >= 0 and paragraph_ends[boundary] > next_word:
            chunk_end = paragraph_ends[boundary]
        else:
            chunk_end = limit

        if chunk_end <= next_word:
            break

        chunks.append(text[words[chunk_start].start():words[chunk_end - 1].end()])
        previous_start = chunk_start
        next_word = chunk_end

    return [
        {
            "document_id": document["document_id"],
            "title": document["title"],
            "source_url": document["source_url"],
            "retrieved_at": document["retrieved_at"],
            "passage_id": f"{document['document_id']}_p{number:03d}",
            "text": chunk,
        }
        for number, chunk in enumerate(chunks, start=1)
    ]
