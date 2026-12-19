"""Split source documents into passages with stable IDs and metadata."""

import re
from bisect import bisect_left, bisect_right


def chunk_document(
    document: dict[str, str],
    chunk_size: int = 250,
    overlap: int = 40,
) -> list[dict[str, str]]:
    """Return ordered passages for the given document."""
    _validate_parameters(chunk_size, overlap)
    chunks = _split_text(document["text"], chunk_size, overlap)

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


def _validate_parameters(chunk_size: int, overlap: int) -> None:
    """Require a positive chunk size and an overlap that permits progress."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be nonnegative and smaller than chunk_size")


def _find_boundaries(
    text: str, words: list[re.Match[str]]
) -> tuple[list[int], dict[int, int]]:
    """Find paragraph ends and table row ranges in word coordinates."""
    paragraph_break = re.compile(r"\r?\n[ \t]*\r?\n")
    paragraph_ends = [
        position
        for position in range(1, len(words))
        if paragraph_break.search(text[words[position - 1].end():words[position].start()])
    ]
    paragraph_ends.append(len(words))

    word_starts = [word.start() for word in words]
    table_rows = {
        bisect_left(word_starts, row.start()): bisect_left(word_starts, row.end())
        for row in re.finditer(
            r"^[ \t]*(?:>[ \t]*)*\|[^\r\n]*\|[ \t]*\r?$", text, flags=re.MULTILINE
        )
    }
    return paragraph_ends, table_rows


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into exact source substrings with bounded word overlap."""
    words = list(re.finditer(r"\S+", text))
    paragraph_ends, table_rows = _find_boundaries(text, words)
    table_boundaries = sorted(set(table_rows) | set(table_rows.values()))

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

        if next_word in table_rows and table_rows[next_word] - next_word <= chunk_size:
            chunk_start = max(chunk_start, table_rows[next_word] - chunk_size)

        # Avoid beginning overlap in the middle of a previously covered table row.
        for row_start, row_end in table_rows.items():
            if row_start < chunk_start < row_end <= next_word:
                chunk_start = row_end
                break

        limit = min(chunk_start + chunk_size, len(words))
        boundary = bisect_right(paragraph_ends, limit) - 1

        # Prefer a paragraph boundary, then a complete table row, then a word boundary.
        if boundary >= 0 and paragraph_ends[boundary] > next_word:
            chunk_end = paragraph_ends[boundary]
        else:
            chunk_end = limit
            table_boundary = bisect_right(table_boundaries, limit) - 1
            if table_boundary >= 0 and table_boundaries[table_boundary] > next_word:
                chunk_end = table_boundaries[table_boundary]

        if chunk_end <= next_word:
            break

        chunks.append(text[words[chunk_start].start():words[chunk_end - 1].end()])
        previous_start = chunk_start
        next_word = chunk_end

    return chunks
