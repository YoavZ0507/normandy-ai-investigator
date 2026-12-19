"""Split source documents into passages with stable IDs and metadata."""

import re


def chunk_document(
    document: dict[str, str],
    chunk_size: int = 250,
    overlap: int = 40,
) -> list[dict[str, str]]:
    """Return ordered passages for the given document."""
    text = document["text"]
    paragraphs = re.finditer(
        r"\S.*?(?=\r?\n[ \t]*\r?\n|\Z)", text, flags=re.DOTALL
    )
    chunks: list[str] = []
    chunk_start = 0
    chunk_end = 0
    word_count = 0

    for paragraph in paragraphs:
        paragraph_size = len(paragraph.group().split())

        if word_count and word_count + paragraph_size > chunk_size:
            chunks.append(text[chunk_start:chunk_end])
            word_count = 0

        if word_count == 0:
            chunk_start = paragraph.start()

        chunk_end = paragraph.end()
        word_count += paragraph_size

    if word_count:
        chunks.append(text[chunk_start:chunk_end])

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
