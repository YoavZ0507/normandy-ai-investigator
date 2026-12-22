"""Index the shared saved passages with LightRAG."""

import logging
import time
from pathlib import Path

from lightrag.base import DocStatus
from lightrag.chunker.registry import ChunkingContext, accepts_chunking_context
from lightrag.utils import Tokenizer

from investigator.indexing import PASSAGES_FILENAME, load_documents, load_saved_passages
from investigator.lightrag_client import GRAPH_DIR, create_client, open_client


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


async def ingest_passages(
    passages_by_document: dict[str, list[dict[str, str]]],
    *,
    model: str,
    extraction_output_tokens: int,
    keyword_output_tokens: int,
    documents_dir: str | Path = "data/documents",
    working_dir: str | Path = GRAPH_DIR,
) -> dict[str, str]:
    """Build the graph from existing chunks and return internal-to-original passage IDs."""
    if not passages_by_document:
        raise ValueError("No passages to ingest")

    documents = {document["document_id"]: document for document in load_documents(documents_dir)}
    expected_ids: set[str] = set()
    for doc_id, passages in passages_by_document.items():
        if doc_id not in documents or not passages:
            raise ValueError(f"Missing document or passages: {doc_id}")
        document = documents[doc_id]
        for passage in passages:
            if (
                passage["document_id"] != doc_id
                or passage["source_url"] != document["source_url"]
                or not passage["text"].strip()
                or passage["text"] not in document["text"]
            ):
                raise ValueError(f"Passage does not match its source: {passage['passage_id']}")
            if passage["passage_id"] in expected_ids:
                raise ValueError(f"Duplicate saved passage ID: {passage['passage_id']}")
            expected_ids.add(passage["passage_id"])

    @accepts_chunking_context
    def saved_chunks(
        tokenizer: Tokenizer, _content: str, *_chunking_args: object, context: ChunkingContext,
    ) -> list[dict[str, str | int]]:
        return [
            {
                "chunk_id": f"{context.doc_id}-{passage['passage_id']}",
                "passage_id": passage["passage_id"],
                "content": passage["text"],
                "tokens": len(tokenizer.encode(passage["text"])),
                "chunk_order_index": index,
                "source_url": passage["source_url"],
            }
            for index, passage in enumerate(passages_by_document[context.doc_id])
        ]

    document_ids = list(passages_by_document)
    start = time.monotonic()
    logger.info("Graph ingestion started: documents=%d passages=%d", len(document_ids), len(expected_ids))
    client = create_client(
        model=model,
        extraction_output_tokens=extraction_output_tokens,
        keyword_output_tokens=keyword_output_tokens,
        working_dir=working_dir,
        chunking_func=saved_chunks,
    )
    mapping: dict[str, str] = {}
    async with open_client(client):
        track_id = await client.apipeline_enqueue_documents(
            input=[documents[doc_id]["text"] for doc_id in document_ids],
            ids=document_ids,
            file_paths=[f"{doc_id}.json" for doc_id in document_ids],
            process_options="C",
        )
        await client.apipeline_process_enqueue_documents()
        for doc_id, passages in passages_by_document.items():
            status = await client.doc_status.get_by_id(doc_id)
            if not status or status.get("status") != DocStatus.PROCESSED:
                logger.error("Graph ingestion failed: document=%s track_id=%s", doc_id, track_id)
                raise RuntimeError(f"Graph ingestion failed for document {doc_id}")

            chunk_ids = status.get("chunks_list") or []
            expected = {passage["passage_id"]: passage for passage in passages}
            if not isinstance(chunk_ids, list) or len(chunk_ids) != len(expected):
                raise RuntimeError(f"Graph chunk count does not match saved passages: {doc_id}")
            for chunk_id in chunk_ids:
                source = await client.text_chunks.get_by_id(chunk_id)
                passage = expected.pop(source.get("passage_id"), None) if source else None
                if not passage or (
                    source.get("content") != passage["text"]
                    or source.get("full_doc_id") != doc_id
                    or source.get("source_url") != passage["source_url"]
                ):
                    raise RuntimeError(f"Invalid graph source reference: {chunk_id}")
                mapping[chunk_id] = passage["passage_id"]

    logger.info("Graph ingestion completed: passages=%d elapsed=%.2fs", len(mapping), time.monotonic() - start)
    return mapping
