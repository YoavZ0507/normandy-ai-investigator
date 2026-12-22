"""Index the shared saved passages with LightRAG."""

import hashlib
import json
import logging
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from lightrag import LightRAG
from lightrag.base import DocStatus
from lightrag.chunker.registry import ChunkingContext, accepts_chunking_context
from lightrag.kg.shared_storage import (
    commit_manual_retry_request, get_namespace_data, get_namespace_lock, get_pipeline_ingress,
)
from lightrag.utils import Tokenizer

from investigator.embeddings import EMBEDDING_DIMENSIONS, MODEL_NAME
from investigator.graph_schema import build_extraction_guidance
from investigator.indexing import PASSAGES_FILENAME, load_documents, load_saved_passages
from investigator.lightrag_client import GRAPH_DIR, create_client, open_client


logger = logging.getLogger(__name__)
GRAPH_METADATA_FILENAME = "graph_metadata.json"
REQUIRED_GRAPH_FILES = (
    "config_storage_anchor.json",
    "kv_workspace_config.json",
    "kv_store_doc_status.json",
    "kv_store_text_chunks.json",
    "graph_chunk_entity_relation.graphml",
    "faiss_index_chunks.index",
    "faiss_index_entities.index",
    "faiss_index_relationships.index",
)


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
    retry_failed: bool = False,
    max_concurrency: int = 1,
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
        max_concurrency=max_concurrency,
    )
    async with open_client(client):
        if retry_failed:
            statuses = {doc_id: await client.doc_status.get_by_id(doc_id) for doc_id in document_ids}
            document_ids = [doc_id for doc_id, status in statuses.items() if not status]
            if any(status and status.get("status") == DocStatus.FAILED for status in statuses.values()):
                pipeline_status = await get_namespace_data("pipeline_status", workspace=client.workspace)
                pipeline_lock = get_namespace_lock("pipeline_status", workspace=client.workspace)
                ingress = await get_pipeline_ingress(client.workspace)
                refusal = await commit_manual_retry_request(
                    pipeline_status, pipeline_lock, ingress, uuid4().hex,
                    {"committed": False, "refusal": None},
                )
                if refusal is not None:
                    raise RuntimeError(f"Graph ingestion retry refused: {refusal}")
                logger.info("Requested retry for failed graph documents")

        if document_ids:
            track_id = await client.apipeline_enqueue_documents(
                input=[documents[doc_id]["text"] for doc_id in document_ids],
                ids=document_ids,
                file_paths=[f"{doc_id}.json" for doc_id in document_ids],
                process_options="C",
            )
            logger.info("Enqueued graph documents: track_id=%s", track_id)
        await client.apipeline_process_enqueue_documents()
        mapping = await _read_passage_mapping(client, passages_by_document)

    logger.info("Graph ingestion completed: passages=%d elapsed=%.2fs", len(mapping), time.monotonic() - start)
    return mapping


async def _read_passage_mapping(
    client: LightRAG, passages_by_document: dict[str, list[dict[str, str]]],
) -> dict[str, str]:
    """Verify processed documents and recover original passage IDs from stored chunks."""
    mapping: dict[str, str] = {}
    for doc_id, passages in passages_by_document.items():
        status = await client.doc_status.get_by_id(doc_id)
        if not status or status.get("status") != DocStatus.PROCESSED:
            logger.error("Graph ingestion failed: document=%s", doc_id)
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
    return mapping


async def build_or_load_graph(
    *,
    model: str,
    extraction_output_tokens: int,
    keyword_output_tokens: int,
    passages_path: str | Path = Path("data") / PASSAGES_FILENAME,
    documents_dir: str | Path = "data/documents",
    working_dir: str | Path = GRAPH_DIR,
    max_concurrency: int = 1,
) -> tuple[str, dict[str, str]]:
    """Build, resume, or load a compatible graph and return the action and passage mapping."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must not be empty")
    for name, limit in (
        ("extraction_output_tokens", extraction_output_tokens),
        ("keyword_output_tokens", keyword_output_tokens),
        ("max_concurrency", max_concurrency),
    ):
        if type(limit) is not int or limit <= 0:
            raise ValueError(f"{name} must be a positive integer")

    passages = load_passages(passages_path)
    directory = Path(working_dir)
    metadata_path = directory / GRAPH_METADATA_FILENAME
    config = {
        "passages_sha256": hashlib.sha256(
            json.dumps(passages, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "extraction_model": model,
        "extraction_output_tokens": extraction_output_tokens,
        "schema_sha256": hashlib.sha256(build_extraction_guidance().encode("utf-8")).hexdigest(),
        "embedding_model": MODEL_NAME,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
    }
    options = {
        "model": model,
        "extraction_output_tokens": extraction_output_tokens,
        "keyword_output_tokens": keyword_output_tokens,
        "working_dir": directory,
        "max_concurrency": max_concurrency,
    }

    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeError) as exc:
            raise ValueError(f"Invalid graph metadata: {metadata_path}") from exc
        if not isinstance(metadata, dict) or metadata.get("status") not in ("building", "ready"):
            raise ValueError(f"Invalid graph metadata: {metadata_path}")
        if metadata.get("config") != config:
            raise ValueError("Saved graph configuration does not match the current passages or settings")

        if metadata["status"] == "ready":
            files = metadata.get("artifacts")
            if not isinstance(files, list) or any(
                not isinstance(name, str) or not name or Path(name).name != name for name in files
            ) or not set(REQUIRED_GRAPH_FILES).issubset(files):
                raise ValueError("Invalid graph artifact list")
            for filename in files:
                artifact = directory / filename
                if not artifact.is_file() or artifact.stat().st_size == 0:
                    raise FileNotFoundError(f"Missing or empty graph artifact: {artifact}")

            logger.info("Loading saved graph: directory=%s", directory)
            async with open_client(create_client(**options)) as client:
                mapping = await _read_passage_mapping(client, passages)
            return "loaded", mapping

        action = "resumed"
    else:
        if directory.exists() and any(directory.iterdir()):
            raise FileNotFoundError(f"Graph metadata missing in existing directory: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
        metadata = {"status": "building", "config": config}
        with metadata_path.open("x", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2)
        action = "built"

    logger.info("Graph build started: action=%s directory=%s", action, directory)
    mapping = await ingest_passages(
        passages, documents_dir=documents_dir, retry_failed=action == "resumed", **options,
    )
    artifacts = sorted(
        path.name for path in directory.iterdir()
        if path.is_file() and path.name.startswith((
            "graph_", "faiss_index_", "kv_store_", "kv_workspace_", "config_storage_anchor",
        ))
        and path.name != GRAPH_METADATA_FILENAME and path.name != "kv_store_llm_response_cache.json"
    )
    if not set(REQUIRED_GRAPH_FILES).issubset(artifacts):
        raise RuntimeError("Graph build did not persist the required artifacts")
    for filename in artifacts:
        if (directory / filename).stat().st_size == 0:
            raise RuntimeError(f"Graph build produced an empty artifact: {filename}")

    metadata = {"status": "ready", "config": config, "artifacts": artifacts}
    with TemporaryDirectory(dir=directory) as staging:
        staged = Path(staging) / GRAPH_METADATA_FILENAME
        staged.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staged.replace(metadata_path)

    logger.info("Graph build completed: action=%s passages=%d", action, len(mapping))
    return action, mapping
