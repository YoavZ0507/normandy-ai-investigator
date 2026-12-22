"""Coordinate document indexing and loading of persisted retrieval artifacts."""

import argparse
import json
import logging
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss

from investigator.chunking import chunk_document
from investigator.embeddings import EMBEDDING_DIMENSIONS, MODEL_NAME, embed_passages
from investigator.vector_index import build_index, load_index, save_index


logger = logging.getLogger(__name__)
DOCUMENT_FIELDS = ("document_id", "title", "source_url", "retrieved_at", "text")
PASSAGE_FIELDS = (*DOCUMENT_FIELDS, "passage_id")
PASSAGES_FILENAME = "passages.json"
INDEX_FILENAME = "vector_index.faiss"


def build_or_load_index(
    documents_dir: str | Path = "data/documents",
    output_dir: str | Path = "data",
    chunk_size: int = 250,
    overlap: int = 40,
    rebuild: bool = False,
) -> tuple[faiss.IndexFlatIP, list[dict[str, str]]]:
    """Reuse compatible saved artifacts or build and persist a new index."""
    output = Path(output_dir)
    config = {
        "source_directory": os.path.relpath(Path(documents_dir).resolve(), output.resolve()),
        "chunk_size": chunk_size,
        "overlap": overlap,
        "model": MODEL_NAME,
        "dimensions": EMBEDDING_DIMENSIONS,
    }
    index_exists = (output / INDEX_FILENAME).exists()
    passages_exist = (output / PASSAGES_FILENAME).exists()

    if not rebuild:
        if index_exists and passages_exist:
            return _load_pipeline(output, config)
        if index_exists or passages_exist:
            raise FileNotFoundError("Incomplete saved index: rebuild to restore both files")

    logger.info("Building index from documents: directory=%s rebuild=%s", documents_dir, rebuild)
    documents = load_documents(documents_dir)
    index, passages = _build_pipeline(documents, chunk_size=chunk_size, overlap=overlap)
    _validate_index(index, passages)
    _save_pipeline(output, index, passages, config)
    return index, passages


def _load_pipeline(
    output_dir: Path, expected_config: dict[str, str | int]
) -> tuple[faiss.IndexFlatIP, list[dict[str, str]]]:
    """Load matching passages and index without generating embeddings."""
    passages_path = output_dir / PASSAGES_FILENAME
    index_path = output_dir / INDEX_FILENAME
    if not passages_path.is_file() or not index_path.is_file():
        raise FileNotFoundError("Both saved passage and index files are required")

    passages = load_saved_passages(passages_path, expected_config=expected_config)
    index = load_index(index_path)
    _validate_index(index, passages)
    logger.info("Reused saved index: passages=%d directory=%s", len(passages), output_dir)
    return index, passages


def load_saved_passages(
    path: str | Path,
    *,
    expected_config: dict[str, str | int] | None = None,
) -> list[dict[str, str]]:
    """Read and validate shared passage records, optionally checking index configuration."""
    passages_path = Path(path)
    try:
        data = json.loads(passages_path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f"Invalid passage JSON: {passages_path}") from exc

    if expected_config is not None and (
        not isinstance(data, dict) or data.get("config") != expected_config
    ):
        raise ValueError("Saved index configuration does not match; rebuild the index")

    passages = data.get("passages") if isinstance(data, dict) else None
    if not isinstance(passages, list) or not passages:
        raise ValueError("Saved passages must be a nonempty list")

    seen_ids = set()
    for passage in passages:
        if not isinstance(passage, dict) or any(
            not isinstance(passage.get(field), str) or not passage[field].strip()
            for field in PASSAGE_FIELDS
        ):
            raise ValueError("Saved passage has missing or invalid fields")

        passage_id = passage["passage_id"]
        if passage_id in seen_ids:
            raise ValueError(f"Duplicate saved passage ID: {passage_id}")
        seen_ids.add(passage_id)

    return passages


def _validate_index(index: faiss.IndexFlatIP, passages: list[dict[str, str]]) -> None:
    """Verify the shared index-to-passage mapping and embedding dimensions."""
    if index.ntotal != len(passages):
        raise ValueError("Index vector count does not match passage count")
    if index.d != EMBEDDING_DIMENSIONS:
        raise ValueError("Index dimensions do not match the embedding model")


def _save_pipeline(
    output_dir: Path,
    index: faiss.IndexFlatIP,
    passages: list[dict[str, str]],
    config: dict[str, str | int],
) -> None:
    """Stage both artifacts before publishing them and restore existing files on failure."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as directory:
        staging = Path(directory)
        save_index(index, staging / INDEX_FILENAME)
        (staging / PASSAGES_FILENAME).write_text(
            json.dumps({"config": config, "passages": passages}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        backups: list[tuple[Path, Path]] = []
        published: list[Path] = []
        try:
            for filename in (INDEX_FILENAME, PASSAGES_FILENAME):
                destination = output_dir / filename
                if destination.exists():
                    backup = staging / f"{filename}.previous"
                    destination.replace(backup)
                    backups.append((destination, backup))
            for filename in (INDEX_FILENAME, PASSAGES_FILENAME):
                destination = output_dir / filename
                (staging / filename).replace(destination)
                published.append(destination)
        except OSError:
            for destination in published:
                destination.unlink()
            for destination, backup in backups:
                backup.replace(destination)
            raise

    logger.info("Saved index and passages: directory=%s passages=%d", output_dir, len(passages))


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


def main(argv: list[str] | None = None) -> int:
    """Run the indexing workflow from the command line."""
    parser = argparse.ArgumentParser(
        description="Build or load the AI Investigator's local document index.",
        epilog="Offline tests: .venv/bin/python -m unittest discover -s tests -v",
    )
    parser.add_argument("--documents-dir", default="data/documents", help="Source JSON document directory")
    parser.add_argument("--output-dir", default="data", help="Directory for the persisted index and passages")
    parser.add_argument("--chunk-size", type=int, default=250, help="Maximum words per passage (default: 250)")
    parser.add_argument("--overlap", type=int, default=40, help="Overlapping words per passage (default: 40)")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the index instead of reusing it")
    args = parser.parse_args(argv)

    output = Path(args.output_dir)
    action = "LOADED" if (
        not args.rebuild
        and (output / INDEX_FILENAME).is_file()
        and (output / PASSAGES_FILENAME).is_file()
    ) else "BUILT"

    start = time.monotonic()
    try:
        index, passages = build_or_load_index(
            documents_dir=args.documents_dir,
            output_dir=args.output_dir,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            rebuild=args.rebuild,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        logger.error("Indexing failed: %s", exc)
        return 1

    print("\n========== INDEXING SUMMARY ==========")
    print("Status: SUCCESS")
    print(f"Action: {action}")
    print(f"Embedding model: {MODEL_NAME}")
    print(f"Documents: {len({passage['document_id'] for passage in passages})}")
    print(f"Passages: {len(passages)}")
    print(f"Vectors: {index.ntotal}")
    print(f"Embedding dimensions: {index.d}")
    print(f"Chunk size: {args.chunk_size}")
    print(f"Overlap: {args.overlap}")
    print(f"Passage file: {output / PASSAGES_FILENAME}")
    print(f"Index file: {output / INDEX_FILENAME}")
    print(f"Elapsed: {time.monotonic() - start:.2f}s")
    print("======================================")
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    raise SystemExit(main())
