"""Offline unit tests for the indexing orchestrator."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import call, patch

import numpy as np

from investigator import indexing
from investigator.chunking import chunk_document

from investigator.indexing import load_documents


class LoadDocumentsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)
        self.document = {
            "document_id": "doc_example",
            "title": "Example document",
            "source_url": "https://example.org/document",
            "retrieved_at": "2026-12-19",
            "text": "Original document text.\n\nSecond paragraph.",
        }

    def write_document(self, filename, document):
        (self.path / filename).write_text(json.dumps(document), encoding="utf-8")

    def test_loads_multiple_valid_documents(self):
        second = {**self.document, "document_id": "doc_second"}
        self.write_document("first.json", self.document)
        self.write_document("second.json", second)

        self.assertEqual(load_documents(self.path), [self.document, second])

    def test_loads_documents_in_filename_order(self):
        second = {**self.document, "document_id": "doc_second"}
        self.write_document("z.json", self.document)
        self.write_document("a.json", second)

        self.assertEqual(load_documents(self.path), [second, self.document])

    def test_rejects_missing_required_fields(self):
        for field in self.document:
            with self.subTest(field=field):
                incomplete = self.document.copy()
                del incomplete[field]
                self.write_document("document.json", incomplete)

                with self.assertRaisesRegex(ValueError, field):
                    load_documents(self.path)

    def test_rejects_invalid_required_field_values(self):
        for value in ("", "   ", None, 123):
            with self.subTest(value=value):
                self.write_document("document.json", {**self.document, "title": value})

                with self.assertRaisesRegex(ValueError, "title"):
                    load_documents(self.path)

    def test_rejects_invalid_json(self):
        (self.path / "broken.json").write_text("{invalid JSON", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Invalid JSON document"):
            load_documents(self.path)

    def test_rejects_nonobject_json(self):
        self.write_document("document.json", [self.document])

        with self.assertRaisesRegex(ValueError, "JSON object"):
            load_documents(self.path)

    def test_rejects_duplicate_document_ids(self):
        self.write_document("first.json", self.document)
        self.write_document("second.json", {**self.document, "text": "Different text."})

        with self.assertRaisesRegex(ValueError, "Duplicate document ID"):
            load_documents(self.path)

    def test_raises_for_missing_directory(self):
        with self.assertRaises(FileNotFoundError):
            load_documents(self.path / "missing")

    def test_rejects_file_as_directory(self):
        self.write_document("document.json", self.document)

        with self.assertRaises(NotADirectoryError):
            load_documents(self.path / "document.json")

    def test_rejects_empty_directory(self):
        with self.assertRaisesRegex(ValueError, "No JSON documents"):
            load_documents(self.path)

    def test_ignores_nonjson_files(self):
        self.write_document("document.json", self.document)
        (self.path / "notes.txt").write_text("Development notes.", encoding="utf-8")

        self.assertEqual(load_documents(self.path), [self.document])


class BuildPipelineTests(unittest.TestCase):
    def setUp(self):
        first = {
            "document_id": "doc_a",
            "title": "First document",
            "source_url": "https://example.org/a",
            "retrieved_at": "2026-12-19",
            "text": "First short paragraph.\n\nSecond short paragraph.",
        }
        second = {
            **first,
            "document_id": "doc_b",
            "title": "Second document",
            "source_url": "https://example.org/b",
            "text": "Another short paragraph.",
        }
        self.documents = [first, second]
        self.vectors = [[1.0, 0.0], [0.0, 1.0], [3.0, 4.0]]

    def test_chunks_all_documents_with_requested_parameters(self):
        with (
            patch.object(indexing, "chunk_document", wraps=chunk_document) as chunk,
            patch.object(indexing, "embed_passages", return_value=self.vectors),
        ):
            indexing._build_pipeline(self.documents, chunk_size=3, overlap=0)

        self.assertEqual(chunk.call_args_list, [
            call(self.documents[0], chunk_size=3, overlap=0),
            call(self.documents[1], chunk_size=3, overlap=0),
        ])

    def test_preserves_passage_and_vector_order(self):
        with patch.object(indexing, "embed_passages", return_value=self.vectors) as embed:
            index, passages = indexing._build_pipeline(self.documents, chunk_size=3, overlap=0)

        embed.assert_called_once_with(passages)
        self.assertEqual([p["passage_id"] for p in passages], ["doc_a_p001", "doc_a_p002", "doc_b_p001"])
        self.assertEqual([p["text"] for p in passages], [
            "First short paragraph.", "Second short paragraph.", "Another short paragraph.",
        ])
        for position, vector in enumerate([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]]):
            with self.subTest(position=position):
                np.testing.assert_allclose(index.reconstruct(position), vector, atol=1e-6)

    def test_returns_matching_index_and_passage_counts(self):
        with patch.object(indexing, "embed_passages", return_value=self.vectors):
            index, passages = indexing._build_pipeline(self.documents, chunk_size=3, overlap=0)

        self.assertEqual(index.ntotal, len(passages))
        self.assertEqual(index.ntotal, 3)
        self.assertEqual(index.d, 2)

    def test_rejects_collection_without_passages(self):
        documents = [{**self.documents[0], "text": ""}]
        with patch.object(indexing, "embed_passages") as embed:
            with self.assertRaisesRegex(ValueError, "No passages"):
                indexing._build_pipeline(documents)
        embed.assert_not_called()

    def test_rejects_mismatched_embedding_count_before_indexing(self):
        with (
            patch.object(indexing, "embed_passages", return_value=self.vectors[:1]),
            patch.object(indexing, "build_index") as build,
        ):
            with self.assertRaisesRegex(RuntimeError, "Embedding count"):
                indexing._build_pipeline(self.documents, chunk_size=3, overlap=0)
            build.assert_not_called()

    def test_stops_when_embedding_fails(self):
        with (
            patch.object(indexing, "embed_passages", side_effect=RuntimeError("Embedding service unavailable")),
            patch.object(indexing, "build_index") as build,
        ):
            with self.assertRaisesRegex(RuntimeError, "Embedding service unavailable"):
                indexing._build_pipeline(self.documents, chunk_size=3, overlap=0)
            build.assert_not_called()


class LoadPipelineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output = Path(self.directory.name)
        self.config = {
            "source_directory": "../documents",
            "chunk_size": 250,
            "overlap": 40,
            "model": indexing.MODEL_NAME,
            "dimensions": indexing.EMBEDDING_DIMENSIONS,
        }
        self.passages = [{
            "document_id": "doc_a",
            "passage_id": "doc_a_p001",
            "title": "Example",
            "source_url": "https://example.org/a",
            "retrieved_at": "2026-12-19",
            "text": "First passage.",
        }]
        self.passages_path = self.output / indexing.PASSAGES_FILENAME
        self.index_path = self.output / indexing.INDEX_FILENAME
        self.write_passages(self.passages)
        indexing.save_index(
            indexing.build_index([[1.0] + [0.0] * 767]), self.index_path
        )

    def write_passages(self, passages):
        self.passages_path.write_text(
            json.dumps({"config": self.config, "passages": passages}), encoding="utf-8"
        )

    def test_loads_matching_index_and_passages(self):
        index, passages = indexing._load_pipeline(self.output, self.config)
        self.assertEqual(passages, self.passages)
        self.assertEqual(index.ntotal, 1)
        self.assertEqual(index.d, 768)

    def test_rejects_missing_artifact(self):
        self.passages_path.unlink()
        with self.assertRaises(FileNotFoundError):
            indexing._load_pipeline(self.output, self.config)

        self.write_passages(self.passages)
        self.index_path.unlink()
        with self.assertRaises(FileNotFoundError):
            indexing._load_pipeline(self.output, self.config)

    def test_rejects_invalid_passage_json(self):
        self.passages_path.write_text("{invalid", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Invalid passage JSON"):
            indexing._load_pipeline(self.output, self.config)

    def test_rejects_mismatched_configuration(self):
        with self.assertRaisesRegex(ValueError, "configuration"):
            indexing._load_pipeline(self.output, {**self.config, "chunk_size": 100})

    def test_rejects_invalid_passage_records(self):
        for passages in ([], [{"passage_id": "doc_a_p001"}]):
            with self.subTest(passages=passages):
                self.write_passages(passages)
                with self.assertRaises(ValueError):
                    indexing._load_pipeline(self.output, self.config)

    def test_rejects_duplicate_passage_ids(self):
        self.write_passages(self.passages * 2)
        with self.assertRaisesRegex(ValueError, "Duplicate saved passage ID"):
            indexing._load_pipeline(self.output, self.config)

    def test_rejects_mismatched_passage_count(self):
        self.write_passages(self.passages + [{**self.passages[0], "passage_id": "doc_a_p002"}])
        with self.assertRaisesRegex(ValueError, "vector count"):
            indexing._load_pipeline(self.output, self.config)

    def test_rejects_mismatched_vector_dimensions(self):
        indexing.save_index(indexing.build_index([[1.0, 0.0]]), self.index_path)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            indexing._load_pipeline(self.output, self.config)


class BuildOrLoadIndexTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.documents_dir = self.root / "documents"
        self.output = self.root / "out"
        self.documents_dir.mkdir()
        self.document = {
            "document_id": "doc_a",
            "title": "Example",
            "source_url": "https://example.org/a",
            "retrieved_at": "2026-12-19",
            "text": "First short paragraph.",
        }
        (self.documents_dir / "doc_a.json").write_text(
            json.dumps(self.document), encoding="utf-8"
        )
        self.vector = [1.0] + [0.0] * 767

    def build(self):
        with patch.object(indexing, "embed_passages", return_value=[self.vector]):
            return indexing.build_or_load_index(self.documents_dir, self.output)

    def test_builds_and_saves_both_artifacts_on_first_run(self):
        index, passages = self.build()

        self.assertEqual(index.ntotal, 1)
        self.assertEqual(passages[0]["text"], self.document["text"])
        stored = json.loads((self.output / indexing.PASSAGES_FILENAME).read_text())
        self.assertEqual(stored["passages"], passages)
        self.assertEqual(stored["config"]["chunk_size"], 250)
        self.assertTrue((self.output / indexing.INDEX_FILENAME).is_file())

    def test_reuses_existing_index_without_embedding(self):
        original_index, original_passages = self.build()
        with patch.object(indexing, "embed_passages") as embed:
            restored_index, restored_passages = indexing.build_or_load_index(
                self.documents_dir, self.output
            )

        embed.assert_not_called()
        self.assertEqual(restored_passages, original_passages)
        np.testing.assert_array_equal(restored_index.reconstruct(0), original_index.reconstruct(0))

    def test_explicit_rebuild_generates_new_embeddings(self):
        self.build()
        updated_vector = [0.0, 1.0] + [0.0] * 766
        with patch.object(indexing, "embed_passages", return_value=[updated_vector]) as embed:
            index, passages = indexing.build_or_load_index(
                self.documents_dir, self.output, rebuild=True
            )

        embed.assert_called_once_with(passages)
        np.testing.assert_array_equal(index.reconstruct(0), updated_vector)
        restored, _ = indexing.build_or_load_index(self.documents_dir, self.output)
        np.testing.assert_array_equal(restored.reconstruct(0), updated_vector)

    def test_detects_changed_chunking_parameters(self):
        self.build()
        with patch.object(indexing, "embed_passages") as embed:
            with self.assertRaisesRegex(ValueError, "configuration"):
                indexing.build_or_load_index(self.documents_dir, self.output, chunk_size=100)
        embed.assert_not_called()

    def test_detects_changed_document_directory(self):
        self.build()
        other = self.root / "other"
        other.mkdir()
        with self.assertRaisesRegex(ValueError, "configuration"):
            indexing.build_or_load_index(other, self.output)

    def test_rejects_partial_saved_artifacts(self):
        self.build()
        (self.output / indexing.PASSAGES_FILENAME).unlink()
        with patch.object(indexing, "embed_passages") as embed:
            with self.assertRaisesRegex(FileNotFoundError, "Incomplete"):
                indexing.build_or_load_index(self.documents_dir, self.output)
        embed.assert_not_called()

    def test_rebuild_recovers_partial_saved_artifacts(self):
        self.build()
        (self.output / indexing.PASSAGES_FILENAME).unlink()
        with patch.object(indexing, "embed_passages", return_value=[self.vector]):
            indexing.build_or_load_index(self.documents_dir, self.output, rebuild=True)

        self.assertTrue((self.output / indexing.PASSAGES_FILENAME).is_file())
        self.assertTrue((self.output / indexing.INDEX_FILENAME).is_file())

    def test_failed_publication_restores_previous_artifacts(self):
        self.build()
        paths = [self.output / name for name in (indexing.INDEX_FILENAME, indexing.PASSAGES_FILENAME)]
        previous = [path.read_bytes() for path in paths]
        original_replace = Path.replace

        def fail_passage_publication(source, target):
            if source.name == indexing.PASSAGES_FILENAME and Path(target) == paths[1]:
                raise OSError("Simulated publication failure")
            return original_replace(source, target)

        with (
            patch.object(indexing, "embed_passages", return_value=[self.vector]),
            patch.object(Path, "replace", autospec=True, side_effect=fail_passage_publication),
        ):
            with self.assertRaisesRegex(OSError, "publication failure"):
                indexing.build_or_load_index(self.documents_dir, self.output, rebuild=True)

        self.assertEqual([path.read_bytes() for path in paths], previous)


class IndexingCLITests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output = Path(self.directory.name)
        self.index = indexing.build_index([[1.0, 0.0], [0.0, 1.0], [3.0, 4.0]])
        self.passages = [
            {"document_id": "doc_a"},
            {"document_id": "doc_a"},
            {"document_id": "doc_b"},
        ]
        self.result = self.index, self.passages

    def test_passes_default_arguments_to_pipeline(self):
        with (
            patch.object(indexing, "build_or_load_index", return_value=self.result) as build,
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(indexing.main([]), 0)

        build.assert_called_once_with(
            documents_dir="data/documents",
            output_dir="data",
            chunk_size=250,
            overlap=40,
            rebuild=False,
        )

    def test_passes_custom_arguments_to_pipeline(self):
        with (
            patch.object(indexing, "build_or_load_index", return_value=self.result) as build,
            redirect_stdout(StringIO()),
        ):
            indexing.main([
                "--documents-dir", "other/documents",
                "--output-dir", str(self.output),
                "--chunk-size", "200",
                "--overlap", "30",
            ])

        build.assert_called_once_with(
            documents_dir="other/documents",
            output_dir=str(self.output),
            chunk_size=200,
            overlap=30,
            rebuild=False,
        )

    def test_enables_rebuild(self):
        with (
            patch.object(indexing, "build_or_load_index", return_value=self.result) as build,
            redirect_stdout(StringIO()),
        ):
            indexing.main(["--rebuild", "--output-dir", str(self.output)])

        self.assertTrue(build.call_args.kwargs["rebuild"])

    def test_reports_built_action(self):
        output = StringIO()
        with (
            patch.object(indexing, "build_or_load_index", return_value=self.result),
            redirect_stdout(output),
        ):
            self.assertEqual(indexing.main(["--output-dir", str(self.output)]), 0)

        self.assertIn("Action: BUILT", output.getvalue())

    def test_reports_loaded_action(self):
        (self.output / indexing.INDEX_FILENAME).touch()
        (self.output / indexing.PASSAGES_FILENAME).touch()
        output = StringIO()
        with (
            patch.object(indexing, "build_or_load_index", return_value=self.result),
            redirect_stdout(output),
        ):
            self.assertEqual(indexing.main(["--output-dir", str(self.output)]), 0)

        self.assertIn("Action: LOADED", output.getvalue())

    def test_reports_summary_counts_and_artifact_paths(self):
        output = StringIO()
        with (
            patch.object(indexing, "build_or_load_index", return_value=self.result),
            redirect_stdout(output),
        ):
            indexing.main(["--output-dir", str(self.output)])

        for expected in (
            "Status: SUCCESS",
            "Documents: 2",
            "Passages: 3",
            "Vectors: 3",
            "Embedding dimensions: 2",
            "Chunk size: 250",
            "Overlap: 40",
            indexing.MODEL_NAME,
            str(self.output / indexing.PASSAGES_FILENAME),
            str(self.output / indexing.INDEX_FILENAME),
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, output.getvalue())

    def test_returns_nonzero_status_and_logs_failure(self):
        with (
            patch.object(indexing, "build_or_load_index", side_effect=RuntimeError("Ollama unavailable")),
            self.assertLogs(indexing.logger, level="ERROR") as captured,
        ):
            self.assertEqual(indexing.main(["--output-dir", str(self.output)]), 1)

        self.assertIn("Ollama unavailable", "\n".join(captured.output))

    def test_help_lists_options_and_offline_test_command(self):
        output = StringIO()
        with (
            patch.object(indexing, "build_or_load_index") as build,
            redirect_stdout(output),
            self.assertRaises(SystemExit) as exit_context,
        ):
            indexing.main(["--help"])

        self.assertEqual(exit_context.exception.code, 0)
        build.assert_not_called()
        for expected in ("--documents-dir", "--output-dir", "--chunk-size", "--overlap", "--rebuild", "unittest discover -s tests -v"):
            with self.subTest(expected=expected):
                self.assertIn(expected, output.getvalue())
