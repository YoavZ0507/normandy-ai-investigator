"""Integration tests for the indexing pipeline with a mocked Ollama HTTP service.

Run with: .venv/bin/python -m integration_tests.test_indexing_pipeline -v
"""

import io
import json
import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from investigator import embeddings
from investigator.indexing import build_or_load_index
from investigator.vector_index import search


logger = logging.getLogger(__name__)


class IndexingPipelineIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        root = Path(directory.name)
        cls.documents_dir = root / "documents"
        cls.output_dir = root / "index"
        cls.documents_dir.mkdir()

        cls.documents = [
            {
                "document_id": "doc_a",
                "title": "Normandy",
                "source_url": "https://example.org/normandy",
                "retrieved_at": "2026-12-19",
                "text": "VII Corps command structure.\n\nHarbor logistics near Cherbourg.",
            },
            {
                "document_id": "doc_b",
                "title": "Baking",
                "source_url": "https://example.org/baking",
                "retrieved_at": "2026-12-19",
                "text": "Bread uses yeast.",
            },
        ]
        for document in reversed(cls.documents):
            (cls.documents_dir / f"{document['document_id']}.json").write_text(
                json.dumps(document), encoding="utf-8"
            )

        cls.passage_inputs = [
            "title: Normandy | text: VII Corps command structure.",
            "title: Normandy | text: Harbor logistics near Cherbourg.",
            "title: Baking | text: Bread uses yeast.",
        ]
        cls.question = "How was VII Corps organized?"
        cls.query_input = f"task: question answering | query: {cls.question}"
        cls.vectors = [
            [1.0, 0.0] + [0.0] * 766,
            [0.6, 0.8] + [0.0] * 766,
            [0.0, 1.0] + [0.0] * 766,
        ]
        responses = dict(zip(cls.passage_inputs, cls.vectors, strict=True))
        responses[cls.query_input] = cls.vectors[0]
        cls.requests = []

        def fake_ollama(request, **kwargs):
            body = json.loads(request.data)
            cls.requests.append(body)
            return io.BytesIO(json.dumps({
                "embeddings": [responses[text] for text in body["input"]]
            }).encode("utf-8"))

        with patch.object(embeddings, "urlopen", side_effect=fake_ollama):
            cls.first_index, cls.first_passages = build_or_load_index(
                cls.documents_dir, cls.output_dir, chunk_size=4, overlap=0
            )
            cls.requests_after_build = len(cls.requests)

            cls.loaded_index, cls.loaded_passages = build_or_load_index(
                cls.documents_dir, cls.output_dir, chunk_size=4, overlap=0
            )
            cls.requests_after_reload = len(cls.requests)

            query_vector = embeddings.embed_query(cls.question)
            cls.results = search(cls.loaded_index, query_vector, top_k=3)

    def test_builds_passages_in_source_order(self):
        self.assertEqual(
            [passage["passage_id"] for passage in self.first_passages],
            ["doc_a_p001", "doc_a_p002", "doc_b_p001"],
        )
        self.assertEqual(
            [passage["text"] for passage in self.first_passages],
            ["VII Corps command structure.", "Harbor logistics near Cherbourg.", "Bread uses yeast."],
        )
        for passage in self.first_passages:
            original = next(
                document for document in self.documents
                if document["document_id"] == passage["document_id"]
            )
            self.assertIn(passage["text"], original["text"])
            self.assertEqual(passage["source_url"], original["source_url"])

    def test_requests_embeddings_for_passages_in_order(self):
        self.assertEqual(self.requests_after_build, 1)
        self.assertEqual(self.requests[0]["model"], embeddings.MODEL_NAME)
        self.assertEqual(self.requests[0]["input"], self.passage_inputs)
        self.assertFalse(self.requests[0]["truncate"])
        for position, vector in enumerate(self.vectors):
            with self.subTest(position=position):
                np.testing.assert_allclose(
                    self.first_index.reconstruct(position), vector, atol=1e-6
                )

    def test_persists_and_reloads_matching_artifacts(self):
        self.assertTrue((self.output_dir / "passages.json").is_file())
        self.assertTrue((self.output_dir / "vector_index.faiss").is_file())
        self.assertEqual(self.first_passages, self.loaded_passages)
        self.assertEqual(self.loaded_index.ntotal, len(self.loaded_passages))
        self.assertEqual(self.loaded_index.d, embeddings.EMBEDDING_DIMENSIONS)
        for position in range(self.first_index.ntotal):
            np.testing.assert_array_equal(
                self.first_index.reconstruct(position),
                self.loaded_index.reconstruct(position),
            )

    def test_reload_does_not_request_embeddings(self):
        self.assertEqual(self.requests_after_reload, self.requests_after_build)

    def test_query_returns_expected_passages_and_scores(self):
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.requests[-1]["input"], [self.query_input])
        self.assertEqual([result["position"] for result in self.results], [0, 1, 2])
        np.testing.assert_allclose(
            [result["score"] for result in self.results], [1.0, 0.6, 0.0], atol=1e-6
        )
        best = self.loaded_passages[self.results[0]["position"]]
        self.assertEqual(best["passage_id"], "doc_a_p001")
        self.assertEqual(best["text"], "VII Corps command structure.")
        logger.info("Mocked pipeline search results: %s", self.results)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    unittest.main()
