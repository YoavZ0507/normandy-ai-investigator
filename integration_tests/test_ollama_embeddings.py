"""Integration test for the real local Ollama embedding model.

Run with: python3 -m integration_tests.test_ollama_embeddings -v
"""

import logging
import math
import unittest

from investigator.embeddings import (
    EMBEDDING_DIMENSIONS,
    MODEL_NAME,
    embed_passages,
    embed_query,
)


logger = logging.getLogger(__name__)
PASSAGES = [
    {
        "title": "Military command in Normandy",
        "text": "Allied commanders in Normandy organized armies, corps, and infantry divisions within a military chain of command.",
    },
    {
        "title": "Baking bread",
        "text": "To bake bread, combine flour, water, yeast, and salt. Let the dough rise before baking.",
    },
]
QUESTION = "How were Allied military formations organized in Normandy?"


class OllamaEmbeddingIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.passage_vectors = embed_passages(PASSAGES)
        cls.query_vector = embed_query(QUESTION)

    def test_returns_one_vector_per_input(self):
        self.assertEqual(len(self.passage_vectors), len(PASSAGES))
        self.assertIsInstance(self.query_vector, list)

    def test_vectors_have_valid_dimensions_and_values(self):
        for index, vector in enumerate([*self.passage_vectors, self.query_vector]):
            with self.subTest(vector=index):
                self.assertEqual(len(vector), EMBEDDING_DIMENSIONS)
                self.assertTrue(all(math.isfinite(value) for value in vector))
                self.assertGreater(math.hypot(*vector), 0.0)

    def test_relevant_passage_has_higher_cosine_similarity(self):
        query_norm = math.hypot(*self.query_vector)
        scores = [
            math.fsum(a * b for a, b in zip(self.query_vector, vector))
            / (query_norm * math.hypot(*vector))
            for vector in self.passage_vectors
        ]

        logger.info(
            "Model %s cosine scores: Normandy=%.6f, baking=%.6f",
            MODEL_NAME,
            scores[0],
            scores[1],
        )
        self.assertGreater(scores[0], scores[1])


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    unittest.main()
