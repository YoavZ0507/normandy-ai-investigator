"""Integration tests for the complete local FAISS index lifecycle.

Run with: .venv/bin/python -m integration_tests.test_vector_index -v
"""

import logging
import tempfile
import unittest
from pathlib import Path

from investigator.vector_index import build_index, load_index, save_index, search


logger = logging.getLogger(__name__)


class VectorIndexIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        vectors = [[0.0, 2.0], [3.0, 4.0], [1.0, 0.0]]
        query = [3.0, 0.0]
        cls.index = build_index(vectors)
        cls.before = search(cls.index, query, top_k=3)

        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        path = Path(directory.name) / "vector_index.faiss"

        save_index(cls.index, path)
        cls.restored = load_index(path)
        cls.after = search(cls.restored, query, top_k=3)

        logger.info("Search before reload: %s", cls.before)
        logger.info("Search after reload: %s", cls.after)

    def test_preserves_index_count_and_dimensions(self):
        self.assertEqual(self.restored.ntotal, self.index.ntotal)
        self.assertEqual(self.restored.d, self.index.d)
        self.assertEqual(self.restored.ntotal, 3)
        self.assertEqual(self.restored.d, 2)

    def test_search_results_are_identical_after_reload(self):
        self.assertEqual(self.after, self.before)

    def test_search_matches_expected_cosine_ranking(self):
        self.assertEqual([result["position"] for result in self.after], [2, 1, 0])

        for result, expected_score in zip(self.after, [1.0, 0.6, 0.0], strict=True):
            with self.subTest(position=result["position"]):
                self.assertAlmostEqual(result["score"], expected_score, places=6)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    unittest.main()
