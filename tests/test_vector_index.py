"""Unit tests for building a real, local FAISS index."""

import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np

from investigator.vector_index import build_index, search, save_index


class BuildIndexTests(unittest.TestCase):
    def setUp(self):
        self.vectors = [[3.0, 4.0], [1.0, 0.0], [0.0, 2.0]]

    def test_builds_inner_product_index(self):
        self.assertIsInstance(build_index(self.vectors), faiss.IndexFlatIP)

    def test_stores_all_vectors(self):
        self.assertEqual(build_index(self.vectors).ntotal, 3)

    def test_preserves_vector_dimensions(self):
        self.assertEqual(build_index(self.vectors).d, 2)

    def test_normalizes_vectors(self):
        index = build_index(self.vectors)
        np.testing.assert_allclose(index.reconstruct(0), [0.6, 0.8], atol=1e-6)

    def test_preserves_vector_order(self):
        index = build_index(self.vectors)
        expected = [[0.6, 0.8], [1.0, 0.0], [0.0, 1.0]]
        for position, vector in enumerate(expected):
            with self.subTest(position=position):
                np.testing.assert_allclose(index.reconstruct(position), vector, atol=1e-6)

    def test_does_not_modify_original_vectors(self):
        original_list = [vector.copy() for vector in self.vectors]
        build_index(self.vectors)
        self.assertEqual(self.vectors, original_list)

        array = np.array(self.vectors, dtype=np.float32)
        original_array = array.copy()
        build_index(array)
        np.testing.assert_array_equal(array, original_array)

    def test_rejects_empty_input(self):
        for vectors in ([], [[]]):
            with self.subTest(vectors=vectors):
                with self.assertRaises(ValueError):
                    build_index(vectors)

    def test_rejects_mismatched_dimensions(self):
        with self.assertRaises(ValueError):
            build_index([[1.0, 2.0], [3.0]])

    def test_rejects_zero_vector(self):
        with self.assertRaisesRegex(ValueError, "Zero vectors"):
            build_index([[1.0, 0.0], [0.0, 0.0]])

    def test_rejects_nonfinite_vectors(self):
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "finite"):
                    build_index([[1.0, value]])


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.index = build_index([[0.0, 2.0], [3.0, 4.0], [1.0, 0.0]])

    def test_ranks_results_by_descending_similarity(self):
        results = search(self.index, [1.0, 0.0], top_k=3)
        self.assertEqual([result["position"] for result in results], [2, 1, 0])

    def test_returns_expected_cosine_scores_for_nonnormalized_query(self):
        results = search(self.index, [3.0, 0.0], top_k=3)
        np.testing.assert_allclose([result["score"] for result in results], [1.0, 0.6, 0.0], atol=1e-6)

    def test_respects_requested_top_k(self):
        results = search(self.index, [1.0, 0.0], top_k=2)
        self.assertEqual([result["position"] for result in results], [2, 1])

    def test_limits_top_k_to_available_vectors(self):
        results = search(self.index, [1.0, 0.0], top_k=10)
        self.assertEqual([result["position"] for result in results], [2, 1, 0])

    def test_rejects_mismatched_query_dimensions(self):
        with self.assertRaisesRegex(ValueError, "dimensions"):
            search(self.index, [1.0, 0.0, 0.0])

    def test_rejects_zero_query_vector(self):
        with self.assertRaisesRegex(ValueError, "Zero vectors"):
            search(self.index, [0.0, 0.0])

    def test_rejects_invalid_top_k(self):
        for top_k in (0, -1, 1.5, True):
            with self.subTest(top_k=top_k):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    search(self.index, [1.0, 0.0], top_k=top_k)

    def test_does_not_modify_query_vector(self):
        query = np.array([3.0, 0.0], dtype=np.float32)
        original = query.copy()
        search(self.index, query)
        np.testing.assert_array_equal(query, original)

    def test_returns_no_results_for_empty_index(self):
        empty_index = faiss.IndexFlatIP(2)
        self.assertEqual(search(empty_index, [1.0, 0.0]), [])

    def test_rejects_nonfinite_query_vector(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            search(self.index, [1.0, float("nan")])


class SaveIndexTests(unittest.TestCase):
    def setUp(self):
        self.index = build_index([[3.0, 4.0], [1.0, 0.0]])
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "vector_index.faiss"

    def test_creates_index_file(self):
        save_index(self.index, self.path)
        self.assertTrue(self.path.is_file())
        self.assertGreater(self.path.stat().st_size, 0)

    def test_creates_missing_parent_directory(self):
        path = self.path.parent / "nested" / "index.faiss"
        save_index(self.index, path)
        self.assertTrue(path.is_file())

    def test_saved_index_is_readable_by_faiss(self):
        save_index(self.index, self.path)
        restored = faiss.read_index(str(self.path))
        self.assertIsInstance(restored, faiss.IndexFlatIP)

    def test_preserves_index_contents(self):
        save_index(self.index, self.path)
        restored = faiss.read_index(str(self.path))
        self.assertEqual(restored.d, self.index.d)
        self.assertEqual(restored.ntotal, self.index.ntotal)
        for position in range(self.index.ntotal):
            with self.subTest(position=position):
                np.testing.assert_array_equal(
                    restored.reconstruct(position), self.index.reconstruct(position)
                )

    def test_failed_write_preserves_previous_index(self):
        save_index(self.index, self.path)
        previous_contents = self.path.read_bytes()

        with patch("investigator.vector_index.faiss.write_index", side_effect=RuntimeError("Write failed")):
            with self.assertRaisesRegex(RuntimeError, "Write failed"):
                save_index(self.index, self.path)

        self.assertEqual(self.path.read_bytes(), previous_contents)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
