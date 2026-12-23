"""Offline unit tests for shared evidence tokenizer loading and counting."""

from pathlib import Path
import tempfile
import unittest

from investigator.evidence_budget import (
    DEFAULT_TOKENIZER_PATH,
    EVIDENCE_TOKEN_LIMIT,
    TOKENIZER_NAME,
    TOKENIZER_REVISION,
    count_evidence_tokens,
    load_evidence_tokenizer,
)
from investigator.indexing import load_documents


class EvidenceTokenizerTests(unittest.TestCase):
    def test_load_evidence_tokenizer_valid_and_error_cases(self):
        tokenizer = load_evidence_tokenizer()
        self.assertEqual(tokenizer.name, TOKENIZER_NAME)
        self.assertEqual(tokenizer.revision, TOKENIZER_REVISION)
        self.assertFalse(tokenizer.is_estimate)
        self.assertEqual(tokenizer.path, DEFAULT_TOKENIZER_PATH.resolve())
        self.assertEqual(tokenizer.display_name(), TOKENIZER_NAME)

        with self.subTest(case="estimate_label"):
            estimated = load_evidence_tokenizer(is_estimate=True)
            self.assertEqual(estimated.display_name(), f"{TOKENIZER_NAME} (estimate)")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with self.subTest(case="missing_file"):
                with self.assertRaises(FileNotFoundError):
                    load_evidence_tokenizer(tmp_dir / "missing.json")

            with self.subTest(case="corrupt_file"):
                broken = tmp_dir / "broken.json"
                broken.write_text("{not valid json", encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_evidence_tokenizer(broken)

    def test_count_tokens_boundaries_and_corpus_exceeds_limit(self):
        tokenizer = load_evidence_tokenizer()

        for case, text, expected in (
            ("empty", "", 0),
            ("sample_question", "Who commanded VII Corps during the capture of Cherbourg?", 11),
        ):
            with self.subTest(case=case):
                self.assertEqual(tokenizer.count_tokens(text), expected)
                self.assertEqual(count_evidence_tokens(text, tokenizer), expected)

        with self.subTest(case="deterministic_repeat"):
            sample = "Major General J. Lawton Collins commanded VII Corps in June 1944."
            self.assertEqual(tokenizer.count_tokens(sample), tokenizer.count_tokens(sample))

        with self.subTest(case="non_string_rejected"):
            with self.assertRaises(TypeError):
                tokenizer.count_tokens(None)  # type: ignore[arg-type]

        with self.subTest(case="full_collection_exceeds_2000_tokens"):
            documents_dir = Path(__file__).resolve().parents[1] / "data" / "documents"
            documents = load_documents(documents_dir)
            total_tokens = sum(tokenizer.count_tokens(doc["text"]) for doc in documents)
            self.assertEqual(len(documents), 12)
            self.assertGreater(total_tokens, EVIDENCE_TOKEN_LIMIT)


if __name__ == "__main__":
    unittest.main()
