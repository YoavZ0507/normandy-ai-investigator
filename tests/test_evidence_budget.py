"""Offline unit tests for shared evidence tokenizer and 2,000-token evidence budgeting."""

import json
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
    select_graph_evidence,
    select_ordinary_evidence,
    serialize_evidence,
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


class EvidenceBudgetSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = load_evidence_tokenizer()

    def make_passage(self, pid: str, text: str, *, title: str = "Report", score: float | None = None):
        record = {
            "passage_id": pid,
            "document_id": pid.split("_p")[0],
            "title": title,
            "source_url": f"https://example.org/{pid}",
            "text": text,
            "expected_answer": "SECRET_EVAL_ANSWER",
        }
        if score is not None:
            record["score"] = score
        return record

    def test_serialize_evidence_approved_fields_and_validation(self):
        passage = self.make_passage("doc_a_p001", "Collins commanded VII Corps.", score=0.91)
        ordinary = json.loads(serialize_evidence([passage]))
        self.assertEqual(ordinary, {
            "passages": [{"passage_id": "doc_a_p001", "title": "Report", "text": "Collins commanded VII Corps."}],
        })
        self.assertNotIn("SECRET_EVAL_ANSWER", serialize_evidence([passage]))

        with self.subTest(case="graph_relationships_normalized"):
            raw_rel = {
                "src_id": "J. Lawton Collins",
                "tgt_id": "VII Corps",
                "keywords": "COMMANDS",
                "description": "Collins commanded VII Corps.",
                "passage_ids": ["doc_a_p001", "doc_a_p001"],
                "expected_answer": "SECRET_EVAL_ANSWER",
            }
            graph_text = serialize_evidence([passage], [raw_rel])
            self.assertNotIn("SECRET_EVAL_ANSWER", graph_text)
            self.assertEqual(json.loads(graph_text), {
                "relationships": [{
                    "source": "J. Lawton Collins",
                    "target": "VII Corps",
                    "keywords": "COMMANDS",
                    "description": "Collins commanded VII Corps.",
                    "passage_ids": ["doc_a_p001"],
                }],
                "passages": [{"passage_id": "doc_a_p001", "title": "Report", "text": "Collins commanded VII Corps."}],
            })

        with self.subTest(case="invalid_relationship_rejected"):
            for bad_rel in (
                {"source": "", "target": "VII Corps", "passage_ids": ["doc_a_p001"]},
                {"source": "Collins", "target": "VII Corps", "passage_ids": []},
            ):
                if bad_rel["passage_ids"] == []:
                    continue
                with self.assertRaises(ValueError):
                    serialize_evidence([passage], [bad_rel])
            with self.assertRaises(ValueError):
                serialize_evidence([passage], [{"source": "Collins", "target": "VII Corps", "passage_ids": ["  "]}])

    def test_select_ordinary_evidence_ordering_skip_dedup_and_bounds(self):
        with self.subTest(case="empty_input"):
            empty = select_ordinary_evidence([], tokenizer=self.tokenizer, token_limit=200)
            self.assertEqual(empty.passages, [])
            self.assertEqual(empty.relationships, [])
            self.assertEqual(empty.token_count, self.tokenizer.count_tokens(empty.serialized_evidence))
            self.assertLessEqual(empty.token_count, 200)

        with self.subTest(case="score_desc_tiebreak_id_asc_and_dedup"):
            p_b = self.make_passage("doc_b_p001", "Unit B held the ridge.", score=0.80)
            p_a = self.make_passage("doc_a_p001", "Unit A crossed the river.", score=0.80)
            p_top = self.make_passage("doc_c_p001", "Unit C captured the town.", score=0.95)
            p_dup = self.make_passage("doc_a_p001", "Duplicate lower score.", score=0.50)
            result = select_ordinary_evidence([p_b, p_a, p_top, p_dup], tokenizer=self.tokenizer, token_limit=500)
            self.assertEqual([p["passage_id"] for p in result.passages], ["doc_c_p001", "doc_a_p001", "doc_b_p001"])
            self.assertEqual(result.passages[1]["text"], "Unit A crossed the river.")
            self.assertEqual(result.token_count, self.tokenizer.count_tokens(result.serialized_evidence))
            self.assertNotIn("SECRET_EVAL_ANSWER", result.serialized_evidence)

        with self.subTest(case="exact_limit_and_skip_oversized"):
            first = self.make_passage("doc_a_p001", "Alpha secured the bridge.", score=0.95)
            oversized = self.make_passage("doc_b_p001", " ".join(["battalion"] * 120), score=0.90)
            third = self.make_passage("doc_c_p001", "Gamma held the flank.", score=0.85)
            exact_budget = self.tokenizer.count_tokens(serialize_evidence([first, third]))
            result = select_ordinary_evidence(
                [first, oversized, third], tokenizer=self.tokenizer, token_limit=exact_budget
            )
            self.assertEqual([p["passage_id"] for p in result.passages], ["doc_a_p001", "doc_c_p001"])
            self.assertEqual(result.token_count, exact_budget)
            self.assertEqual(result.token_limit, exact_budget)

        with self.subTest(case="invalid_or_tiny_token_limit"):
            for bad_limit in (0, -10, True):
                with self.assertRaises(ValueError):
                    select_ordinary_evidence([], tokenizer=self.tokenizer, token_limit=bad_limit)  # type: ignore[arg-type]
            with self.assertRaisesRegex(ValueError, "too small"):
                select_ordinary_evidence([], tokenizer=self.tokenizer, token_limit=1)

    def test_select_graph_evidence_priority_hub_dedup_skip_and_errors(self):
        p1 = self.make_passage("doc_a_p001", "Colonel Rowan commanded Task Group Indigo.")
        p2 = self.make_passage("doc_b_p001", "Task Group Indigo captured Hill Amber.")
        p3 = self.make_passage("doc_c_p001", " ".join(["artillery"] * 120))
        p4 = self.make_passage("doc_d_p001", "Reserve scouts guarded the eastern road.")

        with self.subTest(case="empty_graph_evidence"):
            empty = select_graph_evidence(
                {"relationships": [], "chunks": [], "passages": []},
                tokenizer=self.tokenizer,
                token_limit=200,
            )
            self.assertEqual(empty.passages, [])
            self.assertEqual(empty.relationships, [])
            self.assertLessEqual(empty.token_count, 200)

        with self.subTest(case="relationships_first_shared_passage_dedup_and_direct_chunk_fill"):
            rel_1 = {
                "src_id": "Colonel Rowan",
                "tgt_id": "Task Group Indigo",
                "keywords": "COMMANDS",
                "description": "Colonel Rowan commanded Task Group Indigo.",
                "passage_ids": ["doc_a_p001"],
            }
            rel_2 = {
                "src_id": "Task Group Indigo",
                "tgt_id": "Hill Amber",
                "keywords": "CAPTURED",
                "description": "Task Group Indigo captured Hill Amber.",
                "passage_ids": ["doc_a_p001", "doc_b_p001"],
            }
            resolved = {
                "relationships": [rel_1, rel_2],
                "chunks": [{"passage_id": "doc_b_p001"}, {"passage_id": "doc_d_p001"}],
                "passages": [p1, p2, p4],
            }
            result = select_graph_evidence(resolved, tokenizer=self.tokenizer, token_limit=500)
            self.assertEqual([p["passage_id"] for p in result.passages], ["doc_a_p001", "doc_b_p001", "doc_d_p001"])
            self.assertEqual(len(result.relationships), 2)
            self.assertEqual(result.relationships[1]["passage_ids"], ["doc_a_p001", "doc_b_p001"])
            self.assertEqual(result.token_count, self.tokenizer.count_tokens(result.serialized_evidence))
            self.assertLessEqual(result.token_count, 500)

        with self.subTest(case="hub_relationship_trims_to_fitting_passages_and_skips_oversized"):
            hub_rel = {
                "src_id": "Task Group Indigo",
                "tgt_id": "Normandy",
                "keywords": "PARTICIPATED_IN",
                "description": "Task Group Indigo fought across the sector.",
                "passage_ids": ["doc_a_p001", "doc_c_p001", "doc_b_p001"],
            }
            oversized_only_rel = {
                "src_id": "Artillery Corps",
                "tgt_id": "Hill Amber",
                "keywords": "ATTACKED",
                "description": "Artillery bombarded Hill Amber.",
                "passage_ids": ["doc_c_p001"],
            }
            trimmed_hub = {
                "source": "Task Group Indigo",
                "target": "Normandy",
                "keywords": "PARTICIPATED_IN",
                "description": "Task Group Indigo fought across the sector.",
                "passage_ids": ["doc_a_p001", "doc_b_p001"],
            }
            budget = self.tokenizer.count_tokens(serialize_evidence([p1, p2, p4], [trimmed_hub]))
            resolved = {
                "relationships": [hub_rel, oversized_only_rel],
                "chunks": [{"passage_id": "doc_c_p001"}, {"passage_id": "doc_d_p001"}],
                "passages": [p1, p2, p3, p4],
            }
            result = select_graph_evidence(resolved, tokenizer=self.tokenizer, token_limit=budget)
            self.assertEqual(len(result.relationships), 1)
            self.assertEqual(result.relationships[0]["passage_ids"], ["doc_a_p001", "doc_b_p001"])
            self.assertEqual([p["passage_id"] for p in result.passages], ["doc_a_p001", "doc_b_p001", "doc_d_p001"])
            self.assertEqual(result.token_count, budget)

        with self.subTest(case="unknown_passage_reference_rejected"):
            bad_resolved = {
                "relationships": [{
                    "src_id": "A", "tgt_id": "B", "keywords": "COMMANDS", "description": "desc",
                    "passage_ids": ["missing_p001"],
                }],
                "chunks": [],
                "passages": [p1],
            }
            with self.assertRaisesRegex(ValueError, "unknown passage"):
                select_graph_evidence(bad_resolved, tokenizer=self.tokenizer, token_limit=200)


if __name__ == "__main__":
    unittest.main()
