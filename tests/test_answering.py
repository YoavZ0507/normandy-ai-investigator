"""Offline unit tests for answering prompt construction and response parsing."""

import json
import unittest
from unittest.mock import patch

from investigator import answering
from investigator.answering import FIXED_ANSWER_INSTRUCTIONS, build_prompt, parse_response
from investigator.citations import resolve_citations
from investigator.evidence_budget import (
    BudgetedEvidence,
    load_evidence_tokenizer,
    select_graph_evidence,
    select_ordinary_evidence,
    serialize_evidence,
)


def parse_prompt_sections(prompt: str) -> tuple[str, str, str, dict]:
    """Split a prompt into instructions, question, raw evidence JSON, and parsed evidence."""
    instructions, rest = prompt.split("\n\nQuestion:\n", 1)
    question, raw_evidence = rest.split("\n\nEvidence (JSON):\n", 1)
    return instructions, question, raw_evidence, json.loads(raw_evidence)


class BuildPromptTests(unittest.TestCase):
    def setUp(self):
        self.question = "Who commanded VII Corps?"
        self.passages = [
            {
                "passage_id": "doc_001_p001",
                "title": "Battle of Cherbourg",
                "source_url": "https://example.org/cherbourg",
                "text": 'The VII Corps advanced toward "Cherbourg".',
                "score": 0.92,
            },
            {
                "passage_id": "doc_002_p003",
                "title": "Order of Battle",
                "source_url": "https://example.org/oob",
                "text": "Collins commanded VII Corps.\nThe corps was part of First Army.",
                "score": 0.84,
            },
        ]

    def test_includes_original_question(self):
        prompt = build_prompt(self.question, self.passages)
        _, question, _, _ = parse_prompt_sections(prompt)
        self.assertEqual(question, self.question)

    def test_includes_all_passage_texts_and_titles(self):
        self.passages[0]["expected_answer"] = "Evaluation answer must not be included"
        prompt = build_prompt(self.question, self.passages)
        _, _, _, evidence = parse_prompt_sections(prompt)
        passages = evidence["passages"]
        self.assertEqual(len(passages), len(self.passages))
        self.assertEqual([item["text"] for item in passages], [item["text"] for item in self.passages])
        self.assertEqual([item["title"] for item in passages], [item["title"] for item in self.passages])
        self.assertNotIn("Evaluation answer must not be included", prompt)

    def test_preserves_passage_ids_and_their_associated_text(self):
        prompt = build_prompt(self.question, self.passages)
        _, _, _, evidence = parse_prompt_sections(prompt)
        self.assertEqual(
            [(item["passage_id"], item["text"]) for item in evidence["passages"]],
            [(item["passage_id"], item["text"]) for item in self.passages],
        )

    def test_instructs_model_to_use_evidence_and_explain_uncertainty(self):
        prompt = build_prompt(self.question, self.passages)
        instructions, _, _, _ = parse_prompt_sections(prompt)
        self.assertEqual(instructions, FIXED_ANSWER_INSTRUCTIONS)
        self.assertIn("using only the supplied evidence", instructions)
        self.assertIn("If information is missing or unclear", instructions)
        self.assertIn("If passages disagree", instructions)
        self.assertIn("Cite only supplied passage IDs", instructions)

    def test_defines_json_response_format(self):
        prompt = build_prompt(self.question, self.passages)
        self.assertIn("Return only a valid JSON object", prompt)
        self.assertIn('Response format: {"answer": "...", "citation_ids": []}', prompt)
        self.assertIn("array of strings", prompt)

    def test_handles_empty_passages(self):
        prompt = build_prompt(self.question, [])
        _, _, _, evidence = parse_prompt_sections(prompt)
        self.assertEqual(evidence, {"passages": []})
        self.assertIn("explain that no evidence is available", prompt)
        self.assertIn("Use an empty citation_ids list", prompt)

    def test_rejects_empty_question(self):
        for question in ("", " \n\t"):
            with self.subTest(question=question):
                with self.assertRaisesRegex(ValueError, "question must not be empty"):
                    build_prompt(question, self.passages)

    def test_shared_budgeted_evidence_contract_for_ordinary_and_graph_modes(self):
        tokenizer = load_evidence_tokenizer()
        ordinary_budgeted = select_ordinary_evidence(self.passages, tokenizer=tokenizer, token_limit=2000)
        graph_resolved = {
            "relationships": [{
                "src_id": "J. Lawton Collins",
                "tgt_id": "VII Corps",
                "keywords": "COMMANDS",
                "description": "Collins commanded VII Corps.",
                "passage_ids": ["doc_002_p003"],
            }],
            "chunks": [{"passage_id": "doc_001_p001"}],
            "passages": self.passages,
        }
        graph_budgeted = select_graph_evidence(graph_resolved, tokenizer=tokenizer, token_limit=2000)

        ordinary_prompt = build_prompt(self.question, ordinary_budgeted)
        graph_prompt = build_prompt(self.question, graph_budgeted)
        ord_instr, ord_q, ord_raw, ord_data = parse_prompt_sections(ordinary_prompt)
        grp_instr, grp_q, grp_raw, grp_data = parse_prompt_sections(graph_prompt)

        self.assertEqual(ord_instr, grp_instr)
        self.assertEqual(ord_q, self.question)
        self.assertEqual(grp_q, self.question)
        self.assertEqual(ord_raw, ordinary_budgeted.serialized_evidence)
        self.assertEqual(grp_raw, graph_budgeted.serialized_evidence)
        self.assertEqual(tokenizer.count_tokens(ord_raw), ordinary_budgeted.token_count)
        self.assertEqual(tokenizer.count_tokens(grp_raw), graph_budgeted.token_count)
        self.assertNotIn("relationships", ord_data)
        self.assertEqual(len(grp_data["relationships"]), 1)

        with self.subTest(case="citations_only_validate_against_budgeted_passages"):
            one_passage_limit = tokenizer.count_tokens(serialize_evidence([self.passages[0]]))
            tight = select_ordinary_evidence(self.passages, tokenizer=tokenizer, token_limit=one_passage_limit)
            self.assertEqual([p["passage_id"] for p in tight.passages], ["doc_001_p001"])
            self.assertEqual(len(resolve_citations(["doc_001_p001"], tight.passages)), 1)
            with self.assertRaisesRegex(ValueError, "was not retrieved"):
                resolve_citations(["doc_002_p003"], tight.passages)

        with self.subTest(case="rejects_invalid_budgeted_evidence_usage"):
            with self.assertRaises(ValueError):
                build_prompt(self.question, ordinary_budgeted, relationships=[])
            over_budget = BudgetedEvidence(
                passages=self.passages,
                relationships=[],
                serialized_evidence=ordinary_budgeted.serialized_evidence,
                token_count=2001,
                token_limit=2000,
                tokenizer_name=tokenizer.display_name(),
                is_estimate=False,
            )
            with self.assertRaisesRegex(ValueError, "exceeds limit"):
                build_prompt(self.question, over_budget)


class ParseResponseTests(unittest.TestCase):
    def test_parses_valid_answer_with_multiple_citations(self):
        expected = {
            "answer": "Collins commanded VII Corps.",
            "citation_ids": ["doc_001_p001", "doc_002_p003"],
        }
        response = json.dumps({**expected, "extra": "ignored"})
        self.assertEqual(parse_response(response), expected)

    def test_accepts_an_answer_without_supporting_citations(self):
        expected = {"answer": "The passages do not identify the commander.", "citation_ids": []}
        self.assertEqual(parse_response(json.dumps(expected)), expected)

    def test_rejects_invalid_json(self):
        for response in ("", "not JSON", '{"answer":', '```json\n{}\n```'):
            with self.subTest(response=response):
                with self.assertRaisesRegex(ValueError, "not valid JSON"):
                    parse_response(response)

    def test_logs_json_error_location_without_response_text(self):
        response = '{"answer": "private incomplete answer'
        with self.assertLogs(answering.logger, level="ERROR") as logs:
            with self.assertRaisesRegex(ValueError, "not valid JSON"):
                parse_response(response)

        output = "\n".join(logs.output)
        self.assertIn("line=1", output)
        self.assertIn("column=12", output)
        self.assertIn(f"response_chars={len(response)}", output)
        self.assertIn("markdown_fence=False", output)
        self.assertNotIn("private incomplete answer", output)

    def test_rejects_non_object_json(self):
        for payload in ([], "answer", 42, None):
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "must be a JSON object"):
                    parse_response(json.dumps(payload))

    def test_rejects_missing_required_fields(self):
        for payload in ({}, {"answer": "Example answer"}, {"citation_ids": []}):
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "missing answer or citation_ids"):
                    parse_response(json.dumps(payload))

    def test_rejects_empty_or_invalid_answer_values(self):
        for answer in ("", " \n\t", 42, None, []):
            with self.subTest(answer=answer):
                response = json.dumps({"answer": answer, "citation_ids": []})
                with self.assertRaisesRegex(ValueError, "answer must be a nonempty string"):
                    parse_response(response)

    def test_rejects_invalid_citation_lists_and_values(self):
        for citations in ("doc_001_p001", None, {}, [42], [""], [" \t"], ["doc_001_p001", None]):
            with self.subTest(citations=citations):
                response = json.dumps({"answer": "Example answer", "citation_ids": citations})
                with self.assertRaisesRegex(ValueError, "citation_ids must be a list of nonempty strings"):
                    parse_response(response)


class AnswerQuestionTests(unittest.TestCase):
    def setUp(self):
        self.question = "Who commanded VII Corps?"
        self.passages = [
            {
                "passage_id": "doc_002_p003",
                "title": "Order of Battle",
                "text": "Collins commanded VII Corps.",
                "score": 0.84,
            }
        ]
        self.model = "test/model"
        self.expected = {
            "answer": "Collins commanded VII Corps.",
            "citation_ids": ["doc_002_p003"],
        }
        self.generate = self.enterContext(patch.object(answering, "generate"))
        self.generate.return_value = json.dumps(self.expected)

    def test_sends_prompt_with_question_and_retrieved_evidence(self):
        answering.answer_question(self.question, self.passages, self.model)

        self.generate.assert_called_once()
        prompt = self.generate.call_args.args[0]
        _, question, _, evidence = parse_prompt_sections(prompt)
        self.assertEqual(question, self.question)
        self.assertEqual(evidence, {
            "passages": [{
                "passage_id": "doc_002_p003",
                "title": "Order of Battle",
                "text": "Collins commanded VII Corps.",
            }],
        })

    def test_sends_request_to_selected_model(self):
        answering.answer_question(self.question, self.passages, self.model)

        self.generate.assert_called_once()
        self.assertEqual(self.generate.call_args.args[1], self.model)

    def test_returns_parsed_model_answer(self):
        result = answering.answer_question(self.question, self.passages, self.model)

        self.assertEqual(result, self.expected)

    def test_empty_question_prevents_model_call(self):
        with self.assertRaisesRegex(ValueError, "question must not be empty"):
            answering.answer_question(" \n", self.passages, self.model)
        self.generate.assert_not_called()

    def test_propagates_model_connection_error(self):
        self.generate.side_effect = RuntimeError("Could not complete the OpenRouter request")

        with self.assertRaisesRegex(RuntimeError, "Could not complete the OpenRouter request"):
            answering.answer_question(self.question, self.passages, self.model)
        self.generate.assert_called_once()

    def test_propagates_invalid_model_response_error(self):
        self.generate.return_value = "not JSON"

        with self.assertRaisesRegex(ValueError, "not valid JSON"):
            answering.answer_question(self.question, self.passages, self.model)
        self.generate.assert_called_once()
