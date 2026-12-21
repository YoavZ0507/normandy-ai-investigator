"""Offline checks for the live querying smoke-test script."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import check_live_querying


class LiveQueryingScriptTests(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.data / "development").mkdir()
        self.question = "Who commanded VII Corps?"
        (self.data / "development/questions.json").write_text(json.dumps([
            {"question_id": "Q01", "question": self.question},
        ]))
        (self.data / "passages.json").touch()
        (self.data / "vector_index.faiss").touch()
        self.passage = {
            "passage_id": "fixture_p001", "text": "Collins commanded VII Corps.",
            "source_url": "https://example.org/command",
        }
        self.index = object()
        self.enterContext(patch.object(check_live_querying, "DATA", self.data))
        self.load = self.enterContext(patch.object(
            check_live_querying.indexing, "build_or_load_index", return_value=(self.index, [self.passage]),
        ))
        self.query = self.enterContext(patch.object(
            check_live_querying.querying, "query",
            return_value={"answer": "Collins commanded VII Corps.", "citations": [self.passage]},
        ))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def test_passes_with_correct_answer_and_supporting_citation(self):
        self.assertEqual(check_live_querying.main(), 0)
        self.load.assert_called_once_with(self.data / "documents", self.data)
        self.query.assert_called_once_with(self.question, self.index, [self.passage], check_live_querying.MODEL)
        output = self.output.getvalue()
        self.assertIn("Status: PASS", output)
        self.assertIn("Collins commanded VII Corps.", output)
        self.assertIn(self.passage["source_url"], output)

    def test_fails_when_saved_index_is_missing(self):
        (self.data / "vector_index.faiss").unlink()
        self.assertEqual(check_live_querying.main(), 1)
        self.load.assert_not_called()
        self.query.assert_not_called()
        self.assertIn("Status: FAIL", self.output.getvalue())

    def test_fails_when_answer_does_not_identify_commander(self):
        self.query.return_value = {"answer": "Unknown commander.", "citations": [self.passage]}
        self.assertEqual(check_live_querying.main(), 1)
        self.assertIn("Expected the answer to identify Collins", self.output.getvalue())

    def test_fails_when_answer_has_no_supporting_citation(self):
        self.query.return_value = {"answer": "Collins commanded VII Corps.", "citations": []}
        self.assertEqual(check_live_querying.main(), 1)
        self.assertIn("No validated citation connects Collins to VII Corps", self.output.getvalue())

    def test_fails_when_external_model_request_fails(self):
        self.query.side_effect = RuntimeError("OpenRouter unavailable")
        self.assertEqual(check_live_querying.main(), 1)
        self.assertIn("OpenRouter unavailable", self.output.getvalue())
