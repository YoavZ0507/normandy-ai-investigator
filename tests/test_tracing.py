"""Offline unit tests for Langfuse config loading, dataset building, and dataset sync."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from investigator import tracing
from scripts import sync_langfuse_dataset


class LangfuseTracingConfigAndDatasetTests(unittest.TestCase):
    def test_load_langfuse_config_sources_redaction_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                'LANGFUSE_PUBLIC_KEY="pk-lf-from-dotenv"\n'
                "LANGFUSE_SECRET_KEY='sk-lf-from-dotenv'\n"
                "LANGFUSE_HOST=https://us.cloud.langfuse.com/\n",
                encoding="utf-8",
            )

            with self.subTest(case="loads_from_dotenv_and_redacts_repr"):
                with patch.dict(os.environ, {}, clear=True):
                    cfg = tracing.load_langfuse_config(env_file)
                self.assertEqual(cfg.public_key, "pk-lf-from-dotenv")
                self.assertEqual(cfg.secret_key, "sk-lf-from-dotenv")
                self.assertEqual(cfg.base_url, "https://us.cloud.langfuse.com")
                self.assertNotIn("sk-lf-from-dotenv", repr(cfg))
                self.assertNotIn("pk-lf-from-dotenv", repr(cfg))

            with self.subTest(case="env_vars_override_dotenv"):
                with patch.dict(os.environ, {
                    "LANGFUSE_PUBLIC_KEY": "pk-lf-env",
                    "LANGFUSE_SECRET_KEY": "sk-lf-env",
                    "LANGFUSE_BASE_URL": "https://cloud.langfuse.com",
                }, clear=True):
                    cfg = tracing.load_langfuse_config(env_file)
                self.assertEqual(cfg.public_key, "pk-lf-env")
                self.assertEqual(cfg.secret_key, "sk-lf-env")
                self.assertEqual(cfg.base_url, "https://cloud.langfuse.com")

            with self.subTest(case="missing_keys_or_invalid_url_rejected"):
                missing = Path(tmp) / "empty.env"
                missing.write_text("", encoding="utf-8")
                with patch.dict(os.environ, {}, clear=True):
                    with self.assertRaisesRegex(ValueError, "LANGFUSE_PUBLIC_KEY"):
                        tracing.load_langfuse_config(missing)
                with patch.dict(os.environ, {"LANGFUSE_PUBLIC_KEY": "pk-1"}, clear=True):
                    with self.assertRaisesRegex(ValueError, "LANGFUSE_SECRET_KEY"):
                        tracing.load_langfuse_config(missing)
                with patch.dict(os.environ, {
                    "LANGFUSE_PUBLIC_KEY": "pk-1",
                    "LANGFUSE_SECRET_KEY": "sk-1",
                    "LANGFUSE_BASE_URL": "cloud.langfuse.com",
                }, clear=True):
                    with self.assertRaisesRegex(ValueError, "https://"):
                        tracing.load_langfuse_config(missing)

    def test_build_evaluation_dataset_items_real_files_and_validation(self):
        with self.subTest(case="real_evaluation_collection"):
            items = tracing.build_evaluation_dataset_items()
            self.assertEqual(len(items), 8)
            self.assertEqual(len({item["id"] for item in items}), 8)
            for item in items:
                self.assertEqual(set(item["input"].keys()), {"question_id", "question"})
                self.assertNotIn("expected_answer", item["input"])
                self.assertIn("expected_answer", item["expected_output"])
                self.assertIn("supporting_passage_ids", item["expected_output"])
                self.assertIn(item["metadata"]["category"], tracing.EXPECTED_CATEGORIES)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            q_path = root / "questions.json"
            a_path = root / "answers.json"
            q_path.write_text(json.dumps([
                {"question_id": "Q1", "category": "direct", "question": "Q1?"},
            ]), encoding="utf-8")
            a_path.write_text(json.dumps([
                {"question_id": "Q1", "expected_answer": "A1", "supporting_passage_ids": []},
            ]), encoding="utf-8")

            with self.subTest(case="wrong_count_rejected"):
                with self.assertRaisesRegex(ValueError, "Expected 8"):
                    tracing.build_evaluation_dataset_items(q_path, a_path)

            with self.subTest(case="missing_file_rejected"):
                with self.assertRaises(FileNotFoundError):
                    tracing.build_evaluation_dataset_items(root / "missing.json", a_path)

    def test_sync_evaluation_dataset_and_cli_script(self):
        items = [
            {
                "id": "normandy-eval-Q02",
                "question_id": "Q02",
                "input": {"question_id": "Q02", "question": "Example question?"},
                "expected_output": {"expected_answer": "Example answer.", "supporting_passage_ids": ["doc_p001"]},
                "metadata": {"category": "direct", "question_id": "Q02"},
            }
        ]

        with self.subTest(case="sync_creates_dataset_upserts_items_and_flushes"):
            fake_client = MagicMock()
            summary = tracing.sync_evaluation_dataset(fake_client, items, dataset_name="test-ds")
            fake_client.create_dataset.assert_called_once()
            fake_client.create_dataset_item.assert_called_once_with(
                dataset_name="test-ds",
                id="normandy-eval-Q02",
                input=items[0]["input"],
                expected_output=items[0]["expected_output"],
                metadata=items[0]["metadata"],
            )
            fake_client.flush.assert_called_once()
            self.assertEqual(summary["item_count"], 1)

        with self.subTest(case="sync_flushes_even_when_item_upload_fails"):
            failing_client = MagicMock()
            failing_client.create_dataset_item.side_effect = RuntimeError("network error")
            with self.assertRaisesRegex(RuntimeError, "network error"):
                tracing.sync_evaluation_dataset(failing_client, items, dataset_name="test-ds")
            failing_client.flush.assert_called_once()

        with self.subTest(case="cli_script_success_and_auth_failure"):
            cfg = tracing.LangfuseConfig(public_key="pk-test", secret_key="sk-test", base_url="https://cloud.langfuse.com")
            mock_client = MagicMock()
            mock_client.auth_check.return_value = True
            with (
                patch.object(sync_langfuse_dataset, "load_langfuse_config", return_value=cfg),
                patch.object(sync_langfuse_dataset, "build_evaluation_dataset_items", return_value=items),
                patch.object(sync_langfuse_dataset, "create_langfuse_client", return_value=mock_client),
                redirect_stdout(io.StringIO()) as out,
            ):
                status = sync_langfuse_dataset.main(["--dataset-name", "test-ds"])
            self.assertEqual(status, 0)
            mock_client.auth_check.assert_called_once()
            mock_client.shutdown.assert_called_once()
            output = out.getvalue()
            self.assertIn("Status: PASS", output)
            self.assertIn("Items synced: 1", output)
            self.assertNotIn("sk-test", output)
            self.assertNotIn("pk-test", output)

            mock_client.reset_mock()
            mock_client.auth_check.return_value = False
            with (
                patch.object(sync_langfuse_dataset, "load_langfuse_config", return_value=cfg),
                patch.object(sync_langfuse_dataset, "build_evaluation_dataset_items", return_value=items),
                patch.object(sync_langfuse_dataset, "create_langfuse_client", return_value=mock_client),
                redirect_stdout(io.StringIO()) as fail_out,
            ):
                status = sync_langfuse_dataset.main([])
            self.assertEqual(status, 1)
            mock_client.shutdown.assert_called_once()
            self.assertIn("Status: FAIL", fail_out.getvalue())


if __name__ == "__main__":
    unittest.main()
