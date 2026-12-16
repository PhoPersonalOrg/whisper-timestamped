"""Unit tests for non-Cohere reprocess discovery / action decisions."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.reprocess_non_cohere import (
    ACTION_PROMOTE,
    ACTION_RETRANSCRIBE,
    STATUS_DONE,
    STATUS_PENDING,
    decide_queue_action,
    is_cohere_like_backend,
    merge_queue_rows,
    rows_to_process,
    target_run_params,
)
from scripts.transcript_outputs import (
    demote_active_to_archive,
    enrich_transcription_params,
    write_params_sidecar,
)


def _touch_transcript(output_dir: Path, base_name: str) -> None:
    (output_dir / f"{base_name}.txt").write_text("hello", encoding="utf-8")


class TestCohereLike(unittest.TestCase):
    def test_cohere_backends(self):
        self.assertTrue(is_cohere_like_backend("cohere"))
        self.assertTrue(is_cohere_like_backend("mlx"))
        self.assertFalse(is_cohere_like_backend("crisperwhisper"))
        self.assertFalse(is_cohere_like_backend(""))
        self.assertFalse(is_cohere_like_backend(None))


class TestDecideQueueAction(unittest.TestCase):
    def test_no_artifacts_queues_retranscribe(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = target_run_params(backend="cohere", model_name="cohere-transcribe-2")
            action = decide_queue_action(Path(tmp), "missing", target_params=target)
            self.assertIsNotNone(action)
            assert action is not None
            self.assertEqual(action["action"], ACTION_RETRANSCRIBE)

    def test_cohere_in_other_folder_skips(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_dir = root / "write"
            other = root / "other"
            write_dir.mkdir()
            other.mkdir()
            _touch_transcript(write_dir, "session")
            write_params_sidecar(
                write_dir,
                "session",
                enrich_transcription_params(
                    {
                        "backend": "crisperwhisper",
                        "model_name": "turbo",
                        "crisper_mode": "verbatim",
                    }
                ),
            )
            _touch_transcript(other, "session")
            write_params_sidecar(
                other,
                "session",
                enrich_transcription_params(
                    {
                        "backend": "cohere",
                        "model_name": "cohere-transcribe-2",
                        "cohere_transcript_mode": "verbatim",
                    }
                ),
            )
            target = target_run_params(backend="cohere", model_name="cohere-transcribe-2")
            self.assertIsNone(
                decide_queue_action(
                    write_dir,
                    "session",
                    target_params=target,
                    search_dirs=[write_dir, other],
                )
            )

    def test_active_cohere_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            _touch_transcript(output_dir, "session")
            write_params_sidecar(
                output_dir,
                "session",
                enrich_transcription_params(
                    {
                        "backend": "cohere",
                        "model_name": "cohere-transcribe-2",
                        "cohere_transcript_mode": "verbatim",
                    }
                ),
            )
            target = target_run_params(backend="cohere", model_name="cohere-transcribe-2")
            self.assertIsNone(
                decide_queue_action(output_dir, "session", target_params=target)
            )

    def test_active_crisper_needs_retranscribe(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            _touch_transcript(output_dir, "session")
            write_params_sidecar(
                output_dir,
                "session",
                enrich_transcription_params(
                    {
                        "backend": "crisperwhisper",
                        "model_name": "turbo",
                        "crisper_mode": "verbatim",
                    }
                ),
            )
            target = target_run_params(backend="cohere", model_name="cohere-transcribe-2")
            action = decide_queue_action(output_dir, "session", target_params=target)
            self.assertIsNotNone(action)
            assert action is not None
            self.assertEqual(action["action"], ACTION_RETRANSCRIBE)
            self.assertEqual(action["old_backend"], "crisperwhisper")
            self.assertEqual(action["reprocess_status"], STATUS_PENDING)
            self.assertEqual(action["promote_hash"], "")

    def test_legacy_missing_backend_needs_retranscribe(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            _touch_transcript(output_dir, "legacy")
            # Artifacts only — no params sidecar → treat as non-Cohere.
            target = target_run_params(backend="cohere", model_name="cohere-transcribe-2")
            action = decide_queue_action(output_dir, "legacy", target_params=target)
            self.assertIsNotNone(action)
            assert action is not None
            self.assertEqual(action["action"], ACTION_RETRANSCRIBE)
            self.assertEqual(action["old_backend"], "")

    def test_archived_cohere_prefers_promote(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            _touch_transcript(output_dir, "session")
            cohere_params = enrich_transcription_params(
                {
                    "backend": "cohere",
                    "model_name": "cohere-transcribe-2",
                    "cohere_transcript_mode": "verbatim",
                    "language": "en",
                    "vad": "silero",
                    "remove_empty_words": True,
                }
            )
            write_params_sidecar(output_dir, "session", cohere_params)
            # Demote Cohere version to archive, then write active Crisper.
            demote_active_to_archive(output_dir, "session")
            _touch_transcript(output_dir, "session")
            write_params_sidecar(
                output_dir,
                "session",
                enrich_transcription_params(
                    {
                        "backend": "crisperwhisper",
                        "model_name": "turbo",
                        "crisper_mode": "verbatim",
                    }
                ),
            )
            target = target_run_params(backend="cohere", model_name="cohere-transcribe-2")
            action = decide_queue_action(output_dir, "session", target_params=target)
            self.assertIsNotNone(action)
            assert action is not None
            self.assertEqual(action["action"], ACTION_PROMOTE)
            self.assertEqual(action["promote_hash"], cohere_params["params_hash"])
            self.assertEqual(action["old_backend"], "crisperwhisper")


class TestQueueMergeAndResume(unittest.TestCase):
    def test_merge_preserves_done_status(self):
        existing = pd.DataFrame(
            [
                {
                    "full_path": "/a/one.m4a",
                    "name": "one.m4a",
                    "format_id": "ios_whisper_app",
                    "output_dir": "/out",
                    "old_backend": "crisperwhisper",
                    "old_model": "turbo",
                    "old_params_hash": "abc",
                    "action": ACTION_RETRANSCRIBE,
                    "promote_hash": "",
                    "reprocess_status": STATUS_DONE,
                    "reprocess_error": "",
                    "reprocess_started_at": "t0",
                    "reprocess_finished_at": "t1",
                }
            ]
        )
        discovered = [
            {
                "full_path": "/a/one.m4a",
                "name": "one.m4a",
                "format_id": "ios_whisper_app",
                "output_dir": "/out",
                "old_backend": "crisperwhisper",
                "old_model": "turbo",
                "old_params_hash": "abc",
                "action": ACTION_RETRANSCRIBE,
                "promote_hash": "",
                "reprocess_status": STATUS_PENDING,
                "reprocess_error": "",
                "reprocess_started_at": "",
                "reprocess_finished_at": "",
            }
        ]
        merged = merge_queue_rows(existing, discovered)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged.iloc[0]["reprocess_status"], STATUS_DONE)
        self.assertEqual(merged.iloc[0]["reprocess_finished_at"], "t1")

    def test_rows_to_process_resume(self):
        df = pd.DataFrame(
            [
                {"reprocess_status": STATUS_PENDING, "name": "a"},
                {"reprocess_status": STATUS_DONE, "name": "b"},
                {"reprocess_status": "failed", "name": "c"},
                {"reprocess_status": "skipped", "name": "d"},
            ]
        )
        idxs = rows_to_process(df, force_all=False)
        self.assertEqual([df.loc[i, "name"] for i in idxs], ["a", "c"])
        force_idxs = rows_to_process(df, force_all=True)
        self.assertEqual([df.loc[i, "name"] for i in force_idxs], ["a", "b", "c"])


if __name__ == "__main__":
    unittest.main()
