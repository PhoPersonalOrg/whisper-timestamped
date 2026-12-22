"""Unit tests for live Transcription Settings / backend dispatch (no model load)."""

import unittest
from unittest import mock

import numpy as np

from whisper_timestamped.live_backends import (
    resolve_crisper_model_shorthand,
    resolve_live_backend_kind,
    _segments_from_timestamped_result,
)
from whisper_timestamped.mixins.live_whisper_transcription import (
    LIVE_MODEL_CHOICES,
    LiveWhisperTranscriptionAppMixin,
)


class TestLiveModelChoices(unittest.TestCase):
    def test_includes_whisper_crisper_and_cohere(self):
        self.assertIn("large-v3", LIVE_MODEL_CHOICES)
        self.assertIn("large-v3-turbo", LIVE_MODEL_CHOICES)
        self.assertIn("crisperwhisper-turbo", LIVE_MODEL_CHOICES)
        self.assertIn("cohere-transcribe-2", LIVE_MODEL_CHOICES)
        self.assertIn("cohere-transcribe-2-nano", LIVE_MODEL_CHOICES)
        self.assertIn("cohere-transcribe-2-8bit", LIVE_MODEL_CHOICES)
        self.assertIn("cohere-transcribe-2-mlx", LIVE_MODEL_CHOICES)


class TestLiveBackendDispatch(unittest.TestCase):
    def test_resolve_kinds(self):
        self.assertEqual(resolve_live_backend_kind("large-v3"), "faster-whisper")
        self.assertEqual(resolve_live_backend_kind("large-v3-turbo"), "faster-whisper")
        self.assertEqual(resolve_live_backend_kind("crisperwhisper-turbo"), "crisper")
        self.assertEqual(
            resolve_live_backend_kind("nyralabs/CrisperWhisper2.0_turbo"), "crisper"
        )
        self.assertEqual(resolve_live_backend_kind("cohere-transcribe-2"), "cohere")
        self.assertEqual(
            resolve_live_backend_kind("cohere-transcribe-2-nano"), "cohere"
        )
        self.assertEqual(resolve_live_backend_kind("cohere-transcribe-2-8bit"), "mlx")
        self.assertEqual(
            resolve_live_backend_kind("nativ-community/cohere-transcribe-2.0-8bit"),
            "mlx",
        )

    def test_crisper_shorthand_mapping(self):
        self.assertEqual(resolve_crisper_model_shorthand("crisperwhisper-turbo"), "turbo")
        self.assertEqual(
            resolve_crisper_model_shorthand("crisperwhisper-turbo_pro"), "turbo_pro"
        )
        self.assertEqual(
            resolve_crisper_model_shorthand("nyralabs/CrisperWhisper2.0_turbo"),
            "nyralabs/CrisperWhisper2.0_turbo",
        )

    def test_segments_from_timestamped_result(self):
        result = {
            "text": "hello world",
            "language": "en",
            "segments": [
                {
                    "id": 0,
                    "start": 0.1,
                    "end": 0.9,
                    "text": "hello world",
                    "words": [
                        {"text": "hello", "start": 0.1, "end": 0.4},
                        {"text": "world", "start": 0.5, "end": 0.9},
                    ],
                }
            ],
        }
        segs = _segments_from_timestamped_result(result)
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0].text, "hello world")
        self.assertEqual([w.word for w in segs[0].words], ["hello", "world"])


class TestCreateLiveEngineDispatch(unittest.TestCase):
    def test_create_live_engine_routes_crisper(self):
        from whisper_timestamped import live_backends as lb

        cfg = mock.Mock()
        cfg.model = "crisperwhisper-turbo"
        cfg.crisper_runtime = "transformers"
        cfg.crisper_mode = "verbatim"
        cfg.language = "en"
        cfg.hotwords = None

        fake_wrapper = mock.Mock()
        with mock.patch.object(
            lb, "CrisperLiveEngine", wraps=lb.CrisperLiveEngine
        ) as eng_cls:
            with mock.patch(
                "whisper_timestamped.crisper_backend.load_crisper_model",
                return_value=fake_wrapper,
            ):
                kind, engine = lb.create_live_engine(
                    cfg, device="cpu", compute_type="float32"
                )
        self.assertEqual(kind, "crisper")
        self.assertIsInstance(engine, lb.CrisperLiveEngine)

    def test_create_live_engine_routes_cohere(self):
        from whisper_timestamped import live_backends as lb

        cfg = mock.Mock()
        cfg.model = "cohere-transcribe-2-nano"
        cfg.cohere_transcript_mode = "verbatim"
        cfg.language = "en"

        fake_wrapper = mock.Mock()
        with mock.patch(
            "whisper_timestamped.cohere_backend.load_cohere_model",
            return_value=fake_wrapper,
        ):
            kind, engine = lb.create_live_engine(
                cfg, device="cpu", compute_type="float32"
            )
        self.assertEqual(kind, "cohere")
        self.assertIsInstance(engine, lb.CohereLiveEngine)

    def test_crisper_engine_transcribe_window(self):
        from whisper_timestamped import live_backends as lb

        cfg = mock.Mock()
        cfg.model = "crisperwhisper-turbo"
        cfg.crisper_runtime = "transformers"
        cfg.crisper_mode = "verbatim"
        cfg.language = "en"
        cfg.hotwords = ["EEG"]

        with mock.patch(
            "whisper_timestamped.crisper_backend.load_crisper_model",
            return_value=mock.Mock(),
        ):
            engine = lb.CrisperLiveEngine("crisperwhisper-turbo", "cpu", cfg)

        with mock.patch(
            "whisper_timestamped.crisper_backend.transcribe_crisper",
            return_value={
                "text": "hi",
                "language": "en",
                "segments": [
                    {
                        "start": 0.0,
                        "end": 0.5,
                        "text": "hi",
                        "words": [{"text": "hi", "start": 0.0, "end": 0.5}],
                    }
                ],
            },
        ) as tr:
            segs = engine.transcribe_window(np.zeros(16000, dtype=np.float32))
        tr.assert_called_once()
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0].words[0].word, "hi")


class TestTranscriptionModelStatus(unittest.TestCase):
    def _stub(self):
        stub = LiveWhisperTranscriptionAppMixin()
        stub.init_LiveWhisperTranscriptionAppMixin()
        stub.transcription_config = mock.Mock(model="cohere-transcribe-2-nano")
        return stub

    def test_not_loaded_by_default(self):
        stub = self._stub()
        self.assertEqual(stub._selected_transcription_model_name(), "cohere-transcribe-2-nano")
        self.assertEqual(stub._transcription_model_status()[0], "Not loaded")

    def test_loading_loaded_and_failed_states(self):
        stub = self._stub()
        stub._transcription_loading = True
        self.assertEqual(stub._transcription_model_status()[0], "Loading")
        stub._transcription_cancel_requested = True
        self.assertEqual(stub._transcription_model_status()[0], "Cancelling")
        stub._transcription_loading = False
        stub._transcription_cancel_requested = False
        stub.live_transcriber = object()
        self.assertEqual(stub._transcription_model_status()[0], "Loaded")
        stub.live_transcriber = None
        stub._transcription_model_load_failed = True
        self.assertEqual(stub._transcription_model_status()[0], "Load failed")


if __name__ == "__main__":
    unittest.main()
