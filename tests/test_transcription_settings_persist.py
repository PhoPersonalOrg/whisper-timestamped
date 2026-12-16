"""Unit tests for live Transcription Settings persistence (no GUI)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from whisper_timestamped.live import LiveConfig
from whisper_timestamped.mixins.live_whisper_transcription import (
    LiveWhisperTranscriptionAppMixin,
)


class _Harness(LiveWhisperTranscriptionAppMixin):
    def __init__(self, settings_path: Path):
        self._settings_path = settings_path
        self.transcription_config = None

    def get_transcription_settings_path(self) -> Path:
        return self._settings_path


class TestTranscriptionSettingsPersist(unittest.TestCase):
    def test_round_trip_save_load(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "transcription_settings.json"
            app = _Harness(path)
            app.transcription_config = LiveConfig(
                model="crisperwhisper-turbo",
                device="cuda",
                language="en",
                vad_filter=False,
                chunk_length_s=12.0,
                step_s=1.5,
                write_audio_wav=False,
            )
            app.save_transcription_settings()
            self.assertTrue(path.is_file())
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["model"], "crisperwhisper-turbo")
            self.assertEqual(data["chunk_length_s"], 12.0)
            self.assertFalse(data["vad_filter"])

            app2 = _Harness(path)
            app2.transcription_config = LiveConfig(model="large-v3", device="cpu")
            loaded = app2.load_transcription_settings()
            app2.apply_transcription_settings_dict(loaded)
            self.assertEqual(app2.transcription_config.model, "crisperwhisper-turbo")
            self.assertEqual(app2.transcription_config.device, "cuda")
            self.assertEqual(app2.transcription_config.chunk_length_s, 12.0)
            self.assertEqual(app2.transcription_config.step_s, 1.5)
            self.assertFalse(app2.transcription_config.vad_filter)
            self.assertFalse(app2.transcription_config.write_audio_wav)

    def test_setup_transcription_config_applies_saved(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "transcription_settings.json"
            path.write_text(
                json.dumps(
                    {
                        "model": "cohere-transcribe-2-nano",
                        "language": "en",
                        "device": "cpu",
                        "vad_filter": True,
                        "chunk_length_s": 10.0,
                        "step_s": 2.0,
                        "write_audio_wav": True,
                    }
                ),
                encoding="utf-8",
            )
            app = _Harness(path)
            with mock.patch(
                "whisper_timestamped.mixins.live_whisper_transcription.get_whisper_live_transcripts_dir",
                return_value=Path(td),
            ):
                app.setup_transcription_config()
            self.assertEqual(app.transcription_config.model, "cohere-transcribe-2-nano")
            self.assertEqual(app.transcription_config.device, "cpu")
            self.assertEqual(app.transcription_config.chunk_length_s, 10.0)


if __name__ == "__main__":
    unittest.main()
