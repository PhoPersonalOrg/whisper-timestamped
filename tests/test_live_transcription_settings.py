"""Unit tests for live Transcription Settings model choices (no GUI)."""

import unittest

from whisper_timestamped.mixins.live_whisper_transcription import (
    LIVE_MODEL_CHOICES,
    _is_live_unsupported_model,
)


class TestLiveModelChoices(unittest.TestCase):
    def test_includes_whisper_and_cohere(self):
        self.assertIn("large-v3", LIVE_MODEL_CHOICES)
        self.assertIn("large-v3-turbo", LIVE_MODEL_CHOICES)
        self.assertIn("cohere-transcribe-2", LIVE_MODEL_CHOICES)
        self.assertIn("cohere-transcribe-2-nano", LIVE_MODEL_CHOICES)

    def test_cohere_unsupported_for_live(self):
        self.assertTrue(_is_live_unsupported_model("cohere-transcribe-2"))
        self.assertTrue(_is_live_unsupported_model("cohere-transcribe-2-nano"))
        self.assertTrue(
            _is_live_unsupported_model("CohereLabs/cohere-transcribe-2.0")
        )
        self.assertFalse(_is_live_unsupported_model("large-v3"))
        self.assertFalse(_is_live_unsupported_model("tiny"))


if __name__ == "__main__":
    unittest.main()
