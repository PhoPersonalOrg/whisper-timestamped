"""Unit tests for live Transcription Settings model choices (no GUI)."""

import unittest

from whisper_timestamped.mixins.live_whisper_transcription import (
    LIVE_MODEL_CHOICES,
    _is_crisper_live_model_name,
    _is_live_unsupported_model,
    _live_unsupported_model_kind,
)


class TestLiveModelChoices(unittest.TestCase):
    def test_includes_whisper_crisper_and_cohere(self):
        self.assertIn("large-v3", LIVE_MODEL_CHOICES)
        self.assertIn("large-v3-turbo", LIVE_MODEL_CHOICES)
        self.assertIn("crisperwhisper-turbo", LIVE_MODEL_CHOICES)
        self.assertIn("cohere-transcribe-2", LIVE_MODEL_CHOICES)
        self.assertIn("cohere-transcribe-2-nano", LIVE_MODEL_CHOICES)

    def test_cohere_unsupported_for_live(self):
        self.assertTrue(_is_live_unsupported_model("cohere-transcribe-2"))
        self.assertTrue(_is_live_unsupported_model("cohere-transcribe-2-nano"))
        self.assertTrue(
            _is_live_unsupported_model("CohereLabs/cohere-transcribe-2.0")
        )
        self.assertEqual(
            _live_unsupported_model_kind("cohere-transcribe-2"),
            "Cohere Transcribe 2",
        )

    def test_crisper_turbo_unsupported_for_live(self):
        self.assertTrue(_is_crisper_live_model_name("crisperwhisper-turbo"))
        self.assertTrue(_is_live_unsupported_model("crisperwhisper-turbo"))
        self.assertTrue(
            _is_live_unsupported_model("nyralabs/CrisperWhisper2.0_turbo")
        )
        self.assertEqual(
            _live_unsupported_model_kind("crisperwhisper-turbo"),
            "CrisperWhisper",
        )
        # Bare Whisper sizes remain live-capable (including large-v3-turbo).
        self.assertFalse(_is_live_unsupported_model("large-v3"))
        self.assertFalse(_is_live_unsupported_model("large-v3-turbo"))
        self.assertFalse(_is_live_unsupported_model("tiny"))


if __name__ == "__main__":
    unittest.main()
