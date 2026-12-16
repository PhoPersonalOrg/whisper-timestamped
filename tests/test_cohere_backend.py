"""Unit tests for Cohere Transcribe 2 → whisper-timestamped mapping (mocked HF)."""

import unittest
from unittest import mock

from whisper_timestamped.cohere_backend import (
    _from_pretrained_kwargs,
    _hub_kernels_need_disable,
    apply_vad_time_offset,
    is_cohere_model_name,
    load_cohere_model,
    map_cohere_words_to_result,
    resolve_cohere_model_id,
    transcribe_cohere,
)


class TestCohereAliasResolution(unittest.TestCase):
    def test_short_aliases(self):
        self.assertEqual(
            resolve_cohere_model_id("cohere-transcribe-2"),
            "CohereLabs/cohere-transcribe-2.0",
        )
        self.assertEqual(
            resolve_cohere_model_id("cohere-transcribe-2-nano"),
            "CohereLabs/cohere-transcribe-2.0-nano",
        )

    def test_full_hf_ids(self):
        self.assertEqual(
            resolve_cohere_model_id("CohereLabs/cohere-transcribe-2.0"),
            "CohereLabs/cohere-transcribe-2.0",
        )
        self.assertEqual(
            resolve_cohere_model_id("CohereLabs/cohere-transcribe-2.0-nano"),
            "CohereLabs/cohere-transcribe-2.0-nano",
        )

    def test_is_cohere_model_name(self):
        self.assertTrue(is_cohere_model_name("cohere-transcribe-2"))
        self.assertTrue(is_cohere_model_name("cohere-transcribe-2-nano"))
        self.assertTrue(is_cohere_model_name("CohereLabs/cohere-transcribe-2.0"))
        self.assertFalse(is_cohere_model_name("large-v3"))
        self.assertFalse(is_cohere_model_name("turbo"))

    def test_unknown_alias_raises(self):
        with self.assertRaises(ValueError):
            resolve_cohere_model_id("not-a-cohere-model")


class TestCohereOutputSchema(unittest.TestCase):
    def test_map_words_schema(self):
        chunks = [
            {"text": "hello", "timestamp": (0.10, 0.40)},
            {"text": "world", "timestamp": (0.45, 0.90)},
        ]
        out = map_cohere_words_to_result("hello world", "en", chunks)
        self.assertEqual(out["text"], "hello world")
        self.assertEqual(out["language"], "en")
        self.assertEqual(len(out["segments"]), 1)
        seg = out["segments"][0]
        self.assertEqual(seg["id"], 0)
        self.assertEqual(seg["start"], 0.10)
        self.assertEqual(seg["end"], 0.90)
        self.assertEqual([w["text"] for w in seg["words"]], ["hello", "world"])
        for w in seg["words"]:
            self.assertIn("start", w)
            self.assertIn("end", w)
            self.assertIn("text", w)

    def test_map_preserves_confidence_when_present(self):
        chunks = [
            {"text": "hi", "timestamp": (0.0, 0.2), "confidence": 0.91},
        ]
        out = map_cohere_words_to_result("hi", "en", chunks)
        self.assertEqual(out["segments"][0]["words"][0]["confidence"], 0.91)


class TestCohereVadOffset(unittest.TestCase):
    def test_apply_vad_time_offset(self):
        result = map_cohere_words_to_result(
            "a b",
            "en",
            [
                {"text": "a", "timestamp": (0.0, 0.2)},
                {"text": "b", "timestamp": (0.3, 0.5)},
            ],
        )

        def convert(start, end):
            # Simulate VAD: speech region starts at t=10s in the original file
            return start + 10.0, end + 10.0

        out = apply_vad_time_offset(result, convert)
        words = out["segments"][0]["words"]
        self.assertEqual(words[0]["start"], 10.0)
        self.assertEqual(words[0]["end"], 10.2)
        self.assertEqual(words[1]["start"], 10.3)
        self.assertEqual(words[1]["end"], 10.5)
        self.assertEqual(out["segments"][0]["start"], 10.0)
        self.assertEqual(out["segments"][0]["end"], 10.5)

    def test_apply_vad_time_offset_none_is_noop(self):
        result = map_cohere_words_to_result(
            "x", "en", [{"text": "x", "timestamp": (1.0, 1.5)}]
        )
        out = apply_vad_time_offset(result, None)
        self.assertEqual(out["segments"][0]["words"][0]["start"], 1.0)


class TestTranscribeCohereMocked(unittest.TestCase):
    def test_transcribe_cohere_uses_alignment_logits(self):
        captured = {}

        class FakeOutputs:
            sequences = mock.Mock(name="sequences")
            alignment_logits = mock.Mock(name="alignment_logits")

        class FakeInputs(dict):
            def to(self, device, dtype=None):
                captured["device"] = device
                captured["dtype"] = dtype
                return self

            def get(self, key, default=None):
                return dict.get(self, key, default)

        fake_inputs = FakeInputs(
            {
                "attention_mask": mock.Mock(name="attention_mask"),
                "audio_chunk_index": [(0, 0)],
            }
        )

        processor = mock.Mock()
        processor.apply_transcription_request.return_value = fake_inputs
        processor.decode.return_value = ["hello world"]
        processor.align_word_timestamps.return_value = {
            "chunks": [
                {"text": "hello", "timestamp": (0.1, 0.3)},
                {"text": "world", "timestamp": (0.4, 0.7)},
            ]
        }

        hf_model = mock.Mock()
        hf_model.device = "cpu"
        hf_model.generate.return_value = FakeOutputs()

        wrapper = mock.Mock()
        wrapper.processor = processor
        wrapper.model = hf_model
        wrapper.dtype = "float32"

        out = transcribe_cohere(
            wrapper,
            "dummy.wav",
            language="en",
            transcript_mode="clean",
        )

        processor.apply_transcription_request.assert_called_once()
        call_kw = processor.apply_transcription_request.call_args
        self.assertEqual(call_kw.kwargs.get("language"), "en")
        self.assertEqual(call_kw.kwargs.get("transcript_mode"), "clean")

        hf_model.generate.assert_called_once()
        gen_kw = hf_model.generate.call_args.kwargs
        self.assertTrue(gen_kw.get("return_alignment_logits"))

        processor.align_word_timestamps.assert_called_once()
        self.assertEqual(out["text"], "hello world")
        self.assertEqual(out["language"], "en")
        self.assertEqual(len(out["segments"]), 1)
        self.assertEqual(
            [w["text"] for w in out["segments"][0]["words"]],
            ["hello", "world"],
        )
        self.assertEqual(out["segments"][0]["words"][0]["start"], 0.1)
        self.assertEqual(out["segments"][0]["words"][1]["end"], 0.7)


class TestHubKernelsWindowsGuard(unittest.TestCase):
    def test_from_pretrained_kwargs_disables_kernels_without_triton(self):
        with mock.patch(
            "whisper_timestamped.cohere_backend._hub_kernels_need_disable",
            return_value=True,
        ):
            kwargs = _from_pretrained_kwargs({"torch_dtype": "float16"})
        self.assertFalse(kwargs["use_kernels"])
        self.assertEqual(kwargs["torch_dtype"], "float16")

    def test_load_cohere_passes_use_kernels_false(self):
        fake_processor = mock.Mock()
        fake_model = mock.Mock()
        fake_model.to = mock.Mock(return_value=fake_model)

        with mock.patch(
            "whisper_timestamped.cohere_backend._hub_kernels_need_disable",
            return_value=True,
        ), mock.patch(
            "transformers.AutoProcessor.from_pretrained",
            return_value=fake_processor,
        ), mock.patch(
            "transformers.AutoModelForSpeechSeq2Seq.from_pretrained",
            return_value=fake_model,
        ) as from_pretrained:
            load_cohere_model("cohere-transcribe-2-nano", device="cpu")

        self.assertTrue(from_pretrained.called)
        call_kwargs = from_pretrained.call_args.kwargs
        self.assertEqual(call_kwargs.get("use_kernels"), False)


if __name__ == "__main__":
    unittest.main()
