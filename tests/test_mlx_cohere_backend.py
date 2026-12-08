"""Unit tests for MLX Cohere Transcribe 2 → whisper-timestamped mapping (mocked)."""

import unittest
from types import SimpleNamespace
from unittest import mock

from whisper_timestamped.cohere_backend import apply_vad_time_offset
from whisper_timestamped.live_backends import resolve_live_backend_kind
from whisper_timestamped.mlx_cohere_backend import (
    is_mlx_cohere_model_name,
    load_mlx_cohere_model,
    map_mlx_stt_to_result,
    resolve_mlx_cohere_model_id,
    transcribe_mlx_cohere,
)


class TestMlxCohereAliasResolution(unittest.TestCase):
    def test_short_aliases(self):
        self.assertEqual(
            resolve_mlx_cohere_model_id("cohere-transcribe-2-8bit"),
            "nativ-community/cohere-transcribe-2.0-8bit",
        )
        self.assertEqual(
            resolve_mlx_cohere_model_id("cohere-transcribe-2-mlx"),
            "nativ-community/cohere-transcribe-2.0-8bit",
        )

    def test_nativ_community_passthrough(self):
        self.assertEqual(
            resolve_mlx_cohere_model_id("nativ-community/cohere-transcribe-2.0-8bit"),
            "nativ-community/cohere-transcribe-2.0-8bit",
        )
        self.assertEqual(
            resolve_mlx_cohere_model_id("nativ-community/cohere-transcribe-2.0-4bit"),
            "nativ-community/cohere-transcribe-2.0-4bit",
        )
        self.assertEqual(
            resolve_mlx_cohere_model_id(
                "nativ-community/cohere-transcribe-2.0-nano-bf16"
            ),
            "nativ-community/cohere-transcribe-2.0-nano-bf16",
        )

    def test_is_mlx_cohere_model_name(self):
        self.assertTrue(is_mlx_cohere_model_name("cohere-transcribe-2-8bit"))
        self.assertTrue(is_mlx_cohere_model_name("cohere-transcribe-2-mlx"))
        self.assertTrue(
            is_mlx_cohere_model_name("nativ-community/cohere-transcribe-2.0-6bit")
        )
        self.assertFalse(is_mlx_cohere_model_name("cohere-transcribe-2"))
        self.assertFalse(is_mlx_cohere_model_name("large-v3"))

    def test_unknown_alias_raises(self):
        with self.assertRaises(ValueError):
            resolve_mlx_cohere_model_id("not-an-mlx-cohere-model")


class TestMlxOutputSchema(unittest.TestCase):
    def test_map_word_key_to_text_and_schema(self):
        stt = SimpleNamespace(
            text="hello world",
            language=None,
            segments=[
                {
                    "start": 0.10,
                    "end": 0.90,
                    "text": "hello world",
                    "words": [
                        {"word": "hello", "start": 0.10, "end": 0.40},
                        {"word": "world", "text": "world", "start": 0.45, "end": 0.90},
                    ],
                }
            ],
        )
        out = map_mlx_stt_to_result(stt, language="auto")
        self.assertEqual(out["text"], "hello world")
        self.assertEqual(out["language"], "auto")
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
            self.assertEqual(w["confidence"], 1.0)

    def test_map_preserves_confidence_when_present(self):
        stt = {
            "text": "hi",
            "language": "en",
            "segments": [
                {
                    "start": 0.0,
                    "end": 0.2,
                    "text": "hi",
                    "words": [
                        {
                            "word": "hi",
                            "start": 0.0,
                            "end": 0.2,
                            "confidence": 0.91,
                        }
                    ],
                }
            ],
        }
        out = map_mlx_stt_to_result(stt, language=None)
        self.assertEqual(out["language"], "en")
        self.assertEqual(out["segments"][0]["words"][0]["confidence"], 0.91)


class TestMlxVadOffset(unittest.TestCase):
    def test_apply_vad_time_offset(self):
        stt = SimpleNamespace(
            text="a b",
            language="en",
            segments=[
                {
                    "start": 0.0,
                    "end": 0.5,
                    "text": "a b",
                    "words": [
                        {"word": "a", "start": 0.0, "end": 0.2},
                        {"word": "b", "start": 0.3, "end": 0.5},
                    ],
                }
            ],
        )
        result = map_mlx_stt_to_result(stt, language="en")

        def convert(start, end):
            return start + 10.0, end + 10.0

        out = apply_vad_time_offset(result, convert)
        words = out["segments"][0]["words"]
        self.assertEqual(words[0]["start"], 10.0)
        self.assertEqual(words[0]["end"], 10.2)
        self.assertEqual(words[1]["start"], 10.3)
        self.assertEqual(words[1]["end"], 10.5)
        self.assertEqual(out["segments"][0]["start"], 10.0)
        self.assertEqual(out["segments"][0]["end"], 10.5)


class TestMlxLoadGuards(unittest.TestCase):
    def test_import_helper_missing_mlx_audio(self):
        from whisper_timestamped import mlx_cohere_backend as m

        with mock.patch.object(m, "_require_apple_silicon_mlx"):
            real_import = __import__

            def fake_import(name, *args, **kwargs):
                if name == "mlx_audio.stt" or (
                    isinstance(name, str) and name.startswith("mlx_audio")
                ):
                    raise ImportError("No module named 'mlx_audio'")
                return real_import(name, *args, **kwargs)

            with mock.patch("builtins.__import__", side_effect=fake_import):
                with self.assertRaises(ImportError) as ctx:
                    m._import_mlx_stt_load()
        self.assertIn("uv sync --extra mlx", str(ctx.exception))

    def test_non_apple_silicon_raises(self):
        from whisper_timestamped import mlx_cohere_backend as m

        with mock.patch.object(m.platform, "system", return_value="Linux"), mock.patch.object(
            m.platform, "machine", return_value="x86_64"
        ):
            with self.assertRaises(RuntimeError) as ctx:
                m._require_apple_silicon_mlx()
        self.assertIn("Apple Silicon", str(ctx.exception))

    def test_load_calls_mlx_stt_load(self):
        from whisper_timestamped import mlx_cohere_backend as m

        fake_model = mock.Mock(name="mlx_model")
        fake_load = mock.Mock(return_value=fake_model)
        with mock.patch.object(m, "_import_mlx_stt_load", return_value=fake_load):
            wrapper = load_mlx_cohere_model("cohere-transcribe-2-8bit")
        fake_load.assert_called_once_with("nativ-community/cohere-transcribe-2.0-8bit")
        self.assertEqual(wrapper.name, "nativ-community/cohere-transcribe-2.0-8bit")
        self.assertIs(wrapper.model, fake_model)


class TestTranscribeMlxMocked(unittest.TestCase):
    def test_transcribe_mlx_cohere_maps_generate_output(self):
        fake_inner = mock.Mock()
        fake_inner.generate.return_value = SimpleNamespace(
            text="hello world",
            language=None,
            segments=[
                {
                    "start": 0.1,
                    "end": 0.7,
                    "text": "hello world",
                    "words": [
                        {"word": "hello", "start": 0.1, "end": 0.3},
                        {"word": "world", "start": 0.4, "end": 0.7},
                    ],
                }
            ],
        )
        wrapper = mock.Mock()
        wrapper.model = fake_inner

        out = transcribe_mlx_cohere(
            wrapper,
            "dummy.wav",
            language=None,
            transcript_mode="clean",
        )

        fake_inner.generate.assert_called_once()
        call_kw = fake_inner.generate.call_args.kwargs
        self.assertEqual(call_kw.get("language"), "auto")
        self.assertEqual(call_kw.get("transcript_mode"), "clean")
        self.assertTrue(call_kw.get("word_timestamps"))
        self.assertEqual(out["text"], "hello world")
        self.assertEqual(out["language"], "auto")
        self.assertEqual(
            [w["text"] for w in out["segments"][0]["words"]],
            ["hello", "world"],
        )


class TestLiveMlxDispatch(unittest.TestCase):
    def test_resolve_live_backend_kind_mlx_before_cohere(self):
        self.assertEqual(resolve_live_backend_kind("cohere-transcribe-2-8bit"), "mlx")
        self.assertEqual(resolve_live_backend_kind("cohere-transcribe-2-mlx"), "mlx")
        self.assertEqual(
            resolve_live_backend_kind("nativ-community/cohere-transcribe-2.0-8bit"),
            "mlx",
        )
        # Transformers Cohere aliases remain cohere
        self.assertEqual(resolve_live_backend_kind("cohere-transcribe-2"), "cohere")
        self.assertEqual(
            resolve_live_backend_kind("cohere-transcribe-2-nano"), "cohere"
        )

    def test_create_live_engine_routes_mlx(self):
        from whisper_timestamped import live_backends as lb

        cfg = mock.Mock()
        cfg.model = "cohere-transcribe-2-8bit"
        cfg.cohere_transcript_mode = "verbatim"
        cfg.language = "en"

        fake_wrapper = mock.Mock()
        with mock.patch(
            "whisper_timestamped.mlx_cohere_backend.load_mlx_cohere_model",
            return_value=fake_wrapper,
        ):
            kind, engine = lb.create_live_engine(
                cfg, device="cpu", compute_type="float32"
            )
        self.assertEqual(kind, "mlx")
        self.assertIsInstance(engine, lb.MlxCohereLiveEngine)


if __name__ == "__main__":
    unittest.main()
