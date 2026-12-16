"""Adapter: MLX Cohere Transcribe 2 → whisper-timestamped result dict.

Loads ``nativ-community/cohere-transcribe-2.0-*`` (quantized Apple Silicon ports)
via ``mlx-audio`` ``mlx_audio.stt.load`` + ``model.generate(..., word_timestamps=True)``,
and maps onto the existing ``{text, language, segments[].words[]}`` schema.
"""

from __future__ import annotations

import os
import platform
import string
import tempfile
from typing import Any, Optional, Union

import numpy as np

from whisper_timestamped.cohere_backend import apply_vad_time_offset  # noqa: F401

# Short aliases → Hugging Face repo IDs (Apple Silicon MLX ports).
MLX_COHERE_MODEL_ALIASES: dict[str, str] = {
    "cohere-transcribe-2-mlx": "nativ-community/cohere-transcribe-2.0-8bit",
    "cohere-transcribe-2-8bit": "nativ-community/cohere-transcribe-2.0-8bit",
    "nativ-community/cohere-transcribe-2.0-8bit": "nativ-community/cohere-transcribe-2.0-8bit",
}

_MLX_COHERE_HF_PREFIX = "nativ-community/cohere-transcribe-2.0"
_VALID_TRANSCRIPT_MODES = ("verbatim", "clean")
_SAMPLE_RATE = 16000
_MLX_BACKENDS = ("mlx", "mlx-cohere", "mlx-audio")


class MlxCohereTranscribeAsTimestamped:
    """Thin wrapper so ``isinstance`` / identity checks can detect the backend."""

    def __init__(self, model: Any, name: str):
        self.model = model
        self.name = name

    def __repr__(self) -> str:
        return f"MlxCohereTranscribeAsTimestamped(name={self.name!r})"


def is_mlx_cohere_model(model: Any) -> bool:
    return isinstance(model, MlxCohereTranscribeAsTimestamped)


def is_mlx_backend(backend: Optional[str]) -> bool:
    return (backend or "").strip().lower() in _MLX_BACKENDS


def is_mlx_cohere_model_name(name: str) -> bool:
    """True when ``name`` is a known MLX Cohere alias or nativ-community HF id."""
    if not name or not isinstance(name, str):
        return False
    key = name.strip()
    if key in MLX_COHERE_MODEL_ALIASES:
        return True
    lower = key.lower()
    if lower in {k.lower() for k in MLX_COHERE_MODEL_ALIASES}:
        return True
    return lower.startswith(_MLX_COHERE_HF_PREFIX)


def resolve_mlx_cohere_model_id(name: str) -> str:
    """Resolve a model alias to a Hugging Face repo id (or pass through)."""
    key = name.strip()
    if key in MLX_COHERE_MODEL_ALIASES:
        return MLX_COHERE_MODEL_ALIASES[key]
    lower_map = {k.lower(): v for k, v in MLX_COHERE_MODEL_ALIASES.items()}
    if key.lower() in lower_map:
        return lower_map[key.lower()]
    if key.lower().startswith(_MLX_COHERE_HF_PREFIX):
        return key
    known = ", ".join(sorted(set(MLX_COHERE_MODEL_ALIASES.keys())))
    raise ValueError(
        f"Unknown MLX Cohere Transcribe model {name!r}. "
        f"Use one of: {known}, or a nativ-community/cohere-transcribe-2.0* id."
    )


def _require_apple_silicon_mlx() -> None:
    """Raise a clear error when mlx-audio cannot run on this host."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError(
            "MLX Cohere Transcribe requires macOS Apple Silicon (darwin/arm64). "
            "Install on a supported Mac with: uv sync --extra mlx"
        )


def _import_mlx_stt_load():
    """Lazy-import ``mlx_audio.stt.load`` with a clear install hint."""
    _require_apple_silicon_mlx()
    try:
        from mlx_audio.stt import load as mlx_stt_load
    except ImportError as exc:
        raise ImportError(
            "MLX Cohere Transcribe requires mlx-audio (Apple Silicon only). "
            "Install with:\n"
            "  uv sync --extra mlx"
        ) from exc
    return mlx_stt_load


def load_mlx_cohere_model(
    name: str,
    device: Optional[Union[str, Any]] = None,  # noqa: ARG001 — API parity
    download_root: Optional[str] = None,  # noqa: ARG001 — HF cache via mlx-audio
) -> MlxCohereTranscribeAsTimestamped:
    """Load an MLX Cohere Transcribe 2 checkpoint via ``mlx_audio.stt.load``."""
    mlx_stt_load = _import_mlx_stt_load()
    model_id = resolve_mlx_cohere_model_id(name)
    model = mlx_stt_load(model_id)
    return MlxCohereTranscribeAsTimestamped(model=model, name=model_id)


def _strip_punctuation(text: str) -> str:
    return text.strip(string.punctuation + " ")


def _audio_for_mlx_generate(audio: Any) -> tuple[Any, Optional[str], Optional[float]]:
    """Normalize audio for ``model.generate``.

    Returns ``(audio_input, temp_wav_path_or_None, sample_rate_or_None)``.
    File paths are passed through. Arrays are mono float32; ``sample_rate`` is
    set when the caller did not provide a path (assumed 16 kHz).
    """
    if isinstance(audio, str):
        return audio, None, None

    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=0) if arr.shape[0] <= 8 else arr.mean(axis=-1)
    return arr, None, float(_SAMPLE_RATE)


def _word_text(word: dict) -> str:
    if "text" in word and word["text"] is not None:
        return str(word["text"])
    if "word" in word and word["word"] is not None:
        return str(word["word"])
    return ""


def map_mlx_stt_to_result(
    stt_output: Any,
    *,
    language: Optional[str] = None,
    remove_punctuation_from_words: bool = False,
) -> dict:
    """Map ``mlx_audio`` ``STTOutput`` (or dict-like) to the timestamped schema."""
    if isinstance(stt_output, dict):
        text = str(stt_output.get("text") or "")
        raw_segments = stt_output.get("segments") or []
        detected = stt_output.get("language")
    else:
        text = str(getattr(stt_output, "text", None) or "")
        raw_segments = getattr(stt_output, "segments", None) or []
        detected = getattr(stt_output, "language", None)

    # mlx-audio language="auto" does not return a detected label.
    out_language = detected or language or "auto"

    segments: list[dict] = []
    for idx, seg in enumerate(raw_segments):
        if not isinstance(seg, dict):
            continue
        words_out: list[dict] = []
        for w in seg.get("words") or []:
            if not isinstance(w, dict):
                continue
            wtext = _word_text(w)
            if remove_punctuation_from_words:
                wtext = _strip_punctuation(wtext)
            if not wtext:
                continue
            conf = w.get("confidence")
            if conf is None:
                conf = 1.0
            words_out.append(
                {
                    "text": wtext,
                    "start": float(w["start"]),
                    "end": float(w["end"]),
                    "confidence": float(conf),
                }
            )

        seg_text = str(seg.get("text") or "")
        if not seg_text and words_out:
            seg_text = " ".join(w["text"] for w in words_out)
        if words_out:
            seg_start = words_out[0]["start"]
            seg_end = words_out[-1]["end"]
        else:
            seg_start = float(seg.get("start", 0.0))
            seg_end = float(seg.get("end", seg_start))

        segments.append(
            {
                "id": idx,
                "start": seg_start,
                "end": seg_end,
                "text": seg_text,
                "words": words_out,
            }
        )

    # If mlx returned only top-level text with no segments, synthesize one.
    if not segments and text:
        segments = [
            {
                "id": 0,
                "start": 0.0,
                "end": 0.0,
                "text": text,
                "words": [],
            }
        ]

    if not text and segments:
        text = " ".join(s["text"] for s in segments if s.get("text")).strip()

    return {
        "text": text,
        "language": out_language,
        "segments": segments,
    }


def transcribe_mlx_cohere(
    model: MlxCohereTranscribeAsTimestamped,
    audio: Any,
    *,
    language: Optional[str] = None,
    transcript_mode: str = "verbatim",
    remove_punctuation_from_words: bool = False,
    verbose: bool = False,
    **_ignored,
) -> dict:
    """Run MLX Cohere Transcribe 2 and return a whisper-timestamped-compatible dict."""
    if transcript_mode not in _VALID_TRANSCRIPT_MODES:
        raise ValueError(
            f"transcript_mode must be one of {_VALID_TRANSCRIPT_MODES}, "
            f"got {transcript_mode!r}"
        )

    audio_in, temp_path, sample_rate = _audio_for_mlx_generate(audio)
    lang = language or "auto"
    try:
        # Arrays are preferred; if generate rejects non-path input, fall back to WAV.
        try:
            gen_kwargs: dict[str, Any] = {
                "language": lang,
                "transcript_mode": transcript_mode,
                "word_timestamps": True,
            }
            if sample_rate is not None and not isinstance(audio_in, str):
                gen_kwargs["sample_rate"] = sample_rate
            stt_output = model.model.generate(audio_in, **gen_kwargs)
        except (TypeError, ValueError):
            if isinstance(audio_in, str):
                raise
            fd, temp_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            try:
                import soundfile as sf

                sf.write(temp_path, np.asarray(audio_in, dtype=np.float32), _SAMPLE_RATE)
            except Exception:
                # Minimal WAV via scipy if soundfile is unavailable.
                from scipy.io import wavfile

                pcm = np.asarray(audio_in, dtype=np.float32)
                pcm_i16 = np.clip(pcm * 32767.0, -32768, 32767).astype(np.int16)
                wavfile.write(temp_path, _SAMPLE_RATE, pcm_i16)
            stt_output = model.model.generate(
                temp_path,
                language=lang,
                transcript_mode=transcript_mode,
                word_timestamps=True,
            )
    finally:
        if temp_path and os.path.isfile(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass

    out = map_mlx_stt_to_result(
        stt_output,
        language=language,
        remove_punctuation_from_words=remove_punctuation_from_words,
    )
    if verbose:
        print(out["text"])
    return out
