"""Live-mic ASR backends: faster-whisper, CrisperWhisper, Cohere, and MLX Cohere.

Each engine exposes ``transcribe_window(audio) -> list[LiveSegment]`` with times
relative to the provided window (same contract as faster-whisper segments).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

import numpy as np


@dataclass
class LiveWord:
    word: str
    start: float
    end: float
    probability: Optional[float] = None


@dataclass
class LiveSegment:
    text: str
    start: float
    end: float
    words: List[LiveWord] = field(default_factory=list)


def resolve_live_backend_kind(model_name: str) -> str:
    """Return ``faster-whisper``, ``crisper``, ``cohere``, or ``mlx`` for a model id."""
    name = (model_name or "").strip()
    if not name:
        return "faster-whisper"

    # MLX before Cohere: aliases like cohere-transcribe-2-8bit contain "cohere-transcribe".
    try:
        from whisper_timestamped.mlx_cohere_backend import is_mlx_cohere_model_name

        if is_mlx_cohere_model_name(name):
            return "mlx"
    except Exception:
        lower_early = name.lower()
        if lower_early.startswith("nativ-community/cohere-transcribe-2.0") or lower_early in (
            "cohere-transcribe-2-mlx",
            "cohere-transcribe-2-8bit",
        ):
            return "mlx"

    try:
        from whisper_timestamped.cohere_backend import is_cohere_model_name

        if is_cohere_model_name(name):
            return "cohere"
    except Exception:
        if "cohere-transcribe" in name.lower():
            return "cohere"

    lower = name.lower()
    if (
        lower.startswith("crisperwhisper-")
        or lower.startswith("crisper-")
        or lower.startswith("nyralabs/crisperwhisper")
        or "crisperwhisper2.0" in lower.replace("_", "").replace("-", "")
    ):
        return "crisper"
    return "faster-whisper"


def resolve_crisper_model_shorthand(model_name: str) -> str:
    """Map live UI ids like ``crisperwhisper-turbo`` to Crisper shorthand ``turbo``."""
    name = (model_name or "").strip()
    lower = name.lower()
    if lower.startswith("crisperwhisper-"):
        return name.split("-", 1)[1]
    if lower.startswith("crisper-"):
        return name.split("-", 1)[1]
    return name


def _segments_from_timestamped_result(result: dict) -> List[LiveSegment]:
    out: List[LiveSegment] = []
    for seg in result.get("segments") or []:
        words_src = seg.get("words") or []
        words: List[LiveWord] = []
        for w in words_src:
            words.append(
                LiveWord(
                    word=str(w.get("text", "")),
                    start=float(w["start"]),
                    end=float(w["end"]),
                    probability=(
                        float(w["confidence"])
                        if w.get("confidence") is not None
                        else None
                    ),
                )
            )
        text = str(seg.get("text") or "").strip()
        if not text and words:
            text = " ".join(w.word for w in words).strip()
        if not text and not words:
            continue
        start = float(seg.get("start", words[0].start if words else 0.0))
        end = float(seg.get("end", words[-1].end if words else start))
        out.append(LiveSegment(text=text, start=start, end=end, words=words))
    return out


class FasterWhisperLiveEngine:
    def __init__(self, model_name: str, device: str, compute_type: str, cfg: Any):
        from faster_whisper import WhisperModel

        self.cfg = cfg
        self.model = WhisperModel(
            model_name, device=device, compute_type=compute_type
        )

    def transcribe_window(self, audio: np.ndarray) -> List[LiveSegment]:
        cfg = self.cfg
        transcribe_kwargs = dict(
            language=cfg.language,
            beam_size=cfg.beam_size,
            vad_filter=cfg.vad_filter,
            temperature=cfg.temperature,
            word_timestamps=cfg.word_timestamps,
            no_speech_threshold=cfg.no_speech_threshold,
            condition_on_previous_text=True,
        )
        if cfg.initial_prompt:
            transcribe_kwargs["initial_prompt"] = cfg.initial_prompt
        if cfg.hotwords:
            transcribe_kwargs["hotwords"] = " ".join(cfg.hotwords)

        try:
            segments, _info = self.model.transcribe(audio, **transcribe_kwargs)
        except TypeError:
            for drop_key in (
                "hotwords",
                "initial_prompt",
                "condition_on_previous_text",
                "no_speech_threshold",
            ):
                transcribe_kwargs.pop(drop_key, None)
                try:
                    segments, _info = self.model.transcribe(
                        audio, **transcribe_kwargs
                    )
                    break
                except TypeError:
                    continue
            else:
                segments, _info = self.model.transcribe(
                    audio,
                    language=cfg.language,
                    beam_size=cfg.beam_size,
                    vad_filter=cfg.vad_filter,
                    temperature=cfg.temperature,
                    word_timestamps=cfg.word_timestamps,
                )

        out: List[LiveSegment] = []
        for seg in segments:
            words: List[LiveWord] = []
            if getattr(seg, "words", None):
                for w in seg.words:
                    words.append(
                        LiveWord(
                            word=w.word,
                            start=float(w.start),
                            end=float(w.end),
                            probability=getattr(w, "probability", None),
                        )
                    )
            out.append(
                LiveSegment(
                    text=(seg.text or "").strip(),
                    start=float(seg.start),
                    end=float(seg.end),
                    words=words,
                )
            )
        return out


class CrisperLiveEngine:
    def __init__(self, model_name: str, device: str, cfg: Any):
        from whisper_timestamped.crisper_backend import load_crisper_model

        self.cfg = cfg
        shorthand = resolve_crisper_model_shorthand(model_name)
        runtime = getattr(cfg, "crisper_runtime", "auto") or "auto"
        self.wrapper = load_crisper_model(
            shorthand, device=device, crisper_runtime=runtime
        )

    def transcribe_window(self, audio: np.ndarray) -> List[LiveSegment]:
        from whisper_timestamped.crisper_backend import transcribe_crisper

        cfg = self.cfg
        mode = getattr(cfg, "crisper_mode", "verbatim") or "verbatim"
        result = transcribe_crisper(
            self.wrapper,
            audio,
            language=cfg.language or "en",
            crisper_mode=mode,
            hotwords=cfg.hotwords,
            verbose=False,
        )
        return _segments_from_timestamped_result(result)


class CohereLiveEngine:
    def __init__(self, model_name: str, device: str, cfg: Any):
        from whisper_timestamped.cohere_backend import load_cohere_model

        self.cfg = cfg
        self.wrapper = load_cohere_model(model_name, device=device)

    def transcribe_window(self, audio: np.ndarray) -> List[LiveSegment]:
        from whisper_timestamped.cohere_backend import transcribe_cohere

        cfg = self.cfg
        mode = getattr(cfg, "cohere_transcript_mode", "verbatim") or "verbatim"
        result = transcribe_cohere(
            self.wrapper,
            audio,
            language=cfg.language,
            transcript_mode=mode,
            verbose=False,
        )
        return _segments_from_timestamped_result(result)


class MlxCohereLiveEngine:
    def __init__(self, model_name: str, device: str, cfg: Any):
        from whisper_timestamped.mlx_cohere_backend import load_mlx_cohere_model

        self.cfg = cfg
        self.wrapper = load_mlx_cohere_model(model_name, device=device)

    def transcribe_window(self, audio: np.ndarray) -> List[LiveSegment]:
        from whisper_timestamped.mlx_cohere_backend import transcribe_mlx_cohere

        cfg = self.cfg
        mode = getattr(cfg, "cohere_transcript_mode", "verbatim") or "verbatim"
        result = transcribe_mlx_cohere(
            self.wrapper,
            audio,
            language=cfg.language,
            transcript_mode=mode,
            verbose=False,
        )
        return _segments_from_timestamped_result(result)


def create_live_engine(cfg: Any, device: str, compute_type: str):
    """Build the live window engine for ``cfg.model``."""
    kind = resolve_live_backend_kind(cfg.model)
    if kind == "mlx":
        return "mlx", MlxCohereLiveEngine(cfg.model, device=device, cfg=cfg)
    if kind == "cohere":
        return "cohere", CohereLiveEngine(cfg.model, device=device, cfg=cfg)
    if kind == "crisper":
        return "crisper", CrisperLiveEngine(cfg.model, device=device, cfg=cfg)
    return "faster-whisper", FasterWhisperLiveEngine(
        cfg.model, device=device, compute_type=compute_type, cfg=cfg
    )
