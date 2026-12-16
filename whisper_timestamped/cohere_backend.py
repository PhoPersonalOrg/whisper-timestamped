"""Adapter: Cohere Transcribe 2 → whisper-timestamped result dict.

Loads ``CohereLabs/cohere-transcribe-2.0`` (and nano) via ``transformers``
``AutoProcessor`` / ``AutoModelForSpeechSeq2Seq``, runs local inference with
native 10 ms word timestamps (``return_alignment_logits=True`` +
``align_word_timestamps``), and maps onto the existing
``{text, language, segments[].words[]}`` schema.
"""

from __future__ import annotations

import os
import string
import sys
from typing import Any, Optional, Union

import numpy as np

# Short aliases and full Hugging Face repo IDs.
COHERE_MODEL_ALIASES: dict[str, str] = {
    "cohere-transcribe-2": "CohereLabs/cohere-transcribe-2.0",
    "cohere-transcribe-2.0": "CohereLabs/cohere-transcribe-2.0",
    "cohere-transcribe-2.0-nano": "CohereLabs/cohere-transcribe-2.0-nano",
    "cohere-transcribe-2-nano": "CohereLabs/cohere-transcribe-2.0-nano",
    "CohereLabs/cohere-transcribe-2.0": "CohereLabs/cohere-transcribe-2.0",
    "CohereLabs/cohere-transcribe-2.0-nano": "CohereLabs/cohere-transcribe-2.0-nano",
}

_COHERE_HF_PREFIX = "coherelabs/cohere-transcribe-2"
_VALID_TRANSCRIPT_MODES = ("verbatim", "clean")
_SAMPLE_RATE = 16000


class CohereTranscribeAsTimestamped:
    """Thin wrapper so ``isinstance`` / identity checks can detect the backend."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        name: str,
        device: str,
        dtype: Any,
    ):
        self.model = model
        self.processor = processor
        self.name = name
        self.device = device
        self.dtype = dtype

    def __repr__(self) -> str:
        return (
            f"CohereTranscribeAsTimestamped(name={self.name!r}, "
            f"device={self.device!r})"
        )


def is_cohere_model(model: Any) -> bool:
    return isinstance(model, CohereTranscribeAsTimestamped)


def is_cohere_model_name(name: str) -> bool:
    """True when ``name`` is a known Cohere Transcribe 2 alias or HF id."""
    if not name or not isinstance(name, str):
        return False
    key = name.strip()
    if key in COHERE_MODEL_ALIASES:
        return True
    return key.lower().startswith(_COHERE_HF_PREFIX) or key.lower() in {
        k.lower() for k in COHERE_MODEL_ALIASES
    }


def resolve_cohere_model_id(name: str) -> str:
    """Resolve a model alias to a Hugging Face repo id (or pass through)."""
    key = name.strip()
    if key in COHERE_MODEL_ALIASES:
        return COHERE_MODEL_ALIASES[key]
    # Case-insensitive alias lookup
    lower_map = {k.lower(): v for k, v in COHERE_MODEL_ALIASES.items()}
    if key.lower() in lower_map:
        return lower_map[key.lower()]
    if key.lower().startswith(_COHERE_HF_PREFIX) or "/" in key:
        return key
    known = ", ".join(sorted(set(COHERE_MODEL_ALIASES.keys())))
    raise ValueError(
        f"Unknown Cohere Transcribe model {name!r}. "
        f"Use one of: {known}, or a Hugging Face id / local path."
    )


def _resolve_device(device: Optional[Union[str, Any]]) -> str:
    if device is None:
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    device_str = str(device)
    if device_str.startswith("cuda"):
        return "cuda" if device_str == "cuda" else device_str
    return device_str


def _resolve_dtype(dtype: Optional[Any], device: str) -> Any:
    import torch

    if dtype is not None:
        if isinstance(dtype, str):
            mapping = {
                "float16": torch.float16,
                "fp16": torch.float16,
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float32": torch.float32,
                "fp32": torch.float32,
            }
            return mapping.get(dtype.lower(), torch.float32)
        return dtype
    if device.startswith("cuda"):
        return torch.float16
    return torch.float32


def _hub_kernels_need_disable() -> bool:
    """True when HF hub kernels would fail (no Triton on native Windows).

    Recent transformers defaults ``use_kernels=True``, which pulls Liger RMSNorm
    via the ``kernels`` package and imports ``triton``. Official Triton wheels
    are not published for native Windows, so loading crashes with
    ``No module named 'triton'``. See huggingface/transformers#51653.
    """
    if sys.platform == "win32":
        return True
    try:
        import triton  # noqa: F401
    except ImportError:
        return True
    return False


def _from_pretrained_kwargs(base: dict[str, Any]) -> dict[str, Any]:
    """Augment ``from_pretrained`` kwargs for Windows / missing-triton safety."""
    kwargs = dict(base)
    if _hub_kernels_need_disable():
        # Prefer the explicit API; also set the env fallback for older builds.
        os.environ.setdefault("USE_HUB_KERNELS", "0")
        kwargs["use_kernels"] = False
    return kwargs


def load_cohere_model(
    name: str,
    device: Optional[Union[str, Any]] = None,
    dtype: Optional[Any] = None,
    download_root: Optional[str] = None,
) -> CohereTranscribeAsTimestamped:
    """Load Cohere Transcribe 2 / Nano via transformers Auto* classes."""
    try:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    except ImportError as exc:
        raise ImportError(
            "Cohere Transcribe 2 requires transformers from the Hugging Face "
            "main branch (Python 3.11+). Install with:\n"
            '  uv sync --extra cohere\n'
            "or:\n"
            '  pip install "transformers[torch,audio] @ '
            'git+https://github.com/huggingface/transformers"'
        ) from exc

    import torch

    model_id = resolve_cohere_model_id(name)
    device_str = _resolve_device(device)
    torch_dtype = _resolve_dtype(dtype, device_str)

    cache_kwargs: dict[str, Any] = {}
    if download_root:
        cache_kwargs["cache_dir"] = os.path.join(
            download_root, "huggingface", "hub"
        )

    processor = AutoProcessor.from_pretrained(model_id, **cache_kwargs)

    load_kwargs = _from_pretrained_kwargs(
        {
            "torch_dtype": torch_dtype,
            **cache_kwargs,
        }
    )

    def _load(**extra: Any):
        try:
            return AutoModelForSpeechSeq2Seq.from_pretrained(
                model_id, **load_kwargs, **extra
            )
        except TypeError:
            # Older transformers without use_kernels= — env var still helps.
            fallback = {k: v for k, v in load_kwargs.items() if k != "use_kernels"}
            return AutoModelForSpeechSeq2Seq.from_pretrained(
                model_id, **fallback, **extra
            )

    # device_map="auto" needs accelerate and is awkward for explicit CPU.
    if device_str == "cpu":
        model = _load(device_map=None)
        model = model.to("cpu")
    elif device is not None and str(device) not in ("cuda", "auto", None):
        # Explicit device string such as "cuda:0"
        model = _load(device_map=None)
        model = model.to(device_str)
    else:
        model = _load(device_map="auto")

    return CohereTranscribeAsTimestamped(
        model=model,
        processor=processor,
        name=model_id,
        device=device_str,
        dtype=torch_dtype,
    )


def _strip_punctuation(text: str) -> str:
    return text.strip(string.punctuation + " ")


def _model_device(model: Any) -> Any:
    """Best-effort device for tensors after device_map=auto or .to(...)."""
    try:
        return model.device
    except Exception:
        pass
    try:
        return next(model.parameters()).device
    except StopIteration:
        import torch

        return torch.device("cpu")


def _audio_for_processor(audio: Any) -> Any:
    """Normalize audio to a path, URL, or mono float32 16 kHz array."""
    if isinstance(audio, str):
        return audio

    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        # Prefer channel-first (C, T) when C is small
        audio = audio.mean(axis=0) if audio.shape[0] <= 8 else audio.mean(axis=-1)
    return audio


def map_cohere_words_to_result(
    text: str,
    language: Optional[str],
    word_chunks: list[dict],
    *,
    remove_punctuation_from_words: bool = False,
    time_offset: float = 0.0,
) -> dict:
    """Map Cohere ``align_word_timestamps`` chunks to the timestamped schema.

    ``word_chunks`` items look like
    ``{"text": "hello", "timestamp": (start, end)}`` (and optionally confidence).
    """
    flat_words: list[dict] = []
    for chunk in word_chunks or []:
        ts = chunk.get("timestamp")
        if ts is None or len(ts) < 2:
            continue
        start, end = float(ts[0]) + time_offset, float(ts[1]) + time_offset
        wtext = chunk.get("text", "")
        if remove_punctuation_from_words:
            wtext = _strip_punctuation(wtext)
        if not wtext:
            continue
        word: dict[str, Any] = {
            "text": wtext,
            "start": start,
            "end": end,
        }
        if "confidence" in chunk and chunk["confidence"] is not None:
            word["confidence"] = float(chunk["confidence"])
        flat_words.append(word)

    if flat_words:
        seg_start = flat_words[0]["start"]
        seg_end = flat_words[-1]["end"]
    else:
        seg_start = time_offset
        seg_end = time_offset

    return {
        "text": text,
        "language": language,
        "segments": [
            {
                "id": 0,
                "start": seg_start,
                "end": seg_end,
                "text": text,
                "words": flat_words,
            }
        ],
    }


def apply_vad_time_offset(result: dict, convert_timestamps) -> dict:
    """Offset segment/word times from VAD-compressed audio back to original."""
    if convert_timestamps is None:
        return result
    for segment in result.get("segments", []):
        for word in segment.get("words", []):
            word["start"], word["end"] = convert_timestamps(
                word["start"], word["end"]
            )
        if segment.get("words"):
            segment["start"] = segment["words"][0]["start"]
            segment["end"] = segment["words"][-1]["end"]
        else:
            segment["start"], segment["end"] = convert_timestamps(
                segment["start"], segment["end"]
            )
    return result


def transcribe_cohere(
    model: CohereTranscribeAsTimestamped,
    audio: Any,
    *,
    language: Optional[str] = None,
    transcript_mode: str = "verbatim",
    remove_punctuation_from_words: bool = False,
    verbose: bool = False,
    **_ignored,
) -> dict:
    """Run Cohere Transcribe 2 and return a whisper-timestamped-compatible dict."""
    if transcript_mode not in _VALID_TRANSCRIPT_MODES:
        raise ValueError(
            f"transcript_mode must be one of {_VALID_TRANSCRIPT_MODES}, "
            f"got {transcript_mode!r}"
        )

    processor = model.processor
    hf_model = model.model
    audio_in = _audio_for_processor(audio)

    # language=None → automatic detection (Cohere does not report the label).
    inputs = processor.apply_transcription_request(
        audio_in,
        language=language,
        transcript_mode=transcript_mode,
    )
    target_device = _model_device(hf_model)
    inputs = inputs.to(target_device, dtype=model.dtype)

    outputs = hf_model.generate(**inputs, return_alignment_logits=True)

    audio_chunk_index = inputs.get("audio_chunk_index")
    texts = processor.decode(
        outputs.sequences,
        skip_special_tokens=True,
        audio_chunk_index=audio_chunk_index,
    )
    if isinstance(texts, str):
        text = texts
        text_list = [texts]
    else:
        text_list = list(texts)
        text = text_list[0] if text_list else ""

    attention_mask = inputs.get("attention_mask")
    timestamps = processor.align_word_timestamps(
        text_list if len(text_list) > 1 else text,
        outputs.alignment_logits,
        attention_mask,
        language=language,
        audio_chunk_index=audio_chunk_index,
    )

    # align_word_timestamps returns a dict for one audio, or a list of dicts.
    if isinstance(timestamps, list):
        ts0 = timestamps[0] if timestamps else {"chunks": []}
    else:
        ts0 = timestamps or {"chunks": []}
    word_chunks = ts0.get("chunks") or []

    out = map_cohere_words_to_result(
        text,
        language,
        word_chunks,
        remove_punctuation_from_words=remove_punctuation_from_words,
    )
    if verbose:
        print(out["text"])
    return out
