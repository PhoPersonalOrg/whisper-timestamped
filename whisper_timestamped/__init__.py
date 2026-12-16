"""Public package API for whisper-timestamped.

Heavy dependencies (torch / openai-whisper) are imported lazily so lightweight
submodules such as ``app_config`` and ``recording_formats`` can be used by the
GUI without paying CUDA startup cost on launch.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "available_models",
    "_download",
    "_MODELS",
    "audio",
    "decoding",
    "model",
    "normalizers",
    "tokenizer",
    "utils",
    "load_audio",
    "log_mel_spectrogram",
    "pad_or_trim",
    "DecodingOptions",
    "DecodingResult",
    "decode",
    "detect_language",
    "Whisper",
    "ModelDimensions",
    "transcribe_timestamped",
    "transcribe",
    "load_model",
    "__version__",
]

# name -> (module, attribute). Relative modules are resolved against this package.
#
# ``transcribe`` is intentionally NOT listed here: importing
# ``whisper_timestamped.transcribe`` binds that name to the submodule, which
# would shadow a lazy function attribute and make ``whisper.transcribe(...)``
# raise TypeError: 'module' object is not callable. Use the thin wrapper below.
_LAZY_ATTRS = {
    "available_models": ("whisper", "available_models"),
    "_download": ("whisper", "_download"),
    "_MODELS": ("whisper", "_MODELS"),
    "audio": ("whisper", "audio"),
    "decoding": ("whisper", "decoding"),
    "model": ("whisper", "model"),
    "normalizers": ("whisper", "normalizers"),
    "tokenizer": ("whisper", "tokenizer"),
    "utils": ("whisper", "utils"),
    "load_audio": ("whisper.audio", "load_audio"),
    "log_mel_spectrogram": ("whisper.audio", "log_mel_spectrogram"),
    "pad_or_trim": ("whisper.audio", "pad_or_trim"),
    "DecodingOptions": ("whisper.decoding", "DecodingOptions"),
    "DecodingResult": ("whisper.decoding", "DecodingResult"),
    "decode": ("whisper.decoding", "decode"),
    "detect_language": ("whisper.decoding", "detect_language"),
    "Whisper": ("whisper.model", "Whisper"),
    "ModelDimensions": ("whisper.model", "ModelDimensions"),
    "transcribe_timestamped": ("whisper_timestamped.transcribe", "transcribe_timestamped"),
    "load_model": ("whisper_timestamped.transcribe", "load_model"),
    "__version__": ("whisper_timestamped.transcribe", "__version__"),
}


def transcribe(*args: Any, **kwargs: Any) -> Any:
    """Lazy alias for ``transcribe_timestamped`` (must not collide with the submodule)."""
    from whisper_timestamped.transcribe import transcribe_timestamped as _transcribe

    return _transcribe(*args, **kwargs)


def __getattr__(name: str) -> Any:
    try:
        module_name, attr_name = _LAZY_ATTRS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    ## END try known lazy attr....

    import importlib

    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
