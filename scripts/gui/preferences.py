"""Persist GUI path/filelist preferences via QSettings."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List

from PyQt6.QtCore import QSettings

from scripts.gui.idle import (
    DEFAULT_IDLE_SECONDS,
    DEFAULT_LOW_PRIORITY,
    DEFAULT_RUN_WHEN,
    normalize_idle_seconds,
    normalize_run_when,
)
from whisper_timestamped.app_config import (
    SourceSpec,
    collapse_duplicate_csv_sources,
    sources_from_legacy_loaded_csvs,
    sources_from_prefs_list,
    sources_to_prefs_list,
)
from whisper_timestamped.recording_formats.completeness import (
    default_watch_folders,
    normalize_watch_folders,
)

# Offline transcription GUI defaults (fresh prefs / empty fallbacks).
# Apple Silicon defaults to the MLX quantized Cohere port.
IS_APPLE_SILICON = sys.platform == "darwin" and platform.machine() == "arm64"
DEFAULT_TRANSCRIBE_BACKEND = "mlx" if IS_APPLE_SILICON else "cohere"
DEFAULT_TRANSCRIBE_MODEL = (
    "cohere-transcribe-2-8bit" if IS_APPLE_SILICON else "cohere-transcribe-2"
)
DEFAULT_TRANSCRIBE_MODE = "verbatim"
DEFAULT_EXIT_WHEN_FINISHED = False
# Model combo for Cohere (transformers) and MLX backends.
COHERE_MODEL_CHOICES = (
    (
        "cohere-transcribe-2-8bit",
        "cohere-transcribe-2-mlx",
        "cohere-transcribe-2",
        "cohere-transcribe-2-nano",
    )
    if IS_APPLE_SILICON
    else (
        "cohere-transcribe-2",
        "cohere-transcribe-2-nano",
    )
)
COHERE_MODEL_PLACEHOLDER = (
    "cohere-transcribe-2-8bit / cohere-transcribe-2 "
    "(or nativ-community / CohereLabs HF ids)"
    if IS_APPLE_SILICON
    else (
        "cohere-transcribe-2 or cohere-transcribe-2-nano "
        "(or CohereLabs/cohere-transcribe-2.0[-nano])"
    )
)
# Backends that use the Cohere/MLX model combo + verbatim/clean mode.
COHERE_LIKE_BACKENDS = (
    "cohere",
    "cohere-transcribe",
    "mlx",
    "mlx-cohere",
    "mlx-audio",
)


def is_cohere_like_backend(backend: str | None) -> bool:
    return (backend or "").strip() in COHERE_LIKE_BACKENDS


def transcribe_backend_choices() -> tuple[tuple[str, str], ...]:
    """``(label, backend_id)`` rows for the GUI backend combo (platform-aware)."""
    rows: list[tuple[str, str]] = []
    if IS_APPLE_SILICON:
        rows.append(("MLX Cohere (Apple Silicon)", "mlx"))
    rows.extend(
        [
            ("Cohere Transcribe 2", "cohere"),
            ("CrisperWhisper", "crisperwhisper"),
            ("OpenAI Whisper", "openai-whisper"),
        ]
    )
    return tuple(rows)


def _settings() -> QSettings:
    return QSettings()


def _load_loaded_csvs(s: QSettings) -> Dict[str, Path]:
    """Deserialize legacy format_id → CSV path map; skip missing files."""
    loaded_csvs: Dict[str, Path] = {}
    raw = s.value("loaded_csvs", "")
    mapping: Dict[str, Any] = {}
    if isinstance(raw, dict):
        mapping = raw
    elif isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                mapping = parsed
        except json.JSONDecodeError:
            mapping = {}
        ## END try json.loads....

    ## END if raw type....

    for format_id, path_str in mapping.items():
        if not format_id or not path_str:
            continue
        path = Path(str(path_str))
        if path.is_file():
            loaded_csvs[str(format_id)] = path
        ## END if path.is_file()....

    ## END for format_id, path_str in mapping.items()....

    return loaded_csvs


def _load_sources(s: QSettings) -> Dict[str, SourceSpec]:
    """Load source map; migrate from legacy ``loaded_csvs`` when needed."""
    raw = s.value("sources", "")
    parsed: Any = raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = []
        ## END try json.loads....

    ## END if raw is str....

    sources = sources_from_prefs_list(parsed if isinstance(parsed, list) else [])
    if sources:
        # Drop CSV paths that no longer exist (keep source otherwise).
        for spec in sources.values():
            if spec.csv_path and not Path(spec.csv_path).is_file():
                spec.csv_path = ""
            ## END if csv missing....

        ## END for spec in sources.values()....

        return sources
    ## END if sources....

    legacy = _load_loaded_csvs(s)
    return sources_from_legacy_loaded_csvs(legacy)


def _coerce_bool(raw: Any, default: bool) -> bool:
    if raw is None:
        return default
    if isinstance(raw, str):
        text = raw.strip().lower()
        if not text:
            return default
        return text not in ("0", "false", "no")
    ## END if raw is str....

    return bool(raw)


def _load_watch_folders(s: QSettings) -> List[Dict[str, Any]]:
    raw = s.value("watch/folders", "")
    parsed: Any = raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = []
        ## END try json.loads....

    folders = normalize_watch_folders(parsed)
    if folders:
        return folders
    return default_watch_folders()


def load_prefs() -> Dict[str, Any]:
    """Load path-related prefs. Drop loaded CSV paths that no longer exist."""
    s = _settings()
    watch_enabled = _coerce_bool(s.value("watch/enabled", True), True)
    watch_low_priority = _coerce_bool(
        s.value("watch/low_priority", DEFAULT_LOW_PRIORITY),
        DEFAULT_LOW_PRIORITY,
    )

    hidden_raw = s.value("table/hidden_columns", "")
    hidden_columns: List[str] = []
    if isinstance(hidden_raw, list):
        hidden_columns = [str(name) for name in hidden_raw if name]
    elif isinstance(hidden_raw, str) and hidden_raw.strip():
        try:
            parsed_hidden = json.loads(hidden_raw)
            if isinstance(parsed_hidden, list):
                hidden_columns = [str(name) for name in parsed_hidden if name]
            ## END if parsed_hidden is list....

        except json.JSONDecodeError:
            hidden_columns = []
        ## END try json.loads....

    ## END if hidden_raw type....

    return {
        "scan_audio_dir": str(s.value("scan/audio_dir", "") or ""),
        "scan_format_id": str(s.value("scan/format_id", "") or ""),
        "scan_timezone": str(s.value("scan/timezone", "") or ""),
        "scan_csv_path": str(s.value("scan/csv_path", "") or ""),
        "scan_max_workers": s.value("scan/max_workers", ""),
        "loaded_csvs": _load_loaded_csvs(s),
        "sources": _load_sources(s),
        "config_last_path": str(s.value("config/last_path", "") or ""),
        "config_name": str(s.value("config/name", "") or ""),
        "browse_load_csv_dir": str(s.value("browse/load_csv_dir", "") or ""),
        "browse_config_dir": str(s.value("browse/config_dir", "") or ""),
        "transcribe_output_dir": str(s.value("transcribe/output_dir", "") or ""),
        "transcribe_backend": str(
            s.value("transcribe/backend", DEFAULT_TRANSCRIBE_BACKEND)
            or DEFAULT_TRANSCRIBE_BACKEND
        ),
        "transcribe_model": str(
            s.value("transcribe/model", DEFAULT_TRANSCRIBE_MODEL)
            or DEFAULT_TRANSCRIBE_MODEL
        ),
        "transcribe_crisper_mode": str(
            s.value("transcribe/crisper_mode", DEFAULT_TRANSCRIBE_MODE)
            or DEFAULT_TRANSCRIBE_MODE
        ),
        "exit_when_finished": _coerce_bool(
            s.value("transcribe/exit_when_finished", DEFAULT_EXIT_WHEN_FINISHED),
            DEFAULT_EXIT_WHEN_FINISHED,
        ),
        "watch_enabled": watch_enabled,
        "watch_folders": _load_watch_folders(s),
        "watch_run_when": normalize_run_when(
            s.value("watch/run_when", DEFAULT_RUN_WHEN)
        ),
        "watch_idle_seconds": normalize_idle_seconds(
            s.value("watch/idle_seconds", DEFAULT_IDLE_SECONDS)
        ),
        "watch_low_priority": watch_low_priority,
        "hidden_columns": hidden_columns,
    }


def save_prefs(prefs: Dict[str, Any]) -> None:
    """Write path-related prefs to QSettings."""
    s = _settings()
    s.setValue("scan/audio_dir", str(prefs.get("scan_audio_dir", "") or ""))
    s.setValue("scan/format_id", str(prefs.get("scan_format_id", "") or ""))
    s.setValue("scan/timezone", str(prefs.get("scan_timezone", "") or ""))
    s.setValue("scan/csv_path", str(prefs.get("scan_csv_path", "") or ""))
    s.setValue("scan/max_workers", str(prefs.get("scan_max_workers", "") or ""))
    s.setValue("browse/load_csv_dir", str(prefs.get("browse_load_csv_dir", "") or ""))
    s.setValue(
        "transcribe/output_dir",
        str(prefs.get("transcribe_output_dir", "") or ""),
    )
    s.setValue(
        "transcribe/backend",
        str(
            prefs.get("transcribe_backend", DEFAULT_TRANSCRIBE_BACKEND)
            or DEFAULT_TRANSCRIBE_BACKEND
        ),
    )
    s.setValue(
        "transcribe/model",
        str(
            prefs.get("transcribe_model", DEFAULT_TRANSCRIBE_MODEL)
            or DEFAULT_TRANSCRIBE_MODEL
        ),
    )
    s.setValue(
        "transcribe/crisper_mode",
        str(
            prefs.get("transcribe_crisper_mode", DEFAULT_TRANSCRIBE_MODE)
            or DEFAULT_TRANSCRIBE_MODE
        ),
    )
    s.setValue(
        "transcribe/exit_when_finished",
        bool(prefs.get("exit_when_finished", DEFAULT_EXIT_WHEN_FINISHED)),
    )
    s.setValue("watch/enabled", bool(prefs.get("watch_enabled", True)))
    s.setValue(
        "watch/run_when",
        normalize_run_when(prefs.get("watch_run_when", DEFAULT_RUN_WHEN)),
    )
    s.setValue(
        "watch/idle_seconds",
        normalize_idle_seconds(prefs.get("watch_idle_seconds", DEFAULT_IDLE_SECONDS)),
    )
    s.setValue(
        "watch/low_priority",
        bool(prefs.get("watch_low_priority", DEFAULT_LOW_PRIORITY)),
    )
    hidden_columns = [
        str(name) for name in (prefs.get("hidden_columns") or []) if name
    ]
    s.setValue("table/hidden_columns", json.dumps(hidden_columns))
    s.setValue(
        "watch/folders",
        json.dumps(normalize_watch_folders(prefs.get("watch_folders") or [])),
    )

    sources = prefs.get("sources") or {}
    if isinstance(sources, dict):
        sources = collapse_duplicate_csv_sources(
            {
                sid: spec
                for sid, spec in sources.items()
                if isinstance(spec, SourceSpec)
            }
        )
        prefs["sources"] = sources
        s.setValue("sources", json.dumps(sources_to_prefs_list(sources)))
        # Keep legacy loaded_csvs in sync for older builds / migration.
        legacy = {
            str(spec.format_id): str(spec.csv_path)
            for spec in sources.values()
            if isinstance(spec, SourceSpec) and spec.format_id and spec.csv_path
        }
        # Last writer wins per format_id (legacy shape).
        s.setValue("loaded_csvs", json.dumps(legacy))
    else:
        loaded = prefs.get("loaded_csvs") or {}
        serializable = {
            str(fid): str(Path(path))
            for fid, path in loaded.items()
            if fid and path
        }
        s.setValue("loaded_csvs", json.dumps(serializable))
    ## END if sources is dict....

    s.setValue("config/last_path", str(prefs.get("config_last_path", "") or ""))
    s.setValue("config/name", str(prefs.get("config_name", "") or ""))
    s.setValue("browse/config_dir", str(prefs.get("browse_config_dir", "") or ""))
    s.sync()
