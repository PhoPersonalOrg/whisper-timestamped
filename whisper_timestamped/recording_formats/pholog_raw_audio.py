"""PhoLogToLabStreamingLayer raw_audio WAV format with JSON sidecars."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

from whisper_timestamped.recording_formats.base import RecordingsFormat

_AUDIO_STEM_RE = re.compile(r"^(\d{8}_\d{6})_audio$", re.IGNORECASE)

_DEFAULT_RECORDINGS_DIR = Path(
    r"E:/Dropbox (Personal)/Databases/UnparsedData/PhoLogToLabStreamingLayer_logs/raw_audio"
)

_EXTRA_COLUMNS = (
    "audio_sidecar",
    "start_lsl_clock",
    "stop_lsl_clock",
    "frames_written",
    "sample_rate",
    "complete",
)


def sidecar_path_for(recording_file: Path) -> Path:
    """Mirror PhoLog RecoverableWavWriter: ``file.wav`` → ``file.json``."""
    return recording_file.with_suffix(".json")


def parse_pholog_audio_filename(path: Path) -> Optional[datetime]:
    """Parse ``YYYYMMDD_HHMMSS_audio`` stem into a naive local datetime."""
    match = _AUDIO_STEM_RE.match(path.stem)
    if match is None:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y%m%d_%H%M%S")
    except ValueError:
        return None


def read_audio_sidecar(recording_file: Path) -> Optional[Dict[str, Any]]:
    """Load the PhoLog raw-audio sidecar JSON next to *recording_file*, or None."""
    sidecar = sidecar_path_for(recording_file)
    if not sidecar.is_file():
        return None
    try:
        with open(sidecar, encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def is_pholog_audio_sidecar_path(path: Path) -> bool:
    """True when *path* is a ``*_audio.json`` sidecar (not media)."""
    if path.suffix.lower() != ".json":
        return False
    return _AUDIO_STEM_RE.match(path.stem) is not None


def _start_datetime_to_local_str(raw: Any, tz_name: str) -> Optional[str]:
    """Convert sidecar ``start_datetime`` ISO string to ``YYYY-MM-DD HH:MM:SS`` local."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(ZoneInfo(tz_name)).replace(tzinfo=None)
    return dt.strftime("%Y-%m-%d %H:%M:%S")


class PhoLogRawAudioFormat(RecordingsFormat):
    """``{YYYYMMDD_HHMMSS}_audio.wav`` from PhoLogToLabStreamingLayer raw_audio."""

    def __init__(self) -> None:
        root = _DEFAULT_RECORDINGS_DIR
        super().__init__(
            id="pholog_raw_audio",
            label="PhoLog raw_audio",
            media_extensions=(".wav",),
            input_mode="directory",
            default_recordings_dir=root,
            default_output_dir=root / "transcriptions",
            default_filelists_dir=root / "filelists",
            filelist_name_prefix="pholog_raw_audio",
            nest_one_level=False,
            extra_filelist_columns=_EXTRA_COLUMNS,
        )


    def matches_file(self, path: Path) -> bool:
        if path.suffix.lower() not in self.media_extensions:
            return False
        return parse_pholog_audio_filename(path) is not None


    def extract_creation_time(self, path: Path, tz_name: str = "America/Los_Angeles") -> Optional[str]:
        sidecar = read_audio_sidecar(path)
        if sidecar is not None:
            from_sidecar = _start_datetime_to_local_str(
                sidecar.get("start_datetime"), tz_name
            )
            if from_sidecar is not None:
                return from_sidecar
            ## END if from_sidecar is not None....
        ## END if sidecar is not None....

        parsed = parse_pholog_audio_filename(path)
        if parsed is None:
            return None
        return parsed.strftime("%Y-%m-%d %H:%M:%S")


    def extra_row_fields(self, path: Path) -> Dict[str, Any]:
        fields: Dict[str, Any] = {
            "audio_sidecar": "",
            "start_lsl_clock": "",
            "stop_lsl_clock": "",
            "frames_written": "",
            "sample_rate": "",
            "complete": "",
        }
        sidecar_path = sidecar_path_for(path)
        sidecar = read_audio_sidecar(path)
        if sidecar is None:
            if sidecar_path.is_file():
                fields["audio_sidecar"] = str(sidecar_path)
            return fields
        ## END if sidecar is None....

        fields["audio_sidecar"] = str(sidecar_path)
        if "start_lsl_clock" in sidecar and sidecar["start_lsl_clock"] is not None:
            fields["start_lsl_clock"] = sidecar["start_lsl_clock"]
        ## END if start_lsl_clock....
        if "stop_lsl_clock" in sidecar and sidecar["stop_lsl_clock"] is not None:
            fields["stop_lsl_clock"] = sidecar["stop_lsl_clock"]
        ## END if stop_lsl_clock....
        if "frames_written" in sidecar and sidecar["frames_written"] is not None:
            fields["frames_written"] = sidecar["frames_written"]
        ## END if frames_written....
        if "sample_rate" in sidecar and sidecar["sample_rate"] is not None:
            fields["sample_rate"] = sidecar["sample_rate"]
        ## END if sample_rate....
        if "complete" in sidecar and sidecar["complete"] is not None:
            fields["complete"] = sidecar["complete"]
        ## END if complete....
        return fields
