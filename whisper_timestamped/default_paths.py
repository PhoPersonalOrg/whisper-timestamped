"""Platform-aware default filesystem locations for recordings and model caches."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional, Sequence

_WINDOWS_IPHONE_BACKUP_ROOT = Path(r"H:/backups/2026-09-21_iPhone15Pro")
_WINDOWS_MODEL_PATH_ROOT = Path(r"F:\AITEMP\whisper_models")
_WINDOWS_REC_CONTINUOUS_DIR = Path(r"H:/ScreenRecordings/REC_continuous_video_recorder")
_WINDOWS_EYETRACKER_VR_DIR = Path(r"M:\ScreenRecordings\EyeTrackerVR_Recordings")
_WINDOWS_LIVE_EYETRACKER_VR_DIR = Path(r"L:/ScreenRecordings/EyeTrackerVR_Recordings")
_WINDOWS_PHOLOG_LOGS_DIR = Path(r"E:/Dropbox (Personal)/Databases/UnparsedData/PhoLogToLabStreamingLayer_logs")
_WINDOWS_DROPBOX_DATABASES = Path(r"E:/Dropbox (Personal)/Databases")


def running_in_wsl() -> bool:
    """True when running inside WSL (not native Windows or bare Linux)."""
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
        return True
    try:
        with open("/proc/version", encoding="utf-8") as f:
            return "microsoft" in f.read().lower()
    except OSError:
        return False


def uses_windows_drive_defaults() -> bool:
    """True on native Windows and WSL, where ``H:/`` / ``F:/`` defaults remain valid."""
    return sys.platform == "win32" or running_in_wsl()


def _env_path(name: str) -> Optional[Path]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    return Path(raw).expanduser()


def _first_existing(candidates: Sequence[Path]) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
        ## END if candidate.exists()....
    ## END for candidate in candidates...

    return candidates[0]


def _home() -> Path:
    return Path.home()


def dropbox_databases_root() -> Path:
    """Dropbox ``Databases`` root for this machine."""
    if uses_windows_drive_defaults():
        return _WINDOWS_DROPBOX_DATABASES
    home = _home()
    candidates = [
        home / "Dropbox (Personal)" / "Databases",
        home / "Dropbox" / "Databases",
    ]
    if sys.platform.startswith("linux"):
        candidates.append(home / "Recordings")
    ## END if linux fallback....

    return _first_existing(candidates)


def audio_recordings_root() -> Path:
    """Just Press Record / phone-audio library root."""
    env_root = _env_path("WHISPER_AUDIO_RECORDINGS_ROOT")
    if env_root is not None:
        return env_root
    if uses_windows_drive_defaults():
        return iphone_backup_root() / "Just Press Record"
    home = _home()
    candidates = [
        dropbox_databases_root() / "Audio Recordings",
        home / "Dropbox (Personal)" / "Databases" / "Audio Recordings",
        home / "Dropbox" / "Databases" / "Audio Recordings",
    ]
    if sys.platform.startswith("linux"):
        candidates.append(home / "Recordings" / "Audio Recordings")
    ## END if linux fallback....

    return _first_existing(candidates)


def iphone_backup_root() -> Path:
    """iPhone export snapshot root (Windows ``H:/backups/...``; POSIX audio library)."""
    env_root = _env_path("WHISPER_IPHONE_BACKUP_ROOT")
    if env_root is not None:
        return env_root
    if uses_windows_drive_defaults():
        return _WINDOWS_IPHONE_BACKUP_ROOT
    return audio_recordings_root()


def _posix_iphone_layout_override() -> bool:
    return (not uses_windows_drive_defaults()) and (_env_path("WHISPER_IPHONE_BACKUP_ROOT") is not None)


def jpr_recordings_dir() -> Path:
    if uses_windows_drive_defaults() or _posix_iphone_layout_override():
        return iphone_backup_root() / "Just Press Record"
    return audio_recordings_root()


def jpr_output_dir() -> Path:
    root = jpr_recordings_dir()
    if uses_windows_drive_defaults() or _posix_iphone_layout_override():
        return root / "transcriptions"
    existing = root / "TRANSCRIPTIONS"
    if existing.is_dir():
        return existing
    return root / "transcriptions"


def _has_jpr_filelist_csv(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    for csv_path in directory.glob("*jpr*file_list*.csv"):
        if csv_path.is_file():
            return True
        ## END if csv_path.is_file()....
    ## END for csv_path in directory.glob(...)...

    return False


def jpr_filelists_dir() -> Path:
    root = jpr_recordings_dir()
    if uses_windows_drive_defaults() or _posix_iphone_layout_override():
        return root / "filelists"
    if _has_jpr_filelist_csv(root):
        return root
    return root / "filelists"


def whisper_app_root() -> Path:
    if uses_windows_drive_defaults() or _posix_iphone_layout_override():
        return iphone_backup_root() / "WhisperApp"
    return audio_recordings_root() / "WhisperApp"


def voice_memos_root() -> Path:
    if uses_windows_drive_defaults() or _posix_iphone_layout_override():
        return iphone_backup_root() / "VoiceMemos"
    return audio_recordings_root() / "VoiceMemos"


def rec_continuous_dir() -> Path:
    if uses_windows_drive_defaults():
        return _WINDOWS_REC_CONTINUOUS_DIR
    home = _home()
    candidates = [home / "Movies" / "REC_continuous_video_recorder"]
    if sys.platform.startswith("linux"):
        candidates.append(home / "Videos" / "REC_continuous_video_recorder")
        candidates.append(home / "Recordings" / "REC_continuous_video_recorder")
    ## END if linux fallback....

    return _first_existing(candidates)


def eyetracker_vr_dir() -> Path:
    """Debut / EyeTrackerVR screen-recording folder."""
    if uses_windows_drive_defaults():
        return _WINDOWS_EYETRACKER_VR_DIR
    home = _home()
    candidates = [home / "Movies" / "EyeTrackerVR_Recordings"]
    if sys.platform.startswith("linux"):
        candidates.append(home / "Videos" / "EyeTrackerVR_Recordings")
        candidates.append(home / "Recordings" / "EyeTrackerVR_Recordings")
    ## END if linux fallback....

    return _first_existing(candidates)


def live_eyetracker_vr_dir() -> Path:
    """Live-transcription EyeTrackerVR folder (Windows ``L:/...``)."""
    if uses_windows_drive_defaults():
        return _WINDOWS_LIVE_EYETRACKER_VR_DIR
    return eyetracker_vr_dir()


def pholog_logs_dir() -> Path:
    if uses_windows_drive_defaults():
        return _WINDOWS_PHOLOG_LOGS_DIR
    return dropbox_databases_root() / "UnparsedData" / "PhoLogToLabStreamingLayer_logs"


def pholog_raw_audio_dir() -> Path:
    return pholog_logs_dir() / "raw_audio"


def live_transcripts_dir() -> Path:
    return pholog_logs_dir() / "live_transcripts"


def default_model_path_root(*, create: bool = True) -> Path:
    """OpenAI Whisper download root. POSIX uses ``~/.cache/whisper``."""
    env_root = _env_path("WHISPER_MODEL_PATH_ROOT")
    if env_root is not None:
        root = env_root
    elif uses_windows_drive_defaults():
        root = _WINDOWS_MODEL_PATH_ROOT
    else:
        root = _home() / ".cache" / "whisper"
    ## END if env / windows / posix....

    if create and not uses_windows_drive_defaults():
        root.mkdir(parents=True, exist_ok=True)
    ## END if create posix cache....

    return root
