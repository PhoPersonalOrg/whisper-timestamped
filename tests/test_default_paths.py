"""Platform-aware default path and host_path tests."""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.transcript_outputs import host_path
from whisper_timestamped.default_paths import (
    default_model_path_root,
    eyetracker_vr_dir,
    iphone_backup_root,
    jpr_filelists_dir,
    jpr_output_dir,
    jpr_recordings_dir,
    live_eyetracker_vr_dir,
    pholog_raw_audio_dir,
    rec_continuous_dir,
    uses_windows_drive_defaults,
    voice_memos_root,
    whisper_app_root,
)
from whisper_timestamped.recording_formats.debut import DebutFormat
from whisper_timestamped.recording_formats.ios_whisper_app import IOSWhisperAppFormat
from whisper_timestamped.recording_formats.just_press_record import JustPressRecordFormat
from whisper_timestamped.recording_formats.pholog_raw_audio import PhoLogRawAudioFormat
from whisper_timestamped.recording_formats.rec_continuous import (
    RecContinuousVideoRecorderFormat,
)
from whisper_timestamped.recording_formats.voice_memos import VoiceMemosFormat

_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def _is_drive_letter_path(path: Path) -> bool:
    text = str(path).replace("\\", "/")
    return bool(_DRIVE_RE.match(text))


class TestDefaultPaths(unittest.TestCase):
    def test_windows_defaults_keep_drive_letters(self) -> None:
        with mock.patch(
            "whisper_timestamped.default_paths.uses_windows_drive_defaults",
            return_value=True,
        ):
            self.assertEqual(
                str(iphone_backup_root()).replace("\\", "/"),
                "H:/backups/2026-09-21_iPhone15Pro",
            )
            self.assertEqual(
                str(default_model_path_root(create=False)).replace("\\", "/"),
                "F:/AITEMP/whisper_models",
            )
            self.assertEqual(
                str(jpr_recordings_dir()).replace("\\", "/"),
                "H:/backups/2026-09-21_iPhone15Pro/Just Press Record",
            )
            self.assertEqual(
                str(rec_continuous_dir()).replace("\\", "/"),
                "H:/ScreenRecordings/REC_continuous_video_recorder",
            )
            self.assertTrue(_is_drive_letter_path(pholog_raw_audio_dir()))
            self.assertTrue(_is_drive_letter_path(eyetracker_vr_dir()))
            self.assertTrue(_is_drive_letter_path(live_eyetracker_vr_dir()))
        ## END with windows drive defaults....


    @unittest.skipIf(
        uses_windows_drive_defaults(),
        "POSIX defaults apply on native macOS/Linux",
    )
    def test_posix_format_defaults_are_absolute_without_drive_letters(self) -> None:
        formats = [
            JustPressRecordFormat(),
            IOSWhisperAppFormat(),
            VoiceMemosFormat(),
            RecContinuousVideoRecorderFormat(),
            PhoLogRawAudioFormat(),
            DebutFormat(),
        ]
        for fmt in formats:
            paths = [fmt.default_recordings_dir]
            if fmt.default_output_dir is not None:
                paths.append(fmt.default_output_dir)
            ## END if fmt.default_output_dir is not None....

            if fmt.default_filelists_dir is not None:
                paths.append(fmt.default_filelists_dir)
            ## END if fmt.default_filelists_dir is not None....

            for path in paths:
                self.assertTrue(path.is_absolute(), msg=f"{fmt.id}: {path}")
                self.assertFalse(
                    _is_drive_letter_path(path),
                    msg=f"{fmt.id}: {path}",
                )
            ## END for path in paths...
        ## END for fmt in formats...

        model_root = default_model_path_root(create=False)
        self.assertTrue(model_root.is_absolute())
        self.assertFalse(_is_drive_letter_path(model_root))
        self.assertEqual(model_root, Path.home() / ".cache" / "whisper")

        for resolver in (
            jpr_recordings_dir,
            jpr_output_dir,
            jpr_filelists_dir,
            whisper_app_root,
            voice_memos_root,
            rec_continuous_dir,
            pholog_raw_audio_dir,
            eyetracker_vr_dir,
        ):
            path = resolver()
            self.assertTrue(path.is_absolute(), msg=str(path))
            self.assertFalse(_is_drive_letter_path(path), msg=str(path))
        ## END for resolver in resolvers...


class TestHostPath(unittest.TestCase):
    def test_wsl_maps_drive_letter_to_mnt(self) -> None:
        with mock.patch(
            "scripts.transcript_outputs._running_in_wsl",
            return_value=True,
        ):
            self.assertEqual(
                host_path("H:/backups/x"),
                Path("/mnt/h/backups/x"),
            )
        ## END with WSL host_path....


    @unittest.skipIf(
        sys.platform == "win32" or uses_windows_drive_defaults(),
        "native macOS/Linux reject Windows drive-letter paths",
    )
    def test_native_posix_rejects_drive_letter_paths(self) -> None:
        with self.assertRaises(ValueError):
            host_path("H:/backups/x")
        ## END with assertRaises ValueError....
