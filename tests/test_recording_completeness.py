"""Unit tests for recording completeness and default watch-folder seeding."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from whisper_timestamped.recording_formats.completeness import (
    default_watch_folders,
    is_recording_complete,
    normalize_watch_folders,
    output_dir_for_format,
    recording_path_for_event,
    skip_watch_reason,
)
from whisper_timestamped.recording_formats.just_press_record import (
    JustPressRecordFormat,
)
from whisper_timestamped.recording_formats.pholog_raw_audio import (
    PhoLogRawAudioFormat,
    sidecar_path_for as pholog_sidecar_path_for,
)
from whisper_timestamped.recording_formats.rec_continuous import (
    RecContinuousVideoRecorderFormat,
    sidecar_path_for,
)


def _age_file(path: Path, age_s: float = 30.0) -> None:
    now = time.time()
    os.utime(path, (now - age_s, now - age_s))


class TestRecordingCompleteness(unittest.TestCase):
    def setUp(self) -> None:
        self.fmt = RecContinuousVideoRecorderFormat()
        self.min_age_s = 10.0

    def test_cam_sidecar_without_stop_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "CAM_2026-01-09T081552.mkv"
            path.write_bytes(b"x" * 100)
            sidecar_path_for(path).write_text(
                json.dumps({"wall_clock_start_unix": 1.0}),
                encoding="utf-8",
            )
            _age_file(path)
            now = time.time()
            first, snap1 = is_recording_complete(
                path, self.fmt, None, min_age_s=self.min_age_s, now=now
            )
            self.assertFalse(first)
            self.assertIsNotNone(snap1)
            second, _snap2 = is_recording_complete(
                path, self.fmt, snap1, min_age_s=self.min_age_s, now=now
            )
            self.assertFalse(second)
        ## END with tempfile....

    def test_cam_sidecar_with_stop_and_stable_size_is_complete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "CAM_2026-01-09T081552.mkv"
            path.write_bytes(b"x" * 100)
            sidecar_path_for(path).write_text(
                json.dumps(
                    {
                        "wall_clock_start_unix": 1.0,
                        "wall_clock_stop_unix": 2.0,
                    }
                ),
                encoding="utf-8",
            )
            _age_file(path)
            now = time.time()
            first, snap1 = is_recording_complete(
                path, self.fmt, None, min_age_s=self.min_age_s, now=now
            )
            self.assertFalse(first)
            second, _snap2 = is_recording_complete(
                path, self.fmt, snap1, min_age_s=self.min_age_s, now=now
            )
            self.assertTrue(second)
        ## END with tempfile....

    def test_young_mtime_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "CAM_2026-01-09T081552.mkv"
            path.write_bytes(b"x" * 100)
            sidecar_path_for(path).write_text(
                json.dumps({"wall_clock_stop_unix": 2.0}),
                encoding="utf-8",
            )
            now = time.time()
            complete, snap = is_recording_complete(
                path, self.fmt, None, min_age_s=self.min_age_s, now=now
            )
            self.assertFalse(complete)
            self.assertIsNotNone(snap)
        ## END with tempfile....

    def test_growing_size_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "CAM_2026-01-09T081552.mkv"
            path.write_bytes(b"a" * 10)
            sidecar_path_for(path).write_text(
                json.dumps({"wall_clock_stop_unix": 2.0}),
                encoding="utf-8",
            )
            _age_file(path)
            now = time.time()
            _complete, snap1 = is_recording_complete(
                path, self.fmt, None, min_age_s=self.min_age_s, now=now
            )
            path.write_bytes(b"a" * 50)
            _age_file(path)
            complete, _snap2 = is_recording_complete(
                path, self.fmt, snap1, min_age_s=self.min_age_s, now=now
            )
            self.assertFalse(complete)
        ## END with tempfile....

    def test_dup_dir_and_non_cam_names_are_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dup = Path(tmp) / "_DUP" / "CAM_2026-01-09T081552.mkv"
            dup.parent.mkdir()
            dup.write_bytes(b"x")
            self.assertEqual(skip_watch_reason(dup, self.fmt), "dup_dir")
            other = Path(tmp) / "notes.mkv"
            other.write_bytes(b"x")
            self.assertEqual(skip_watch_reason(other, self.fmt), "format_mismatch")
            sidecar = Path(tmp) / "CAM_2026-01-09T081552.mkv.timing.json"
            sidecar.write_text("{}", encoding="utf-8")
            self.assertEqual(skip_watch_reason(sidecar, self.fmt), "timing_sidecar")
            complete, snap = is_recording_complete(dup, self.fmt)
            self.assertFalse(complete)
            self.assertIsNone(snap)
        ## END with tempfile....


class TestPhoLogRecordingCompleteness(unittest.TestCase):
    def setUp(self) -> None:
        self.fmt = PhoLogRawAudioFormat()
        self.min_age_s = 10.0

    def test_json_watch_path_maps_to_wav(self) -> None:
        sidecar = Path("20261030_112615_audio.json")
        media = recording_path_for_event(sidecar)
        self.assertEqual(media, Path("20261030_112615_audio.wav"))
        self.assertEqual(skip_watch_reason(sidecar, self.fmt), "audio_sidecar")

    def test_sidecar_complete_false_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "20261030_112615_audio.wav"
            path.write_bytes(b"x" * 100)
            pholog_sidecar_path_for(path).write_text(
                json.dumps({"complete": False, "start_lsl_clock": 1.0}),
                encoding="utf-8",
            )
            _age_file(path)
            now = time.time()
            first, snap1 = is_recording_complete(
                path, self.fmt, None, min_age_s=self.min_age_s, now=now
            )
            self.assertFalse(first)
            self.assertIsNotNone(snap1)
            second, _snap2 = is_recording_complete(
                path, self.fmt, snap1, min_age_s=self.min_age_s, now=now
            )
            self.assertFalse(second)
        ## END with tempfile....

    def test_sidecar_complete_true_and_stable_size_is_complete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "20261030_112615_audio.wav"
            path.write_bytes(b"x" * 100)
            pholog_sidecar_path_for(path).write_text(
                json.dumps({"complete": True, "frames_written": 100}),
                encoding="utf-8",
            )
            _age_file(path)
            now = time.time()
            first, snap1 = is_recording_complete(
                path, self.fmt, None, min_age_s=self.min_age_s, now=now
            )
            self.assertFalse(first)
            second, _snap2 = is_recording_complete(
                path, self.fmt, snap1, min_age_s=self.min_age_s, now=now
            )
            self.assertTrue(second)
        ## END with tempfile....


class TestDefaultWatchFolders(unittest.TestCase):
    def test_only_existing_default_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            existing = Path(tmp) / "cam"
            existing.mkdir()
            cam = RecContinuousVideoRecorderFormat()
            cam.default_recordings_dir = existing
            missing = RecContinuousVideoRecorderFormat()
            missing.id = "missing_format"
            missing.default_recordings_dir = Path(tmp) / "does_not_exist"
            folders = default_watch_folders(
                formats=[cam, missing], require_existing=True
            )
            self.assertEqual(len(folders), 1)
            self.assertEqual(
                folders[0]["format_id"], "rec_continuous_video_recorder"
            )
            self.assertEqual(folders[0]["path"], str(existing))
            self.assertTrue(folders[0]["enabled"])
            self.assertFalse(folders[0]["recursive"])
        ## END with tempfile....

    def test_just_press_record_is_recursive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "jpr"
            root.mkdir()
            fmt = JustPressRecordFormat()
            fmt.default_recordings_dir = root
            folders = default_watch_folders(formats=[fmt], require_existing=True)
            self.assertEqual(len(folders), 1)
            self.assertTrue(folders[0]["recursive"])
            self.assertEqual(folders[0]["format_id"], "just_press_record")
        ## END with tempfile....

    def test_default_output_dir_is_relative_transcriptions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cam"
            root.mkdir()
            cam = RecContinuousVideoRecorderFormat()
            cam.default_recordings_dir = root
            cam.default_output_dir = root / "transcriptions"
            folders = default_watch_folders(formats=[cam], require_existing=True)
            self.assertEqual(len(folders), 1)
            self.assertEqual(folders[0]["default_output_dir"], "transcriptions")
        ## END with tempfile....

    def test_normalize_preserves_default_output_dir(self) -> None:
        raw = [
            {
                "format_id": "voice_memos",
                "path": "C:/memos",
                "enabled": True,
                "output_dir": "transcriptions",
            },
            {
                "format_id": "ios_whisper_app",
                "path": "D:/ios",
                "default_output_dir": r"E:\transcripts",
                "recursive": False,
            },
        ]
        folders = normalize_watch_folders(raw)
        self.assertEqual(len(folders), 2)
        self.assertEqual(folders[0]["default_output_dir"], "transcriptions")
        self.assertEqual(folders[1]["default_output_dir"], r"E:\transcripts")

    def test_output_dir_for_other_recordings_dir(self) -> None:
        fmt = RecContinuousVideoRecorderFormat()
        other = Path(r"C:/other/recordings")
        self.assertEqual(output_dir_for_format(fmt, other), other / "transcriptions")
        self.assertEqual(
            output_dir_for_format(fmt, fmt.default_recordings_dir),
            Path(fmt.default_output_dir),
        )


if __name__ == "__main__":
    unittest.main()
