"""QThread worker for scanning audio directories and extracting metadata.

Wraps the existing functions from extract_m4a_creation_times and recording_formats
to run the potentially slow ffprobe + filesystem probing off the GUI thread.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import pandas as pd
from PyQt6.QtCore import QThread, pyqtSignal

from whisper_timestamped.recording_formats import RecordingsFormat
from scripts.iOSWhisperAppHelpers.extract_m4a_creation_times import (
    ScanCancelled,
    build_file_list_from_audio_dir,
    extract_for_csv,
)
from scripts.transcript_outputs import merge_transcript_status_columns


# Bound parallel directory scans so ffprobe does not stampede the disk.
DEFAULT_MAX_PARALLEL_SCANS = 4


class ScanWorker(QThread):
    """Discover audio files, probe metadata, flag duplicates — off the GUI thread."""

    progress = pyqtSignal(str)
    scan_finished = pyqtSignal(str, str, object)  # (source_id, format_id, csv_path)
    scan_error = pyqtSignal(str, str)  # (source_id, message)
    scan_cancelled = pyqtSignal(str)  # source_id

    def __init__(
        self,
        audio_dir: Path,
        fmt: RecordingsFormat,
        tz_name: str,
        csv_path: Path,
        parent=None,
        *,
        source_id: str = "",
    ) -> None:
        super().__init__(parent)
        self.audio_dir = audio_dir
        self.fmt = fmt
        self.tz_name = tz_name
        self.csv_path = csv_path
        self.source_id = source_id or fmt.id
        self._cancel = threading.Event()


    def request_cancel(self) -> None:
        self._cancel.set()


    def run(self) -> None:
        label = self.audio_dir.name or str(self.audio_dir)
        try:
            if self._cancel.is_set():
                self.scan_cancelled.emit(self.source_id)
                return
            if not self.audio_dir.is_dir():
                self.scan_error.emit(
                    self.source_id,
                    f"Directory does not exist: {self.audio_dir}",
                )
                return

            previous_df: Optional[pd.DataFrame] = None
            if self.csv_path.is_file():
                try:
                    previous_df = pd.read_csv(self.csv_path)
                except (OSError, pd.errors.ParserError, UnicodeDecodeError):
                    previous_df = None
                ## END try read previous CSV....
            ## END if self.csv_path.is_file()....

            self.csv_path.parent.mkdir(parents=True, exist_ok=True)

            self.progress.emit(f"{label}: Scanning ({self.fmt.id})…")
            build_file_list_from_audio_dir(
                audio_dir=self.audio_dir,
                csv_path=self.csv_path,
                tz_name=self.tz_name,
                fmt=self.fmt,
            )
            if self._cancel.is_set():
                self.scan_cancelled.emit(self.source_id)
                return

            self.progress.emit(f"{label}: Probing metadata with ffprobe…")
            (
                probed, creation_ok, duration_ok, _missing_file, _ffprobe_fail,
                _fs_set_ok, _fs_set_fail, dup_groups, dup_rows,
                _moved, _skipped, _fail, reused,
            ) = extract_for_csv(
                csv_path=self.csv_path,
                output_path=self.csv_path,
                audio_dir=self.audio_dir,
                tz_name=self.tz_name,
                fmt=self.fmt,
                cancel_event=self._cancel,
            )
            if self._cancel.is_set():
                self.scan_cancelled.emit(self.source_id)
                return

            if previous_df is not None:
                self.progress.emit(f"{label}: Preserving existing transcript status…")
                new_df = pd.read_csv(self.csv_path)
                merged = merge_transcript_status_columns(new_df, previous_df)
                if self._cancel.is_set():
                    self.scan_cancelled.emit(self.source_id)
                    return
                merged.to_csv(self.csv_path, index=False, encoding="utf-8")
            ## END if previous_df is not None....

            summary = (
                f"{label}: Scan complete: {probed} probed, {reused} reused, "
                f"{creation_ok} creation times, {duration_ok} durations, "
                f"{dup_groups} duplicate groups ({dup_rows} rows)"
            )
            self.progress.emit(summary)
            self.scan_finished.emit(self.source_id, self.fmt.id, self.csv_path)

        except ScanCancelled:
            self.scan_cancelled.emit(self.source_id)
        except (Exception, SystemExit) as exc:
            self.scan_error.emit(self.source_id, f"Scan failed: {exc}")


class MergeFilelistsWorker(QThread):
    """Merge per-source filelist CSVs off the GUI thread."""

    merged = pyqtSignal(object)  # DataFrame
    error = pyqtSignal(str)

    def __init__(self, entries: list, parent=None) -> None:
        super().__init__(parent)
        self._entries = list(entries)


    def run(self) -> None:
        try:
            from scripts.gui.table_model import merge_source_csvs

            self.merged.emit(merge_source_csvs(self._entries))
        except Exception as exc:
            self.error.emit(f"Could not load filelists: {exc}")
