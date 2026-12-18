"""Scan All stays off the GUI thread and runs directories in parallel."""

from __future__ import annotations

import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication, QMessageBox

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.gui.folder_watch import FolderWatchWorker, path_under_roots
from scripts.gui.main_window import MainWindow
from scripts.gui.scan_worker import ScanWorker
from scripts.iOSWhisperAppHelpers.extract_m4a_creation_times import (
    ScanCancelled,
    build_file_list_from_audio_dir,
    extract_for_csv,
    set_windows_creation_time,
)
from whisper_timestamped.app_config import upsert_source
from whisper_timestamped.recording_formats import get_format


def _app() -> QApplication:
    existing = QApplication.instance()
    if existing is not None:
        return existing
    return QApplication([])


def _pump_until(predicate, timeout: float = 3.0) -> bool:
    app = _app()
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    ## END while time.time() < deadline....

    app.processEvents()
    return bool(predicate())


class TestPathUnderRoots(unittest.TestCase):
    def test_matches_directory_and_children_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scan_root = root / "scan"
            other = root / "other"
            scan_root.mkdir()
            other.mkdir()
            inside = scan_root / "a.m4a"
            outside = other / "b.m4a"
            inside.write_bytes(b"a")
            outside.write_bytes(b"b")
            self.assertTrue(path_under_roots(inside, [scan_root]))
            self.assertTrue(path_under_roots(scan_root, [scan_root]))
            self.assertFalse(path_under_roots(outside, [scan_root]))


class TestFolderWatchSuppression(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _app()

    def test_suppressed_root_drops_events_and_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scan_root = root / "scan"
            other_root = root / "other"
            scan_root.mkdir()
            other_root.mkdir()
            scan_file = scan_root / "a.m4a"
            other_file = other_root / "b.m4a"
            scan_file.write_bytes(b"a")
            other_file.write_bytes(b"b")

            worker = FolderWatchWorker([])
            emitted: list[str] = []
            worker.file_ready.connect(lambda _fmt, path: emitted.append(path))
            worker.set_suppressed_roots([scan_root])
            worker._note_event(scan_file, "ios_whisper_app", scan_root, False)
            worker._note_event(other_file, "ios_whisper_app", other_root, False)
            self.assertNotIn(scan_file, worker._pending)
            self.assertIn(other_file, worker._pending)

            worker._pending[scan_file] = ("ios_whisper_app", None)
            worker.set_suppressed_roots([scan_root])
            self.assertNotIn(scan_file, worker._pending)
            self.assertIn(other_file, worker._pending)

            worker._pending[scan_file] = ("ios_whisper_app", None)
            worker._flush_pending()
            self.app.processEvents()
            self.assertEqual(emitted, [])
            self.assertNotIn(scan_file, worker._pending)
            self.assertIn(other_file, worker._pending)


class TestExtractCancelAndCreationTime(unittest.TestCase):
    def test_cancel_event_skips_writing_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "clip.m4a"
            audio.write_bytes(b"not-audio")
            src = root / "in.csv"
            out = root / "out.csv"
            src.write_text("name,full_path\nclip.m4a," + str(audio) + "\n", encoding="utf-8")
            event = threading.Event()

            def _probe(_path):
                event.set()
                return None, 1.5

            with patch(
                "scripts.iOSWhisperAppHelpers.extract_m4a_creation_times.probe_format_metadata",
                _probe,
            ):
                with self.assertRaises(ScanCancelled):
                    extract_for_csv(
                        src,
                        out,
                        root,
                        "America/Los_Angeles",
                        fmt=get_format("ios_whisper_app"),
                        cancel_event=event,
                    )
            self.assertFalse(out.is_file())

    def test_cancel_before_start_does_not_touch_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out.csv"
            event = threading.Event()
            event.set()
            with self.assertRaises(ScanCancelled):
                extract_for_csv(
                    root / "missing.csv",
                    out,
                    root,
                    "America/Los_Angeles",
                    cancel_event=event,
                )
            self.assertFalse(out.exists())

    @unittest.skipUnless(sys.platform == "win32", "Windows creation times")
    def test_set_windows_creation_time_skips_when_already_matching(self):
        import ctypes

        real = ctypes.WinDLL("kernel32", use_last_error=True)
        calls = {"set": 0}

        class _Proxy:
            def CreateFileW(self, *args, **kwargs):
                return real.CreateFileW(*args, **kwargs)

            def GetFileTime(self, *args, **kwargs):
                return real.GetFileTime(*args, **kwargs)

            def SetFileTime(self, *args, **kwargs):
                calls["set"] += 1
                return real.SetFileTime(*args, **kwargs)

            def CloseHandle(self, *args, **kwargs):
                return real.CloseHandle(*args, **kwargs)

        proxy = _Proxy()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.m4a"
            path.write_bytes(b"x")
            when = datetime(2020, 6, 1, 12, 0, 0, tzinfo=ZoneInfo("UTC"))
            with patch(
                "scripts.iOSWhisperAppHelpers.extract_m4a_creation_times.ctypes.WinDLL",
                return_value=proxy,
            ):
                set_windows_creation_time(path, when)
                first = calls["set"]
                set_windows_creation_time(path, when)
                same = calls["set"]
                set_windows_creation_time(path, when + timedelta(seconds=5))
            self.assertGreaterEqual(first, 1)
            self.assertEqual(same, first)
            self.assertEqual(calls["set"], first + 1)

    def test_rescan_skips_cached_row_and_preserves_transcript_columns(self):
        fmt = get_format("ios_whisper_app")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            keep = root / "Recording_2026-12-15_1914.m4a"
            keep.write_bytes(b"12345")
            gone = root / "Recording_2026-12-15_1915.m4a"
            gone.write_bytes(b"999")
            csv_path = root / "filelist.csv"

            build_file_list_from_audio_dir(root, csv_path, "America/Los_Angeles", fmt=fmt)
            with (
                patch(
                    "scripts.iOSWhisperAppHelpers.extract_m4a_creation_times.probe_format_metadata",
                    return_value=(datetime(2026, 12, 16, 3, 14, 10, tzinfo=ZoneInfo("UTC")), 42.5),
                ),
                patch(
                    "scripts.iOSWhisperAppHelpers.extract_m4a_creation_times.set_windows_creation_time",
                ),
            ):
                res1 = extract_for_csv(csv_path, csv_path, root, "America/Los_Angeles", fmt=fmt)
            self.assertEqual(res1[0], 2)  # probed
            self.assertEqual(res1[12], 0)  # reused

            # Attach transcript column and remove one file; also normalize slash variant.
            df = pd.read_csv(csv_path)
            df["transcript_path"] = "transcriptions/keep.txt"
            df.loc[df["name"] == keep.name, "full_path"] = str(keep).replace("\\", "/")
            df.to_csv(csv_path, index=False)
            gone.unlink()

            probed_paths: list[Path] = []
            set_time_paths: list[Path] = []

            def _probe(path: Path):
                probed_paths.append(path)
                return datetime(2026, 12, 16, 3, 14, 10, tzinfo=ZoneInfo("UTC")), 42.5

            def _set_time(path: Path, _dt: datetime):
                set_time_paths.append(path)

            build_file_list_from_audio_dir(root, csv_path, "America/Los_Angeles", fmt=fmt)
            with (
                patch(
                    "scripts.iOSWhisperAppHelpers.extract_m4a_creation_times.probe_format_metadata",
                    side_effect=_probe,
                ),
                patch(
                    "scripts.iOSWhisperAppHelpers.extract_m4a_creation_times.set_windows_creation_time",
                    side_effect=_set_time,
                ),
            ):
                res2 = extract_for_csv(csv_path, csv_path, root, "America/Los_Angeles", fmt=fmt)

            self.assertEqual(probed_paths, [])
            self.assertEqual(set_time_paths, [])
            self.assertEqual(res2[0], 0)
            self.assertEqual(res2[12], 1)

            after = pd.read_csv(csv_path)
            self.assertEqual(list(after["name"]), [keep.name])
            self.assertEqual(after.iloc[0]["transcript_path"], "transcriptions/keep.txt")
            self.assertEqual(float(after.iloc[0]["duration (seconds)"]), 42.5)

    def test_rescan_probes_new_missing_duration_and_resized_files(self):
        fmt = get_format("ios_whisper_app")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cached = root / "Recording_2026-12-15_1000.m4a"
            no_dur = root / "Recording_2026-12-15_1001.m4a"
            resized = root / "Recording_2026-12-15_1002.m4a"
            for p, data in ((cached, b"aaa"), (no_dur, b"bbb"), (resized, b"ccc")):
                p.write_bytes(data)
            ## END for p, data in ((cached, b"aaa"), (no_dur, b"bbb"), (resized, b"ccc"))...

            csv_path = root / "filelist.csv"
            build_file_list_from_audio_dir(root, csv_path, "America/Los_Angeles", fmt=fmt)
            df = pd.read_csv(csv_path)
            df["extracted_creation_time"] = "2026-12-15 10:00:00"
            df["duration (seconds)"] = ["10.000", "", "30.000"]
            df["duration_hms"] = ["00:00:10", "", "00:00:30"]
            df.to_csv(csv_path, index=False)

            resized.write_bytes(b"cccccc")
            added = root / "Recording_2026-12-15_1003.m4a"
            added.write_bytes(b"ddd")

            probed_names: list[str] = []

            def _probe(path: Path):
                probed_names.append(path.name)
                return datetime(2026, 12, 15, 18, 0, 0, tzinfo=ZoneInfo("UTC")), 15.0

            build_file_list_from_audio_dir(root, csv_path, "America/Los_Angeles", fmt=fmt)
            with (
                patch(
                    "scripts.iOSWhisperAppHelpers.extract_m4a_creation_times.probe_format_metadata",
                    side_effect=_probe,
                ),
                patch(
                    "scripts.iOSWhisperAppHelpers.extract_m4a_creation_times.set_windows_creation_time",
                ),
            ):
                res = extract_for_csv(csv_path, csv_path, root, "America/Los_Angeles", fmt=fmt)

            self.assertEqual(sorted(probed_names), sorted([no_dur.name, resized.name, added.name]))
            self.assertEqual(res[0], 3)  # probed
            self.assertEqual(res[12], 1)  # reused

            after = pd.read_csv(csv_path).set_index("name")
            self.assertEqual(int(after.loc[resized.name, "size_bytes"]), 6)


class TestScanWorker(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _app()

    def _fmt(self):
        return get_format("ios_whisper_app")

    def test_missing_directory_emits_error_and_keeps_qthread_finished(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = ScanWorker(
                root / "missing",
                self._fmt(),
                "America/Los_Angeles",
                root / "out.csv",
                source_id="missing-src",
            )
            errors: list[tuple[str, str]] = []
            finished: list[tuple] = []
            qt_finished: list[bool] = []
            worker.scan_error.connect(lambda sid, msg: errors.append((sid, msg)))
            worker.scan_finished.connect(lambda *args: finished.append(args))
            worker.finished.connect(lambda: qt_finished.append(True))
            worker.start()
            self.assertTrue(worker.wait(5000))
            self.app.processEvents()
            self.assertEqual(len(errors), 1)
            self.assertEqual(errors[0][0], "missing-src")
            self.assertIn("does not exist", errors[0][1])
            self.assertEqual(finished, [])
            self.assertEqual(qt_finished, [True])

    def test_system_exit_is_reported_as_scan_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "audio"
            audio.mkdir()
            worker = ScanWorker(
                audio,
                self._fmt(),
                "America/Los_Angeles",
                root / "out.csv",
                source_id="boom",
            )
            errors: list[tuple[str, str]] = []
            worker.scan_error.connect(lambda sid, msg: errors.append((sid, msg)))
            with patch(
                "scripts.gui.scan_worker.build_file_list_from_audio_dir",
                side_effect=SystemExit("nope"),
            ):
                worker.start()
                self.assertTrue(worker.wait(5000))
            self.app.processEvents()
            self.assertEqual(len(errors), 1)
            self.assertEqual(errors[0][0], "boom")
            self.assertIn("nope", errors[0][1])

    def test_request_cancel_emits_scan_cancelled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "audio"
            audio.mkdir()
            started = threading.Event()

            def _extract(*_args, **kwargs):
                started.set()
                cancel_event = kwargs.get("cancel_event")
                while cancel_event is not None and not cancel_event.is_set():
                    cancel_event.wait(0.05)
                raise ScanCancelled("scan cancelled")

            worker = ScanWorker(
                audio,
                self._fmt(),
                "America/Los_Angeles",
                root / "out.csv",
                source_id="cancel-me",
            )
            cancelled: list[str] = []
            errors: list[tuple[str, str]] = []
            worker.scan_cancelled.connect(cancelled.append)
            worker.scan_error.connect(lambda sid, msg: errors.append((sid, msg)))
            with patch(
                "scripts.gui.scan_worker.build_file_list_from_audio_dir",
                return_value=0,
            ), patch(
                "scripts.gui.scan_worker.extract_for_csv",
                side_effect=_extract,
            ):
                worker.start()
                self.assertTrue(started.wait(2))
                worker.request_cancel()
                self.assertTrue(worker.wait(5000))
            self.app.processEvents()
            self.assertEqual(cancelled, ["cancel-me"])
            self.assertEqual(errors, [])


class TestMainWindowParallelScan(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _app()
        cls.app.setOrganizationName("whisper-timestamped-scan-tests")
        cls.app.setApplicationName("ScanTests")

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(
            QSettings.Format.IniFormat,
            QSettings.Scope.UserScope,
            self._tmp.name,
        )
        QSettings().clear()
        self._release = threading.Event()
        self.warns: list[tuple] = []
        self.crits: list[tuple] = []
        self._patches = [
            patch(
                "scripts.gui.main_window.QSystemTrayIcon.isSystemTrayAvailable",
                return_value=False,
            ),
            patch.object(FolderWatchWorker, "start", lambda *_args, **_kwargs: None),
            patch(
                "scripts.gui.main_window.QMessageBox.warning",
                side_effect=lambda *args, **_kwargs: self.warns.append(args),
            ),
            patch(
                "scripts.gui.main_window.QMessageBox.critical",
                side_effect=lambda *args, **_kwargs: self.crits.append(args),
            ),
            patch(
                "scripts.gui.main_window.QMessageBox.information",
                return_value=QMessageBox.StandardButton.Ok,
            ),
        ]
        for item in self._patches:
            item.start()
        ## END for item in self._patches....

        self.window = MainWindow()
        self.window._prefs["scan_timezone"] = "America/Los_Angeles"

    def tearDown(self) -> None:
        self._release.set()
        self.window._force_quit = True
        self.window.close()
        self.app.processEvents()
        for item in self._patches:
            item.stop()
        ## END for item in self._patches....

        QSettings().clear()
        self._tmp.cleanup()

    def _add_source(self, sid: str, csv: Path) -> None:
        audio = Path(self._tmp.name) / sid
        audio.mkdir(parents=True, exist_ok=True)
        upsert_source(
            self.window._sources,
            audio_dir=audio,
            format_id="ios_whisper_app",
            timezone="America/Los_Angeles",
            csv_path=csv,
            source_id=sid,
        )

    def test_scan_max_workers_is_clamped(self):
        self.window._prefs["scan_max_workers"] = "99"
        self.assertEqual(self.window._scan_max_workers(), 8)
        self.window._prefs["scan_max_workers"] = "0"
        self.assertEqual(self.window._scan_max_workers(), 1)
        self.window._prefs["scan_max_workers"] = ""
        self.assertEqual(self.window._scan_max_workers(), 4)

    def test_parallel_scan_respects_cap_and_does_not_stall(self):
        root = Path(self._tmp.name)
        for sid in ("a", "b", "c", "d"):
            self._add_source(sid, root / f"{sid}.csv")
        ## END for sid in ("a", "b", "c", "d")....

        self.window._prefs["scan_max_workers"] = 2
        started: list[str] = []
        started_lock = threading.Lock()
        started_two = threading.Event()

        def _blocking_run(worker: ScanWorker) -> None:
            with started_lock:
                started.append(worker.source_id)
                if len(started) >= 2:
                    started_two.set()
            self._release.wait(5)
            worker.scan_finished.emit(worker.source_id, worker.fmt.id, worker.csv_path)

        with patch.object(ScanWorker, "run", _blocking_run):
            self.window._on_scan_all_sources()
            self.assertTrue(started_two.wait(2))
            self.assertEqual(len(started), 2)
            self.assertEqual(len(self.window._active_scan_workers), 2)
            self.assertEqual(len(self.window._scan_queue), 2)
            self._release.set()
            self.assertTrue(
                _pump_until(lambda: not self.window._scan_batch_active, timeout=4)
            )
        self.assertEqual(sorted(started), ["a", "b", "c", "d"])
        self.assertFalse(self.window._scans_busy())
        self.assertEqual(self.crits, [])
        self.assertEqual(self.warns, [])
        self.assertTrue(self.window._scan_all_btn.isEnabled())

    def test_duplicate_csv_paths_are_not_scanned_together(self):
        root = Path(self._tmp.name)
        shared = root / "shared.csv"
        self._add_source("a", shared)
        self._add_source("b", shared)
        self._add_source("c", root / "other.csv")
        self.window._prefs["scan_max_workers"] = 4
        entered = threading.Event()

        def _blocking_run(worker: ScanWorker) -> None:
            entered.set()
            self._release.wait(5)
            worker.scan_finished.emit(worker.source_id, worker.fmt.id, worker.csv_path)

        with patch.object(ScanWorker, "run", _blocking_run):
            self.window._on_scan_all_sources()
            self.assertTrue(entered.wait(2))
            time.sleep(0.1)
            active_keys = list(self.window._active_scan_csv_keys.values())
            self.assertEqual(len(active_keys), len(set(active_keys)))
            self.assertEqual(len(self.window._active_scan_workers), 2)
            self.assertEqual(self.window._scan_queue, ["b"])
            self._release.set()
            self.assertTrue(
                _pump_until(lambda: not self.window._scan_batch_active, timeout=4)
            )
        self.assertFalse(self.window._scans_busy())

    def test_scan_errors_are_shown_once_at_the_end(self):
        root = Path(self._tmp.name)
        self._add_source("a", root / "a.csv")
        self._add_source("b", root / "b.csv")

        def _error_run(worker: ScanWorker) -> None:
            worker.scan_error.emit(worker.source_id, f"boom-{worker.source_id}")

        with patch.object(ScanWorker, "run", _error_run):
            self.window._on_scan_all_sources()
            self.assertTrue(
                _pump_until(lambda: not self.window._scan_batch_active, timeout=4)
            )
        self.assertEqual(self.crits, [])
        self.assertEqual(len(self.warns), 1)
        text = str(self.warns[0][-1])
        self.assertIn("boom-a", text)
        self.assertIn("boom-b", text)
        self.assertIn("2 error", self.window._status_label.text())
