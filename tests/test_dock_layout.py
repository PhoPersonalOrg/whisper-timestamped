"""Unit tests for Playback and Transcription Log bottom dock layout and pop-out."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
from PyQt6.QtCore import QItemSelectionModel, QSettings, Qt
from PyQt6.QtWidgets import QApplication, QToolButton

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.gui.folder_watch import FolderWatchWorker
from scripts.gui.main_window import (
    MainWindow,
    _LOG_DOCK_MAX_HEIGHT,
    _LOG_UNBOUNDED_HEIGHT,
)


def _app() -> QApplication:
    existing = QApplication.instance()
    if existing is not None:
        return existing
    return QApplication([])


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "name": ["a.mkv", "b.mkv", "c.mkv"],
            "full_path": ["/tmp/a.mkv", "/tmp/b.mkv", "/tmp/c.mkv"],
            "format_id": ["rec", "rec", "rec"],
            "title": ["a", "b", "c"],
            "size_mb": [1.0, 2.0, 3.0],
            "duration_hms": ["00:01:00", "00:02:00", "00:03:00"],
            "extracted_creation_time": ["", "", ""],
            "is_duplicate": [False, False, False],
            "transcript_txt": ["", "", ""],
        }
    )


class TestBottomDockLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _app()
        cls.app.setOrganizationName("whisper-timestamped-dock-tests")
        cls.app.setApplicationName("DockLayoutTests")


    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(
            QSettings.Format.IniFormat,
            QSettings.Scope.UserScope,
            self._tmp.name,
        )
        QSettings().clear()
        self._patches = [
            patch("scripts.gui.main_window.QSystemTrayIcon.isSystemTrayAvailable", return_value=False),
            patch.object(FolderWatchWorker, "start", lambda *_args, **_kwargs: None),
            patch.object(MainWindow, "_start_waveform_prefetch", lambda *_args, **_kwargs: None),
        ]
        for item in self._patches:
            item.start()
        ## END for item in self._patches...

        self.window = MainWindow()
        self.window._model.set_dataframe(_sample_df())
        self.app.processEvents()


    def tearDown(self) -> None:
        self.window._transcribe_worker = None
        self.window._force_quit = True
        self.window.close()
        self.app.processEvents()
        for item in self._patches:
            item.stop()
        ## END for item in self._patches...

        QSettings().clear()
        self._tmp.cleanup()


    def test_playback_dock_visibility_tracks_single_selection(self) -> None:
        sel = self.window._table.selectionModel()
        assert sel is not None
        proxy = self.window._proxy

        self.assertTrue(self.window._playback_dock.isHidden())

        with patch.object(self.window, "_resolve_media_path", return_value=Path("/tmp/a.mkv")), \
             patch.object(self.window, "_show_waveform_for_path") as mock_wave:
            # Single selection shows Playback and loads waveform
            sel.select(
                proxy.index(0, 0),
                QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows,
            )
            self.app.processEvents()
            self.assertFalse(self.window._playback_dock.isHidden())
            self.assertEqual(mock_wave.call_count, 1)

            # Multi-selection hides Playback and does not load waveform again
            sel.select(
                proxy.index(1, 0),
                QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
            )
            self.app.processEvents()
            self.assertTrue(self.window._playback_dock.isHidden())
            self.assertEqual(mock_wave.call_count, 1)

            # Clearing selection keeps Playback hidden
            sel.clearSelection()
            self.app.processEvents()
            self.assertTrue(self.window._playback_dock.isHidden())

            # Model reset hides Playback even after single selection
            sel.select(
                proxy.index(0, 0),
                QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows,
            )
            self.app.processEvents()
            self.assertFalse(self.window._playback_dock.isHidden())

            self.window._model.set_dataframe(pd.DataFrame())
            self.app.processEvents()
            self.assertTrue(self.window._playback_dock.isHidden())


    def test_log_dock_pop_out_and_redock(self) -> None:
        self.assertTrue(self.window._log_dock.isHidden())
        self.assertEqual(self.window._log_text.maximumHeight(), _LOG_DOCK_MAX_HEIGHT)

        self.window._log_dock.show()
        self.window._log_text.appendPlainText("line 1")
        self.window._log_popout_btn.click()
        self.app.processEvents()

        win = self.window._log_window
        self.assertIsNotNone(win)
        assert win is not None
        self.assertTrue(self.window._log_dock.isHidden())
        self.assertIsNone(self.window._log_dock.widget())
        self.assertTrue(win.isVisible())
        self.assertTrue(bool(win.windowFlags() & Qt.WindowType.Window))
        self.assertIsNone(win.parent())
        self.assertEqual(self.window._log_text.maximumHeight(), _LOG_UNBOUNDED_HEIGHT)

        self.window._log_text.appendPlainText("line 2")
        self.assertIn("line 1", self.window._log_text.toPlainText())
        self.assertIn("line 2", self.window._log_text.toPlainText())

        # Click the Dock button inside the detached window
        dock_btns = [b for b in win.findChildren(QToolButton) if "Dock" in b.text()]
        self.assertEqual(len(dock_btns), 1)
        dock_btns[0].click()
        self.app.processEvents()

        self.assertTrue(win.isHidden())
        self.assertIs(self.window._log_dock.widget(), self.window._log_text)
        self.assertFalse(self.window._log_dock.isHidden())
        self.assertEqual(self.window._log_text.maximumHeight(), _LOG_DOCK_MAX_HEIGHT)

        # Closing detached window while idle re-docks and hides dock
        self.window._log_popout_btn.click()
        self.app.processEvents()
        win.close()
        self.app.processEvents()
        self.assertIs(self.window._log_dock.widget(), self.window._log_text)
        self.assertTrue(self.window._log_dock.isHidden())

        # Closing detached window while transcribing re-docks and keeps dock visible
        worker = MagicMock()
        worker.isRunning.return_value = True
        self.window._transcribe_worker = worker
        self.window._log_popout_btn.click()
        self.app.processEvents()
        win.close()
        self.app.processEvents()
        self.assertIs(self.window._log_dock.widget(), self.window._log_text)
        self.assertFalse(self.window._log_dock.isHidden())


    def test_playback_and_log_stacked_vertically_full_width(self) -> None:
        self.window.resize(1200, 800)
        self.window.show()
        sel = self.window._table.selectionModel()
        assert sel is not None
        with patch.object(self.window, "_resolve_media_path", return_value=None):
            sel.select(
                self.window._proxy.index(0, 0),
                QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows,
            )
        self.window._log_dock.show()
        self.app.processEvents()

        pb = self.window._playback_dock
        lg = self.window._log_dock
        self.assertEqual(lg.width(), pb.width())
        self.assertGreater(lg.width(), 1000)
        self.assertGreater(lg.y(), pb.y())


if __name__ == "__main__":
    unittest.main()
