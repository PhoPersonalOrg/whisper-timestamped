"""Unit tests for Settings dialog accessors and Alt-click helper."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.gui.dialogs import TranscribeConfigDialog
from scripts.gui.preferences import (
    COHERE_MODEL_CHOICES,
    DEFAULT_TRANSCRIBE_BACKEND,
    DEFAULT_TRANSCRIBE_MODE,
    DEFAULT_TRANSCRIBE_MODEL,
)
from scripts.gui.settings_dialog import SettingsDialog, alt_held
from whisper_timestamped.recording_formats import list_format_ids


def _app() -> QApplication:
    existing = QApplication.instance()
    if existing is not None:
        return existing
    return QApplication([])


class TestAltHeld(unittest.TestCase):
    def test_alt_on_and_off(self):
        self.assertTrue(alt_held(Qt.KeyboardModifier.AltModifier))
        self.assertFalse(alt_held(Qt.KeyboardModifier.NoModifier))
        self.assertFalse(alt_held(Qt.KeyboardModifier.ControlModifier))
        self.assertTrue(
            alt_held(
                Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.ShiftModifier
            )
        )


class TestSettingsDialogAccessors(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _app()

    def test_round_trip_accessors(self):
        format_ids = list_format_ids()
        self.assertTrue(format_ids)
        format_id = format_ids[0]
        folders = [
            {
                "format_id": format_id,
                "path": "C:/recordings/cam",
                "enabled": True,
                "recursive": False,
                "default_output_dir": "transcriptions",
            },
            {
                "format_id": format_id,
                "path": "C:/recordings/extra",
                "enabled": False,
                "recursive": True,
                "default_output_dir": "D:/absolute/out",
            },
        ]
        dlg = SettingsDialog(
            folders,
            auto_transcribe=False,
            start_with_windows=False,
            show_autostart=True,
            scan_timezone="America/Chicago",
            transcribe_backend="openai-whisper",
            transcribe_model="medium.en",
            transcribe_crisper_mode="intended",
            transcribe_output_dir="D:/out",
            run_when="always",
            idle_seconds=120,
            low_priority=False,
            exit_when_finished=True,
        )
        self.assertFalse(dlg.auto_transcribe())
        self.assertFalse(dlg.start_with_windows())
        self.assertEqual(dlg.scan_timezone(), "America/Chicago")
        self.assertEqual(dlg.transcribe_backend(), "openai-whisper")
        self.assertEqual(dlg.transcribe_model(), "medium.en")
        self.assertEqual(dlg.transcribe_crisper_mode(), "intended")
        self.assertEqual(dlg.transcribe_output_dir(), "D:/out")
        self.assertEqual(dlg.run_when(), "always")
        self.assertEqual(dlg.idle_seconds(), 120)
        self.assertFalse(dlg.low_priority())
        self.assertTrue(dlg.exit_when_finished())
        self.assertEqual(dlg.folders(), folders)
        dlg.close()

    def test_auto_transcribe_off_disables_when_how_controls(self):
        dlg = SettingsDialog(
            auto_transcribe=False,
            run_when="idle",
            idle_seconds=300,
            low_priority=True,
        )
        self.assertFalse(dlg.auto_transcribe())
        self.assertFalse(dlg._when_group.isEnabled())
        self.assertFalse(dlg._always_radio.isEnabled())
        self.assertFalse(dlg._idle_radio.isEnabled())
        self.assertFalse(dlg._idle_combo.isEnabled())
        self.assertFalse(dlg._low_priority_cb.isEnabled())

        dlg._auto_cb.setChecked(True)
        self.assertTrue(dlg._when_group.isEnabled())
        self.assertTrue(dlg._always_radio.isEnabled())
        self.assertTrue(dlg._idle_radio.isEnabled())
        self.assertTrue(dlg._low_priority_cb.isEnabled())
        self.assertTrue(dlg._idle_combo.isEnabled())

        dlg._always_radio.setChecked(True)
        self.assertFalse(dlg._idle_combo.isEnabled())
        dlg.close()

    def test_watch_table_hides_row_header_and_stretches_folder(self):
        from PyQt6.QtWidgets import QHeaderView

        format_ids = list_format_ids()
        dlg = SettingsDialog(
            [
                {
                    "format_id": format_ids[0],
                    "path": "C:/recordings/very/long/nested/folder/path",
                    "enabled": True,
                    "recursive": False,
                }
            ]
        )
        self.assertFalse(dlg._table.verticalHeader().isVisible())
        self.assertEqual(
            dlg._table.horizontalHeader().sectionResizeMode(2),
            QHeaderView.ResizeMode.Stretch,
        )
        self.assertGreaterEqual(dlg._table.columnWidth(1), 200)
        dlg.close()


class TestTranscribeConfigDialog(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _app()

    def test_openai_backend_initializes_without_mode_combo_error(self):
        dlg = TranscribeConfigDialog(
            default_output_dir="D:/out",
            initial_backend="openai-whisper",
            initial_model="large-v3",
        )
        self.assertEqual(dlg.backend(), "openai-whisper")
        self.assertEqual(dlg.model_name(), "large-v3")
        self.assertEqual(dlg._model_stack.currentIndex(), 1)
        self.assertTrue(hasattr(dlg, "_mode_combo"))
        dlg.close()

    def test_default_backend_is_cohere(self):
        dlg = TranscribeConfigDialog(default_output_dir="D:/out")
        self.assertEqual(dlg.backend(), DEFAULT_TRANSCRIBE_BACKEND)
        self.assertEqual(dlg.model_name(), DEFAULT_TRANSCRIBE_MODEL)
        self.assertEqual(dlg.crisper_mode(), DEFAULT_TRANSCRIBE_MODE)
        self.assertEqual(dlg._backend_combo.itemData(0), DEFAULT_TRANSCRIBE_BACKEND)
        self.assertEqual(dlg._model_stack.currentIndex(), 0)
        combo_models = [
            dlg._model_combo.itemData(i) for i in range(dlg._model_combo.count())
        ]
        self.assertEqual(tuple(combo_models), COHERE_MODEL_CHOICES)
        self.assertEqual(dlg._model_combo.currentData(), DEFAULT_TRANSCRIBE_MODEL)
        dlg.close()

    def test_cohere_model_combo_selects_nano(self):
        dlg = TranscribeConfigDialog(
            default_output_dir="D:/out",
            initial_backend="cohere",
            initial_model="cohere-transcribe-2-nano",
        )
        self.assertEqual(dlg.model_name(), "cohere-transcribe-2-nano")
        self.assertEqual(dlg._model_stack.currentIndex(), 0)
        self.assertEqual(dlg._model_combo.currentData(), "cohere-transcribe-2-nano")
        dlg.close()

    def test_backend_switch_shows_line_edit_for_openai(self):
        dlg = TranscribeConfigDialog(
            default_output_dir="D:/out",
            initial_backend="cohere",
            initial_model="cohere-transcribe-2-nano",
        )
        openai_idx = dlg._backend_combo.findData("openai-whisper")
        self.assertGreaterEqual(openai_idx, 0)
        dlg._backend_combo.setCurrentIndex(openai_idx)
        self.assertEqual(dlg._model_stack.currentIndex(), 1)
        self.assertEqual(dlg.model_name(), "medium.en")
        dlg.close()

    def test_settings_default_backend_is_cohere(self):
        format_ids = list_format_ids()
        dlg = SettingsDialog(
            [
                {
                    "format_id": format_ids[0],
                    "path": "C:/recordings",
                    "enabled": True,
                    "recursive": False,
                }
            ]
        )
        self.assertEqual(dlg.transcribe_backend(), DEFAULT_TRANSCRIBE_BACKEND)
        self.assertEqual(dlg.transcribe_model(), DEFAULT_TRANSCRIBE_MODEL)
        self.assertEqual(dlg._backend_combo.itemData(0), DEFAULT_TRANSCRIBE_BACKEND)
        self.assertEqual(dlg._model_stack.currentIndex(), 0)
        combo_models = [
            dlg._model_combo.itemData(i) for i in range(dlg._model_combo.count())
        ]
        self.assertEqual(tuple(combo_models), COHERE_MODEL_CHOICES)
        self.assertEqual(dlg._model_combo.currentData(), DEFAULT_TRANSCRIBE_MODEL)
        dlg.close()
