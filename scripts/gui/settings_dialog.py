"""Persisted Settings dialog for the Audio Recording Manager."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QStackedWidget,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from scripts.gui.idle import (
    DEFAULT_IDLE_SECONDS,
    DEFAULT_LOW_PRIORITY,
    DEFAULT_RUN_WHEN,
    IDLE_SECONDS_CHOICES,
    normalize_idle_seconds,
    normalize_run_when,
)
from scripts.gui.preferences import (
    COHERE_MODEL_CHOICES,
    DEFAULT_EXIT_WHEN_FINISHED,
    DEFAULT_TRANSCRIBE_BACKEND,
    DEFAULT_TRANSCRIBE_MODE,
    DEFAULT_TRANSCRIBE_MODEL,
    is_cohere_like_backend,
    transcribe_backend_choices,
)
from whisper_timestamped.app_config import (
    SourceSpec,
    infer_default_output_dir,
    resolve_source_output_dir,
    serialize_output_dir_for_source,
)
from whisper_timestamped.recording_formats import (
    canonical_format_id,
    detect_format,
    list_canonical_format_ids,
)

IDLE_LABELS = {
    60: "1 minute",
    120: "2 minutes",
    300: "5 minutes",
    600: "10 minutes",
    900: "15 minutes",
}


def alt_held(modifiers: Optional[Qt.KeyboardModifier] = None) -> bool:
    """True when Alt is down. Pass *modifiers* in tests; otherwise read the app."""
    if modifiers is None:
        modifiers = QApplication.keyboardModifiers()
    return bool(modifiers & Qt.KeyboardModifier.AltModifier)


class SettingsDialog(QDialog):
    """Edit persisted watch, transcription, and background preferences."""

    def __init__(
        self,
        folders: Optional[List[Dict[str, Any]]] = None,
        *,
        auto_transcribe: bool = True,
        start_with_windows: bool = False,
        show_autostart: bool = True,
        scan_timezone: str = "America/Los_Angeles",
        exit_when_finished: bool = DEFAULT_EXIT_WHEN_FINISHED,
        transcribe_backend: str = DEFAULT_TRANSCRIBE_BACKEND,
        transcribe_model: str = DEFAULT_TRANSCRIBE_MODEL,
        transcribe_crisper_mode: str = DEFAULT_TRANSCRIBE_MODE,
        transcribe_output_dir: str = "",
        run_when: str = DEFAULT_RUN_WHEN,
        idle_seconds: int = DEFAULT_IDLE_SECONDS,
        low_priority: bool = DEFAULT_LOW_PRIORITY,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(860)
        self.setMinimumHeight(520)
        self.resize(1040, 580)

        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        tabs.addTab(
            self._build_general_tab(
                start_with_windows=start_with_windows,
                show_autostart=show_autostart,
                scan_timezone=scan_timezone,
                exit_when_finished=exit_when_finished,
            ),
            "General",
        )
        tabs.addTab(
            self._build_transcription_tab(
                transcribe_backend=transcribe_backend,
                transcribe_model=transcribe_model,
                transcribe_crisper_mode=transcribe_crisper_mode,
                transcribe_output_dir=transcribe_output_dir,
            ),
            "Transcription",
        )
        tabs.addTab(
            self._build_background_tab(
                auto_transcribe=auto_transcribe,
                run_when=run_when,
                idle_seconds=idle_seconds,
                low_priority=low_priority,
            ),
            "Auto-transcribe",
        )
        tabs.addTab(self._build_watch_tab(folders or []), "Watch folders")
        layout.addWidget(tabs)

        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton("Save")
        save_btn.setObjectName("accentButton")
        save_btn.clicked.connect(self.accept)
        btn_layout.addWidget(cancel_btn)
        btn_layout.addWidget(save_btn)
        layout.addLayout(btn_layout)

    def _build_general_tab(
        self,
        *,
        start_with_windows: bool,
        show_autostart: bool,
        scan_timezone: str,
        exit_when_finished: bool,
    ) -> QWidget:
        tab = QWidget()
        form = QFormLayout(tab)
        form.setSpacing(10)

        self._exit_when_finished_cb = QCheckBox(
            "Exit when Finished (manual Transcribe only)"
        )
        self._exit_when_finished_cb.setChecked(bool(exit_when_finished))
        self._exit_when_finished_cb.setToolTip(
            "Quit the app after a manual Transcribe Selected / "
            "Transcribe All Pending batch completes. Auto-transcribe stays running."
        )
        form.addRow(self._exit_when_finished_cb)

        self._autostart_cb: Optional[QCheckBox] = None
        if show_autostart:
            self._autostart_cb = QCheckBox("Start with Windows")
            self._autostart_cb.setChecked(bool(start_with_windows))
            form.addRow(self._autostart_cb)
        ## END if show_autostart....

        self._tz_edit = QLineEdit(scan_timezone or "America/Los_Angeles")
        form.addRow("Default timezone:", self._tz_edit)
        return tab

    def _build_transcription_tab(
        self,
        *,
        transcribe_backend: str,
        transcribe_model: str,
        transcribe_crisper_mode: str,
        transcribe_output_dir: str,
    ) -> QWidget:
        tab = QWidget()
        form = QFormLayout(tab)
        form.setSpacing(10)

        self._backend_combo = QComboBox()
        for label, backend_id in transcribe_backend_choices():
            self._backend_combo.addItem(label, backend_id)
        ## END for label, backend_id in transcribe_backend_choices()....
        form.addRow("Backend:", self._backend_combo)

        initial_model = transcribe_model or DEFAULT_TRANSCRIBE_MODEL
        self._model_stack = QStackedWidget()
        self._model_combo = QComboBox()
        for model_id in COHERE_MODEL_CHOICES:
            self._model_combo.addItem(model_id, model_id)
        ## END for model_id in COHERE_MODEL_CHOICES....
        self._model_combo.setEditable(False)
        self._model_edit = QLineEdit(initial_model)
        self._model_stack.addWidget(self._model_combo)  # page 0: Cohere/MLX
        self._model_stack.addWidget(self._model_edit)  # page 1: other backends
        form.addRow("Model:", self._model_stack)
        self._set_cohere_model_selection(initial_model)
        # Match stack page to the initial backend before the first change handler
        # so getters/swaps read the right widget (not the Cohere combo default).
        if is_cohere_like_backend(transcribe_backend):
            self._model_stack.setCurrentIndex(0)
        else:
            self._model_stack.setCurrentIndex(1)
        ## END if initial backend is cohere-like....

        self._mode_combo = QComboBox()
        self._mode_combo.addItem("Verbatim", "verbatim")
        self._mode_combo.addItem("Intended", "intended")
        self._mode_combo.addItem("Clean", "clean")
        mode_idx = self._mode_combo.findData(transcribe_crisper_mode)
        if mode_idx >= 0:
            self._mode_combo.setCurrentIndex(mode_idx)
        ## END if mode_idx >= 0....

        self._mode_label = QLabel("Mode:")
        form.addRow(self._mode_label, self._mode_combo)

        idx = self._backend_combo.findData(transcribe_backend)
        self._backend_combo.currentIndexChanged.connect(self._on_backend_changed)
        if idx >= 0:
            self._backend_combo.setCurrentIndex(idx)
        ## END if idx >= 0....

        dir_row = QHBoxLayout()
        self._dir_edit = QLineEdit(transcribe_output_dir or "")
        self._dir_edit.setPlaceholderText("Transcriptions output directory")
        dir_row.addWidget(self._dir_edit, stretch=1)
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._browse_output_dir)
        dir_row.addWidget(browse_btn)
        form.addRow("Default output dir:", dir_row)

        hint = QLabel(
            "Fallback when a source has no default_output_dir in the "
            ".arm.config (per-source output wins). Alt-click still lets you "
            "change it per run. Use an absolute path on this machine — "
            "Windows drive letters like H:/ are not valid on macOS."
        )
        hint.setWordWrap(True)
        form.addRow(hint)
        self._on_backend_changed(self._backend_combo.currentIndex())
        return tab

    def _build_background_tab(
        self,
        *,
        auto_transcribe: bool,
        run_when: str,
        idle_seconds: int,
        low_priority: bool,
    ) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        self._auto_cb = QCheckBox("Auto-transcribe completed recordings")
        self._auto_cb.setChecked(bool(auto_transcribe))
        layout.addWidget(self._auto_cb)

        self._when_group = QGroupBox("When to auto-transcribe")
        bg_layout = QVBoxLayout(self._when_group)
        self._run_when_group = QButtonGroup(self)
        self._always_radio = QRadioButton("Whenever files are ready")
        self._idle_radio = QRadioButton("When this computer is idle")
        self._run_when_group.addButton(self._always_radio)
        self._run_when_group.addButton(self._idle_radio)
        bg_layout.addWidget(self._always_radio)
        bg_layout.addWidget(self._idle_radio)
        if normalize_run_when(run_when) == "always":
            self._always_radio.setChecked(True)
        else:
            self._idle_radio.setChecked(True)
        ## END if run_when is always....

        idle_row = QHBoxLayout()
        self._idle_for_label = QLabel("Idle for:")
        idle_row.addWidget(self._idle_for_label)
        self._idle_combo = QComboBox()
        chosen_idle = normalize_idle_seconds(idle_seconds)
        for seconds in IDLE_SECONDS_CHOICES:
            self._idle_combo.addItem(IDLE_LABELS[seconds], seconds)
        ## END for seconds in IDLE_SECONDS_CHOICES....

        idle_idx = self._idle_combo.findData(chosen_idle)
        if idle_idx >= 0:
            self._idle_combo.setCurrentIndex(idle_idx)
        ## END if idle_idx >= 0....

        idle_row.addWidget(self._idle_combo)
        idle_row.addStretch()
        bg_layout.addLayout(idle_row)

        self._low_priority_cb = QCheckBox("Run auto-transcribe at low CPU priority")
        self._low_priority_cb.setChecked(bool(low_priority))
        bg_layout.addWidget(self._low_priority_cb)
        self._idle_radio.toggled.connect(self._sync_idle_combo_enabled)
        self._auto_cb.toggled.connect(self._sync_auto_transcribe_controls)
        self._sync_auto_transcribe_controls(self._auto_cb.isChecked())
        layout.addWidget(self._when_group)
        layout.addStretch()
        return tab

    def _build_watch_tab(self, folders: List[Dict[str, Any]]) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self._table = QTableWidget(0, 5)
        self._table.setHorizontalHeaderLabels(
            ["On", "Format", "Folder", "Output dir", "Recursive"]
        )
        self._table.verticalHeader().setVisible(False)
        self._table.setShowGrid(False)
        self._table.setWordWrap(False)
        self._table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self._table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        # Tall enough for styled QComboBox widgets inside cells.
        self._table.verticalHeader().setDefaultSectionSize(40)
        header = self._table.horizontalHeader()
        header.setMinimumSectionSize(56)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self._table, stretch=1)

        for spec in folders:
            self._add_row(spec)
        ## END for spec in folders....

        self._fit_watch_table_columns()

        row_btns = QHBoxLayout()
        add_btn = QPushButton("Add folder…")
        add_btn.clicked.connect(self._add_folder)
        remove_btn = QPushButton("Remove")
        remove_btn.clicked.connect(self._remove_selected)
        output_btn = QPushButton("Set output…")
        output_btn.clicked.connect(self._set_output_for_selected)
        row_btns.addWidget(add_btn)
        row_btns.addWidget(remove_btn)
        row_btns.addWidget(output_btn)
        row_btns.addStretch()
        layout.addLayout(row_btns)
        hint = QLabel(
            "Output dir is per watch folder. A relative path (for example "
            "transcriptions) is inside that folder. An absolute path is used "
            "as-is. Leave blank to fall back to Transcription → Default output dir."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        return tab

    def _fit_watch_table_columns(self) -> None:
        """Size On/Format/Recursive to contents; keep Folder as the stretch column."""
        header = self._table.horizontalHeader()
        for col in (0, 1, 3, 4):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        ## END for col in (0, 1, 3, 4)....

        self._table.resizeColumnsToContents()
        # Format ids are long; give the combo column room even if sizeHint is tight.
        format_width = max(self._table.columnWidth(1), 200)
        output_width = max(self._table.columnWidth(3), 180)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        self._table.setColumnWidth(1, format_width)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Interactive)
        self._table.setColumnWidth(3, output_width)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)

    def _resolved_watch_output(self, folder: str, output: str) -> Path:
        """Resolve a watch-folder output string against its recordings folder."""
        raw = (output or "").strip()
        audio = (folder or "").strip()
        if raw:
            resolved = resolve_source_output_dir(
                SourceSpec(
                    id="watch",
                    audio_dir=audio,
                    format_id="",
                    default_output_dir=raw,
                )
            )
            if resolved is not None:
                return resolved
            ## END if resolved is not None....

        ## END if raw....

        if audio:
            return Path(audio) / "transcriptions"
        return Path("transcriptions")

    def _set_cohere_model_selection(self, model: str) -> None:
        idx = self._model_combo.findData(model)
        if idx < 0:
            idx = self._model_combo.findData(DEFAULT_TRANSCRIBE_MODEL)
        if idx < 0:
            idx = 0
        self._model_combo.setCurrentIndex(idx)

    def _current_model_text(self) -> str:
        if self._model_stack.currentIndex() == 0:
            return (
                self._model_combo.currentData()
                or self._model_combo.currentText()
                or ""
            ).strip()
        return self._model_edit.text().strip()

    def _on_backend_changed(self, index: int) -> None:
        backend = self._backend_combo.currentData()
        is_crisper = backend == "crisperwhisper"
        is_cohere_like = is_cohere_like_backend(backend)
        show_mode = is_crisper or is_cohere_like
        self._mode_combo.setVisible(show_mode)
        self._mode_label.setVisible(show_mode)
        current_model = self._current_model_text()
        cohere_like_models = tuple(COHERE_MODEL_CHOICES)
        if is_cohere_like:
            mode_label = (
                "MLX Mode:"
                if (backend or "").startswith("mlx")
                else "Cohere Mode:"
            )
            self._mode_label.setText(mode_label)
            self._rebuild_mode_combo(["verbatim", "clean"], labels=["Verbatim", "Clean"])
            default_model = DEFAULT_TRANSCRIBE_MODEL
            swap_from = ("medium.en", "medium", "turbo", "large-v3")
            if current_model in swap_from or not current_model:
                current_model = default_model
            self._set_cohere_model_selection(current_model)
            self._model_edit.setText(
                self._model_combo.currentData() or DEFAULT_TRANSCRIBE_MODEL
            )
            self._model_stack.setCurrentIndex(0)
        elif is_crisper:
            self._mode_label.setText("CrisperWhisper Mode:")
            self._rebuild_mode_combo(
                ["verbatim", "intended"], labels=["Verbatim", "Intended"]
            )
            default_model = "turbo"
            swap_from = ("medium.en", "medium") + cohere_like_models
            self._model_edit.setPlaceholderText("turbo, small, medium, large, …")
            if current_model in swap_from or not current_model:
                current_model = default_model
            self._model_edit.setText(current_model)
            self._model_stack.setCurrentIndex(1)
        else:
            # Keep prior mode selection while hidden (prefs round-trip).
            default_model = "medium.en"
            swap_from = ("turbo", "medium") + cohere_like_models
            self._model_edit.setPlaceholderText("medium.en, large-v3, …")
            if current_model in swap_from or not current_model:
                current_model = default_model
            self._model_edit.setText(current_model)
            self._model_stack.setCurrentIndex(1)
        ## END if backend branch....

    def _rebuild_mode_combo(self, values: list, labels: list) -> None:
        current = self._mode_combo.currentData()
        self._mode_combo.blockSignals(True)
        self._mode_combo.clear()
        for label, value in zip(labels, values):
            self._mode_combo.addItem(label, value)
        mode_idx = self._mode_combo.findData(current)
        if mode_idx >= 0:
            self._mode_combo.setCurrentIndex(mode_idx)
        elif self._mode_combo.count():
            self._mode_combo.setCurrentIndex(0)
        self._mode_combo.blockSignals(False)

    def _browse_output_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self,
            "Select Output Directory",
            self._dir_edit.text() or str(Path.home()),
        )
        if path:
            self._dir_edit.setText(path)
        ## END if path....

    def _add_row(self, spec: Dict[str, Any]) -> None:
        row = self._table.rowCount()
        self._table.insertRow(row)

        enabled_item = QTableWidgetItem()
        enabled_item.setFlags(
            Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
        )
        enabled_item.setCheckState(
            Qt.CheckState.Checked
            if spec.get("enabled", True)
            else Qt.CheckState.Unchecked
        )
        self._table.setItem(row, 0, enabled_item)

        format_combo = QComboBox()
        format_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        format_ids = list_canonical_format_ids()
        for fid in format_ids:
            format_combo.addItem(fid, fid)
        ## END for fid in format_ids....

        if format_ids:
            format_combo.setMinimumContentsLength(
                max(len(fid) for fid in format_ids)
            )
        ## END if format_ids....

        format_id = canonical_format_id(str(spec.get("format_id") or ""))
        idx = format_combo.findData(format_id)
        if idx >= 0:
            format_combo.setCurrentIndex(idx)
        ## END if idx >= 0....

        self._table.setCellWidget(row, 1, format_combo)

        path_text = str(spec.get("path") or "")
        path_item = QTableWidgetItem(path_text)
        path_item.setToolTip(path_text)
        self._table.setItem(row, 2, path_item)

        output_text = str(spec.get("default_output_dir") or "")
        output_item = QTableWidgetItem(output_text)
        resolved = self._resolved_watch_output(path_text, output_text)
        if output_text.strip():
            output_item.setToolTip(str(resolved))
        else:
            output_item.setToolTip(
                "Blank: Settings default output dir, else " + str(resolved)
            )
        ## END if output_text.strip()....

        self._table.setItem(row, 3, output_item)

        recursive_item = QTableWidgetItem()
        recursive_item.setFlags(
            Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
        )
        recursive_item.setCheckState(
            Qt.CheckState.Checked
            if spec.get("recursive")
            else Qt.CheckState.Unchecked
        )
        self._table.setItem(row, 4, recursive_item)

    def _add_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "Select recordings folder", str(Path.home())
        )
        if not path:
            return
        detected = detect_format(Path(path))
        format_id = detected.id if detected is not None else "ios_whisper_app"
        recursive = bool(detected.nest_one_level) if detected is not None else False
        default_output_dir = infer_default_output_dir(
            SourceSpec(id="watch", audio_dir=path, format_id=format_id)
        ) or "transcriptions"
        self._add_row(
            {
                "format_id": format_id,
                "path": path,
                "enabled": True,
                "recursive": recursive,
                "default_output_dir": default_output_dir,
            }
        )
        self._fit_watch_table_columns()

    def _set_output_for_selected(self) -> None:
        row = self._table.currentRow()
        if row < 0:
            QMessageBox.information(self, "Set output", "Select a watch folder first.")
            return
        path_item = self._table.item(row, 2)
        out_item = self._table.item(row, 3)
        folder = path_item.text().strip() if path_item is not None else ""
        current = out_item.text().strip() if out_item is not None else ""
        start = str(self._resolved_watch_output(folder, current))
        chosen = QFileDialog.getExistingDirectory(
            self, "Transcript output directory", start or str(Path.home())
        )
        if not chosen:
            return
        stored = (
            serialize_output_dir_for_source(folder, Path(chosen))
            if folder
            else chosen
        )
        if out_item is None:
            out_item = QTableWidgetItem(stored)
            self._table.setItem(row, 3, out_item)
        else:
            out_item.setText(stored)
        ## END if out_item is None....

        out_item.setToolTip(str(self._resolved_watch_output(folder, stored)))

    def _remove_selected(self) -> None:
        row = self._table.currentRow()
        if row >= 0:
            self._table.removeRow(row)
        ## END if row >= 0....

    def _sync_idle_combo_enabled(self, idle_selected: bool) -> None:
        enabled = bool(idle_selected) and self._auto_cb.isChecked()
        self._idle_combo.setEnabled(enabled)
        self._idle_for_label.setEnabled(enabled)

    def _sync_auto_transcribe_controls(self, enabled: bool) -> None:
        on = bool(enabled)
        self._when_group.setEnabled(on)
        self._always_radio.setEnabled(on)
        self._idle_radio.setEnabled(on)
        self._low_priority_cb.setEnabled(on)
        self._sync_idle_combo_enabled(self._idle_radio.isChecked())

    def auto_transcribe(self) -> bool:
        return self._auto_cb.isChecked()

    def exit_when_finished(self) -> bool:
        return self._exit_when_finished_cb.isChecked()

    def start_with_windows(self) -> bool:
        if self._autostart_cb is None:
            return False
        return self._autostart_cb.isChecked()

    def scan_timezone(self) -> str:
        tz = self._tz_edit.text().strip()
        return tz if tz else "America/Los_Angeles"

    def transcribe_backend(self) -> str:
        return self._backend_combo.currentData() or DEFAULT_TRANSCRIBE_BACKEND

    def transcribe_model(self) -> str:
        return self._current_model_text() or DEFAULT_TRANSCRIBE_MODEL

    def transcribe_crisper_mode(self) -> str:
        return self._mode_combo.currentData() or DEFAULT_TRANSCRIBE_MODE

    def transcribe_output_dir(self) -> str:
        return self._dir_edit.text().strip()

    def run_when(self) -> str:
        if self._always_radio.isChecked():
            return "always"
        return DEFAULT_RUN_WHEN

    def idle_seconds(self) -> int:
        data = self._idle_combo.currentData()
        return normalize_idle_seconds(
            data if data is not None else DEFAULT_IDLE_SECONDS
        )

    def low_priority(self) -> bool:
        return self._low_priority_cb.isChecked()

    def folders(self) -> List[Dict[str, Any]]:
        result: List[Dict[str, Any]] = []
        for row in range(self._table.rowCount()):
            enabled_item = self._table.item(row, 0)
            path_item = self._table.item(row, 2)
            output_item = self._table.item(row, 3)
            recursive_item = self._table.item(row, 4)
            combo = self._table.cellWidget(row, 1)
            format_id = ""
            if isinstance(combo, QComboBox):
                format_id = str(combo.currentData() or combo.currentText() or "")
            path = path_item.text().strip() if path_item is not None else ""
            if not format_id or not path:
                continue
            result.append(
                {
                    "format_id": format_id,
                    "path": path,
                    "enabled": (
                        enabled_item is not None
                        and enabled_item.checkState() == Qt.CheckState.Checked
                    ),
                    "recursive": (
                        recursive_item is not None
                        and recursive_item.checkState() == Qt.CheckState.Checked
                    ),
                    "default_output_dir": (
                        output_item.text().strip() if output_item is not None else ""
                    ),
                }
            )
        ## END for row in range(self._table.rowCount())....

        return result
