"""Configuration dialogs for scanning and transcription."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence
from zoneinfo import ZoneInfo

from PyQt6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QStackedWidget,
    QVBoxLayout,
)

from scripts.gui.preferences import (
    COHERE_MODEL_CHOICES,
    DEFAULT_TRANSCRIBE_BACKEND,
    DEFAULT_TRANSCRIBE_MODE,
    DEFAULT_TRANSCRIBE_MODEL,
    is_cohere_like_backend,
    transcribe_backend_choices,
)
from scripts.transcript_outputs import (
    VERSION_POLICY_FORCE_NEW,
    VERSION_POLICY_OVERWRITE_ACTIVE,
    VERSION_POLICY_PROMOTE,
    VERSION_POLICY_SKIP_IF_EXISTS,
    VersionInfo,
)
from whisper_timestamped.recording_formats import (
    canonical_format_id,
    detect_format,
    get_format,
    list_canonical_format_ids,
    RecordingsFormat,
)


# -- Scan Config Dialog --------------------------------------------------------

class ScanConfigDialog(QDialog):
    """Pre-scan configuration: audio dir, format, timezone, CSV output path."""

    def __init__(
        self,
        parent=None,
        *,
        initial_audio_dir: str = "",
        initial_format_id: str = "",
        initial_timezone: Optional[str] = None,
        initial_csv_path: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Scan Audio Directory")
        self.setMinimumWidth(550)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(10)

        # Audio directory
        dir_row = QHBoxLayout()
        self._dir_edit = QLineEdit(initial_audio_dir or "")
        self._dir_edit.setPlaceholderText("Select audio directory…")
        dir_row.addWidget(self._dir_edit, stretch=1)
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._browse_dir)
        dir_row.addWidget(browse_btn)
        form.addRow("Audio Directory:", dir_row)

        # Format
        self._format_combo = QComboBox()
        self._format_combo.addItem("Auto-detect", "")
        for fid in list_canonical_format_ids():
            fmt = get_format(fid)
            self._format_combo.addItem(f"{fid} — {fmt.label}", fid)
        ## END for fid in list_canonical_format_ids()...
        self._format_combo.currentIndexChanged.connect(self._on_format_changed)
        if initial_format_id:
            idx = self._format_combo.findData(canonical_format_id(initial_format_id))
            if idx >= 0:
                self._format_combo.setCurrentIndex(idx)
        form.addRow("Format:", self._format_combo)

        # Timezone
        self._tz_edit = QLineEdit(initial_timezone or "America/Los_Angeles")
        form.addRow("Timezone:", self._tz_edit)

        # Output CSV
        csv_row = QHBoxLayout()
        self._csv_edit = QLineEdit(initial_csv_path or "")
        self._csv_edit.setPlaceholderText("Auto-generated from format defaults")
        csv_row.addWidget(self._csv_edit, stretch=1)
        csv_browse = QPushButton("Browse…")
        csv_browse.clicked.connect(self._browse_csv)
        csv_row.addWidget(csv_browse)
        form.addRow("Output CSV:", csv_row)

        layout.addLayout(form)

        # Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)
        scan_btn = QPushButton("Scan")
        scan_btn.setObjectName("accentButton")
        scan_btn.clicked.connect(self.accept)
        btn_layout.addWidget(scan_btn)
        layout.addLayout(btn_layout)


    def _browse_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "Select Audio Directory",
            self._dir_edit.text() or str(Path.home()),
        )
        if path:
            self._dir_edit.setText(path)
            self._auto_fill_csv()


    def _browse_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Output CSV Path",
            self._csv_edit.text() or "",
            "CSV files (*.csv)",
        )
        if path:
            self._csv_edit.setText(path)


    def _on_format_changed(self, index: int) -> None:
        self._auto_fill_csv()


    def _auto_fill_csv(self) -> None:
        """Auto-fill the CSV path from the selected format's defaults."""
        fmt = self.selected_format()
        if fmt is not None and fmt.default_filelists_dir is not None:
            try:
                csv_path = fmt.default_filelist_csv_path(
                    datetime.now(ZoneInfo(self.timezone())).replace(tzinfo=None)
                )
                self._csv_edit.setText(str(csv_path))
            except Exception:
                pass


    def audio_dir(self) -> Path:
        return Path(self._dir_edit.text().strip())


    def format_id(self) -> str:
        """Raw combo value; empty string means Auto-detect."""
        return self._format_combo.currentData() or ""


    def selected_format(self) -> Optional[RecordingsFormat]:
        fid = self.format_id()
        if not fid:
            # Auto-detect from the selected directory
            audio_dir = self.audio_dir()
            if audio_dir.is_dir():
                detected = detect_format(audio_dir)
                if detected is not None:
                    return detected
            return get_format("ios_whisper_app")
        return get_format(fid)


    def timezone(self) -> str:
        tz = self._tz_edit.text().strip()
        return tz if tz else "America/Los_Angeles"


    def csv_path(self) -> Path:
        text = self._csv_edit.text().strip()
        if text:
            return Path(text)
        # Fall back to format default
        fmt = self.selected_format()
        if fmt is not None:
            try:
                return fmt.default_filelist_csv_path(
                    datetime.now(ZoneInfo(self.timezone())).replace(tzinfo=None)
                )
            except Exception:
                pass
        return Path("audio_file_list.csv")


# -- Transcribe Config Dialog --------------------------------------------------

class TranscribeConfigDialog(QDialog):
    """Pre-transcription configuration: backend, model, output dir, version policy."""

    def __init__(
        self,
        default_output_dir: str = "",
        parent=None,
        *,
        initial_backend: str = DEFAULT_TRANSCRIBE_BACKEND,
        initial_model: str = DEFAULT_TRANSCRIBE_MODEL,
        initial_crisper_mode: str = DEFAULT_TRANSCRIBE_MODE,
        existing_versions: Optional[Sequence[VersionInfo]] = None,
        matching_version: Optional[VersionInfo] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Transcription Settings")
        self.setMinimumWidth(520)
        self._existing_versions: List[VersionInfo] = list(existing_versions or [])

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(10)

        # Backend
        self._backend_combo = QComboBox()
        for label, backend_id in transcribe_backend_choices():
            self._backend_combo.addItem(label, backend_id)
        ## END for label, backend_id in transcribe_backend_choices()....
        form.addRow("Backend:", self._backend_combo)

        # Model — Cohere/MLX use a fixed dropdown; other backends keep free text.
        initial = initial_model or DEFAULT_TRANSCRIBE_MODEL
        self._model_stack = QStackedWidget()
        self._model_combo = QComboBox()
        for model_id in COHERE_MODEL_CHOICES:
            self._model_combo.addItem(model_id, model_id)
        ## END for model_id in COHERE_MODEL_CHOICES....
        self._model_combo.setEditable(False)
        self._model_edit = QLineEdit(initial)
        self._model_stack.addWidget(self._model_combo)  # page 0: Cohere/MLX
        self._model_stack.addWidget(self._model_edit)  # page 1: other backends
        form.addRow("Model:", self._model_stack)
        self._set_cohere_model_selection(initial)
        # Match stack page to the initial backend before the first change handler
        # so getters/swaps read the right widget (not the Cohere combo default).
        if is_cohere_like_backend(initial_backend):
            self._model_stack.setCurrentIndex(0)
        else:
            self._model_stack.setCurrentIndex(1)
        ## END if initial backend is cohere-like....

        # CrisperWhisper / Cohere mode — create before connecting backend, because
        # setCurrentIndex fires _on_backend_changed immediately.
        self._mode_combo = QComboBox()
        self._mode_combo.addItem("Verbatim", "verbatim")
        self._mode_combo.addItem("Intended", "intended")
        self._mode_combo.addItem("Clean", "clean")
        mode_idx = self._mode_combo.findData(initial_crisper_mode)
        if mode_idx >= 0:
            self._mode_combo.setCurrentIndex(mode_idx)
        ## END if mode_idx >= 0....

        self._mode_label = QLabel("Mode:")
        form.addRow(self._mode_label, self._mode_combo)
        self._backend_combo.currentIndexChanged.connect(self._on_backend_changed)
        idx = self._backend_combo.findData(initial_backend)
        if idx >= 0:
            self._backend_combo.setCurrentIndex(idx)
        ## END if idx >= 0....

        self._on_backend_changed(self._backend_combo.currentIndex())
        if self._model_stack.currentIndex() == 0:
            self._set_cohere_model_selection(initial)
        else:
            self._model_edit.setText(initial)

        # Output directory
        dir_row = QHBoxLayout()
        self._dir_edit = QLineEdit(default_output_dir)
        self._dir_edit.setPlaceholderText("Transcriptions output directory")
        dir_row.addWidget(self._dir_edit, stretch=1)
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._browse_dir)
        dir_row.addWidget(browse_btn)
        form.addRow("Output Dir:", dir_row)

        layout.addLayout(form)

        # Version policy (Alt-click override)
        self._match_label = QLabel()
        self._match_label.setWordWrap(True)
        if matching_version is not None:
            where = "active" if matching_version.is_active else "archive"
            self._match_label.setText(
                f"Matching version already exists ({where}): {matching_version.label()}"
            )
        elif self._existing_versions:
            self._match_label.setText(
                f"{len(self._existing_versions)} existing version(s) on disk; "
                "no exact match for the current settings."
            )
        else:
            self._match_label.setText("No existing transcript versions for this recording.")
        layout.addWidget(self._match_label)

        self._policy_group = QButtonGroup(self)
        self._radio_skip = QRadioButton("Skip if same params already exist (default)")
        self._radio_new = QRadioButton("Create new version (archive current active)")
        self._radio_overwrite = QRadioButton("Overwrite active (do not archive)")
        self._radio_promote = QRadioButton("Use existing version (promote to active)")
        self._policy_group.addButton(self._radio_skip)
        self._policy_group.addButton(self._radio_new)
        self._policy_group.addButton(self._radio_overwrite)
        self._policy_group.addButton(self._radio_promote)
        self._radio_skip.setChecked(True)
        layout.addWidget(self._radio_skip)
        layout.addWidget(self._radio_new)
        layout.addWidget(self._radio_overwrite)
        layout.addWidget(self._radio_promote)

        promote_row = QHBoxLayout()
        promote_row.addWidget(QLabel("Version:"))
        self._version_combo = QComboBox()
        for ver in self._existing_versions:
            self._version_combo.addItem(ver.label(), ver.params_hash)
        ## END for ver in self._existing_versions....

        if matching_version is not None:
            idx = self._version_combo.findData(matching_version.params_hash)
            if idx >= 0:
                self._version_combo.setCurrentIndex(idx)
        ## END if matching_version....

        self._version_combo.setEnabled(False)
        promote_row.addWidget(self._version_combo, stretch=1)
        layout.addLayout(promote_row)

        self._radio_promote.toggled.connect(self._version_combo.setEnabled)
        if not self._existing_versions:
            self._radio_promote.setEnabled(False)

        # Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)
        start_btn = QPushButton("Start Transcription")
        start_btn.setObjectName("accentButton")
        start_btn.clicked.connect(self.accept)
        btn_layout.addWidget(start_btn)
        layout.addLayout(btn_layout)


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
        if not hasattr(self, "_mode_combo"):
            return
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
            openai_like = ("medium.en", "medium", "turbo", "large-v3")
            if current_model in openai_like or not current_model:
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
            openai_like = ("medium.en", "medium") + cohere_like_models
            self._model_edit.setPlaceholderText("turbo, small, medium, large, …")
            if current_model in openai_like or not current_model:
                current_model = default_model
            self._model_edit.setText(current_model)
            self._model_stack.setCurrentIndex(1)
        else:
            # Keep prior mode selection while hidden (prefs round-trip).
            default_model = "medium.en"
            openai_like = ("turbo", "medium") + cohere_like_models
            self._model_edit.setPlaceholderText("medium.en, large-v3, …")
            if current_model in openai_like or not current_model:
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


    def _browse_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "Select Output Directory",
            self._dir_edit.text() or str(Path.home()),
        )
        if path:
            self._dir_edit.setText(path)


    def backend(self) -> str:
        return self._backend_combo.currentData() or DEFAULT_TRANSCRIBE_BACKEND


    def model_name(self) -> str:
        return self._current_model_text() or DEFAULT_TRANSCRIBE_MODEL


    def crisper_mode(self) -> str:
        return self._mode_combo.currentData() or DEFAULT_TRANSCRIBE_MODE


    def output_dir(self) -> Path:
        text = self._dir_edit.text().strip()
        return Path(text) if text else Path("transcriptions")


    def version_policy(self) -> str:
        if self._radio_new.isChecked():
            return VERSION_POLICY_FORCE_NEW
        if self._radio_overwrite.isChecked():
            return VERSION_POLICY_OVERWRITE_ACTIVE
        if self._radio_promote.isChecked():
            return VERSION_POLICY_PROMOTE
        return VERSION_POLICY_SKIP_IF_EXISTS


    def promote_hash(self) -> Optional[str]:
        if not self._radio_promote.isChecked():
            return None
        data = self._version_combo.currentData()
        return str(data) if data else None

