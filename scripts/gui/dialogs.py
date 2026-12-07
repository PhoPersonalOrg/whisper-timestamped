"""Configuration dialogs for scanning and transcription."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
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
    """Pre-transcription configuration: backend, model, output dir."""

    def __init__(
        self,
        default_output_dir: str = "",
        parent=None,
        *,
        initial_backend: str = "crisperwhisper",
        initial_model: str = "turbo",
        initial_crisper_mode: str = "verbatim",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Transcription Settings")
        self.setMinimumWidth(480)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(10)

        # Backend
        self._backend_combo = QComboBox()
        self._backend_combo.addItem("CrisperWhisper", "crisperwhisper")
        self._backend_combo.addItem("OpenAI Whisper", "openai-whisper")
        self._backend_combo.addItem("Cohere Transcribe 2", "cohere")
        form.addRow("Backend:", self._backend_combo)

        # Model
        self._model_edit = QLineEdit("turbo")
        form.addRow("Model:", self._model_edit)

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
        self._model_edit.setText(initial_model or "turbo")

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


    def _on_backend_changed(self, index: int) -> None:
        if not hasattr(self, "_mode_combo"):
            return
        backend = self._backend_combo.currentData()
        is_crisper = backend == "crisperwhisper"
        is_cohere = backend in ("cohere", "cohere-transcribe")
        show_mode = is_crisper or is_cohere
        self._mode_combo.setVisible(show_mode)
        self._mode_label.setVisible(show_mode)
        if is_cohere:
            self._mode_label.setText("Cohere Mode:")
            self._rebuild_mode_combo(["verbatim", "clean"], labels=["Verbatim", "Clean"])
            default_model = "cohere-transcribe-2-nano"
            openai_like = ("medium.en", "medium", "turbo", "large-v3")
        elif is_crisper:
            self._mode_label.setText("CrisperWhisper Mode:")
            self._rebuild_mode_combo(
                ["verbatim", "intended"], labels=["Verbatim", "Intended"]
            )
            default_model = "turbo"
            openai_like = (
                "medium.en",
                "medium",
                "cohere-transcribe-2",
                "cohere-transcribe-2-nano",
            )
        else:
            # Keep prior mode selection while hidden (prefs round-trip).
            default_model = "medium.en"
            openai_like = (
                "turbo",
                "medium",
                "cohere-transcribe-2",
                "cohere-transcribe-2-nano",
            )
        if self._model_edit.text() in openai_like:
            self._model_edit.setText(default_model)
        ## END if model should switch with backend....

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
        return self._backend_combo.currentData() or "crisperwhisper"


    def model_name(self) -> str:
        return self._model_edit.text().strip() or "turbo"


    def crisper_mode(self) -> str:
        return self._mode_combo.currentData() or "verbatim"


    def output_dir(self) -> Path:
        text = self._dir_edit.text().strip()
        return Path(text) if text else Path("transcriptions")

