"""Transcript viewer dialog — readable view plus tabbed raw output files."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
)

from scripts.gui.transcript_format import (
    TranscriptDoc,
    load_transcript,
    render_html,
    render_plain,
    resolve_path,
)
from scripts.transcript_outputs import (
    VersionInfo,
    base_name_from_row,
    list_transcript_versions,
    promote_version_to_active,
    row_paths_for_version,
)


# Tab config: (column_name, tab_label, is_monospace)
_TAB_SPECS = [
    ("transcript_txt",       "Plain Text", False),
    ("transcript_srt",       "SRT",        True),
    ("transcript_vtt",       "VTT",        True),
    ("transcript_json",      "JSON",       True),
    ("transcript_csv",       "CSV",        True),
    ("transcript_words_csv", "Words CSV",  True),
    ("transcript_tsv",       "TSV",        True),
]


def _row_for_version(base_row: pd.Series, version: VersionInfo) -> pd.Series:
    """Copy *base_row* with transcript_* paths pointing at *version*."""
    data = base_row.to_dict()
    data.update(row_paths_for_version(version))
    return pd.Series(data)


class CompareTranscriptsDialog(QDialog):
    """Side-by-side plain-text compare of two transcript versions."""

    def __init__(
        self,
        base_row: pd.Series,
        versions: Sequence[VersionInfo],
        parent=None,
        *,
        left_hash: Optional[str] = None,
        right_hash: Optional[str] = None,
    ) -> None:
        super().__init__(parent)
        name = str(base_row.get("name", "Unknown"))
        self.setWindowTitle(f"Compare transcripts — {name}")
        self.setMinimumSize(900, 560)
        self.resize(1100, 700)
        self._base_row = base_row
        self._versions = list(versions)

        layout = QVBoxLayout(self)
        pickers = QHBoxLayout()
        self._left_combo = QComboBox()
        self._right_combo = QComboBox()
        for ver in self._versions:
            self._left_combo.addItem(ver.label(), ver.params_hash)
            self._right_combo.addItem(ver.label(), ver.params_hash)
        ## END for ver....

        if left_hash:
            idx = self._left_combo.findData(left_hash)
            if idx >= 0:
                self._left_combo.setCurrentIndex(idx)
        if right_hash:
            idx = self._right_combo.findData(right_hash)
            if idx >= 0:
                self._right_combo.setCurrentIndex(idx)
        elif self._right_combo.count() > 1:
            self._right_combo.setCurrentIndex(1)
        ## END if right_hash....

        pickers.addWidget(QLabel("Left:"))
        pickers.addWidget(self._left_combo, stretch=1)
        pickers.addWidget(QLabel("Right:"))
        pickers.addWidget(self._right_combo, stretch=1)
        layout.addLayout(pickers)

        panes = QHBoxLayout()
        self._left_meta = QLabel()
        self._right_meta = QLabel()
        self._left_meta.setWordWrap(True)
        self._right_meta.setWordWrap(True)
        self._left_text = QPlainTextEdit()
        self._right_text = QPlainTextEdit()
        self._left_text.setReadOnly(True)
        self._right_text.setReadOnly(True)
        left_col = QVBoxLayout()
        right_col = QVBoxLayout()
        left_col.addWidget(self._left_meta)
        left_col.addWidget(self._left_text, stretch=1)
        right_col.addWidget(self._right_meta)
        right_col.addWidget(self._right_text, stretch=1)
        panes.addLayout(left_col, stretch=1)
        panes.addLayout(right_col, stretch=1)
        layout.addLayout(panes, stretch=1)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

        self._left_combo.currentIndexChanged.connect(self._reload)
        self._right_combo.currentIndexChanged.connect(self._reload)
        self._reload()


    def _version_at(self, combo: QComboBox) -> Optional[VersionInfo]:
        want = combo.currentData()
        for ver in self._versions:
            if ver.params_hash == want:
                return ver
        return None


    def _fill(self, ver: Optional[VersionInfo], meta: QLabel, editor: QPlainTextEdit) -> None:
        if ver is None:
            meta.setText("")
            editor.setPlainText("")
            return
        meta.setText(ver.label())
        row = _row_for_version(self._base_row, ver)
        doc = load_transcript(row)
        if doc is None:
            editor.setPlainText("(no loadable transcript for this version)")
            return
        editor.setPlainText(render_plain(doc, include_words=False))


    def _reload(self) -> None:
        self._fill(self._version_at(self._left_combo), self._left_meta, self._left_text)
        self._fill(self._version_at(self._right_combo), self._right_meta, self._right_text)


class TranscriptViewerDialog(QDialog):
    """Tabbed read-only viewer for transcript output files."""

    version_promoted = pyqtSignal(str)  # params_hash promoted to active

    def __init__(
        self,
        row_data: pd.Series,
        parent=None,
        *,
        output_dir: Optional[Path] = None,
        versions: Optional[Sequence[VersionInfo]] = None,
    ) -> None:
        super().__init__(parent)
        name = str(row_data.get("name", "Unknown"))
        self.setWindowTitle(f"Transcript — {name}")
        self.setMinimumSize(700, 500)
        self.resize(900, 650)

        self._base_row = row_data
        self._output_dir = Path(output_dir) if output_dir is not None else None
        base_name = base_name_from_row(row_data)
        if versions is not None:
            self._versions: List[VersionInfo] = list(versions)
        elif self._output_dir is not None and base_name:
            self._versions = list_transcript_versions(self._output_dir, base_name)
        else:
            self._versions = []
        ## END if versions....

        self._current_row = row_data
        self._doc: Optional[TranscriptDoc] = None
        self._readable_editor: Optional[QTextEdit] = None
        self._editors: Dict[str, QPlainTextEdit] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # Header + version picker
        header_row = QHBoxLayout()
        header = QLabel(f"<b>{name}</b>")
        header.setTextFormat(Qt.TextFormat.RichText)
        header_row.addWidget(header, stretch=1)
        layout.addLayout(header_row)

        version_row = QHBoxLayout()
        version_row.addWidget(QLabel("Version:"))
        self._version_combo = QComboBox()
        if self._versions:
            for ver in self._versions:
                self._version_combo.addItem(ver.label(), ver.params_hash)
            ## END for ver....

            active_idx = next(
                (i for i, v in enumerate(self._versions) if v.is_active), 0
            )
            self._version_combo.setCurrentIndex(active_idx)
        else:
            self._version_combo.addItem("(active row paths)", "")
        ## END if self._versions....

        self._version_combo.currentIndexChanged.connect(self._on_version_changed)
        version_row.addWidget(self._version_combo, stretch=1)

        self._promote_btn = QPushButton("Promote to active")
        self._promote_btn.clicked.connect(self._on_promote)
        version_row.addWidget(self._promote_btn)

        compare_btn = QPushButton("Compare…")
        compare_btn.setEnabled(len(self._versions) >= 2)
        compare_btn.clicked.connect(self._on_compare)
        version_row.addWidget(compare_btn)
        layout.addLayout(version_row)

        # Tab widget
        self._tabs = QTabWidget()
        layout.addWidget(self._tabs, stretch=1)

        # Bottom buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        copy_btn = QPushButton("Copy to Clipboard")
        copy_btn.clicked.connect(self._copy_current)
        btn_layout.addWidget(copy_btn)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        btn_layout.addWidget(close_btn)

        layout.addLayout(btn_layout)

        self._reload_tabs()
        self._update_promote_enabled()


    def _selected_version(self) -> Optional[VersionInfo]:
        want = self._version_combo.currentData()
        for ver in self._versions:
            if ver.params_hash == want:
                return ver
        return None


    def _update_promote_enabled(self) -> None:
        ver = self._selected_version()
        self._promote_btn.setEnabled(bool(ver and not ver.is_active and self._output_dir))


    def _on_version_changed(self, _index: int = 0) -> None:
        ver = self._selected_version()
        if ver is not None:
            self._current_row = _row_for_version(self._base_row, ver)
        else:
            self._current_row = self._base_row
        self._reload_tabs()
        self._update_promote_enabled()


    def _reload_tabs(self) -> None:
        self._tabs.clear()
        self._editors = {}
        self._readable_editor = None
        self._doc = load_transcript(self._current_row)
        found_any = False

        if self._doc is not None:
            found_any = True
            readable = QTextEdit()
            readable.setReadOnly(True)
            readable.setFont(QFont("Segoe UI", 11))
            readable.setHtml(render_html(self._doc, include_words=True))
            self._readable_editor = readable
            self._tabs.addTab(readable, "Readable")
        ## END if self._doc is not None....

        for col_name, tab_label, mono in _TAB_SPECS:
            path = resolve_path(self._current_row, col_name)
            if path is None:
                continue

            found_any = True
            editor = QPlainTextEdit()
            editor.setReadOnly(True)
            if mono:
                font = QFont("Cascadia Code", 11)
                font.setStyleHint(QFont.StyleHint.Monospace)
                editor.setFont(font)
            else:
                editor.setFont(QFont("Segoe UI", 11))
            ## END if mono....

            try:
                content = path.read_text(encoding="utf-8", errors="replace")
                if len(content) > 512_000:
                    content = content[:512_000] + "\n\n… [truncated — file exceeds 500 KB]"
                ## END if len(content) > 512_000....

                editor.setPlainText(content)
            except OSError as exc:
                editor.setPlainText(f"Error reading {path.name}: {exc}")
            ## END try read path....

            self._editors[col_name] = editor
            self._tabs.addTab(editor, tab_label)
        ## END for col_name, tab_label, mono in _TAB_SPECS....

        if not found_any:
            placeholder = QPlainTextEdit()
            placeholder.setReadOnly(True)
            placeholder.setPlainText("No transcript files found for this recording.")
            self._tabs.addTab(placeholder, "—")
        ## END if not found_any....


    def _on_promote(self) -> None:
        ver = self._selected_version()
        if ver is None or ver.is_active or self._output_dir is None:
            return
        try:
            cols = promote_version_to_active(
                self._output_dir, ver.base_name, ver.params_hash
            )
        except (OSError, FileNotFoundError) as exc:
            self._status_message(f"Promote failed: {exc}")
            return
        self.version_promoted.emit(ver.params_hash)
        # Refresh version list from disk
        self._versions = list_transcript_versions(self._output_dir, ver.base_name)
        self._version_combo.blockSignals(True)
        self._version_combo.clear()
        for item in self._versions:
            self._version_combo.addItem(item.label(), item.params_hash)
        active_idx = next(
            (i for i, v in enumerate(self._versions) if v.is_active), 0
        )
        self._version_combo.setCurrentIndex(active_idx)
        self._version_combo.blockSignals(False)
        self._on_version_changed()
        _ = cols  # filelist update handled by parent via signal


    def _status_message(self, text: str) -> None:
        # Best-effort: parent MainWindow may expose status bar.
        parent = self.parent()
        status = getattr(parent, "_status_label", None) if parent is not None else None
        if status is not None:
            status.setText(text)


    def _on_compare(self) -> None:
        if len(self._versions) < 2:
            return
        ver = self._selected_version()
        left = ver.params_hash if ver else None
        dlg = CompareTranscriptsDialog(
            self._base_row,
            self._versions,
            parent=self,
            left_hash=left,
        )
        dlg.exec()


    def _copy_current(self) -> None:
        """Copy the current tab's text to the clipboard."""
        widget = self._tabs.currentWidget()
        clipboard = QApplication.clipboard()
        if clipboard is None:
            return
        ## END if clipboard is None....

        if widget is self._readable_editor and self._doc is not None:
            clipboard.setText(render_plain(self._doc, include_words=True))
            return
        ## END if readable tab....

        if isinstance(widget, QPlainTextEdit):
            clipboard.setText(widget.toPlainText())
        elif isinstance(widget, QTextEdit):
            clipboard.setText(widget.toPlainText())
        ## END if widget type....
