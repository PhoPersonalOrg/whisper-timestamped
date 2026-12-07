"""Edit the multi-directory source set for the Audio Recording Manager."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from whisper_timestamped.app_config import (
    SourceSpec,
    ensure_unique_source_id,
    source_id_from_audio_dir,
)
from whisper_timestamped.recording_formats import (
    canonical_format_id,
    detect_format,
    list_canonical_format_ids,
)


class SourcesDialog(QDialog):
    """Table editor for ``SourceSpec`` entries (id, format, dir, csv)."""

    def __init__(
        self,
        sources: Optional[Dict[str, SourceSpec]] = None,
        *,
        config_name: str = "",
        timezone: str = "America/Los_Angeles",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit Sources")
        self.setMinimumWidth(860)
        self.setMinimumHeight(420)

        layout = QVBoxLayout(self)

        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Config name:"))
        self._name_edit = QLineEdit(config_name or "")
        name_row.addWidget(self._name_edit, stretch=1)
        name_row.addWidget(QLabel("Default timezone:"))
        self._tz_edit = QLineEdit(timezone or "America/Los_Angeles")
        self._tz_edit.setMaximumWidth(220)
        name_row.addWidget(self._tz_edit)
        layout.addLayout(name_row)

        self._table = QTableWidget(0, 5)
        self._table.setHorizontalHeaderLabels(
            ["Enabled", "Id", "Format", "Audio Directory", "CSV Path"]
        )
        self._table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        self._table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )
        self._table.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeMode.ResizeToContents
        )
        self._table.horizontalHeader().setSectionResizeMode(
            3, QHeaderView.ResizeMode.Stretch
        )
        self._table.horizontalHeader().setSectionResizeMode(
            4, QHeaderView.ResizeMode.Stretch
        )
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        layout.addWidget(self._table)

        btn_row = QHBoxLayout()
        add_btn = QPushButton("Add…")
        add_btn.clicked.connect(self._add_folder)
        btn_row.addWidget(add_btn)
        remove_btn = QPushButton("Remove")
        remove_btn.clicked.connect(self._remove_selected)
        btn_row.addWidget(remove_btn)
        browse_csv_btn = QPushButton("Set CSV…")
        browse_csv_btn.clicked.connect(self._browse_csv_for_selected)
        btn_row.addWidget(browse_csv_btn)
        btn_row.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)
        ok_btn = QPushButton("OK")
        ok_btn.setObjectName("accentButton")
        ok_btn.clicked.connect(self.accept)
        btn_row.addWidget(ok_btn)
        layout.addLayout(btn_row)

        for spec in (sources or {}).values():
            self._add_row(spec)
        ## END for spec in sources....


    def _add_row(self, spec: SourceSpec) -> None:
        row = self._table.rowCount()
        self._table.insertRow(row)

        enabled_item = QTableWidgetItem()
        enabled_item.setFlags(
            Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
        )
        enabled_item.setCheckState(
            Qt.CheckState.Checked if spec.enabled else Qt.CheckState.Unchecked
        )
        self._table.setItem(row, 0, enabled_item)

        id_item = QTableWidgetItem(spec.id)
        self._table.setItem(row, 1, id_item)

        format_combo = QComboBox()
        for fid in list_canonical_format_ids():
            format_combo.addItem(fid, fid)
        ## END for fid....

        format_id = canonical_format_id(spec.format_id or "") or "ios_whisper_app"
        idx = format_combo.findData(format_id)
        if idx >= 0:
            format_combo.setCurrentIndex(idx)
        self._table.setCellWidget(row, 2, format_combo)

        self._table.setItem(row, 3, QTableWidgetItem(spec.audio_dir or ""))
        self._table.setItem(row, 4, QTableWidgetItem(spec.csv_path or ""))


    def _add_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "Select recordings folder", str(Path.home())
        )
        if not path:
            return
        detected = detect_format(Path(path))
        format_id = detected.id if detected is not None else "ios_whisper_app"
        desired = source_id_from_audio_dir(path)
        existing = {
            (self._table.item(r, 1).text().strip() if self._table.item(r, 1) else "")
            for r in range(self._table.rowCount())
        }
        sid = ensure_unique_source_id(desired, existing, audio_dir=path)
        self._add_row(
            SourceSpec(
                id=sid,
                audio_dir=path,
                format_id=format_id,
                enabled=True,
            )
        )


    def _remove_selected(self) -> None:
        row = self._table.currentRow()
        if row >= 0:
            self._table.removeRow(row)


    def _browse_csv_for_selected(self) -> None:
        row = self._table.currentRow()
        if row < 0:
            QMessageBox.information(self, "Set CSV", "Select a source row first.")
            return
        start = ""
        path_item = self._table.item(row, 4)
        if path_item and path_item.text().strip():
            start = path_item.text().strip()
        else:
            dir_item = self._table.item(row, 3)
            if dir_item and dir_item.text().strip():
                start = dir_item.text().strip()
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Filelist CSV Path",
            start,
            "CSV files (*.csv);;All files (*)",
        )
        if path:
            self._table.setItem(row, 4, QTableWidgetItem(path))


    def config_name(self) -> str:
        return self._name_edit.text().strip()


    def timezone(self) -> str:
        tz = self._tz_edit.text().strip()
        return tz if tz else "America/Los_Angeles"


    def sources(self) -> Dict[str, SourceSpec]:
        result: Dict[str, SourceSpec] = {}
        for row in range(self._table.rowCount()):
            enabled_item = self._table.item(row, 0)
            id_item = self._table.item(row, 1)
            dir_item = self._table.item(row, 3)
            csv_item = self._table.item(row, 4)
            combo = self._table.cellWidget(row, 2)
            format_id = ""
            if isinstance(combo, QComboBox):
                format_id = str(combo.currentData() or combo.currentText() or "")
            audio_dir = dir_item.text().strip() if dir_item is not None else ""
            csv_path = csv_item.text().strip() if csv_item is not None else ""
            desired = (id_item.text().strip() if id_item is not None else "") or (
                source_id_from_audio_dir(audio_dir) if audio_dir else f"source_{row}"
            )
            if not format_id:
                continue
            if not audio_dir and not csv_path:
                continue
            sid = ensure_unique_source_id(desired, result.keys(), audio_dir=audio_dir)
            result[sid] = SourceSpec(
                id=sid,
                audio_dir=audio_dir,
                format_id=canonical_format_id(format_id) or format_id,
                csv_path=csv_path,
                enabled=(
                    enabled_item is not None
                    and enabled_item.checkState() == Qt.CheckState.Checked
                ),
            )
        ## END for row....

        return result
