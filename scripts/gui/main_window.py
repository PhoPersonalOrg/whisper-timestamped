"""Main application window for the Audio Recording Manager GUI."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pandas as pd
from PyQt6.QtCore import QItemSelectionModel, Qt, QThread, QTimer
from PyQt6.QtGui import QAction, QFont, QKeySequence
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QStatusBar,
    QSystemTrayIcon,
    QTableView,
    QTextEdit,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QMessageBox,
    QCheckBox,
)

# Ensure repository root is on sys.path
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.gui.audio_player import AudioPlayer
from scripts.gui.waveform_cache import WaveformCache, WaveformPrefetchWorker
from scripts.gui.waveform_widget import WaveformWidget
from scripts.gui.autostart import is_start_with_windows, set_start_with_windows
from scripts.gui.calendar_view import (
    CalendarEntry,
    RecordingCalendarWidget,
    make_calendar_entry,
)
from scripts.gui.dialogs import (
    ScanConfigDialog,
    TranscribeConfigDialog,
)
from scripts.gui.settings_dialog import SettingsDialog, alt_held
from scripts.gui.sources_dialog import SourcesDialog
from scripts.gui.folder_watch import FolderWatchWorker, path_under_roots
from scripts.gui.discover_worker import DiscoverTranscriptsWorker
from scripts.gui.idle import (
    DEFAULT_IDLE_SECONDS,
    DEFAULT_LOW_PRIORITY,
    DEFAULT_RUN_WHEN,
    is_user_idle,
    last_input_idle_seconds,
    leftover_queued_for_requeue,
    should_start_auto,
)
from scripts.gui.preferences import (
    DEFAULT_EXIT_WHEN_FINISHED,
    DEFAULT_TRANSCRIBE_BACKEND,
    DEFAULT_TRANSCRIBE_MODE,
    DEFAULT_TRANSCRIBE_MODEL,
    load_prefs,
    save_prefs,
)
from scripts.gui.scan_worker import (
    DEFAULT_MAX_PARALLEL_SCANS,
    MergeFilelistsWorker,
    ScanWorker,
)
from scripts.gui.status_delegate import NameProgressDelegate
from scripts.gui.table_model import (
    COLUMN_HEADERS,
    DISPLAY_COLUMNS,
    RecordingFilterProxy,
    RecordingTableModel,
    dedupe_filelist_rows,
    order_df_indices_newest_first,
)
from whisper_timestamped.app_config import (
    CONFIG_FILE_FILTER,
    DEFAULT_TIMEZONE,
    SourceSpec,
    app_config_from_sources,
    collapse_duplicate_csv_sources,
    default_csv_path_for_source,
    ensure_unique_source_id,
    fill_missing_output_dirs,
    find_source_id_by_audio_dir,
    load_app_config,
    resolve_source_output_dir,
    save_app_config,
    sources_to_loaded_csv_entries,
    sources_to_watch_folders,
    upsert_source,
    validate_sources,
)
from scripts.gui.transcript_format import (
    TranscriptDoc,
    has_any_transcript,
    load_transcript,
    render_html,
    render_plain,
)
from scripts.gui.transcript_viewer import (
    CompareTranscriptsDialog,
    TranscriptViewerDialog,
)
from scripts.gui.resource_monitor import sample_resources
from scripts.gui.transcribe_worker import TranscribeWorker
from scripts.gui.tray import TrayController
from scripts.transcript_outputs import (
    VERSION_POLICY_SKIP_IF_EXISTS,
    base_name_from_row,
    collect_extant_status_cols,
    csv_derived_output_dir,
    find_matching_transcript,
    list_transcript_versions,
    transcript_status_columns,
)
from whisper_timestamped.path_keys import normalize_path_key
from whisper_timestamped.recording_formats.completeness import (
    output_dir_for_format,
    upsert_filelist_csv_row,
)
from whisper_timestamped.recording_formats.registry import get_format

def _format_time(seconds: float) -> str:
    """Format seconds as HH:MM:SS for the playback scrubber."""
    try:
        total = int(seconds)
    except (TypeError, ValueError, OverflowError):
        total = 0
    ## END try seconds....
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


_LOG_DOCK_MAX_HEIGHT = 180
_LOG_UNBOUNDED_HEIGHT = 16777215


class _LogWindow(QWidget):
    """Detached top-level window hosting the transcription log widget."""

    def __init__(self, on_close) -> None:
        super().__init__(None, Qt.WindowType.Window)
        self.setObjectName("transcriptionLogWindow")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._on_close = on_close


    def closeEvent(self, event) -> None:
        self._on_close()
        event.accept()


class MainWindow(QMainWindow):
    """Central window for the Audio Recording Manager."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Audio Recording Manager")
        self.setMinimumSize(1000, 600)
        self.resize(1400, 850)

        # -- State ---------------------------------------------------------------
        self._model = RecordingTableModel(self)
        self._proxy = RecordingFilterProxy(self)
        self._proxy.setSourceModel(self._model)
        self._player = AudioPlayer(self)
        self._waveform_cache = WaveformCache()
        self._prefetch_worker: Optional[WaveformPrefetchWorker] = None
        self._waveform_source: Optional[Path] = None
        self._player_position: float = 0.0
        self._active_scan_workers: Dict[str, ScanWorker] = {}
        self._active_scan_csv_keys: Dict[str, str] = {}
        self._scan_queue: List[str] = []
        self._scan_batch_total: int = 0
        self._scan_batch_done: int = 0
        self._scan_batch_errors: List[str] = []
        self._scan_batch_active: bool = False
        self._scan_closing: bool = False
        self._suppressed_scan_roots: List[Path] = []
        self._last_scanned_csv_name: str = ""
        self._merge_worker: Optional[MergeFilelistsWorker] = None
        self._merge_generation: int = 0
        self._merge_status: Dict[int, str] = {}
        self._transcribe_worker: Optional[TranscribeWorker] = None
        self._discover_worker: Optional[DiscoverTranscriptsWorker] = None
        self._discovery_dirty: bool = False
        # Multi-directory sources: source_id -> SourceSpec (includes csv_path)
        self._sources: Dict[str, SourceSpec] = {}
        self._config_path: Optional[Path] = None
        self._config_name: str = ""
        self._config_dirty: bool = False
        self._prefs = load_prefs()
        self._playing_row: int = -1
        self._current_preview_row_data: Optional[pd.Series] = None
        self._current_preview_doc: Optional[TranscriptDoc] = None
        self._transcribe_current_name: str = ""
        self._transcribe_current_progress: Optional[float] = None
        self._transcribe_batch_n: int = 0
        self._transcribe_current_i: int = 0
        self._force_quit: bool = False
        self._tray: Optional[TrayController] = None
        self._watch_worker: Optional[FolderWatchWorker] = None
        self._auto_queue: List[int] = []
        self._auto_queue_seen: Set[int] = set()
        self._transcribe_origin: str = ""
        self._idle_paused: bool = False
        self._syncing_selection: bool = False
        self._calendar_refresh_pending: bool = False
        self._log_window: Optional[_LogWindow] = None
        self._log_window_layout: Optional[QVBoxLayout] = None

        # -- Build UI ------------------------------------------------------------
        self._build_menu()
        self._build_toolbar()
        self._build_table()
        self._build_calendar_dock()
        self._build_preview_dock()
        self._build_playback_dock()
        self._build_log_dock()
        self._build_status_bar()
        self._connect_signals()
        self._restore_prefs()
        self._setup_tray()
        self._start_folder_watch()

        # Keep the now-relative "Ago" column fresh while the window stays open.
        self._ago_refresh_timer = QTimer(self)
        self._ago_refresh_timer.setInterval(60_000)
        self._ago_refresh_timer.timeout.connect(self._model.refresh_ago_column)
        self._ago_refresh_timer.start()

        self._idle_timer = QTimer(self)
        self._idle_timer.setInterval(5_000)
        self._idle_timer.timeout.connect(self._on_idle_tick)
        self._idle_timer.start()


    # ── Menu ─────────────────────────────────────────────────────────────────

    def _build_menu(self) -> None:
        menu = self.menuBar()

        file_menu = menu.addMenu("File")
        open_cfg = QAction("Open Config…", self)
        open_cfg.setShortcut(QKeySequence("Ctrl+O"))
        open_cfg.triggered.connect(self._on_open_config)
        file_menu.addAction(open_cfg)
        save_cfg = QAction("Save Config", self)
        save_cfg.setShortcut(QKeySequence("Ctrl+S"))
        save_cfg.triggered.connect(self._on_save_config)
        file_menu.addAction(save_cfg)
        save_cfg_as = QAction("Save Config As…", self)
        save_cfg_as.setShortcut(QKeySequence("Ctrl+Shift+S"))
        save_cfg_as.triggered.connect(self._on_save_config_as)
        file_menu.addAction(save_cfg_as)
        file_menu.addSeparator()
        edit_sources = QAction("Edit Sources…", self)
        edit_sources.triggered.connect(self._on_edit_sources)
        file_menu.addAction(edit_sources)
        self._scan_all_action = QAction("Scan All Sources", self)
        self._scan_all_action.setShortcut(QKeySequence("Ctrl+Shift+R"))
        self._scan_all_action.triggered.connect(self._on_scan_all_sources)
        file_menu.addAction(self._scan_all_action)

        settings_menu = menu.addMenu("Settings")
        settings_action = QAction("Settings…", self)
        settings_action.setShortcut(QKeySequence("Ctrl+,"))
        settings_action.triggered.connect(self._on_settings_clicked)
        settings_menu.addAction(settings_action)

    # ── Toolbar ──────────────────────────────────────────────────────────────

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("Main")
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        self.addToolBar(toolbar)

        # Scan button
        self._scan_btn = QPushButton("⟳ Scan Audio Dir")
        self._scan_btn.setObjectName("accentButton")
        self._scan_btn.clicked.connect(self._on_scan_clicked)
        toolbar.addWidget(self._scan_btn)

        self._scan_all_btn = QPushButton("⟳ Scan All")
        self._scan_all_btn.setToolTip("Scan every enabled source in the current config")
        self._scan_all_btn.clicked.connect(self._on_scan_all_sources)
        toolbar.addWidget(self._scan_all_btn)

        open_cfg_btn = QPushButton("📄 Open Config")
        open_cfg_btn.clicked.connect(self._on_open_config)
        toolbar.addWidget(open_cfg_btn)

        # Load CSV button
        load_btn = QPushButton("📂 Load CSV")
        load_btn.clicked.connect(self._on_load_csv_clicked)
        toolbar.addWidget(load_btn)

        settings_btn = QPushButton("⚙ Settings")
        settings_btn.clicked.connect(self._on_settings_clicked)
        toolbar.addWidget(settings_btn)

        toolbar.addSeparator()

        # Transcribe button
        self._transcribe_btn = QPushButton("🎙 Transcribe Selected")
        self._transcribe_btn.setToolTip(
            "Alt-click to choose backend/model for this run"
        )
        self._transcribe_btn.clicked.connect(self._on_transcribe_selected)
        toolbar.addWidget(self._transcribe_btn)

        self._transcribe_all_btn = QPushButton("⏩ Transcribe All Pending")
        self._transcribe_all_btn.setToolTip(
            "Alt-click to choose backend/model for this run"
        )
        self._transcribe_all_btn.clicked.connect(self._on_transcribe_all_pending)
        toolbar.addWidget(self._transcribe_all_btn)

        self._cancel_transcribe_btn = QPushButton("Cancel")
        self._cancel_transcribe_btn.setEnabled(False)
        self._cancel_transcribe_btn.clicked.connect(self._on_cancel_transcription)
        toolbar.addWidget(self._cancel_transcribe_btn)

        toolbar.addWidget(QLabel("  "))
        self._exit_when_finished_cb = QCheckBox("Exit when Finished")
        self._exit_when_finished_cb.setToolTip(
            "Quit after a manual Transcribe Selected / Transcribe All Pending "
            "batch completes. Does not affect tray auto-transcribe."
        )
        self._exit_when_finished_cb.toggled.connect(
            self._on_exit_when_finished_toggled
        )
        toolbar.addWidget(self._exit_when_finished_cb)

        toolbar.addSeparator()

        # Format filter
        toolbar.addWidget(QLabel("  Format: "))
        self._format_combo = QComboBox()
        self._format_combo.addItem("All", "")
        self._format_combo.setMinimumWidth(140)
        self._format_combo.currentIndexChanged.connect(self._on_format_filter_changed)
        toolbar.addWidget(self._format_combo)

        # Status filter
        toolbar.addWidget(QLabel("  Status: "))
        self._status_combo = QComboBox()
        self._status_combo.addItem("All", "")
        self._status_combo.addItem("✓ Transcribed", "transcribed")
        self._status_combo.addItem("⏳ Pending", "pending")
        self._status_combo.addItem("⋯ Queued", "queued")
        self._status_combo.addItem("▶ Transcribing", "transcribing")
        self._status_combo.addItem("✕ Duplicate", "duplicate")
        self._status_combo.currentIndexChanged.connect(self._on_status_filter_changed)
        toolbar.addWidget(self._status_combo)

        # Hide duplicates checkbox
        toolbar.addWidget(QLabel("  "))
        self._hide_dups_cb = QCheckBox("Hide Duplicates")
        self._hide_dups_cb.toggled.connect(self._on_hide_dups_toggled)
        toolbar.addWidget(self._hide_dups_cb)

        toolbar.addSeparator()

        # Search filter
        toolbar.addWidget(QLabel("  🔍 "))
        self._search_edit = QLineEdit()
        self._search_edit.setPlaceholderText("Filter by name, title, path…")
        self._search_edit.setMinimumWidth(200)
        self._search_edit.setClearButtonEnabled(True)
        self._search_edit.textChanged.connect(self._on_text_filter_changed)
        toolbar.addWidget(self._search_edit)


    # ── Table ────────────────────────────────────────────────────────────────

    def _build_table(self) -> None:
        self._table = QTableView()
        self._table.setModel(self._proxy)
        self._table.setAlternatingRowColors(True)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        # Keep Qt sorting off until after data load. Enabling it with a large
        # model makes QSortFilterProxyModel invoke Python lessThan on every
        # reset (~minutes for 50k rows). Default newest-first order is applied
        # in pandas via ``_sort_table_by_created_newest_first``.
        self._table.setSortingEnabled(False)
        self._table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._table.customContextMenuRequested.connect(self._on_table_context_menu)
        self._table.doubleClicked.connect(self._on_table_double_click)

        # Column widths
        header = self._table.horizontalHeader()
        if header is not None:
            header.setStretchLastSection(True)
            header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
            header.setDefaultSectionSize(120)
            # Status column narrow
            header.resizeSection(0, 36)
            header.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            header.customContextMenuRequested.connect(self._on_header_context_menu)

        try:
            name_col = DISPLAY_COLUMNS.index("name")
        except ValueError:
            name_col = 1
        self._table.setItemDelegateForColumn(name_col, NameProgressDelegate(self._table))
        self._table.clicked.connect(self._on_table_clicked)

        self.setCentralWidget(self._table)

        # Selection change listener for transcript preview
        sel_model = self._table.selectionModel()
        if sel_model is not None:
            sel_model.selectionChanged.connect(self._on_selection_changed)
            sel_model.currentChanged.connect(self._on_selection_changed)


    # ── Recordings Calendar Dock (Right Side, above preview) ─────────────────

    def _build_calendar_dock(self) -> None:
        dock = QDockWidget("Calendar", self)
        dock.setObjectName("recordingsCalendarDock")
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetClosable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
        )
        self._calendar = RecordingCalendarWidget()
        self._calendar.dot_clicked.connect(self._on_calendar_dot_clicked)
        dock.setWidget(self._calendar)
        dock.setMinimumWidth(320)
        dock.setMinimumHeight(160)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self._calendar_dock = dock


    # ── Transcript Preview Dock (Right Side) ─────────────────────────────────

    def _build_preview_dock(self) -> None:
        dock = QDockWidget("Transcript Preview", self)
        dock.setObjectName("transcriptPreviewDock")
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetClosable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
        )

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        # Header with filename and actions
        header_layout = QHBoxLayout()
        self._preview_title = QLabel("No recording selected")
        self._preview_title.setStyleSheet("font-weight: 600; font-size: 13px;")
        self._preview_title.setWordWrap(True)
        header_layout.addWidget(self._preview_title, stretch=1)

        self._copy_transcript_btn = QPushButton("📋 Copy")
        self._copy_transcript_btn.setToolTip("Copy transcript text to clipboard")
        self._copy_transcript_btn.setEnabled(False)
        self._copy_transcript_btn.clicked.connect(self._on_copy_preview_clicked)
        header_layout.addWidget(self._copy_transcript_btn)

        self._view_full_btn = QPushButton("🔍 Full View")
        self._view_full_btn.setToolTip("Open in full tabbed transcript viewer")
        self._view_full_btn.setEnabled(False)
        self._view_full_btn.clicked.connect(self._on_open_full_viewer_clicked)
        header_layout.addWidget(self._view_full_btn)

        layout.addLayout(header_layout)

        # Transcript viewer editor (rich formatted with timestamps)
        self._preview_text = QTextEdit()
        self._preview_text.setReadOnly(True)
        self._preview_text.setPlaceholderText("Select a recording from the table to view its transcript…")
        layout.addWidget(self._preview_text, stretch=1)

        dock.setWidget(container)
        dock.setMinimumWidth(320)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self.splitDockWidget(self._calendar_dock, dock, Qt.Orientation.Vertical)
        self.resizeDocks(
            [self._calendar_dock, dock],
            [240, 500],
            Qt.Orientation.Vertical,
        )
        self._preview_dock = dock


    # ── Playback Dock ────────────────────────────────────────────────────────

    def _build_playback_dock(self) -> None:
        dock = QDockWidget("Playback", self)
        dock.setObjectName("playbackDock")
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetClosable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
        )

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)

        self._waveform = WaveformWidget()
        self._waveform.seek_pressed.connect(self._on_seek_pressed)
        self._waveform.seek_requested.connect(self._on_waveform_seek)
        self._waveform.seek_released.connect(self._on_waveform_seek_released)
        layout.addWidget(self._waveform)

        # Transport controls row
        transport = QHBoxLayout()

        self._play_btn = QPushButton("▶")
        self._play_btn.setFixedWidth(40)
        self._play_btn.clicked.connect(self._on_play_pause)
        transport.addWidget(self._play_btn)

        self._stop_btn = QPushButton("■")
        self._stop_btn.setFixedWidth(40)
        self._stop_btn.clicked.connect(self._player.stop)
        transport.addWidget(self._stop_btn)

        self._position_label = QLabel("00:00")
        self._position_label.setFixedWidth(50)
        transport.addWidget(self._position_label)

        self._seek_slider = QSlider(Qt.Orientation.Horizontal)
        self._seek_slider.setRange(0, 0)
        self._seek_slider.sliderPressed.connect(self._on_seek_pressed)
        self._seek_slider.sliderMoved.connect(self._on_seek_slider_moved)
        self._seek_slider.sliderReleased.connect(self._on_seek_released)
        transport.addWidget(self._seek_slider, stretch=1)

        self._duration_label = QLabel("00:00")
        self._duration_label.setFixedWidth(50)
        transport.addWidget(self._duration_label)

        transport.addWidget(QLabel("🔊"))
        self._volume_slider = QSlider(Qt.Orientation.Horizontal)
        self._volume_slider.setRange(0, 100)
        self._volume_slider.setValue(100)
        self._volume_slider.setFixedWidth(80)
        self._volume_slider.valueChanged.connect(
            lambda v: self._player.set_volume(v / 100.0)
        )
        transport.addWidget(self._volume_slider)

        layout.addLayout(transport)

        # Now-playing label
        self._now_playing = QLabel("")
        self._now_playing.setObjectName("dimLabel")
        layout.addWidget(self._now_playing)

        dock.setWidget(container)
        self.setCorner(Qt.Corner.BottomLeftCorner, Qt.DockWidgetArea.BottomDockWidgetArea)
        self.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.BottomDockWidgetArea)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        dock.hide()  # Hidden unless a single recording is selected
        self._playback_dock = dock

        # Seek state
        self._is_seeking = False


    # ── Log Dock ─────────────────────────────────────────────────────────────

    def _build_log_dock(self) -> None:
        dock = QDockWidget("Transcription Log", self)
        dock.setObjectName("transcriptionLogDock")
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetClosable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
        )

        title_bar = QWidget(dock)
        title_bar.setObjectName("dockTitleBar")
        title_bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        title_layout = QHBoxLayout(title_bar)
        title_layout.setContentsMargins(8, 4, 6, 4)
        title_layout.setSpacing(4)
        title_label = QLabel("Transcription Log", title_bar)
        title_label.setObjectName("dockTitleLabel")
        title_layout.addWidget(title_label)
        title_layout.addStretch(1)

        self._log_popout_btn = QToolButton(title_bar)
        self._log_popout_btn.setObjectName("dockTitleBtn")
        self._log_popout_btn.setText("↗")
        self._log_popout_btn.setToolTip("Pop out to separate window")
        self._log_popout_btn.clicked.connect(self._pop_out_log_window)
        title_layout.addWidget(self._log_popout_btn)

        self._log_close_btn = QToolButton(title_bar)
        self._log_close_btn.setObjectName("dockTitleBtn")
        self._log_close_btn.setText("×")
        self._log_close_btn.setToolTip("Hide transcription log")
        self._log_close_btn.clicked.connect(dock.hide)
        title_layout.addWidget(self._log_close_btn)
        dock.setTitleBarWidget(title_bar)

        self._log_text = QPlainTextEdit()
        self._log_text.setReadOnly(True)
        self._log_text.setMaximumHeight(_LOG_DOCK_MAX_HEIGHT)
        dock.setWidget(self._log_text)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        self.splitDockWidget(self._playback_dock, dock, Qt.Orientation.Vertical)
        dock.hide()  # Hidden by default, shown during transcription
        self._log_dock = dock


    def _pop_out_log_window(self) -> None:
        """Detach the transcription log into a separate top-level window."""
        if self._log_window is None:
            def _on_closed() -> None:
                running = self._transcribe_worker is not None and self._transcribe_worker.isRunning()
                self._dock_log_window(show_dock=running)

            win = _LogWindow(_on_closed)
            win.setWindowTitle("Transcription Log")
            win.setWindowIcon(self.windowIcon())
            win.resize(900, 420)
            layout = QVBoxLayout(win)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)

            header = QWidget(win)
            header.setObjectName("dockTitleBar")
            header.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
            header_layout = QHBoxLayout(header)
            header_layout.setContentsMargins(8, 4, 6, 4)
            header_layout.addStretch(1)
            dock_btn = QToolButton(header)
            dock_btn.setObjectName("dockTitleBtn")
            dock_btn.setText("↙ Dock")
            dock_btn.setToolTip("Dock back into main window")
            dock_btn.clicked.connect(lambda: self._dock_log_window(show_dock=True))
            header_layout.addWidget(dock_btn)
            layout.addWidget(header)

            self._log_window = win
            self._log_window_layout = layout
        ## END if _log_window is None....

        if self._log_dock.widget() is self._log_text:
            self._log_dock.setWidget(None)
            self._log_text.setParent(self._log_window)
            self._log_text.setMaximumHeight(_LOG_UNBOUNDED_HEIGHT)
            assert self._log_window_layout is not None
            self._log_window_layout.addWidget(self._log_text, stretch=1)
            self._log_text.show()
        ## END if log still docked....

        self._log_dock.hide()
        self._log_window.show()
        self._log_window.raise_()
        self._log_window.activateWindow()


    def _dock_log_window(self, show_dock: bool = True) -> None:
        """Return the transcription log widget from the detached window to its dock."""
        if self._log_window is None:
            if show_dock:
                self._log_dock.show()
            return
        ## END if no log window....

        if self._log_dock.widget() is not self._log_text:
            if self._log_window_layout is not None:
                self._log_window_layout.removeWidget(self._log_text)
            self._log_text.setMaximumHeight(_LOG_DOCK_MAX_HEIGHT)
            self._log_dock.setWidget(self._log_text)
            self._log_text.show()
        ## END if log is detached....

        if self._log_window.isVisible():
            self._log_window.hide()
        if show_dock and not self._force_quit:
            self._log_dock.show()


    # ── Status Bar ───────────────────────────────────────────────────────────

    def _build_status_bar(self) -> None:
        status_bar = QStatusBar()
        self.setStatusBar(status_bar)
        self._status_label = QLabel()
        status_bar.addPermanentWidget(self._status_label)
        self._resource_label = QLabel()
        self._resource_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        status_bar.addPermanentWidget(self._resource_label)
        self._resource_timer = QTimer(self)
        self._resource_timer.setInterval(1000)
        self._resource_timer.timeout.connect(self._refresh_resource_label)


    # ── Signal Connections ───────────────────────────────────────────────────

    def _connect_signals(self) -> None:
        self._model.data_changed_signal.connect(self._update_status_bar)
        self._model.data_changed_signal.connect(self._refresh_calendar)
        self._proxy.layoutChanged.connect(self._refresh_calendar)
        self._proxy.modelReset.connect(self._refresh_calendar)
        self._proxy.modelReset.connect(self._on_selection_changed)
        self._proxy.rowsInserted.connect(self._refresh_calendar)
        self._proxy.rowsRemoved.connect(self._refresh_calendar)
        self._proxy.rowsRemoved.connect(self._on_selection_changed)
        self._player.position_changed.connect(self._on_position_changed)
        self._player.duration_changed.connect(self._on_duration_changed)
        self._player.state_changed.connect(self._on_player_state_changed)
        self._player.converting.connect(self._on_player_converting)
        self._player.error.connect(self._on_player_error)


    # ── Preferences ──────────────────────────────────────────────────────────

    def _restore_prefs(self) -> None:
        """Apply persisted paths: reload last filelists into the table."""
        sources = self._prefs.get("sources") or {}
        self._sources = (
            collapse_duplicate_csv_sources(dict(sources))
            if isinstance(sources, dict)
            else {}
        )
        fill_missing_output_dirs(
            self._sources,
            prefs_output_dir=self._prefs.get("transcribe_output_dir") or None,
        )
        self._prefs["sources"] = dict(self._sources)
        last = str(self._prefs.get("config_last_path") or "").strip()
        self._config_path = Path(last) if last else None
        self._config_name = str(self._prefs.get("config_name") or "").strip()
        self._config_dirty = False
        self._apply_hidden_columns()
        self._sync_exit_when_finished_checkbox()
        self._update_window_title()
        if any(s.csv_path and Path(s.csv_path).is_file() for s in self._sources.values()):
            # Defer CSV merge/sort until the event loop so the window can show
            # immediately instead of blocking MainWindow construction.
            names = ", ".join(
                Path(s.csv_path).name
                for s in self._sources.values()
                if s.csv_path and Path(s.csv_path).is_file()
            )
            self._status_label.setText(f"Loading {names}…")
            QTimer.singleShot(0, self._reload_restored_filelists)
        else:
            self._status_label.setText(
                "Ready — Open Config, Scan Audio Dir, or Load CSV to get started"
            )

    def _sync_exit_when_finished_checkbox(self) -> None:
        enabled = bool(
            self._prefs.get("exit_when_finished", DEFAULT_EXIT_WHEN_FINISHED)
        )
        self._exit_when_finished_cb.blockSignals(True)
        self._exit_when_finished_cb.setChecked(enabled)
        self._exit_when_finished_cb.blockSignals(False)

    def _on_exit_when_finished_toggled(self, enabled: bool) -> None:
        self._prefs["exit_when_finished"] = bool(enabled)
        self._save_prefs()


    def _save_prefs(self) -> None:
        """Persist current path/filelist preferences."""
        self._sources = collapse_duplicate_csv_sources(self._sources)
        self._prefs["sources"] = dict(self._sources)
        self._prefs["config_last_path"] = (
            str(self._config_path) if self._config_path else ""
        )
        self._prefs["config_name"] = self._config_name
        # Legacy mirror for older code paths / migration
        self._prefs["loaded_csvs"] = {
            spec.format_id: Path(spec.csv_path)
            for spec in self._sources.values()
            if spec.format_id and spec.csv_path
        }
        self._prefs["hidden_columns"] = self._hidden_column_names()
        save_prefs(self._prefs)

    def _mark_config_dirty(self) -> None:
        self._config_dirty = True
        self._update_window_title()

    def _update_window_title(self) -> None:
        base = "Audio Recording Manager"
        label = self._config_name
        if not label and self._config_path is not None:
            label = self._config_path.name
        if label:
            dirty = " *" if self._config_dirty else ""
            self.setWindowTitle(f"{base} — {label}{dirty}")
        else:
            self.setWindowTitle(base)


    # ── Tray / folder watch ──────────────────────────────────────────────────

    def _setup_tray(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            self._tray = None
            return
        from scripts.gui.style import app_icon

        self._tray = TrayController(
            app_icon(),
            self,
            on_open=self.show_from_tray,
            on_quit=self._quit_from_tray,
            on_settings=self._on_settings_clicked,
            on_auto_transcribe_toggled=self._on_auto_transcribe_toggled,
            on_start_with_windows_toggled=self._on_start_with_windows_toggled,
            auto_transcribe=bool(self._prefs.get("watch_enabled", True)),
            start_with_windows=is_start_with_windows(),
            show_autostart=sys.platform == "win32",
        )
        self._update_tray_tooltip()

    def show_from_tray(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _quit_from_tray(self) -> None:
        self._force_quit = True
        self.close()
        app = QApplication.instance()
        if app is not None:
            app.quit()
        ## END if app is not None....

    def _on_auto_transcribe_toggled(self, enabled: bool) -> None:
        self._prefs["watch_enabled"] = bool(enabled)
        self._save_prefs()
        if enabled:
            self._drain_auto_queue()
        ## END if enabled....

        self._update_tray_tooltip()

    def _on_start_with_windows_toggled(self, enabled: bool) -> None:
        ok = set_start_with_windows(bool(enabled))
        if not ok and enabled:
            QMessageBox.warning(
                self,
                "Start with Windows",
                "Could not create a Startup shortcut.",
            )
            if self._tray is not None:
                self._tray.set_start_with_windows(False)
            ## END if self._tray....

        ## END if not ok....

    def _on_settings_clicked(self) -> None:
        folders: List[Dict[str, Any]] = []
        for spec in self._prefs.get("watch_folders") or []:
            item = dict(spec)
            if not str(item.get("default_output_dir") or "").strip():
                sid = find_source_id_by_audio_dir(
                    self._sources, item.get("path") or ""
                )
                if sid and (self._sources[sid].default_output_dir or "").strip():
                    item["default_output_dir"] = self._sources[sid].default_output_dir
                ## END if matching source has an output dir....

            ## END if watch folder output dir is empty....

            folders.append(item)
        ## END for spec in watch_folders....

        dlg = SettingsDialog(
            folders,
            auto_transcribe=bool(self._prefs.get("watch_enabled", True)),
            start_with_windows=is_start_with_windows(),
            show_autostart=sys.platform == "win32",
            scan_timezone=str(
                self._prefs.get("scan_timezone") or "America/Los_Angeles"
            ),
            transcribe_backend=str(
                self._prefs.get("transcribe_backend") or DEFAULT_TRANSCRIBE_BACKEND
            ),
            transcribe_model=str(
                self._prefs.get("transcribe_model") or DEFAULT_TRANSCRIBE_MODEL
            ),
            transcribe_crisper_mode=str(
                self._prefs.get("transcribe_crisper_mode") or DEFAULT_TRANSCRIBE_MODE
            ),
            transcribe_output_dir=str(
                self._prefs.get("transcribe_output_dir") or ""
            ),
            run_when=str(self._prefs.get("watch_run_when") or DEFAULT_RUN_WHEN),
            idle_seconds=int(
                self._prefs.get("watch_idle_seconds") or DEFAULT_IDLE_SECONDS
            ),
            low_priority=bool(
                self._prefs.get("watch_low_priority", DEFAULT_LOW_PRIORITY)
            ),
            exit_when_finished=bool(
                self._prefs.get("exit_when_finished", DEFAULT_EXIT_WHEN_FINISHED)
            ),
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        saved_folders = dlg.folders()
        self._prefs["watch_folders"] = saved_folders
        sources_changed = False
        for item in saved_folders:
            sid = find_source_id_by_audio_dir(self._sources, item.get("path") or "")
            if not sid or sid not in self._sources:
                continue
            src = self._sources[sid]
            new_out = str(item.get("default_output_dir") or "").strip()
            if (src.default_output_dir or "").strip() != new_out:
                src.default_output_dir = new_out
                sources_changed = True
            ## END if output dir changed....

        ## END for item in saved_folders....

        if sources_changed:
            self._mark_config_dirty()
        ## END if sources_changed....

        self._prefs["watch_enabled"] = dlg.auto_transcribe()
        self._prefs["watch_run_when"] = dlg.run_when()
        self._prefs["watch_idle_seconds"] = dlg.idle_seconds()
        self._prefs["watch_low_priority"] = dlg.low_priority()
        self._prefs["scan_timezone"] = dlg.scan_timezone()
        self._prefs["transcribe_backend"] = dlg.transcribe_backend()
        self._prefs["transcribe_model"] = dlg.transcribe_model()
        self._prefs["transcribe_crisper_mode"] = dlg.transcribe_crisper_mode()
        self._prefs["transcribe_output_dir"] = dlg.transcribe_output_dir()
        self._prefs["exit_when_finished"] = dlg.exit_when_finished()
        self._save_prefs()
        self._sync_exit_when_finished_checkbox()
        if sys.platform == "win32":
            ok = set_start_with_windows(dlg.start_with_windows())
            if not ok and dlg.start_with_windows():
                QMessageBox.warning(
                    self,
                    "Start with Windows",
                    "Could not create a Startup shortcut.",
                )
            ## END if not ok....

        ## END if win32....

        if self._tray is not None:
            self._tray.set_auto_transcribe(bool(self._prefs["watch_enabled"]))
            self._tray.set_start_with_windows(is_start_with_windows())
        ## END if self._tray....

        self._start_folder_watch()
        self._update_tray_tooltip()
        if self._prefs.get("watch_enabled", True):
            self._drain_auto_queue()
        ## END if watch_enabled....

    def _start_folder_watch(self) -> None:
        folders = self._prefs.get("watch_folders") or []
        if self._watch_worker is not None and self._watch_worker.isRunning():
            self._watch_worker.set_folders(folders)
            return
        self._watch_worker = FolderWatchWorker(folders, parent=self)
        self._watch_worker.file_ready.connect(self._on_watch_file_ready)
        self._watch_worker.status_message.connect(self._on_watch_status)
        self._watch_worker.error.connect(self._on_watch_error)
        self._watch_worker.start()

    def _on_watch_status(self, message: str) -> None:
        scanning = self._scan_batch_active or bool(self._active_scan_workers)
        transcribing = (
            self._transcribe_worker is not None and self._transcribe_worker.isRunning()
        )
        if not scanning and not transcribing:
            self._status_label.setText(message)
        ## END if status label is free....

        self._update_tray_tooltip(watch_status=message)

    def _on_watch_error(self, message: str) -> None:
        self._status_label.setText(f"Watch error: {message}")
        self._update_tray_tooltip()

    def _watch_spec_for(self, format_id: str, path: Path) -> Optional[Dict[str, Any]]:
        for spec in self._prefs.get("watch_folders") or []:
            if str(spec.get("format_id") or "") != format_id:
                continue
            root = Path(str(spec.get("path") or ""))
            try:
                path.resolve().relative_to(root.resolve())
                return spec
            except ValueError:
                continue
            ## END try relative_to....

        ## END for spec in watch_folders....

        return None

    def _watch_root_for(self, format_id: str, path: Path) -> Path:
        spec = self._watch_spec_for(format_id, path)
        if spec is not None:
            return Path(str(spec.get("path") or ""))
        return path.parent

    def _upsert_watched_recording(self, format_id: str, path: Path) -> Optional[int]:
        try:
            fmt = get_format(format_id)
        except KeyError:
            return None
        tz = self._prefs.get("scan_timezone") or "America/Los_Angeles"
        try:
            row = fmt.build_filelist_row(path, tz_name=tz)
        except OSError:
            return None
        watch_root = self._watch_root_for(format_id, path)
        watch_spec = self._watch_spec_for(format_id, path)
        source_id = find_source_id_by_audio_dir(self._sources, watch_root)
        if source_id is None:
            # Prefer a source whose audio_dir contains this file.
            for sid, spec in self._sources.items():
                if not spec.enabled or not spec.audio_dir:
                    continue
                if str(spec.format_id) != format_id:
                    continue
                try:
                    path.resolve().relative_to(Path(spec.audio_dir).resolve())
                    source_id = sid
                    break
                except (ValueError, OSError):
                    continue
            ## END for sid, spec....

        ## END if source_id is None....

        if source_id is not None and self._sources[source_id].csv_path:
            csv_path = Path(self._sources[source_id].csv_path)
        else:
            csv_path = fmt.resolve_watch_filelist_csv(watch_root)
            upsert_source(
                self._sources,
                audio_dir=watch_root,
                format_id=format_id,
                csv_path=csv_path,
                timezone=tz,
                source_id=source_id,
                default_output_dir=str(
                    (watch_spec or {}).get("default_output_dir") or ""
                ),
            )
            self._mark_config_dirty()
            self._save_prefs()
        ## END if source has csv....

        upsert_filelist_csv_row(csv_path, row, fmt.extra_filelist_columns)
        row["format_id"] = format_id
        row["source_csv"] = str(csv_path)
        return self._model.upsert_row(row)

    def _on_watch_file_ready(self, format_id: str, path_str: str) -> None:
        path = Path(path_str)
        if path_under_roots(path, self._suppressed_scan_roots):
            return
        df_index = self._upsert_watched_recording(format_id, path)
        if df_index is None:
            return
        self._enqueue_waveform_path(path)
        self._enqueue_auto_transcribe(df_index)

    def _current_run_params_preview(self) -> dict:
        """Params used for same-version detection (matches process_recordings identity)."""
        backend = str(self._prefs.get("transcribe_backend") or DEFAULT_TRANSCRIBE_BACKEND)
        model_name = str(self._prefs.get("transcribe_model") or DEFAULT_TRANSCRIBE_MODEL)
        mode = str(self._prefs.get("transcribe_crisper_mode") or DEFAULT_TRANSCRIBE_MODE)
        cohere_mode = mode if mode in ("verbatim", "clean") else "verbatim"
        return {
            "backend": backend,
            "model_name": model_name,
            "crisper_mode": mode,
            "crisper_runtime": "auto",
            "cohere_transcript_mode": cohere_mode,
            "language": "en",
            "vad": "silero",
            "remove_empty_words": True,
            # device is part of identity but unknown until load; omit so hash matches
            # stored runs that used whatever device was available — prefer matching
            # on the stable knobs users change in the GUI.
            "hotwords": None,
            "initial_prompt": None,
        }


    def _enqueue_auto_transcribe(self, df_index: int) -> None:
        if not self._prefs.get("watch_enabled", True):
            return
        df = self._model.get_dataframe()
        if df_index not in df.index:
            return
        row = df.loc[df_index]
        status = str(row.get("status") or "")
        if status == "duplicate":
            return
        job = self._model.job_state(df_index)
        if job and job.get("phase") in ("queued", "transcribing", "cancelling"):
            return
        output_dir = self._output_dir_for_row(row)
        base_name = base_name_from_row(row)
        if not base_name:
            return

        # Skip auto-queue when the current prefs already have a matching version.
        if find_matching_transcript(
            output_dir, base_name, self._current_run_params_preview()
        ):
            return
        if df_index in self._auto_queue_seen:
            return
        self._auto_queue.append(int(df_index))
        self._auto_queue_seen.add(int(df_index))
        self._drain_auto_queue()

    def _prefs_output_dir(self) -> Optional[Path]:
        """Settings 'Default output dir' when set; else None."""
        saved = str(self._prefs.get("transcribe_output_dir", "") or "").strip()
        return Path(saved) if saved else None

    def _source_for_row(self, row: pd.Series) -> Optional[SourceSpec]:
        """Best-effort SourceSpec lookup for a table row."""
        sid = str(row.get("source_id") or "").strip()
        if sid and sid in self._sources:
            return self._sources[sid]
        source_csv = str(row.get("source_csv") or "").strip()
        if source_csv:
            for spec in self._sources.values():
                if (spec.csv_path or "").strip() and Path(spec.csv_path) == Path(
                    source_csv
                ):
                    return spec
                ## END if csv matches....
            ## END for spec....
        ## END if source_csv....

        full_path = str(row.get("full_path") or "").strip()
        format_id = str(row.get("format_id") or "").strip()
        if full_path:
            watch_root = self._watch_root_for(format_id, Path(full_path))
            found = find_source_id_by_audio_dir(self._sources, watch_root)
            if found and found in self._sources:
                return self._sources[found]
        return None

    def _default_output_dir_for_selection(self, selected_df: pd.DataFrame) -> Path:
        """
        Resolve transcription output dir for a manual/auto batch.

        Precedence: source default_output_dir, watch-folder output dir,
        Settings fallback, CSV/format.
        """
        if not selected_df.empty:
            return self._output_dir_for_row(selected_df.iloc[0])
        prefs = self._prefs_output_dir()
        if prefs is not None:
            return prefs
        return Path("transcriptions")

    def _output_dir_for_row(self, row: pd.Series) -> Path:
        spec = self._source_for_row(row)
        if spec is not None:
            resolved = resolve_source_output_dir(spec)
            if resolved is not None:
                return resolved
        format_id = str(row.get("format_id") or "")
        full_path = Path(str(row.get("full_path") or ""))
        watch = self._watch_spec_for(format_id, full_path) if str(full_path) else None
        if watch is not None:
            raw = str(watch.get("default_output_dir") or "").strip()
            if raw:
                resolved = resolve_source_output_dir(
                    SourceSpec(
                        id="watch",
                        audio_dir=str(watch.get("path") or ""),
                        format_id=format_id,
                        default_output_dir=raw,
                    )
                )
                if resolved is not None:
                    return resolved
                ## END if resolved is not None....

            ## END if raw....

        ## END if watch is not None....

        prefs = self._prefs_output_dir()
        if prefs is not None:
            return prefs
        try:
            fmt = get_format(format_id)
        except KeyError:
            return Path("transcriptions")
        return output_dir_for_format(fmt, self._watch_root_for(format_id, full_path))

    def _drain_auto_queue(self) -> None:
        if not self._prefs.get("watch_enabled", True):
            return
        worker_running = (
            self._transcribe_worker is not None
            and self._transcribe_worker.isRunning()
        )
        if worker_running:
            return
        if not self._auto_queue:
            return
        if not should_start_auto(
            watch_enabled=True,
            worker_running=False,
            run_when=self._watch_run_when(),
            idle_seconds=self._watch_idle_seconds(),
            idle_for=last_input_idle_seconds(),
        ):
            self._update_tray_tooltip()
            scanning = self._scan_batch_active or bool(self._active_scan_workers)
            transcribing = (
                self._transcribe_worker is not None
                and self._transcribe_worker.isRunning()
            )
            if not scanning and not transcribing:
                n = len(self._auto_queue)
                self._status_label.setText(
                    f"Auto-transcribe waiting until idle ({n} queued)…"
                )
            ## END if status label is free....

            return
        ## END if not should_start_auto....
        df = self._model.get_dataframe()
        pending: List[int] = []
        for df_index in self._auto_queue:
            if df_index in df.index:
                pending.append(df_index)
            ## END if df_index in df.index....

        ## END for df_index in self._auto_queue....

        self._auto_queue = []
        if not pending:
            return
        first_row = df.loc[pending[0]]
        first_out = self._output_dir_for_row(first_row)
        same: List[int] = []
        rest: List[int] = []
        for df_index in pending:
            if self._output_dir_for_row(df.loc[df_index]) == first_out:
                same.append(df_index)
            else:
                rest.append(df_index)
            ## END if same output dir....

        ## END for df_index in pending....

        self._auto_queue = rest
        self._start_transcription(
            same, prompt=False, origin="auto", output_dir=first_out
        )

    def _watch_run_when(self) -> str:
        return str(self._prefs.get("watch_run_when") or DEFAULT_RUN_WHEN)

    def _watch_idle_seconds(self) -> int:
        return int(self._prefs.get("watch_idle_seconds") or DEFAULT_IDLE_SECONDS)

    def _watch_low_priority(self) -> bool:
        return bool(self._prefs.get("watch_low_priority", DEFAULT_LOW_PRIORITY))

    def _is_waiting_for_idle(self) -> bool:
        if not self._prefs.get("watch_enabled", True):
            return False
        if not self._auto_queue:
            return False
        worker_running = (
            self._transcribe_worker is not None
            and self._transcribe_worker.isRunning()
        )
        if worker_running:
            return False
        return not is_user_idle(
            run_when=self._watch_run_when(),
            idle_seconds=self._watch_idle_seconds(),
            idle_for=last_input_idle_seconds(),
        )

    def _on_idle_tick(self) -> None:
        worker_running = (
            self._transcribe_worker is not None
            and self._transcribe_worker.isRunning()
        )
        if (
            worker_running
            and self._transcribe_origin == "auto"
            and not self._idle_paused
            and not is_user_idle(
                run_when=self._watch_run_when(),
                idle_seconds=self._watch_idle_seconds(),
                idle_for=last_input_idle_seconds(),
            )
        ):
            self._idle_paused = True
            if self._transcribe_worker is not None:
                self._transcribe_worker.request_pause()
            self._status_label.setText(
                "Idle interrupted — finishing current file, then waiting…"
            )
            self._update_tray_tooltip()
            return
        ## END if auto worker should pause....

        self._drain_auto_queue()
        self._update_tray_tooltip()

    def _requeue_leftover_auto_jobs(self) -> None:
        leftover = leftover_queued_for_requeue(
            origin=self._transcribe_origin,
            paused=self._idle_paused,
            queued_indices=self._model.queued_df_indices(),
        )
        for df_index in leftover:
            if df_index not in self._auto_queue:
                self._auto_queue.append(df_index)
            self._auto_queue_seen.add(df_index)
        ## END for df_index in leftover....

        self._idle_paused = False

    def _update_tray_tooltip(self, watch_status: Optional[str] = None) -> None:
        if self._tray is None:
            return
        folders = self._prefs.get("watch_folders") or []
        enabled_n = sum(1 for spec in folders if spec.get("enabled", True))
        auto = "on" if self._prefs.get("watch_enabled", True) else "paused"
        if self._transcribe_worker is not None and self._transcribe_worker.isRunning():
            n = self._transcribe_batch_n
            i = self._transcribe_current_i
            name = self._transcribe_current_name
            progress = self._transcribe_current_progress
            if name:
                if isinstance(progress, float):
                    text = (
                        f"Transcribing {i}/{n} — {name} "
                        f"{int(round(progress * 100))}%"
                    )
                else:
                    text = f"Transcribing {i}/{n} — {name}"
            else:
                text = f"Transcribing {i}/{n}"
            ## END if name....

        elif self._is_waiting_for_idle():
            n_queued = len(self._auto_queue)
            text = f"waiting for idle · {n_queued} queued"
        elif watch_status:
            text = f"{watch_status} · auto-transcribe {auto}"
        else:
            text = f"Watching {enabled_n} folder(s) · auto-transcribe {auto}"
        ## END if transcribing....

        self._tray.set_tooltip(f"Audio Recording Manager — {text}")


    # ── Toolbar Actions ──────────────────────────────────────────────────────

    def _scans_busy(self) -> bool:
        return bool(self._active_scan_workers or self._scan_queue)


    def _scan_max_workers(self) -> int:
        raw = self._prefs.get("scan_max_workers", DEFAULT_MAX_PARALLEL_SCANS)
        try:
            count = int(raw)
        except (TypeError, ValueError):
            count = DEFAULT_MAX_PARALLEL_SCANS
        return max(1, min(8, count))


    def _set_scan_controls_enabled(self, enabled: bool) -> None:
        self._scan_btn.setEnabled(enabled)
        self._scan_all_btn.setEnabled(enabled)
        self._scan_all_action.setEnabled(enabled)


    def _assign_source_csv_path(self, spec: SourceSpec) -> Path:
        tz = spec.resolved_timezone(self._prefs.get("scan_timezone") or DEFAULT_TIMEZONE)
        csv_path = Path(spec.csv_path) if spec.csv_path else default_csv_path_for_source(spec, default_tz=tz)
        spec.csv_path = str(csv_path)
        return csv_path


    def _sync_scan_suppression(self) -> None:
        """Drop watcher events for directories that are currently being scanned."""
        roots: List[Path] = []
        for sid in self._active_scan_workers:
            spec = self._sources.get(sid)
            if spec is not None and (spec.audio_dir or "").strip():
                roots.append(Path(spec.audio_dir))
            ## END if spec has audio_dir....
        ## END for sid in self._active_scan_workers....

        self._suppressed_scan_roots = roots
        if self._watch_worker is not None:
            self._watch_worker.set_suppressed_roots(roots)


    def _release_scan_worker(self, source_id: str) -> None:
        self._active_scan_workers.pop(source_id, None)
        self._active_scan_csv_keys.pop(source_id, None)
        self._sync_scan_suppression()


    def _on_scan_clicked(self) -> None:
        if self._scans_busy():
            QMessageBox.information(self, "Scan", "A scan is already in progress.")
            return
        dlg = ScanConfigDialog(
            self,
            initial_audio_dir=self._prefs.get("scan_audio_dir", ""),
            initial_format_id=self._prefs.get("scan_format_id", ""),
            initial_timezone=self._prefs.get("scan_timezone") or None,
            initial_csv_path=self._prefs.get("scan_csv_path", ""),
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        audio_dir = dlg.audio_dir()
        fmt = dlg.selected_format()
        tz = dlg.timezone()
        csv_path = dlg.csv_path()

        if not audio_dir.is_dir():
            QMessageBox.warning(
                self, "Invalid Directory",
                f"The selected directory does not exist:\n{audio_dir}",
            )
            return

        if fmt is None:
            QMessageBox.warning(self, "No Format", "Could not determine format.")
            return

        self._prefs["scan_audio_dir"] = str(audio_dir)
        self._prefs["scan_format_id"] = dlg.format_id()
        self._prefs["scan_timezone"] = tz
        self._prefs["scan_csv_path"] = str(csv_path)
        spec = upsert_source(
            self._sources,
            audio_dir=audio_dir,
            format_id=fmt.id,
            timezone=tz,
            csv_path=csv_path,
        )
        # Avoid colliding filelist paths when two sources share a format.
        collision = any(
            sid != spec.id and s.csv_path == str(csv_path)
            for sid, s in self._sources.items()
        )
        if collision or not spec.csv_path:
            csv_path = default_csv_path_for_source(spec, default_tz=tz)
            spec.csv_path = str(csv_path)
        self._mark_config_dirty()
        self._save_prefs()
        self._begin_scan_batch([spec.id])


    def _begin_scan_batch(self, source_ids: List[str]) -> None:
        self._stop_transcript_discovery()
        self._scan_batch_active = True
        self._scan_batch_total = len(source_ids)
        self._scan_batch_done = 0
        self._scan_batch_errors = []
        self._last_scanned_csv_name = ""
        self._scan_queue = list(source_ids)
        self._set_scan_controls_enabled(False)
        self._status_label.setText(f"Scanning 0/{len(source_ids)} (0 active)…")
        self._drain_scan_queue()


    def _start_scan_worker(self, spec: SourceSpec) -> Optional[str]:
        """Start one directory scan. Return an error message, or None if started."""
        try:
            fmt = get_format(spec.format_id)
        except KeyError:
            return f"Unknown format: {spec.format_id}"
        audio_dir = Path(spec.audio_dir)
        tz = spec.resolved_timezone(
            self._prefs.get("scan_timezone") or DEFAULT_TIMEZONE
        )
        csv_path = self._assign_source_csv_path(spec)
        worker = ScanWorker(
            audio_dir,
            fmt,
            tz,
            csv_path,
            parent=self,
            source_id=spec.id,
        )
        self._active_scan_workers[spec.id] = worker
        self._active_scan_csv_keys[spec.id] = normalize_path_key(csv_path)
        worker.progress.connect(self._on_scan_progress)
        worker.scan_finished.connect(self._on_scan_finished)
        worker.scan_error.connect(self._on_scan_error)
        worker.scan_cancelled.connect(self._on_scan_cancelled)
        worker.finished.connect(worker.deleteLater)
        worker.start()
        self._sync_scan_suppression()
        return None


    def _on_scan_progress(self, msg: str) -> None:
        if not (self._scan_batch_active or self._active_scan_workers):
            return
        active = len(self._active_scan_workers)
        self._status_label.setText(
            f"Scanning {self._scan_batch_done}/{self._scan_batch_total} ({active} active): {msg}"
        )


    def _on_scan_finished(self, source_id: str, format_id: str, csv_path: object) -> None:
        csv_path = Path(str(csv_path))
        if source_id in self._sources:
            self._sources[source_id].csv_path = str(csv_path)
            self._sources[source_id].format_id = format_id
        else:
            upsert_source(
                self._sources,
                audio_dir="",
                format_id=format_id,
                csv_path=csv_path,
                source_id=source_id,
            )
        self._prefs["scan_csv_path"] = str(csv_path)
        self._last_scanned_csv_name = csv_path.name
        self._mark_config_dirty()
        self._note_scan_done(source_id)


    def _on_scan_error(self, source_id: str, msg: str) -> None:
        label = f"{source_id}: {msg}" if source_id else msg
        self._scan_batch_errors.append(label)
        self._note_scan_done(source_id)


    def _on_scan_cancelled(self, source_id: str) -> None:
        self._note_scan_done(source_id)


    def _note_scan_done(self, source_id: str) -> None:
        self._release_scan_worker(source_id)
        self._scan_batch_done += 1
        if self._scan_closing:
            if not self._active_scan_workers and not self._scan_queue:
                self._scan_batch_active = False
                self._set_scan_controls_enabled(True)
            return
        self._drain_scan_queue()


    def _drain_scan_queue(self) -> None:
        if self._scan_closing:
            return
        max_workers = self._scan_max_workers()
        deferred: List[str] = []
        while self._scan_queue and len(self._active_scan_workers) < max_workers:
            sid = self._scan_queue.pop(0)
            spec = self._sources.get(sid)
            if spec is None or not spec.enabled or not (spec.audio_dir or "").strip():
                self._scan_batch_done += 1
                continue
            csv_key = normalize_path_key(self._assign_source_csv_path(spec))
            if csv_key and csv_key in self._active_scan_csv_keys.values():
                deferred.append(sid)
                continue
            err = self._start_scan_worker(spec)
            if err:
                self._scan_batch_done += 1
                self._scan_batch_errors.append(f"{spec.id}: {err}")
            ## END if err....
        ## END while self._scan_queue....

        if deferred:
            self._scan_queue = deferred + self._scan_queue
        if not self._active_scan_workers and not self._scan_queue:
            self._finish_scan_batch()


    def _finish_scan_batch(self) -> None:
        if not self._scan_batch_active or self._scan_closing:
            return
        errors = list(self._scan_batch_errors)
        total = self._scan_batch_total
        csv_name = self._last_scanned_csv_name
        self._scan_batch_active = False
        self._scan_queue = []
        self._set_scan_controls_enabled(True)
        self._sync_scan_suppression()
        self._save_prefs()
        if total <= 1 and errors:
            status = f"Scan error: {errors[0]}"
            QMessageBox.critical(self, "Scan Error", errors[0])
        elif total <= 1:
            status = (
                f"Scan complete — loaded {csv_name}" if csv_name else "Scan complete"
            )
        elif errors:
            status = f"Scan All complete — {len(errors)} error(s)"
            preview = "\n".join(errors[:12])
            if len(errors) > 12:
                preview += "\n…"
            QMessageBox.warning(self, "Scan All", preview)
        else:
            status = "Scan All complete"
        self._status_label.setText(status)
        self._reload_merged_data(status_text=status)


    def _on_load_csv_clicked(self) -> None:
        start_dir = self._prefs.get("browse_load_csv_dir", "") or ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Filelist CSV",
            start_dir,
            "CSV files (*.csv);;All files (*)",
        )
        if not path:
            return

        csv_path = Path(path)
        format_id = self._infer_format_id(csv_path)

        # Reuse source that already points at this CSV, else new id from stem.
        existing_id = None
        for sid, spec in self._sources.items():
            if spec.csv_path and Path(spec.csv_path) == csv_path:
                existing_id = sid
                break
        ## END for....

        sid = existing_id or ensure_unique_source_id(
            csv_path.stem, self._sources.keys()
        )
        upsert_source(
            self._sources,
            audio_dir=self._sources[sid].audio_dir if existing_id else "",
            format_id=format_id,
            csv_path=csv_path,
            source_id=sid,
        )

        self._prefs["browse_load_csv_dir"] = str(csv_path.parent)
        self._mark_config_dirty()
        self._save_prefs()
        self._reload_merged_data(
            status_text=f"Loaded {csv_path.name} as {format_id}"
        )


    def _infer_format_id(self, csv_path: Path) -> str:
        """Best-effort format_id inference from CSV path/content."""
        name = csv_path.name.lower()
        if "voicememos" in name or "voice_memos" in name:
            return "voice_memos"
        if "jpr" in name or "just_press" in name:
            return "just_press_record"
        if "rec_continuous_video_recorder" in name:
            return "rec_continuous_video_recorder"
        if "rec_continuous" in name:
            return "rec_continuous"
        if "pholog_raw_audio" in name or "pholog_raw" in name:
            return "pholog_raw_audio"
        if "debut" in name:
            return "debut"
        # Default to ios_whisper_app for WhisperApp CSVs
        return "ios_whisper_app"


    # ── Config / sources ─────────────────────────────────────────────────────

    def _apply_loaded_config(
        self,
        config_path: Optional[Path],
        sources: Dict[str, SourceSpec],
        *,
        name: str = "",
        timezone: str = DEFAULT_TIMEZONE,
        sync_watch: bool = True,
    ) -> None:
        """Replace the active source set and refresh the table."""
        self._sources = dict(sources)
        filled = fill_missing_output_dirs(
            self._sources,
            prefs_output_dir=self._prefs.get("transcribe_output_dir") or None,
        )
        if filled:
            self._config_dirty = True
        self._config_path = config_path
        self._config_name = name or (
            config_path.stem if config_path is not None else ""
        )
        if timezone:
            self._prefs["scan_timezone"] = timezone
        warnings = validate_sources(self._sources)
        if sync_watch:
            self._prefs["watch_folders"] = sources_to_watch_folders(self._sources)
            self._restart_folder_watch()
        if not filled:
            self._config_dirty = False
        self._save_prefs()
        self._update_window_title()
        n_csv = sum(
            1
            for s in self._sources.values()
            if s.csv_path and Path(s.csv_path).is_file()
        )
        msg = f"Loaded config with {len(self._sources)} source(s), {n_csv} CSV(s)"
        if filled:
            msg += f", inferred {filled} output dir(s)"
        if warnings:
            msg += f" — {len(warnings)} warning(s)"
            QMessageBox.warning(
                self,
                "Config warnings",
                "\n".join(warnings[:12])
                + ("\n…" if len(warnings) > 12 else ""),
            )
        self._reload_merged_data(status_text=msg)


    def _on_open_config(self) -> None:
        start = (
            self._prefs.get("browse_config_dir")
            or (str(self._config_path.parent) if self._config_path else "")
            or str(Path.home())
        )
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Config",
            start,
            CONFIG_FILE_FILTER,
        )
        if not path:
            return
        config_path = Path(path)
        try:
            cfg = load_app_config(config_path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Open Config", str(exc))
            return
        self._prefs["browse_config_dir"] = str(config_path.parent)
        self._apply_loaded_config(
            config_path,
            cfg.sources,
            name=cfg.name,
            timezone=cfg.timezone,
            sync_watch=True,
        )
        missing = [
            s.id
            for s in cfg.enabled_sources()
            if s.audio_dir and not (s.csv_path and Path(s.csv_path).is_file())
        ]
        if missing:
            reply = QMessageBox.question(
                self,
                "Scan sources?",
                (
                    f"{len(missing)} enabled source(s) have no filelist CSV yet.\n"
                    "Scan All now?"
                ),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self._on_scan_all_sources()


    def _current_app_config(self):
        return app_config_from_sources(
            self._sources,
            name=self._config_name,
            timezone=self._prefs.get("scan_timezone") or DEFAULT_TIMEZONE,
        )


    def _on_save_config(self) -> None:
        if self._config_path is None:
            self._on_save_config_as()
            return
        try:
            save_app_config(self._config_path, self._current_app_config())
        except OSError as exc:
            QMessageBox.critical(self, "Save Config", str(exc))
            return
        self._config_dirty = False
        self._save_prefs()
        self._update_window_title()
        self._status_label.setText(f"Saved {self._config_path.name}")


    def _on_save_config_as(self) -> None:
        start = (
            str(self._config_path)
            if self._config_path is not None
            else (
                self._prefs.get("browse_config_dir")
                or str(Path.home() / "sources.arm.config")
            )
        )
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Config As",
            start,
            CONFIG_FILE_FILTER,
        )
        if not path:
            return
        config_path = Path(path)
        if config_path.suffix.lower() not in (".config", ".json"):
            config_path = config_path.with_suffix(".arm.config")
        elif not str(config_path).lower().endswith(".arm.config") and config_path.suffix.lower() == ".config":
            # keep .config as-is
            pass
        try:
            save_app_config(config_path, self._current_app_config())
        except OSError as exc:
            QMessageBox.critical(self, "Save Config", str(exc))
            return
        self._config_path = config_path
        if not self._config_name:
            self._config_name = config_path.stem
        self._prefs["browse_config_dir"] = str(config_path.parent)
        self._config_dirty = False
        self._save_prefs()
        self._update_window_title()
        self._status_label.setText(f"Saved {config_path.name}")


    def _on_edit_sources(self) -> None:
        dlg = SourcesDialog(
            self._sources,
            config_name=self._config_name,
            timezone=self._prefs.get("scan_timezone") or DEFAULT_TIMEZONE,
            prefs_output_dir=str(self._prefs.get("transcribe_output_dir") or ""),
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self._sources = dlg.sources()
        fill_missing_output_dirs(
            self._sources,
            prefs_output_dir=self._prefs.get("transcribe_output_dir") or None,
        )
        self._config_name = dlg.config_name()
        self._prefs["scan_timezone"] = dlg.timezone()
        self._prefs["watch_folders"] = sources_to_watch_folders(self._sources)
        self._restart_folder_watch()
        self._mark_config_dirty()
        self._save_prefs()
        self._reload_merged_data(
            status_text=f"Updated {len(self._sources)} source(s)"
        )


    def _on_scan_all_sources(self) -> None:
        if self._scans_busy():
            QMessageBox.information(
                self, "Scan All", "A scan is already in progress."
            )
            return
        queue = [
            sid
            for sid, spec in self._sources.items()
            if spec.enabled and (spec.audio_dir or "").strip()
        ]
        if not queue:
            QMessageBox.information(
                self,
                "Scan All",
                "No enabled sources with an audio directory.\n"
                "Use File → Edit Sources… or Scan Audio Dir first.",
            )
            return
        self._begin_scan_batch(queue)


    def _restart_folder_watch(self) -> None:
        """Apply updated watch_folders to the running watcher (or start it)."""
        if self._prefs.get("watch_enabled", True):
            self._start_folder_watch()
        elif self._watch_worker is not None and self._watch_worker.isRunning():
            self._watch_worker.set_folders([])
        ## END if watch_enabled....


    def _reload_restored_filelists(self) -> None:
        """Finish deferred startup restore of the last filelist CSVs."""
        names = ", ".join(
            Path(s.csv_path).name
            for s in self._sources.values()
            if s.csv_path and Path(s.csv_path).is_file()
        )
        status = f"Restored {names}" if names else ""
        self._reload_merged_data(status_text=status)


    def _reload_merged_data(self, *, status_text: str = "") -> None:
        """Re-merge loaded CSVs off the GUI thread, then refresh the table."""
        # Disable Qt sorting around model reset — proxy re-sort on 50k+ rows
        # freezes the UI for minutes via Python lessThan callbacks.
        self._table.setSortingEnabled(False)
        entries = list(sources_to_loaded_csv_entries(self._sources, enabled_only=True))
        self._merge_generation += 1
        generation = self._merge_generation
        self._merge_status[generation] = status_text
        worker = MergeFilelistsWorker(entries, parent=self)
        self._merge_worker = worker
        worker.merged.connect(
            lambda df, g=generation: self._apply_merged_dataframe(g, df)
        )
        worker.error.connect(lambda msg, g=generation: self._on_merge_error(g, msg))
        worker.finished.connect(worker.deleteLater)
        worker.start()


    def _apply_merged_dataframe(self, generation: int, df: object) -> None:
        if generation != self._merge_generation:
            self._merge_status.pop(generation, None)
            return
        status_text = self._merge_status.pop(generation, "")
        frame = df if isinstance(df, pd.DataFrame) else pd.DataFrame()
        self._table.setSortingEnabled(False)
        self._model.set_dataframe(frame)
        self._sort_table_by_created_newest_first()

        current_format = self._format_combo.currentData()
        self._format_combo.blockSignals(True)
        self._format_combo.clear()
        self._format_combo.addItem("All", "")
        for fid in self._model.format_ids():
            self._format_combo.addItem(fid, fid)
        ## END for fid in self._model.format_ids()...
        idx = self._format_combo.findData(current_format)
        if idx >= 0:
            self._format_combo.setCurrentIndex(idx)
        self._format_combo.blockSignals(False)

        self._auto_size_columns()
        QTimer.singleShot(0, self._auto_size_columns)
        QTimer.singleShot(0, self._start_transcript_discovery)
        QTimer.singleShot(0, self._start_waveform_prefetch)
        if status_text:
            self._status_label.setText(status_text)


    def _on_merge_error(self, generation: int, msg: str) -> None:
        if generation != self._merge_generation:
            self._merge_status.pop(generation, None)
            return
        self._merge_status.pop(generation, None)
        self._status_label.setText(msg)


    def _discovery_jobs_from_model(self) -> List[dict]:
        """Snapshot table rows for background transcript discovery."""
        df = self._model.get_dataframe()
        if df.empty:
            return []
        cols = [
            "name",
            "full_path",
            "format_id",
            "source_csv",
            "source_id",
        ] + transcript_status_columns()
        jobs: List[dict] = []
        for idx, row in df.iterrows():
            job: dict = {"df_index": int(idx)}
            for col in cols:
                val = row.get(col, "") if col in df.columns else ""
                if pd.isna(val):
                    job[col] = ""
                else:
                    job[col] = str(val)
                ## END if pd.isna(val)....
            ## END for col in cols....

            try:
                job["source_output_dir"] = str(self._output_dir_for_row(row))
            except Exception:
                job["source_output_dir"] = ""
            jobs.append(job)
        ## END for idx, row in df.iterrows()....

        return jobs


    def _stop_transcript_discovery(self) -> None:
        worker = self._discover_worker
        if worker is None:
            return
        for signal, slot in (
            (worker.row_updated, self._on_transcript_discovered),
            (worker.progress, self._on_discovery_progress),
            (worker.finished, self._on_discovery_finished),
            (worker.error, self._on_discovery_error),
        ):
            try:
                signal.disconnect(slot)
            except TypeError:
                pass
            ## END try disconnect....
        ## END for signal, slot....

        worker.request_cancel()
        if worker.isRunning():
            worker.wait(1500)
        ## END if worker.isRunning()....

        self._discover_worker = None


    def _start_transcript_discovery(self) -> None:
        """Probe output folders for existing transcripts after a table load."""
        self._stop_transcript_discovery()
        if self._scan_batch_active or self._active_scan_workers or self._scan_queue:
            return
        if self._transcribe_worker is not None and self._transcribe_worker.isRunning():
            return

        jobs = self._discovery_jobs_from_model()
        if not jobs:
            return

        self._discovery_dirty = False
        saved_out = self._prefs.get("transcribe_output_dir", "") or ""
        prefs_dir = Path(saved_out) if saved_out else None
        self._discover_worker = DiscoverTranscriptsWorker(
            jobs=jobs,
            prefs_output_dir=prefs_dir,
            parent=self,
        )
        self._discover_worker.row_updated.connect(self._on_transcript_discovered)
        self._discover_worker.progress.connect(self._on_discovery_progress)
        self._discover_worker.finished.connect(self._on_discovery_finished)
        self._discover_worker.error.connect(self._on_discovery_error)
        self._discover_worker.start()


    def _on_discovery_progress(self, msg: str) -> None:
        if self._scan_batch_active or self._active_scan_workers:
            return
        if self._transcribe_worker is not None and self._transcribe_worker.isRunning():
            return
        self._status_label.setText(msg)


    def _on_transcript_discovered(self, df_index: int, transcript_cols: dict) -> None:
        if self._model.update_row(df_index, transcript_cols):
            self._discovery_dirty = True
        ## END if row columns changed....

        selection = self._table.selectionModel()
        if selection is not None and selection.hasSelection():
            proxy_index = selection.currentIndex()
            if proxy_index.isValid():
                source_index = self._proxy.mapToSource(proxy_index)
                if source_index.isValid() and source_index.row() == df_index:
                    row_data = self._model.get_row_data(source_index.row())
                    if row_data is not None:
                        self._update_transcript_preview(row_data)
                    ## END if row_data is not None....
                ## END if source_index matches discovered row....
            ## END if proxy_index.isValid()....
        ## END if selection hasSelection....


    def _on_discovery_finished(self, found: int) -> None:
        if self._discovery_dirty:
            self._save_all_loaded_csvs()
        ## END if discovery dirty....

        self._update_status_bar()
        self._auto_size_columns()
        if found:
            counts = self._model.status_counts()
            self._status_label.setText(
                f"Found {found} existing transcript(s)  │  "
                f"✓ {counts.get('transcribed', 0)} transcribed"
            )
        ## END if found....


    def _on_discovery_error(self, msg: str) -> None:
        self._status_label.setText(msg)


    def _sort_table_by_created_newest_first(self) -> None:
        """Default table order: newest recording dates first, empty dates last.

        Uses an in-DataFrame pandas reorder instead of QSortFilterProxyModel's
        Python ``lessThan`` (hundreds of thousands of binding calls on large
        filelists freeze startup for minutes).
        """
        self._table.setSortingEnabled(False)
        self._model.sort_by_created_newest_first()


    def _auto_size_columns(self) -> None:
        """Auto-size table columns to fit both header names and cell contents."""
        header = self._table.horizontalHeader()
        if header is not None:
            # Cap rows inspected; full-table ResizeToContents is unusable at 50k+.
            header.setResizeContentsPrecision(64)
        ## END if header....

        self._table.resizeColumnsToContents()
        if header is not None:
            if header.sectionSize(0) < 36:
                header.resizeSection(0, 36)
            for col in range(1, self._model.columnCount()):
                new_width = max(header.sectionSize(col) + 20, 60)
                header.resizeSection(col, new_width)
            ## END for col in range(1, self._model.columnCount())...

        self._apply_hidden_columns()


    def _hidden_column_names(self) -> List[str]:
        """Return currently hidden display-column ids."""
        hidden: List[str] = []
        for col, name in enumerate(DISPLAY_COLUMNS):
            if self._table.isColumnHidden(col):
                hidden.append(name)
            ## END if hidden....

        ## END for col, name in enumerate....

        return hidden


    def _apply_hidden_columns(self) -> None:
        """Hide columns listed in prefs; Name and Status stay visible."""
        hidden = {
            str(name)
            for name in (self._prefs.get("hidden_columns") or [])
            if name
        }
        for col, name in enumerate(DISPLAY_COLUMNS):
            if name in ("status", "name"):
                self._table.setColumnHidden(col, False)
                continue
            self._table.setColumnHidden(col, name in hidden)
        ## END for col, name in enumerate....


    def _set_column_visible(self, col_name: str, visible: bool) -> None:
        if col_name in ("status", "name"):
            return
        try:
            col = DISPLAY_COLUMNS.index(col_name)
        except ValueError:
            return
        self._table.setColumnHidden(col, not visible)
        self._prefs["hidden_columns"] = self._hidden_column_names()
        self._save_prefs()


    def _on_header_context_menu(self, pos) -> None:
        """Right-click column headers to show/hide optional columns."""
        header = self._table.horizontalHeader()
        if header is None:
            return
        menu = QMenu(self)
        for col, name in enumerate(DISPLAY_COLUMNS):
            label = COLUMN_HEADERS.get(name, name)
            if not label:
                continue
            action = menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(not self._table.isColumnHidden(col))
            if name in ("status", "name"):
                action.setEnabled(False)
            else:
                action.triggered.connect(
                    lambda checked, n=name: self._set_column_visible(n, checked)
                )
            ## END if always-visible....

        ## END for col, name in enumerate....

        menu.exec(header.mapToGlobal(pos))


    # -- Transcription ---------------------------------------------------------

    def _get_selected_source_rows(self) -> List[int]:
        """Get source model row indices for the current table selection."""
        sel_model = self._table.selectionModel()
        if sel_model is None:
            return []
        rows = set()
        for idx in sel_model.selectedRows():
            source_idx = self._proxy.mapToSource(idx)
            rows.add(source_idx.row())
        ## END for idx in selectedRows...
        return sorted(rows)


    def _visual_rows_to_df_indices(self, visual_rows: List[int]) -> List[int]:
        indices: List[int] = []
        for visual_row in visual_rows:
            df_index = self._model.df_index_for_row(visual_row)
            if df_index is not None:
                indices.append(int(df_index))
            ## END if df_index is not None....

        ## END for visual_row in visual_rows....

        return indices


    def _on_transcribe_selected(self) -> None:
        source_rows = self._get_selected_source_rows()
        if not source_rows:
            QMessageBox.information(
                self, "No Selection",
                "Select one or more recordings to transcribe.",
            )
            return
        self._start_transcription(
            self._visual_rows_to_df_indices(source_rows),
            prompt=alt_held(),
            origin="manual",
        )


    def _on_transcribe_all_pending(self) -> None:
        df = self._model.get_dataframe()
        if df.empty:
            QMessageBox.information(self, "No Data", "Load recordings first.")
            return

        # Find pending rows (not transcribed, not duplicate)
        pending_mask = df["status"] == "pending"
        pending_rows = [int(i) for i in df.index[pending_mask]]
        if not pending_rows:
            QMessageBox.information(
                self, "Nothing Pending",
                "All recordings are already transcribed or marked as duplicates.",
            )
            return

        reply = QMessageBox.question(
            self, "Transcribe All Pending",
            f"Transcribe {len(pending_rows)} pending recording(s)?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._start_transcription(
            pending_rows, prompt=alt_held(), origin="manual"
        )


    def _start_transcription(
        self,
        source_rows: List[int],
        *,
        prompt: bool = False,
        origin: str = "manual",
        output_dir: Optional[Path] = None,
    ) -> None:
        """Launch the TranscribeWorker for the given DataFrame indices."""
        if origin not in ("auto", "manual"):
            origin = "manual"
        ## END if origin not auto or manual....

        if self._transcribe_worker is not None and self._transcribe_worker.isRunning():
            if origin != "auto":
                QMessageBox.warning(
                    self, "Already Running",
                    "A transcription is already in progress.",
                )
            ## END if origin is not auto....

            return

        if not source_rows:
            return

        self._stop_transcript_discovery()

        df = self._model.get_dataframe()
        # Queue newest recordings first (selection/pending lists are often
        # ascending by source index, which is oldest-first).
        source_rows = order_df_indices_newest_first(df, source_rows)
        selected_df = df.loc[source_rows].copy()

        # Prefs (Settings → Default output dir) win over CSV/format H: defaults.
        default_out = self._default_output_dir_for_selection(selected_df)

        version_policy = VERSION_POLICY_SKIP_IF_EXISTS
        promote_hash = None

        if prompt:
            preview_out = Path(output_dir) if output_dir is not None else default_out
            first_base = base_name_from_row(selected_df.iloc[0])
            existing = (
                list_transcript_versions(preview_out, first_base) if first_base else []
            )
            matching = (
                find_matching_transcript(
                    preview_out, first_base, self._current_run_params_preview()
                )
                if first_base
                else None
            )
            dlg = TranscribeConfigDialog(
                str(preview_out),
                parent=self,
                initial_backend=str(
                    self._prefs.get("transcribe_backend") or DEFAULT_TRANSCRIBE_BACKEND
                ),
                initial_model=str(
                    self._prefs.get("transcribe_model") or DEFAULT_TRANSCRIBE_MODEL
                ),
                initial_crisper_mode=str(
                    self._prefs.get("transcribe_crisper_mode")
                    or DEFAULT_TRANSCRIBE_MODE
                ),
                existing_versions=existing,
                matching_version=matching,
            )
            if dlg.exec() != QDialog.DialogCode.Accepted:
                self._start_transcript_discovery()
                return
            output_dir = dlg.output_dir()
            backend = dlg.backend()
            model_name = dlg.model_name()
            crisper_mode = dlg.crisper_mode()
            version_policy = dlg.version_policy()
            promote_hash = dlg.promote_hash()
            self._prefs["transcribe_output_dir"] = str(output_dir)
            self._prefs["transcribe_backend"] = backend
            self._prefs["transcribe_model"] = model_name
            self._prefs["transcribe_crisper_mode"] = crisper_mode
            self._save_prefs()
        else:
            output_dir = Path(output_dir) if output_dir is not None else default_out
            backend = str(
                self._prefs.get("transcribe_backend") or DEFAULT_TRANSCRIBE_BACKEND
            )
            model_name = str(
                self._prefs.get("transcribe_model") or DEFAULT_TRANSCRIBE_MODEL
            )
            crisper_mode = str(
                self._prefs.get("transcribe_crisper_mode") or DEFAULT_TRANSCRIBE_MODE
            )
        ## END if prompt....

        self._transcribe_origin = origin
        low_priority = origin == "auto" and self._watch_low_priority()

        output_dir.mkdir(parents=True, exist_ok=True)

        # Show log (docked or detached)
        if self._log_window is not None and self._log_dock.widget() is not self._log_text:
            self._log_window.show()
            self._log_window.raise_()
        else:
            self._log_dock.show()
        self._log_text.clear()
        self._log_text.appendPlainText(
            f"Starting {origin} transcription of {len(selected_df)} file(s)…\n"
            f"Version policy: {version_policy}\n"
        )

        self._transcribe_worker = TranscribeWorker(
            rows_df=selected_df,
            output_dir=output_dir,
            backend=backend,
            model_name=model_name,
            crisper_mode=crisper_mode,
            low_priority=low_priority,
            version_policy=version_policy,
            promote_hash=promote_hash,
            parent=self,
        )
        self._transcribe_worker.output_line.connect(self._on_transcribe_output)
        self._transcribe_worker.file_started.connect(self._on_file_transcribe_started)
        self._transcribe_worker.file_progress.connect(self._on_file_transcribe_progress)
        self._transcribe_worker.file_completed.connect(self._on_file_transcribed)
        self._transcribe_worker.file_skipped.connect(self._on_file_transcribe_skipped)
        self._transcribe_worker.file_failed.connect(self._on_file_transcribe_failed)
        self._transcribe_worker.all_done.connect(self._on_transcription_done)
        self._transcribe_worker.error.connect(self._on_transcription_error)

        self._transcribe_batch_n = len(source_rows)
        self._transcribe_current_i = 0
        self._transcribe_current_name = ""
        self._transcribe_current_progress = None
        self._model.set_job_states(source_rows, "queued")
        self._idle_paused = False
        self._transcribe_worker.start()
        if low_priority:
            self._transcribe_worker.setPriority(QThread.Priority.LowestPriority)
        ## END if low_priority....

        self._transcribe_btn.setEnabled(False)
        self._transcribe_all_btn.setEnabled(False)
        self._cancel_transcribe_btn.setEnabled(True)
        self._status_label.setText(f"Transcribing 0/{self._transcribe_batch_n}…")
        self._start_resource_monitor()
        self._update_tray_tooltip()


    def _refresh_transcribe_status_bar(self) -> None:
        n = self._transcribe_batch_n
        i = self._transcribe_current_i
        name = self._transcribe_current_name
        progress = self._transcribe_current_progress
        if name:
            if isinstance(progress, float):
                self._status_label.setText(
                    f"Transcribing {i}/{n} — {name} {int(round(progress * 100))}%"
                )
            else:
                self._status_label.setText(f"Transcribing {i}/{n} — {name}")
        else:
            self._status_label.setText(f"Transcribing {i}/{n}…")
        self._update_tray_tooltip()


    def _on_file_transcribe_started(self, df_index: int, name: str, i: int, n: int) -> None:
        self._transcribe_current_i = i
        self._transcribe_batch_n = n
        self._transcribe_current_name = name
        self._transcribe_current_progress = None
        job = self._model.job_state(df_index)
        phase = "cancelling" if job and job.get("phase") == "cancelling" else "transcribing"
        self._model.set_job_state(
            df_index, phase, progress=None, position=i, total=n
        )
        self._refresh_transcribe_status_bar()


    def _on_file_transcribe_progress(self, df_index: int, fraction: float) -> None:
        self._transcribe_current_progress = fraction
        job = self._model.job_state(df_index)
        phase = "cancelling" if job and job.get("phase") == "cancelling" else "transcribing"
        self._model.set_job_state(df_index, phase, progress=fraction)
        self._refresh_transcribe_status_bar()


    def _on_file_transcribe_skipped(self, df_index: int, reason: str) -> None:
        had_job = self._model.job_state(df_index) is not None
        self._model.clear_job_state(df_index)
        if had_job:
            self._log_text.appendPlainText(f"Skipped ({reason})")


    def _on_file_transcribe_failed(self, df_index: int, message: str) -> None:
        self._model.set_job_state(df_index, "failed", message=message)
        self._log_text.appendPlainText(f"✗ Failed row {df_index}: {message}")


    def _cancel_remaining_transcription(self) -> None:
        """Finish the current file, skip the rest of the queue."""
        if self._transcribe_worker is None or not self._transcribe_worker.isRunning():
            return
        self._idle_paused = False
        current = self._model.transcribing_df_index()
        for df_index in self._model.queued_df_indices():
            self._model.clear_job_state(df_index)
        ## END for df_index in queued....

        if current is not None:
            self._model.set_job_state(current, "cancelling")
        self._transcribe_worker.request_cancel()
        self._cancel_transcribe_btn.setEnabled(False)
        self._status_label.setText("Cancelling… finishing current file")


    def _remove_queued_rows(self, df_indices: List[int]) -> None:
        if self._transcribe_worker is None or not self._transcribe_worker.isRunning():
            return
        removed = 0
        for df_index in df_indices:
            job = self._model.job_state(df_index)
            if job is None:
                continue
            if job.get("phase") == "queued":
                self._transcribe_worker.skip_row(df_index)
                self._model.clear_job_state(df_index)
                removed += 1
            elif job.get("phase") in ("transcribing", "cancelling"):
                self._cancel_remaining_transcription()
                return
            ## END if job phase....

        ## END for df_index in df_indices....

        if removed:
            self._log_text.appendPlainText(
                f"Removed {removed} recording(s) from the transcription queue"
            )


    def _on_cancel_transcription(self) -> None:
        """Soft-stop the transcription queue after the current file finishes."""
        self._cancel_remaining_transcription()


    def _on_transcribe_output(self, line: str) -> None:
        self._log_text.appendPlainText(line)
        # Auto-scroll
        sb = self._log_text.verticalScrollBar()
        if sb is not None:
            sb.setValue(sb.maximum())


    def _on_file_transcribed(self, df_index: int, transcript_cols: dict) -> None:
        self._model.update_row(df_index, transcript_cols)
        # Also update the backing CSV
        self._save_affected_csv(df_index)
        # Refresh preview if this row is currently selected
        selection = self._table.selectionModel()
        if selection is not None and selection.hasSelection():
            proxy_index = selection.currentIndex()
            if proxy_index.isValid():
                source_index = self._proxy.mapToSource(proxy_index)
                selected_df_index = self._model.df_index_for_row(source_index.row())
                if source_index.isValid() and selected_df_index == df_index:
                    row_data = self._model.get_row_data(source_index.row())
                    if row_data is not None:
                        self._update_transcript_preview(row_data)
                    ## END if row_data is not None....
                ## END if source_index matches transcribed row....
            ## END if proxy_index.isValid()....
        ## END if selection hasSelection....



    def _on_transcription_done(self, completed: int, failed: int, cancelled: int = 0) -> None:
        self._transcribe_btn.setEnabled(True)
        self._transcribe_all_btn.setEnabled(True)
        self._cancel_transcribe_btn.setEnabled(False)
        self._stop_resource_monitor()
        self._requeue_leftover_auto_jobs()
        self._model.clear_all_job_state()
        self._transcribe_current_name = ""
        self._transcribe_current_progress = None
        parts = [f"{completed} succeeded"]
        if failed:
            parts.append(f"{failed} failed")
        if cancelled:
            parts.append(f"{cancelled} cancelled")
        summary = ", ".join(parts)
        self._status_label.setText(f"Transcription complete: {summary}")
        self._log_text.appendPlainText(f"\n✓ Done — {summary}")
        self._auto_size_columns()
        origin = self._transcribe_origin
        self._transcribe_origin = ""
        self._update_tray_tooltip()
        should_exit = (
            origin == "manual"
            and bool(self._prefs.get("exit_when_finished", DEFAULT_EXIT_WHEN_FINISHED))
        )
        if should_exit:
            self._log_text.appendPlainText("Exit when Finished — quitting…")
            QTimer.singleShot(400, self._quit_from_tray)
            return
        ## END if should_exit....

        QTimer.singleShot(0, self._drain_auto_queue)
        self._start_waveform_prefetch()


    def _on_transcription_error(self, msg: str) -> None:
        self._transcribe_btn.setEnabled(True)
        self._transcribe_all_btn.setEnabled(True)
        self._cancel_transcribe_btn.setEnabled(False)
        self._stop_resource_monitor()
        self._requeue_leftover_auto_jobs()
        self._model.clear_all_job_state()
        self._status_label.setText(f"Transcription error: {msg}")
        self._log_text.appendPlainText(f"\n✗ Error: {msg}")
        origin = self._transcribe_origin
        self._transcribe_origin = ""
        self._update_tray_tooltip()
        if origin != "auto":
            QMessageBox.critical(self, "Transcription Error", msg)
        ## END if origin != auto....

        QTimer.singleShot(0, self._drain_auto_queue)
        self._start_waveform_prefetch()


    def _save_affected_csv(self, df_index: int) -> None:
        """Persist changes to the source CSV for a given row."""
        df = self._model.get_dataframe()
        if df_index not in df.index:
            return
        source_csv = df.at[df_index, "source_csv"] if "source_csv" in df.columns else None
        if pd.isna(source_csv) or not str(source_csv).strip():
            return

        csv_path = Path(str(source_csv).strip())
        self._write_source_csv(df, csv_path)


    def _write_source_csv(self, df: pd.DataFrame, csv_path: Path) -> None:
        """Write rows belonging to *csv_path* back to that filelist."""
        if "source_csv" not in df.columns:
            return
        target_key = normalize_path_key(csv_path) or str(csv_path)
        source_keys = df["source_csv"].map(
            lambda v: normalize_path_key(v) if pd.notna(v) and str(v).strip() else ""
        )
        mask = source_keys.eq(target_key)
        if not bool(mask.any()):
            # Fallback for unresolved / string-identical paths.
            mask = df["source_csv"].astype(str) == str(csv_path)
        ## END if no normalized matches....

        subset = df[mask].drop(columns=["status", "format_id", "source_csv"], errors="ignore")
        subset = dedupe_filelist_rows(subset)
        try:
            subset.to_csv(csv_path, index=False, encoding="utf-8")
        except OSError:
            pass


    def _save_all_loaded_csvs(self) -> None:
        """Persist transcript/status columns for every loaded filelist CSV."""
        df = self._model.get_dataframe()
        if df.empty or "source_csv" not in df.columns:
            return
        seen_keys: set[str] = set()
        for csv_str in df["source_csv"].dropna().unique():
            text = str(csv_str).strip()
            if not text:
                continue
            key = normalize_path_key(text) or text.replace("\\", "/").lower()
            if key in seen_keys:
                continue
            ## END if already wrote this csv....

            seen_keys.add(key)
            self._write_source_csv(df, Path(text))
        ## END for csv_str in unique source_csv....


    # -- Filter handlers -------------------------------------------------------

    def _on_format_filter_changed(self) -> None:
        fid = self._format_combo.currentData() or ""
        self._proxy.set_format_filter(fid)


    def _on_status_filter_changed(self) -> None:
        status = self._status_combo.currentData() or ""
        self._proxy.set_status_filter(status)


    def _on_hide_dups_toggled(self, checked: bool) -> None:
        self._proxy.set_hide_duplicates(checked)


    def _on_text_filter_changed(self, text: str) -> None:
        self._proxy.set_text_filter(text)


    # -- Table interactions ----------------------------------------------------

    def _on_table_double_click(self, proxy_index) -> None:
        """Double-click → play audio."""
        source_index = self._proxy.mapToSource(proxy_index)
        row_data = self._model.get_row_data(source_index.row())
        if row_data is None:
            return
        self._play_row(row_data, source_index.row())


    def _on_table_clicked(self, proxy_index) -> None:
        """Click the status cell to dequeue or cancel remaining."""
        if not proxy_index.isValid():
            return
        source_index = self._proxy.mapToSource(proxy_index)
        if not source_index.isValid():
            return
        if self._model.column_name(source_index.column()) != "status":
            return
        df_index = self._model.df_index_for_row(source_index.row())
        if df_index is None:
            return
        job = self._model.job_state(df_index)
        if job is None:
            return
        phase = job.get("phase")
        if phase == "queued":
            self._remove_queued_rows([int(df_index)])
        elif phase in ("transcribing", "cancelling"):
            self._cancel_remaining_transcription()
        ## END if phase....



    def _on_table_context_menu(self, pos) -> None:
        proxy_index = self._table.indexAt(pos)
        if not proxy_index.isValid():
            return

        source_index = self._proxy.mapToSource(proxy_index)
        row_data = self._model.get_row_data(source_index.row())
        if row_data is None:
            return

        menu = QMenu(self)

        play_action = menu.addAction("▶ Play Audio")
        play_action.triggered.connect(
            lambda: self._play_row(row_data, source_index.row())
        )

        # View transcript (only if any transcript_* path is set)
        view_action = menu.addAction("📄 View Transcript")
        view_action.setEnabled(has_any_transcript(row_data))
        view_action.triggered.connect(lambda: self._view_transcript(row_data))

        out_dir = self._output_dir_for_row(row_data)
        base = base_name_from_row(row_data)
        versions = list_transcript_versions(out_dir, base) if base else []
        compare_action = menu.addAction("⇄ Compare versions…")
        compare_action.setEnabled(len(versions) >= 2)
        compare_action.triggered.connect(
            lambda _checked=False, row=row_data, vers=versions: self._compare_transcript_versions(
                row, vers
            )
        )

        menu.addSeparator()

        df_index = self._model.df_index_for_row(source_index.row())
        job = self._model.job_state(df_index) if df_index is not None else None
        job_phase = job.get("phase") if job else None

        if job_phase == "queued" and df_index is not None:
            remove_action = menu.addAction("✕ Remove from queue")
            selected_queued = [
                idx for idx in self._visual_rows_to_df_indices(self._get_selected_source_rows())
                if (self._model.job_state(idx) or {}).get("phase") == "queued"
            ]
            targets = selected_queued if df_index in selected_queued and len(selected_queued) > 1 else [df_index]
            remove_action.triggered.connect(
                lambda _checked=False, rows=targets: self._remove_queued_rows(rows)
            )
        elif job_phase in ("transcribing", "cancelling"):
            cancel_action = menu.addAction("⏹ Cancel remaining (finish this file)")
            cancel_action.triggered.connect(self._cancel_remaining_transcription)
        else:
            # Transcribe this file
            transcribe_action = menu.addAction("🎙 Transcribe This File")
            transcribe_action.triggered.connect(
                lambda: self._start_transcription(
                    [df_index] if df_index is not None else [],
                    prompt=alt_held(),
                    origin="manual",
                )
            )
        ## END if job_phase....

        menu.addSeparator()

        # Open folder in Explorer
        reveal_action = menu.addAction("📁 Open in Explorer")
        reveal_action.triggered.connect(lambda: self._reveal_in_explorer(row_data))

        copy_path_action = menu.addAction("📋 Copy path")
        copy_path_action.triggered.connect(
            lambda _checked=False, row=row_data: self._copy_path(row)
        )

        menu.addSeparator()

        # Duplicate management
        is_dup = row_data.get("is_duplicate")
        is_dup_bool = pd.notna(is_dup) and (
            is_dup is True or str(is_dup).strip().lower() in ("true", "1", "yes")
        )
        if is_dup_bool:
            move_dup_action = menu.addAction("🗑 Move Duplicates to _DUP/")
            move_dup_action.triggered.connect(self._on_move_duplicates)

        menu.exec(self._table.viewport().mapToGlobal(pos))


    def _play_row(self, row_data: pd.Series, visual_row: int) -> None:
        """Load and play audio for a row."""
        audio_path = self._resolve_media_path(row_data.get("full_path", ""))
        if audio_path is None:
            QMessageBox.warning(
                self, "File Not Found",
                f"Audio file not found:\n{row_data.get('full_path', '')}",
            )
            return
        ## END if missing file....

        name = row_data.get("name", audio_path.name)
        self._now_playing.setText(f"Now playing: {name}")
        self._playing_row = visual_row

        # Update transcript preview for the playing row
        self._playback_dock.show()
        self._update_transcript_preview(row_data)
        self._show_waveform_for_path(audio_path)

        self._player.load(audio_path)
        if self._player.decode_path is None:
            self._now_playing.setText("")
            self._playing_row = -1
            return
        ## END if load failed....

        self._player.play()


    def _on_selection_changed(self, *args) -> None:
        """Update transcript preview and calendar dots when table selection changes."""
        df_indices = self._visual_rows_to_df_indices(self._get_selected_source_rows())
        scroll = (not self._syncing_selection) and len(df_indices) == 1
        self._calendar.set_selected(df_indices, scroll=scroll)

        sel_model = self._table.selectionModel()
        if sel_model is None:
            self._update_transcript_preview(None)
            self._playback_dock.hide()
            return

        selected_rows = sel_model.selectedRows()
        if not selected_rows:
            self._update_transcript_preview(None)
            self._playback_dock.hide()
            return

        proxy_idx = selected_rows[0]
        source_idx = self._proxy.mapToSource(proxy_idx)
        if not source_idx.isValid():
            self._update_transcript_preview(None)
            self._playback_dock.hide()
            return

        row_data = self._model.get_row_data(source_idx.row())
        self._update_transcript_preview(row_data)
        if len(selected_rows) == 1 and row_data is not None:
            self._playback_dock.show()
            media_path = self._resolve_media_path(row_data.get("full_path", ""))
            if media_path is not None:
                self._show_waveform_for_path(media_path)
            ## END if media_path....
        else:
            self._playback_dock.hide()
        ## END if single valid selection....


    def _visible_calendar_entries(self) -> List[CalendarEntry]:
        """Dated recordings currently visible in the filtered table."""
        entries: List[CalendarEntry] = []
        for proxy_row in range(self._proxy.rowCount()):
            source = self._proxy.mapToSource(self._proxy.index(proxy_row, 0))
            if not source.isValid():
                continue
            df_index = self._model.df_index_for_row(source.row())
            row_data = self._model.get_row_data(source.row())
            if df_index is None or row_data is None:
                continue
            entry = make_calendar_entry(
                int(df_index),
                row_data.get("extracted_creation_time"),
                row_data.get("name", ""),
                row_data.get("status", "pending"),
            )
            if entry is not None:
                entries.append(entry)
            ## END if entry is not None....

        ## END for proxy_row in range....

        return entries


    def _refresh_calendar(self, *args) -> None:
        """Rebuild calendar dots from the filtered table (coalesced to one shot)."""
        if self._calendar_refresh_pending:
            return
        self._calendar_refresh_pending = True
        QTimer.singleShot(0, self._apply_calendar_entries)


    def _apply_calendar_entries(self) -> None:
        self._calendar_refresh_pending = False
        self._calendar.set_entries(self._visible_calendar_entries())
        df_indices = self._visual_rows_to_df_indices(self._get_selected_source_rows())
        self._calendar.set_selected(df_indices, scroll=False)


    def _on_calendar_dot_clicked(self, df_index: int) -> None:
        """Select the table row for a calendar dot (single-select, no calendar scroll)."""
        visual_row = self._model.visual_row_for_df_index(int(df_index))
        if visual_row is None:
            return
        source_idx = self._model.index(visual_row, 0)
        proxy_idx = self._proxy.mapFromSource(source_idx)
        if not proxy_idx.isValid():
            return
        self._syncing_selection = True
        try:
            sel_model = self._table.selectionModel()
            if sel_model is not None:
                flags = (
                    QItemSelectionModel.SelectionFlag.ClearAndSelect
                    | QItemSelectionModel.SelectionFlag.Rows
                )
                sel_model.setCurrentIndex(proxy_idx, flags)
            else:
                self._table.selectRow(proxy_idx.row())
            ## END if sel_model is not None....

            self._table.scrollTo(proxy_idx)
        finally:
            self._syncing_selection = False


    def _update_transcript_preview(self, row_data: Optional[pd.Series]) -> None:
        """Display the transcript for the currently selected row with timestamps in clean readable HTML."""
        if row_data is None:
            self._preview_title.setText("No recording selected")
            self._preview_text.clear()
            self._preview_text.setPlaceholderText(
                "Select a recording from the table to view its transcript…"
            )
            self._current_preview_row_data = None
            self._current_preview_doc = None
            self._copy_transcript_btn.setEnabled(False)
            self._view_full_btn.setEnabled(False)
            return

        self._current_preview_row_data = row_data
        name = row_data.get("name", "Unknown")
        self._preview_title.setText(str(name))

        doc = load_transcript(row_data)
        self._current_preview_doc = doc
        if doc is not None:
            self._preview_text.setHtml(render_html(doc, include_words=False))
            self._copy_transcript_btn.setEnabled(True)
            self._view_full_btn.setEnabled(True)
            return
        ## END if doc is not None....

        self._preview_text.clear()
        self._preview_text.setPlaceholderText("No transcript available for this recording.")
        self._copy_transcript_btn.setEnabled(False)
        self._view_full_btn.setEnabled(has_any_transcript(row_data))


    def _on_copy_preview_clicked(self) -> None:
        """Copy the current transcript preview text to the clipboard."""
        if self._current_preview_doc is not None:
            text = render_plain(self._current_preview_doc, include_words=False)
        else:
            text = self._preview_text.toPlainText()
        ## END if self._current_preview_doc is not None....

        if text:
            clipboard = QApplication.clipboard()
            if clipboard is not None:
                clipboard.setText(text)
                self._status_label.setText("Transcript copied to clipboard")
            ## END if clipboard is not None....
        ## END if text....



    def _on_open_full_viewer_clicked(self) -> None:
        """Open the full tabbed transcript viewer dialog for the previewed recording."""
        if self._current_preview_row_data is not None:
            self._view_transcript(self._current_preview_row_data)


    def _view_transcript(self, row_data: pd.Series) -> None:
        out_dir = self._output_dir_for_row(row_data)
        base = base_name_from_row(row_data)
        versions = list_transcript_versions(out_dir, base) if base else []
        dlg = TranscriptViewerDialog(
            row_data,
            parent=self,
            output_dir=out_dir,
            versions=versions,
        )
        df_index = None
        try:
            if hasattr(row_data, "name") and row_data.name is not None:
                df_index = int(row_data.name)
        except (TypeError, ValueError):
            df_index = None
        ## END try df_index....

        def _on_promoted(_hash: str) -> None:
            status_cols = collect_extant_status_cols(out_dir, base) if base else {}
            if df_index is not None and status_cols:
                self._model.update_row(df_index, status_cols)
                self._save_all_loaded_csvs()
                df = self._model.get_dataframe()
                if df_index in df.index:
                    self._update_transcript_preview(df.loc[df_index])
                ## END if df_index in df.index....
            ## END if df_index....

            self._status_label.setText("Promoted transcript version to active")

        ## END def _on_promoted....

        dlg.version_promoted.connect(_on_promoted)
        dlg.exec()


    def _compare_transcript_versions(
        self,
        row_data: pd.Series,
        versions: Optional[list] = None,
    ) -> None:
        out_dir = self._output_dir_for_row(row_data)
        base = base_name_from_row(row_data)
        vers = list(versions) if versions is not None else (
            list_transcript_versions(out_dir, base) if base else []
        )
        if len(vers) < 2:
            QMessageBox.information(
                self,
                "Compare versions",
                "Need at least two transcript versions to compare.",
            )
            return
        dlg = CompareTranscriptsDialog(row_data, vers, parent=self)
        dlg.exec()


    def _reveal_in_explorer(self, row_data: pd.Series) -> None:
        full_path = row_data.get("full_path", "")
        if pd.isna(full_path) or not str(full_path).strip():
            return

        path = Path(str(full_path).strip())
        # Handle WSL paths
        if str(path).startswith("/mnt/"):
            import re
            m = re.match(r"^/mnt/([a-zA-Z])/(.*)$", str(path))
            if m:
                path = Path(f"{m.group(1).upper()}:/{m.group(2)}")

        if path.is_file():
            # Open Explorer with the file selected
            subprocess.Popen(["explorer", "/select,", str(path)])
        elif path.parent.is_dir():
            subprocess.Popen(["explorer", str(path.parent)])


    def _copy_path(self, row_data: pd.Series) -> None:
        """Copy this recording's full_path to the clipboard."""
        full_path = row_data.get("full_path", "")
        if pd.isna(full_path) or not str(full_path).strip():
            self._status_label.setText("No path to copy")
            return

        text = str(full_path).strip()
        clipboard = QApplication.clipboard()
        if clipboard is None:
            return
        clipboard.setText(text)
        self._status_label.setText(f"Copied path: {Path(text).name}")


    def _on_move_duplicates(self) -> None:
        """Move duplicate rows to _DUP/ for all loaded CSVs."""
        reply = QMessageBox.question(
            self, "Move Duplicates",
            "Move all files marked as duplicates to _DUP/ directories?\n\n"
            "This will physically move files on disk.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        df = self._model.get_dataframe()

        # Group by source_csv and process each
        for csv_str, group_df in df.groupby("source_csv"):
            csv_path = Path(str(csv_str))
            if not csv_path.is_file():
                continue

            # Determine audio_dir from the format or the CSV location
            source_df = pd.read_csv(csv_path)

            # Infer audio_dir from full_path of first row
            first_path = group_df.iloc[0].get("full_path", "")
            if pd.notna(first_path) and str(first_path).strip():
                audio_dir = Path(str(first_path).strip()).parent
                # Handle WSL path
                if str(audio_dir).startswith("/mnt/"):
                    import re
                    m = re.match(r"^/mnt/([a-zA-Z])/(.*)$", str(audio_dir))
                    if m:
                        audio_dir = Path(f"{m.group(1).upper()}:/{m.group(2)}")
            else:
                continue

            from scripts.iOSWhisperAppHelpers.extract_m4a_creation_times import (
                move_duplicates_to_dup_dir,
            )

            moved, skipped, fail = move_duplicates_to_dup_dir(source_df, audio_dir)
            # Save updated CSV
            source_df.to_csv(csv_path, index=False, encoding="utf-8")

            self._status_label.setText(
                f"Duplicates: {moved} moved, {skipped} skipped, {fail} failed"
            )
        ## END for csv_str, group_df in df.groupby("source_csv")...

        # Reload data
        self._reload_merged_data()


    # -- Playback controls -----------------------------------------------------

    def _on_play_pause(self) -> None:
        if self._player.state == "playing":
            self._player.pause()
            return
        if self._player.state == "paused":
            self._player.play()
            return
        ## END if playing/paused....

        rows = self._get_selected_source_rows()
        if rows:
            row_data = self._model.get_row_data(rows[0])
            if row_data is not None:
                self._play_row(row_data, rows[0])
                return
            ## END if row_data....
        ## END if rows....

        if self._player.current_path:
            self._player.play()


    def _on_position_changed(self, seconds: float) -> None:
        self._player_position = seconds
        self._position_label.setText(_format_time(seconds))
        if not self._is_seeking:
            self._seek_slider.blockSignals(True)
            self._seek_slider.setValue(int(seconds * 10))
            self._seek_slider.blockSignals(False)
            if self._waveform_matches_player():
                self._waveform.set_position(seconds)
            ## END if waveform matches player....
        ## END if not seeking....


    def _on_duration_changed(self, seconds: float) -> None:
        try:
            maximum = max(0, int(float(seconds) * 10))
        except (TypeError, ValueError, OverflowError):
            seconds = 0.0
            maximum = 0
        ## END try slider range....

        self._duration_label.setText(_format_time(seconds))
        self._seek_slider.setRange(0, maximum)


    def _on_player_state_changed(self, state: str) -> None:
        if state == "playing":
            self._play_btn.setText("⏸")
        else:
            self._play_btn.setText("▶")

        if state == "stopped":
            self._player_position = 0.0
            if self._waveform_matches_player():
                self._waveform.set_position(0.0)
            ## END if waveform matches player....

            if self._player.current_path is None:
                self._now_playing.setText("")
                self._playing_row = -1
            ## END if nothing loaded....
        ## END if stopped....


    def _on_player_converting(self, msg: str) -> None:
        self._status_label.setText(msg)


    def _on_player_error(self, msg: str) -> None:
        self._status_label.setText(f"Playback error: {msg}")


    def _on_seek_pressed(self) -> None:
        self._is_seeking = True


    def _on_seek_slider_moved(self, value: int) -> None:
        seconds = value / 10.0
        self._position_label.setText(_format_time(seconds))
        if self._waveform_matches_player():
            self._waveform.set_position(seconds)
        ## END if waveform matches player....


    def _on_seek_released(self) -> None:
        self._is_seeking = False
        seconds = self._seek_slider.value() / 10.0
        self._player.seek(seconds)


    def _on_waveform_seek(self, seconds: float) -> None:
        self._position_label.setText(_format_time(seconds))
        self._seek_slider.blockSignals(True)
        self._seek_slider.setValue(int(seconds * 10))
        self._seek_slider.blockSignals(False)
        self._player.seek(seconds)


    def _on_waveform_seek_released(self) -> None:
        self._is_seeking = False


    def _resolve_media_path(self, full_path) -> Optional[Path]:
        if pd.isna(full_path) or not str(full_path).strip():
            return None
        audio_path = Path(str(full_path).strip())
        if audio_path.is_file():
            return audio_path
        if str(audio_path).startswith("/mnt/"):
            m = re.match(r"^/mnt/([a-zA-Z])/(.*)$", str(audio_path))
            if m:
                audio_path = Path(f"{m.group(1).upper()}:/{m.group(2)}")
                if audio_path.is_file():
                    return audio_path
                ## END if converted wsl path exists....
            ## END if wsl match....
        ## END if /mnt/....

        return None


    def _waveform_matches_player(self) -> bool:
        if self._waveform_source is None or self._player.current_path is None:
            return False
        try:
            return self._waveform_source.resolve() == Path(self._player.current_path).resolve()
        except OSError:
            return self._waveform_source == Path(self._player.current_path)
        ## END try resolve....


    def _show_waveform_for_path(self, path: Path) -> None:
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        ## END try resolve....

        same = self._waveform_source is not None and self._waveform_source == resolved
        self._waveform_source = resolved
        hit = self._waveform_cache.get(path)
        if hit is not None:
            mins, maxs, duration = hit
            self._waveform.set_peaks(mins, maxs, duration)
            if self._waveform_matches_player():
                self._waveform.set_position(self._player_position)
            elif not same:
                self._waveform.set_position(0.0)
            ## END if playhead....

            return
        ## END if cache hit....

        if not same:
            self._waveform.set_loading()
        ## END if new path....

        self._enqueue_waveform_path(path, prioritize=True)


    def _waveform_paths_from_model(self) -> List[Path]:
        """Collect media paths for background peak prefetch.

        Skips per-row ``is_file`` probes here — those are ~50k disk hits on
        restore and can stall the GUI for minutes on large filelists. Missing
        files are skipped later inside the prefetch worker.
        """
        df = self._model.get_dataframe()
        if df.empty or "full_path" not in df.columns:
            return []
        paths: List[Path] = []
        seen: Set[str] = set()
        for val in df["full_path"]:
            if pd.isna(val) or not str(val).strip():
                continue
            path = Path(str(val).strip())
            if str(path).startswith("/mnt/"):
                m = re.match(r"^/mnt/([a-zA-Z])/(.*)$", str(path))
                if m:
                    path = Path(f"{m.group(1).upper()}:/{m.group(2)}")
                ## END if wsl match....

            ## END if /mnt/....

            key = str(path)
            if key in seen:
                continue
            seen.add(key)
            paths.append(path)
        ## END for val in df["full_path"]....

        return paths


    def _enqueue_waveform_path(self, path: Path, prioritize: bool = False) -> None:
        worker = self._prefetch_worker
        if worker is not None and worker.isRunning():
            if prioritize:
                worker.prioritize(path)
            else:
                worker.enqueue(path)
            ## END if prioritize....

            return
        ## END if worker running....

        self._start_waveform_prefetch()
        worker = self._prefetch_worker
        if worker is not None and prioritize:
            worker.prioritize(path)
        ## END if prioritize after start....


    def _start_waveform_prefetch(self) -> None:
        self._stop_waveform_prefetch()
        if self._transcribe_worker is not None and self._transcribe_worker.isRunning():
            return
        paths = self._waveform_paths_from_model()
        if not paths:
            return
        self._prefetch_worker = WaveformPrefetchWorker(self._waveform_cache, parent=self)
        self._prefetch_worker.peaks_ready.connect(self._on_waveform_prefetch_ready)
        self._prefetch_worker.peaks_failed.connect(self._on_waveform_prefetch_failed)
        self._prefetch_worker.progress.connect(self._on_waveform_prefetch_progress)
        self._prefetch_worker.set_paths(paths)
        self._prefetch_worker.start()
        self._prefetch_worker.setPriority(QThread.Priority.LowestPriority)


    def _stop_waveform_prefetch(self) -> None:
        worker = self._prefetch_worker
        if worker is None:
            return
        for signal, slot in (
            (worker.peaks_ready, self._on_waveform_prefetch_ready),
            (worker.peaks_failed, self._on_waveform_prefetch_failed),
            (worker.progress, self._on_waveform_prefetch_progress),
        ):
            try:
                signal.disconnect(slot)
            except TypeError:
                pass
            ## END try disconnect....
        ## END for signal, slot....

        worker.request_cancel()
        if worker.isRunning():
            worker.wait(1500)
        ## END if worker.isRunning....

        self._prefetch_worker = None


    def _on_waveform_prefetch_ready(
        self,
        path_str: str,
        mins: object,
        maxs: object,
        duration: float,
    ) -> None:
        if self._waveform_source is None:
            return
        try:
            ready = Path(path_str).resolve()
            current = self._waveform_source.resolve()
        except OSError:
            ready = Path(path_str)
            current = self._waveform_source
        ## END try resolve....

        if ready != current:
            return
        self._waveform.set_peaks(mins, maxs, duration)
        if self._waveform_matches_player():
            self._waveform.set_position(self._player_position)
        ## END if playhead....


    def _on_waveform_prefetch_failed(self, path_str: str, message: str) -> None:
        if self._waveform_source is None:
            return
        try:
            failed = Path(path_str).resolve()
            current = self._waveform_source.resolve()
        except OSError:
            failed = Path(path_str)
            current = self._waveform_source
        ## END try resolve....

        if failed != current:
            return
        self._waveform.clear()
        if message:
            self._status_label.setText(f"Waveform error: {message}")
        ## END if message....


    def _on_waveform_prefetch_progress(self, msg: str) -> None:
        if self._transcribe_worker is not None and self._transcribe_worker.isRunning():
            return
        self._status_label.setText(msg)


    # -- Status bar ------------------------------------------------------------

    def _update_status_bar(self) -> None:
        if self._scan_batch_active or self._active_scan_workers:
            return
        counts = self._model.status_counts()
        total = counts.get("total", 0)
        transcribed = counts.get("transcribed", 0)
        pending = counts.get("pending", 0)
        duplicate = counts.get("duplicate", 0)
        self._status_label.setText(
            f"{total} recordings  │  ✓ {transcribed} transcribed  │  "
            f"⏳ {pending} pending  │  ✕ {duplicate} duplicates"
        )


    def _refresh_resource_label(self) -> None:
        self._resource_label.setText(sample_resources())


    def _start_resource_monitor(self) -> None:
        self._refresh_resource_label()
        if not self._resource_timer.isActive():
            self._resource_timer.start()


    def _stop_resource_monitor(self) -> None:
        if self._resource_timer.isActive():
            self._resource_timer.stop()
        self._resource_label.clear()


    # -- Cleanup ---------------------------------------------------------------

    def closeEvent(self, event) -> None:
        if (
            not self._force_quit
            and self._tray is not None
            and self._tray.is_visible()
        ):
            self._save_prefs()
            event.ignore()
            if self._log_window is not None and self._log_window.isVisible():
                self._log_window.hide()
            self.hide()
            return
        ## END if hide to tray....

        if self._log_window is not None:
            self._dock_log_window(show_dock=False)
            self._log_window.close()
        self._save_prefs()
        self._stop_waveform_prefetch()
        self._player.cleanup()
        self._stop_transcript_discovery()
        if self._watch_worker is not None and self._watch_worker.isRunning():
            self._watch_worker.stop_watch()
            self._watch_worker.wait(3000)
        ## END if watch worker running....

        self._scan_closing = True
        self._scan_queue.clear()
        scan_workers = list(self._active_scan_workers.values())
        for worker in scan_workers:
            worker.request_cancel()
        ## END for worker in scan_workers....

        for worker in scan_workers:
            if worker.isRunning():
                worker.wait(1500)
            ## END if worker.isRunning()....
        ## END for worker in scan_workers....

        self._active_scan_workers.clear()
        self._active_scan_csv_keys.clear()
        self._suppressed_scan_roots = []
        if self._watch_worker is not None:
            self._watch_worker.set_suppressed_roots([])
        self._merge_generation += 1
        if self._merge_worker is not None and self._merge_worker.isRunning():
            self._merge_worker.wait(1500)
        if self._transcribe_worker is not None and self._transcribe_worker.isRunning():
            self._transcribe_worker.request_cancel()
            self._transcribe_worker.wait(5000)
        if self._tray is not None:
            self._tray.hide()
        ## END if self._tray....

        super().closeEvent(event)


def main(argv: Optional[List[str]] = None) -> None:
    """Launch the Audio Recording Manager GUI application."""
    import argparse

    from PyQt6.QtWidgets import QApplication
    from scripts.gui.single_instance import SingleInstance, raise_window
    from scripts.gui.style import apply_dark_theme, app_icon

    parser = argparse.ArgumentParser(description="Audio Recording Manager")
    parser.add_argument(
        "--hidden",
        action="store_true",
        help="Start in the system tray without showing the window",
    )
    args, qt_args = parser.parse_known_args(argv if argv is not None else sys.argv[1:])

    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("whisper-timestamped.AudioRecordingManager")

    app = QApplication([sys.argv[0], *qt_args])
    app.setOrganizationName("whisper-timestamped")
    app.setApplicationName("AudioRecordingManager")
    app.setQuitOnLastWindowClosed(False)

    instance = SingleInstance()
    if not instance.try_acquire():
        instance.notify_existing()
        return
    ## END if not instance.try_acquire()....

    apply_dark_theme(app)
    icon = app_icon()
    app.setWindowIcon(icon)
    window = MainWindow()
    window.setWindowIcon(icon)
    instance.listen(lambda: raise_window(window))
    if args.hidden and QSystemTrayIcon.isSystemTrayAvailable():
        window.hide()
    else:
        window.show()
    ## END if args.hidden....

    try:
        sys.exit(app.exec())
    finally:
        instance.release()



if __name__ == "__main__":
    main()
