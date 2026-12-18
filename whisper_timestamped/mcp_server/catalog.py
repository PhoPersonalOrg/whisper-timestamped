"""Watch-folder discovery, filelist registration, and transcript lookup."""

from __future__ import annotations

import os
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from whisper_timestamped.app_config import (
    DEFAULT_TIMEZONE,
    SourceSpec,
    find_source_id_by_audio_dir,
    normalize_audio_dir,
    resolve_source_output_dir,
    upsert_source,
)
from whisper_timestamped.mcp_server import ensure_repo_on_path
from whisper_timestamped.path_keys import normalize_path_key
from whisper_timestamped.recording_formats.base import RecordingsFormat
from whisper_timestamped.recording_formats.completeness import (
    DEFAULT_MIN_AGE_S,
    file_snapshot,
    is_recording_complete,
    output_dir_for_format,
    skip_watch_reason,
    upsert_filelist_csv_row,
)
from whisper_timestamped.recording_formats.registry import (
    canonical_format_id,
    get_format,
)

ORG_NAME = "whisper-timestamped"
APP_NAME = "AudioRecordingManager"

VALID_STATUSES = frozenset(
    {"new", "incomplete", "missing_transcript", "has_transcript", "all"}
)


def _ensure_qt_app() -> Any:
    """Ensure a QCoreApplication exists with the GUI's QSettings identity."""
    from PyQt6.QtCore import QCoreApplication

    app = QCoreApplication.instance()
    if app is None:
        app = QCoreApplication([])
    app.setOrganizationName(ORG_NAME)
    app.setApplicationName(APP_NAME)
    return app


def load_gui_prefs() -> Dict[str, Any]:
    """Load Audio Recording Manager preferences without constructing a GUI."""
    ensure_repo_on_path()
    _ensure_qt_app()
    from scripts.gui.preferences import load_prefs

    return load_prefs()


def save_gui_prefs(prefs: Dict[str, Any]) -> None:
    """Persist Audio Recording Manager preferences via QSettings."""
    ensure_repo_on_path()
    _ensure_qt_app()
    from scripts.gui.preferences import save_prefs

    save_prefs(prefs)


def run_params_from_prefs(
    prefs: Mapping[str, Any],
    *,
    backend: Optional[str] = None,
    model_name: Optional[str] = None,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Build canonical transcription params matching MainWindow._current_run_params_preview."""
    ensure_repo_on_path()
    from scripts.gui.preferences import (
        DEFAULT_TRANSCRIBE_BACKEND,
        DEFAULT_TRANSCRIBE_MODE,
        DEFAULT_TRANSCRIBE_MODEL,
    )

    chosen_backend = (
        str(backend).strip()
        if backend and str(backend).strip()
        else str(prefs.get("transcribe_backend") or DEFAULT_TRANSCRIBE_BACKEND)
    )
    chosen_model = (
        str(model_name).strip()
        if model_name and str(model_name).strip()
        else str(prefs.get("transcribe_model") or DEFAULT_TRANSCRIBE_MODEL)
    )
    chosen_mode = (
        str(mode).strip()
        if mode and str(mode).strip()
        else str(prefs.get("transcribe_crisper_mode") or DEFAULT_TRANSCRIBE_MODE)
    )
    cohere_mode = chosen_mode if chosen_mode in ("verbatim", "clean") else "verbatim"
    return {
        "backend": chosen_backend,
        "model_name": chosen_model,
        "crisper_mode": chosen_mode,
        "crisper_runtime": "auto",
        "cohere_transcript_mode": cohere_mode,
        "language": "en",
        "vad": "silero",
        "remove_empty_words": True,
        "hotwords": None,
        "initial_prompt": None,
    }


def format_local_12h(dt: Optional[datetime]) -> str:
    """Format a naive/local datetime like ``2026-10-07 (Wed) 4:56pm``."""
    if dt is None:
        return "(unknown date)"
    hour = dt.hour % 12 or 12
    suffix = "am" if dt.hour < 12 else "pm"
    weekday = dt.strftime("%a")
    return f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d} ({weekday}) {hour}:{dt.minute:02d}{suffix}"


def format_hms(seconds: float) -> str:
    """Format non-negative seconds as ``h:mm:ss``."""
    total = max(0, int(round(float(seconds))))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"


def _host_path(path: str | Path) -> Path:
    ensure_repo_on_path()
    from scripts.transcript_outputs import host_path

    return host_path(path)


@dataclass
class WatchFolderInfo:
    """Resolved watch folder with its matching source, CSV, and output directory."""

    format_id: str
    path: Path
    output_dir: Path
    recursive: bool
    enabled: bool
    source_id: Optional[str]
    csv_path: Path
    timezone: str
    raw_default_output_dir: str = ""


def _resolve_output_dir(
    fmt: RecordingsFormat,
    watch_root: Path,
    raw_watch_out: str,
    spec: Optional[SourceSpec],
    prefs: Mapping[str, Any],
) -> Path:
    if spec is not None:
        resolved = resolve_source_output_dir(spec)
        if resolved is not None:
            return _host_path(resolved)
    if raw_watch_out:
        resolved = resolve_source_output_dir(
            SourceSpec(
                id="watch",
                audio_dir=str(watch_root),
                format_id=fmt.id,
                default_output_dir=raw_watch_out,
            )
        )
        if resolved is not None:
            return _host_path(resolved)
    prefs_out = str(prefs.get("transcribe_output_dir") or "").strip()
    if prefs_out:
        return _host_path(prefs_out)
    return _host_path(output_dir_for_format(fmt, watch_root))


def resolve_watch_folders(
    prefs: Mapping[str, Any],
    *,
    enabled_only: bool = True,
) -> List[WatchFolderInfo]:
    """Resolve configured watch folders using the GUI's output-dir and CSV rules."""
    sources: Dict[str, SourceSpec] = dict(prefs.get("sources") or {})
    default_tz = str(prefs.get("scan_timezone") or DEFAULT_TIMEZONE).strip() or DEFAULT_TIMEZONE
    raw_folders = prefs.get("watch_folders") or []
    result: List[WatchFolderInfo] = []

    for item in raw_folders:
        if not isinstance(item, Mapping):
            continue
        enabled = bool(item.get("enabled", True))
        if enabled_only and not enabled:
            continue
        raw_fid = str(item.get("format_id") or "").strip()
        raw_path = str(item.get("path") or "").strip()
        if not raw_fid or not raw_path:
            continue
        fid = canonical_format_id(raw_fid) or raw_fid
        try:
            fmt = get_format(fid)
        except KeyError:
            continue

        watch_root = _host_path(raw_path)
        source_id = find_source_id_by_audio_dir(sources, watch_root)
        if source_id is None:
            source_id = find_source_id_by_audio_dir(sources, raw_path)
        spec = sources.get(source_id) if source_id else None

        raw_out = str(item.get("default_output_dir") or "").strip()
        output_dir = _resolve_output_dir(fmt, watch_root, raw_out, spec, prefs)
        if spec is not None and (spec.csv_path or "").strip():
            csv_path = _host_path(spec.csv_path)
        else:
            csv_path = _host_path(fmt.resolve_watch_filelist_csv(watch_root))
        tz = spec.resolved_timezone(default_tz) if spec is not None else default_tz

        result.append(
            WatchFolderInfo(
                format_id=fmt.id,
                path=watch_root,
                output_dir=output_dir,
                recursive=bool(item.get("recursive", fmt.nest_one_level)),
                enabled=enabled,
                source_id=source_id,
                csv_path=csv_path,
                timezone=tz,
                raw_default_output_dir=raw_out,
            )
        )
    return result


def _matches_folder_filter(
    folder: WatchFolderInfo,
    *,
    folder_filter: Optional[str] = None,
    format_filter: Optional[str] = None,
) -> bool:
    if format_filter and str(format_filter).strip():
        want_fmt = canonical_format_id(str(format_filter).strip()) or str(format_filter).strip().lower()
        if folder.format_id.lower() != want_fmt.lower():
            return False
    if folder_filter and str(folder_filter).strip():
        needle = str(folder_filter).strip().lower()
        norm_needle = normalize_audio_dir(_host_path(folder_filter)).lower()
        norm_path = normalize_audio_dir(folder.path).lower()
        if (
            needle != folder.format_id.lower()
            and needle not in str(folder.path).lower()
            and needle not in folder.path.name.lower()
            and (not norm_needle or norm_needle != norm_path)
        ):
            return False
    return True


def is_file_complete(
    path: Path,
    fmt: RecordingsFormat,
    *,
    min_age_s: float = DEFAULT_MIN_AGE_S,
    now: Optional[float] = None,
) -> bool:
    """One-shot completeness check reusing ``is_recording_complete`` without sleeping."""
    snap = file_snapshot(path)
    if snap is None:
        return False
    complete, _ = is_recording_complete(
        path,
        fmt,
        previous=snap,
        min_age_s=min_age_s,
        now=now,
    )
    return complete


def _load_csv_index(csv_path: Path) -> Dict[str, Dict[str, Any]]:
    if not csv_path.is_file():
        return {}
    try:
        df = pd.read_csv(csv_path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError):
        return {}
    if df.empty or "full_path" not in df.columns:
        return {}
    index: Dict[str, Dict[str, Any]] = {}
    for _, row in df.iterrows():
        raw = row.get("full_path")
        if pd.isna(raw) or not str(raw).strip():
            continue
        key = normalize_path_key(_host_path(str(raw).strip()))
        if key:
            index[key] = row.to_dict()
    return index


def _parse_dt(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=None) if value.tzinfo else value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = pd.to_datetime(text, errors="coerce")
    except (TypeError, ValueError):
        return None
    if pd.isna(parsed):
        return None
    dt = parsed.to_pydatetime()
    return dt.replace(tzinfo=None) if getattr(dt, "tzinfo", None) is not None else dt


@dataclass
class RecordingEntry:
    """One discovered media file in a watch folder with filelist and transcript state."""

    format_id: str
    watch_root: Path
    output_dir: Path
    csv_path: Path
    full_path: Path
    base_name: str
    name: str
    size_bytes: int
    recorded_at: Optional[datetime]
    in_filelist: bool
    complete: bool
    has_matching_transcript: bool
    has_any_transcript: bool
    row: Optional[Dict[str, Any]] = None

    @property
    def status_label(self) -> str:
        if not self.complete:
            return "incomplete"
        if not self.in_filelist:
            return "new (transcribed)" if self.has_matching_transcript else "new"
        if self.has_matching_transcript:
            return "has_transcript"
        return "missing_transcript"


def _sort_key_newest_first(entry: RecordingEntry) -> Tuple[int, float, str]:
    if entry.recorded_at is None:
        return (1, 0.0, entry.name.lower())
    return (0, -entry.recorded_at.timestamp(), entry.name.lower())


def scan_watch_folder(
    folder: WatchFolderInfo,
    params: Mapping[str, Any],
    *,
    min_age_s: float = DEFAULT_MIN_AGE_S,
    now: Optional[float] = None,
) -> List[RecordingEntry]:
    """Discover media files under one watch folder and attach CSV/transcript status."""
    ensure_repo_on_path()
    from scripts.transcript_outputs import (
        base_name_from_row,
        find_matching_transcript,
        list_transcript_artifact_paths,
    )

    if not folder.path.is_dir():
        return []
    fmt = get_format(folder.format_id)
    csv_index = _load_csv_index(folder.csv_path)
    clock = time.time() if now is None else now
    entries: List[RecordingEntry] = []

    for media_path in fmt.discover_media(folder.path):
        if skip_watch_reason(media_path, fmt) is not None:
            continue
        key = normalize_path_key(media_path)
        csv_row = csv_index.get(key)
        in_filelist = csv_row is not None
        if csv_row is not None:
            base_name = base_name_from_row(csv_row) or Path(fmt.transcript_name(media_path)).stem
            name = str(csv_row.get("name") or "").strip() or fmt.transcript_name(media_path)
            recorded_at = _parse_dt(csv_row.get("extracted_creation_time")) or _parse_dt(
                csv_row.get("creation_time")
            )
            try:
                size_bytes = int(csv_row.get("size_bytes") or media_path.stat().st_size)
            except (OSError, TypeError, ValueError):
                size_bytes = 0
        else:
            name = fmt.transcript_name(media_path)
            base_name = Path(name).stem
            created_str = fmt.extract_creation_time(media_path, tz_name=folder.timezone)
            recorded_at = _parse_dt(created_str)
            try:
                st = media_path.stat()
                size_bytes = int(st.st_size)
                if recorded_at is None:
                    recorded_at = datetime.fromtimestamp(st.st_mtime)
            except OSError:
                size_bytes = 0

        complete = is_file_complete(media_path, fmt, min_age_s=min_age_s, now=clock)
        matching = find_matching_transcript(folder.output_dir, base_name, params)
        has_matching = matching is not None
        has_any = has_matching or bool(
            list_transcript_artifact_paths(folder.output_dir, base_name)
        )

        entries.append(
            RecordingEntry(
                format_id=folder.format_id,
                watch_root=folder.path,
                output_dir=folder.output_dir,
                csv_path=folder.csv_path,
                full_path=media_path,
                base_name=base_name,
                name=name,
                size_bytes=size_bytes,
                recorded_at=recorded_at,
                in_filelist=in_filelist,
                complete=complete,
                has_matching_transcript=has_matching,
                has_any_transcript=has_any,
                row=csv_row,
            )
        )

    entries.sort(key=_sort_key_newest_first)
    return entries


def scan_all_folders(
    prefs: Mapping[str, Any],
    params: Mapping[str, Any],
    *,
    folder_filter: Optional[str] = None,
    format_filter: Optional[str] = None,
    min_age_s: float = DEFAULT_MIN_AGE_S,
    now: Optional[float] = None,
) -> Tuple[List[WatchFolderInfo], List[RecordingEntry]]:
    """Scan all matching enabled watch folders, returning entries sorted newest-first."""
    folders = [
        f
        for f in resolve_watch_folders(prefs, enabled_only=True)
        if _matches_folder_filter(f, folder_filter=folder_filter, format_filter=format_filter)
    ]
    all_entries: List[RecordingEntry] = []
    for folder in folders:
        all_entries.extend(scan_watch_folder(folder, params, min_age_s=min_age_s, now=now))
    all_entries.sort(key=_sort_key_newest_first)
    return folders, all_entries


def _parse_date_bound(raw: Optional[str]) -> Optional[date]:
    if not raw or not str(raw).strip():
        return None
    text = str(raw).strip()
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        parsed = _parse_dt(text)
        return parsed.date() if parsed is not None else None


def filter_recordings(
    entries: Sequence[RecordingEntry],
    *,
    name: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    status: str = "all",
) -> List[RecordingEntry]:
    """Filter scanned recordings by name substring, local date range, and status."""
    status_key = (status or "all").strip().lower()
    if status_key not in VALID_STATUSES:
        raise ValueError(
            f"Unknown status {status!r}; expected one of: {', '.join(sorted(VALID_STATUSES))}"
        )
    needle = (name or "").strip().lower()
    start_d = _parse_date_bound(date_from)
    end_d = _parse_date_bound(date_to)

    out: List[RecordingEntry] = []
    for e in entries:
        if status_key == "new" and not (e.complete and not e.in_filelist):
            continue
        if status_key == "incomplete" and e.complete:
            continue
        if status_key == "missing_transcript" and not (
            e.complete and not e.has_matching_transcript
        ):
            continue
        if status_key == "has_transcript" and not e.has_matching_transcript:
            continue

        if needle and needle not in e.name.lower() and needle not in e.base_name.lower() and needle not in e.full_path.name.lower():
            continue

        if start_d is not None or end_d is not None:
            if e.recorded_at is None:
                continue
            d = e.recorded_at.date()
            if start_d is not None and d < start_d:
                continue
            if end_d is not None and d > end_d:
                continue

        out.append(e)
    return out


def add_new_recordings(
    prefs: Dict[str, Any],
    *,
    folder_filter: Optional[str] = None,
    format_filter: Optional[str] = None,
    save_fn: Optional[Callable[[Dict[str, Any]], None]] = None,
    min_age_s: float = DEFAULT_MIN_AGE_S,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Register complete, unindexed media files into each watch folder's filelist CSV."""
    folders = [
        f
        for f in resolve_watch_folders(prefs, enabled_only=True)
        if _matches_folder_filter(f, folder_filter=folder_filter, format_filter=format_filter)
    ]
    sources: Dict[str, SourceSpec] = dict(prefs.get("sources") or {})
    clock = time.time() if now is None else now

    added: List[Dict[str, str]] = []
    skipped_incomplete: List[str] = []
    already_present = 0
    prefs_dirty = False

    for folder in folders:
        if not folder.path.is_dir():
            continue
        fmt = get_format(folder.format_id)
        csv_index = _load_csv_index(folder.csv_path)
        source_ensured = False

        for media_path in fmt.discover_media(folder.path):
            if skip_watch_reason(media_path, fmt) is not None:
                continue
            key = normalize_path_key(media_path)
            if key in csv_index:
                already_present += 1
                continue
            if not is_file_complete(media_path, fmt, min_age_s=min_age_s, now=clock):
                skipped_incomplete.append(str(media_path))
                continue

            try:
                row = fmt.build_filelist_row(media_path, tz_name=folder.timezone)
            except OSError:
                skipped_incomplete.append(str(media_path))
                continue

            if not source_ensured:
                spec = sources.get(folder.source_id) if folder.source_id else None
                if spec is None or not (spec.csv_path or "").strip():
                    upsert_source(
                        sources,
                        audio_dir=folder.path,
                        format_id=folder.format_id,
                        csv_path=folder.csv_path,
                        timezone=folder.timezone,
                        source_id=folder.source_id,
                        default_output_dir=folder.raw_default_output_dir,
                    )
                    prefs_dirty = True
                source_ensured = True

            upsert_filelist_csv_row(folder.csv_path, row, fmt.extra_filelist_columns)
            csv_index[key] = row
            added.append(
                {
                    "format_id": folder.format_id,
                    "path": str(media_path),
                    "csv_path": str(folder.csv_path),
                }
            )

    if prefs_dirty:
        prefs["sources"] = sources
        if save_fn is not None:
            save_fn(prefs)

    return {
        "folders_checked": len(folders),
        "added": added,
        "skipped_incomplete": skipped_incomplete,
        "already_present": already_present,
        "prefs_updated": prefs_dirty,
    }


def _row_for_transcript_dir(output_dir: Path, base_name: str) -> Dict[str, str]:
    row: Dict[str, str] = {"name": base_name}
    stem = output_dir / base_name
    for col, suffix in (
        ("transcript_json", ".words.json"),
        ("transcript_srt", ".srt"),
        ("transcript_vtt", ".vtt"),
        ("transcript_txt", ".txt"),
    ):
        cand = stem.with_suffix(suffix)
        if cand.is_file():
            row[col] = str(cand)
    return row


def _strip_transcript_suffix(filename: str) -> str:
    lower = filename.lower()
    for suffix in (
        ".words.json",
        ".words.csv",
        ".words.vtt",
        ".words.srt",
        ".words.tsv",
        ".params.json",
        ".json",
        ".csv",
        ".vtt",
        ".srt",
        ".tsv",
        ".txt",
    ):
        if lower.endswith(suffix):
            return filename[: -len(suffix)]
    return Path(filename).stem


def get_transcript(
    prefs: Mapping[str, Any],
    recording: str,
    *,
    max_segments: int = 200,
) -> Optional[Dict[str, Any]]:
    """Load the active transcript for a recording path, transcript path, or base name."""
    ensure_repo_on_path()
    from scripts.gui.transcript_format import load_transcript

    raw = (recording or "").strip()
    if not raw:
        return None

    candidate_path = _host_path(raw)
    row: Optional[Dict[str, Any]] = None
    resolved_base = _strip_transcript_suffix(candidate_path.name)
    resolved_dir: Optional[Path] = None

    # 1. Direct transcript file path.
    if candidate_path.is_file() and candidate_path.suffix.lower() in (
        ".json",
        ".srt",
        ".vtt",
        ".txt",
    ):
        resolved_dir = candidate_path.parent
        row = _row_for_transcript_dir(resolved_dir, resolved_base)
        if not any(k.startswith("transcript_") for k in row):
            ext = candidate_path.suffix.lower()
            col = {
                ".json": "transcript_json",
                ".srt": "transcript_srt",
                ".vtt": "transcript_vtt",
                ".txt": "transcript_txt",
            }[ext]
            row[col] = str(candidate_path)

    # 2. Match against watch folders / filelists / output dirs.
    folders = resolve_watch_folders(prefs, enabled_only=False)
    if row is None:
        target_key = normalize_path_key(candidate_path)
        for folder in folders:
            if not folder.output_dir.is_dir():
                continue
            # Check filelist CSV first for exact recording path.
            csv_index = _load_csv_index(folder.csv_path)
            if target_key in csv_index:
                from scripts.transcript_outputs import base_name_from_row

                csv_row = csv_index[target_key]
                base = base_name_from_row(csv_row) or candidate_path.stem
                cand_row = _row_for_transcript_dir(folder.output_dir, base)
                for col in ("extracted_creation_time", "creation_time"):
                    if col in csv_row and pd.notna(csv_row[col]):
                        cand_row[col] = csv_row[col]
                if any(k.startswith("transcript_") for k in cand_row):
                    row = cand_row
                    resolved_base = base
                    resolved_dir = folder.output_dir
                    break
                # Fall back to stored transcript_* columns on the CSV row.
                row = csv_row
                resolved_base = base
                resolved_dir = folder.output_dir
                break

            # Otherwise check by stem / base name directly in output_dir.
            for stem_try in (raw, candidate_path.stem, resolved_base):
                if not stem_try:
                    continue
                cand_row = _row_for_transcript_dir(folder.output_dir, stem_try)
                if any(k.startswith("transcript_") for k in cand_row):
                    row = cand_row
                    resolved_base = stem_try
                    resolved_dir = folder.output_dir
                    break
            if row is not None:
                break

    if row is None:
        return None

    doc = load_transcript(row)
    if doc is None:
        return None

    total_segments = len(doc.segments)
    cap = max(1, int(max_segments))
    shown_segments = doc.segments[:cap]
    lines = [f"{format_hms(seg.start)}  {seg.text.strip()}" for seg in shown_segments]
    plain_text = (
        doc.plain_text.strip()
        if doc.plain_only
        else " ".join(seg.text.strip() for seg in doc.segments if seg.text.strip())
    )

    return {
        "base_name": resolved_base,
        "output_dir": str(resolved_dir) if resolved_dir else "",
        "source": doc.source,
        "language": doc.language or "",
        "plain_only": doc.plain_only,
        "recording_start": doc.recording_start,
        "total_segments": total_segments,
        "truncated": total_segments > cap,
        "plain_text": plain_text,
        "segment_lines": lines,
    }


def _snippet(text: str, pos: int, length: int, radius: int = 80) -> str:
    start = max(0, pos - radius)
    end = min(len(text), pos + length + radius)
    piece = re.sub(r"\s+", " ", text[start:end]).strip()
    if start > 0:
        piece = "…" + piece
    if end < len(text):
        piece = piece + "…"
    return piece


def _search_archive_db(
    db_path: Path,
    query: str,
    limit: int,
) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    if not db_path.is_file():
        return None, []
    exported_at: Optional[str] = None
    hits: List[Dict[str, Any]] = []
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cur = conn.cursor()
        try:
            row = cur.execute("SELECT value FROM meta WHERE key = 'exported_at'").fetchone()
            if row and row[0]:
                exported_at = str(row[0])
        except sqlite3.OperationalError:
            pass
        if not exported_at:
            try:
                row = cur.execute("SELECT MAX(exported_at) FROM recordings").fetchone()
                if row and row[0]:
                    exported_at = str(row[0])
            except sqlite3.OperationalError:
                pass

        escaped = '"' + query.replace('"', '""') + '"'
        sql = """
            SELECT r.source, r.base, r.start, s.start_s, s.text
            FROM segments_fts f
            JOIN segments s ON s.id = f.rowid
            JOIN recordings r ON r.id = s.recording_id
            WHERE segments_fts MATCH ?
            ORDER BY r.start DESC, s.idx ASC
            LIMIT ?
        """
        rows = cur.execute(sql, (escaped, int(limit))).fetchall()
        for source, base, rec_start, seg_start, text in rows:
            dt = datetime.fromtimestamp(float(rec_start)) if rec_start else None
            hits.append(
                {
                    "source": str(source or ""),
                    "base_name": str(base or ""),
                    "recorded_at": dt,
                    "start_s": float(seg_start or 0.0),
                    "snippet": re.sub(r"\s+", " ", str(text or "")).strip(),
                }
            )
    except sqlite3.Error:
        return exported_at, hits
    finally:
        conn.close()
    return exported_at, hits


def search_transcripts(
    prefs: Mapping[str, Any],
    query: str,
    *,
    limit: int = 30,
    archive_db: Optional[Path] = None,
) -> Dict[str, Any]:
    """Search active ``.txt`` transcripts and (when set) ``TRANSCRIPT_ARCHIVE_DB``."""
    needle = (query or "").strip()
    if not needle:
        raise ValueError("Search query must not be empty.")
    needle_lower = needle.lower()
    cap = max(1, int(limit))

    folders = resolve_watch_folders(prefs, enabled_only=True)
    seen_dirs: set[str] = set()
    live_hits: List[Dict[str, Any]] = []

    for folder in folders:
        if not folder.output_dir.is_dir():
            continue
        dir_key = normalize_audio_dir(folder.output_dir)
        if dir_key in seen_dirs:
            continue
        seen_dirs.add(dir_key)

        try:
            txt_files = [
                p
                for p in folder.output_dir.iterdir()
                if p.is_file()
                and p.name.lower().endswith(".txt")
                and not p.name.lower().endswith(".words.txt")
            ]
        except OSError:
            continue

        txt_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for txt_path in txt_files:
            try:
                content = txt_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            pos = content.lower().find(needle_lower)
            if pos < 0:
                continue
            try:
                mtime_dt = datetime.fromtimestamp(txt_path.stat().st_mtime)
            except OSError:
                mtime_dt = None
            live_hits.append(
                {
                    "format_id": folder.format_id,
                    "base_name": txt_path.stem,
                    "path": str(txt_path),
                    "mtime": mtime_dt,
                    "snippet": _snippet(content, pos, len(needle)),
                }
            )

    live_hits.sort(
        key=lambda h: (1, 0.0) if h["mtime"] is None else (0, -h["mtime"].timestamp())
    )
    total_live = len(live_hits)
    live_hits = live_hits[:cap]

    env_db = os.environ.get("TRANSCRIPT_ARCHIVE_DB", "").strip()
    db_path = archive_db if archive_db is not None else (_host_path(env_db) if env_db else None)
    archive_exported_at: Optional[str] = None
    archive_hits: List[Dict[str, Any]] = []
    if db_path is not None and db_path.is_file():
        archive_exported_at, archive_hits = _search_archive_db(db_path, needle, cap)

    return {
        "query": needle,
        "live_total": total_live,
        "live_hits": live_hits,
        "archive_path": str(db_path) if (db_path is not None and db_path.is_file()) else None,
        "archive_exported_at": archive_exported_at,
        "archive_hits": archive_hits,
    }
