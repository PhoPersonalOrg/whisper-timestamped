"""
Extract creation_time / duration into a file-list CSV for audio exports.

Adds/overwrites columns:
  - extracted_creation_time
  - duration (seconds)
  - duration_hms
  - is_duplicate (True for non-keepers that share the same
    extracted_creation_time + duration + size_mb; keeper is False)

Also sets each media file's Windows "Date created" / Creation Time (the
column sortable in Explorer) to the probed recording creation_time when present.

If the input CSV is missing, builds it from --audio-dir via the selected
``RecordingsFormat`` (see ``--format`` / auto-detect). Format-specific
layouts (Just Press Record date folders, Voice Memos ``YYYYMMDD HHMMSS``
filenames, etc.) supply transcript ``name`` and wall-clock creation time;
other layouts fall back to ffprobe ``format.tags.creation_time`` (UTC -> --tz).

After probing, flags content duplicates that match on creation time, duration,
and size_mb. Within each group, keeps the row with extracted_creation_time
present and the longest duration; marks the rest as duplicates. Prints each
duplicate group. Pass --move-duplicates to move non-keepers into
--audio-dir/_DUP/ (created as needed).

Duration fields are optional: missing values leave empty cells (no failure).

Example:
```bash
./.venv/Scripts/python.exe scripts/iOSWhisperAppHelpers/extract_m4a_creation_times.py
./.venv/Scripts/python.exe scripts/iOSWhisperAppHelpers/extract_m4a_creation_times.py --format voice_memos
./.venv/Scripts/python.exe scripts/iOSWhisperAppHelpers/extract_m4a_creation_times.py --move-duplicates
```
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import threading
from ctypes import wintypes
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

from whisper_timestamped.path_keys import normalize_path_key
from whisper_timestamped.recording_formats import (
    DUP_DIR_NAME,
    RecordingsFormat,
    detect_format,
    get_format,
    list_format_ids,
    parse_just_press_record_path,  # re-export for callers
)
from whisper_timestamped.recording_formats.base import FILELIST_COLUMNS

DEFAULT_TZ = "America/Los_Angeles"
_DEFAULT_FORMAT = get_format("ios_whisper_app")
DEFAULT_AUDIO_DIR = _DEFAULT_FORMAT.default_recordings_dir
DEFAULT_CSV_PATH = _DEFAULT_FORMAT.default_filelist_csv_path(
    datetime.now(ZoneInfo(DEFAULT_TZ)).replace(tzinfo=None)
)
COL_CREATION = "extracted_creation_time"
COL_DURATION_SEC = "duration (seconds)"
COL_DURATION_HMS = "duration_hms"
COL_IS_DUPLICATE = "is_duplicate"
COL_SIZE_MB = "size_mb"
AUDIO_EXTENSIONS = (".m4a", ".caf")

# Windows FILETIME: 100-ns intervals since 1601-01-01; Unix epoch offset.
_EPOCH_AS_FILETIME = 116444736000000000
_FILETIME_TICKS_PER_SECOND = 10_000_000
_FILE_READ_ATTRIBUTES = 0x80
_FILE_WRITE_ATTRIBUTES = 0x100
_FILE_SHARE_READ = 0x1
_FILE_SHARE_WRITE = 0x2
_FILE_SHARE_DELETE = 0x4
_OPEN_EXISTING = 3
_FILE_ATTRIBUTE_NORMAL = 0x80
_INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value


class ScanCancelled(Exception):
    """Raised when a scan is aborted before the filelist CSV is written."""


def resolve_audio_path(
    row: pd.Series,
    audio_dir: Path,
) -> Optional[Path]:
    """Prefer existing full_path; else audio_dir / name."""
    full_path_raw = row.get("full_path")
    if pd.notna(full_path_raw) and str(full_path_raw).strip():
        candidate = Path(str(full_path_raw).strip())
        if candidate.is_file():
            return candidate
    ## END if full_path present....

    name_raw = row.get("name")
    if pd.notna(name_raw) and str(name_raw).strip():
        candidate = audio_dir / str(name_raw).strip()
        if candidate.is_file():
            return candidate
    ## END if name present....

    return None


def probe_format_metadata(
    path: Path,
) -> Tuple[Optional[datetime], Optional[float]]:
    """
    Return (creation_time_utc, duration_seconds) from ffprobe format JSON.

    Either field may be None if missing or unparseable; never raises for that.
    """
    probe_kwargs: dict = {"text": True}
    if sys.platform == "win32":
        probe_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    ## END if win32....

    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                str(path),
            ],
            **probe_kwargs,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"  ! ffprobe failed for {path.name}: {exc}")
        return None, None

    fmt = json.loads(out).get("format") or {}
    tags = fmt.get("tags") or {}

    utc_dt: Optional[datetime] = None
    raw_ct = tags.get("creation_time")
    if raw_ct:
        cleaned = str(raw_ct).strip().replace("Z", "+00:00")
        try:
            utc_dt = datetime.fromisoformat(cleaned)
        except ValueError:
            print(f"  ! Unparseable creation_time for {path.name}: {raw_ct!r}")
    ## END if raw_ct....

    duration_sec: Optional[float] = None
    raw_dur = fmt.get("duration")
    if raw_dur is not None and str(raw_dur).strip() != "":
        try:
            duration_sec = float(raw_dur)
        except (TypeError, ValueError):
            print(f"  ! Unparseable duration for {path.name}: {raw_dur!r}")
    ## END if raw_dur....

    return utc_dt, duration_sec


def utc_to_local_str(utc_dt: datetime, tz_name: str) -> str:
    """Convert aware UTC datetime to naive local YYYY-MM-DD HH:MM:SS."""
    if utc_dt.tzinfo is None:
        utc_dt = utc_dt.replace(tzinfo=ZoneInfo("UTC"))
    local = utc_dt.astimezone(ZoneInfo(tz_name)).replace(tzinfo=None)
    return local.strftime("%Y-%m-%d %H:%M:%S")


def local_str_to_utc(local_str: str, tz_name: str) -> datetime:
    """Parse naive YYYY-MM-DD HH:MM:SS as tz_name local, return aware UTC."""
    naive = datetime.strptime(local_str, "%Y-%m-%d %H:%M:%S")
    local = naive.replace(tzinfo=ZoneInfo(tz_name))
    return local.astimezone(ZoneInfo("UTC"))


def format_duration_seconds(duration_sec: float) -> str:
    return f"{duration_sec:.3f}"


def format_duration_hms(duration_sec: float) -> str:
    total = int(duration_sec)  # floor
    hours = total // 3600
    minutes = (total % 3600) // 60
    seconds = total % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _datetime_to_filetime(utc_dt: datetime) -> wintypes.FILETIME:
    """Convert aware (or naive-as-UTC) datetime to Windows FILETIME."""
    if utc_dt.tzinfo is None:
        utc_dt = utc_dt.replace(tzinfo=ZoneInfo("UTC"))
    timestamp = int(utc_dt.timestamp() * 10_000_000) + _EPOCH_AS_FILETIME
    return wintypes.FILETIME(timestamp & 0xFFFFFFFF, timestamp >> 32)


def set_windows_creation_time(path: Path, utc_dt: datetime) -> None:
    """
    Set Windows Explorer "Date created" (Creation Time); leave atime/mtime alone.

    Skips ``SetFileTime`` when the file's creation time already matches *utc_dt*
    within one second, so a rescan does not rewrite timestamps or wake watchers.
    Raises OSError on failure. Only supported on win32.
    """
    if sys.platform != "win32":
        raise OSError("set_windows_creation_time is only supported on Windows")

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    creation = _datetime_to_filetime(utc_dt)
    handle = kernel32.CreateFileW(
        str(path),
        _FILE_READ_ATTRIBUTES | _FILE_WRITE_ATTRIBUTES,
        _FILE_SHARE_READ | _FILE_SHARE_WRITE | _FILE_SHARE_DELETE,
        None,
        _OPEN_EXISTING,
        _FILE_ATTRIBUTE_NORMAL,
        None,
    )
    if handle == _INVALID_HANDLE_VALUE:
        raise ctypes.WinError(ctypes.get_last_error())

    try:
        existing = wintypes.FILETIME()
        if kernel32.GetFileTime(handle, ctypes.byref(existing), None, None):
            target = (int(creation.dwHighDateTime) << 32) | int(creation.dwLowDateTime)
            current = (int(existing.dwHighDateTime) << 32) | int(existing.dwLowDateTime)
            if abs(target - current) <= _FILETIME_TICKS_PER_SECOND:
                return
            ## END if already matches....
        ## END if GetFileTime....

        ok = kernel32.SetFileTime(handle, ctypes.byref(creation), None, None)
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel32.CloseHandle(handle)


def build_file_list_from_audio_dir(audio_dir: Path, csv_path: Path, tz_name: str, fmt: Optional[RecordingsFormat] = None) -> int:
    """
    Scan audio_dir via *fmt* (or auto-detect / ios_whisper_app) and write CSV.

    When *csv_path* already exists, keep prior rows for paths still on disk
    (including extracted metadata and transcript columns), add rows only for
    newly discovered files, and drop rows whose files are gone. Returns the
    number of rows written.
    """
    if fmt is None:
        fmt = detect_format(audio_dir) or get_format("ios_whisper_app")
    ## END if fmt is None....

    prev_df: Optional[pd.DataFrame] = None
    if csv_path.is_file():
        try:
            prev_df = pd.read_csv(csv_path)
        except (OSError, pd.errors.ParserError, UnicodeDecodeError):
            prev_df = None
        ## END try read previous CSV....
    ## END if csv_path.is_file()....

    if prev_df is None:
        try:
            n = fmt.ensure_filelist_csv(
                csv_path=csv_path,
                recordings_dir=audio_dir,
                tz_name=tz_name,
            )
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

        print(f"Built file-list CSV ({n} rows) [{fmt.id}] -> {csv_path}")
        return n
    ## END if prev_df is None....

    if not audio_dir.is_dir():
        raise SystemExit(f"Audio directory not found: {audio_dir}")
    paths = fmt.discover_media(audio_dir)
    if not paths:
        exts = ", ".join(fmt.media_extensions)
        raise SystemExit(f"No media files ({exts}) found in: {audio_dir}")

    prev_by_key: Dict[str, Dict[str, Any]] = {}
    if "full_path" in prev_df.columns:
        for _, prow in prev_df.iterrows():
            fp = _cell_str(prow.get("full_path"))
            if fp:
                prev_by_key[normalize_path_key(fp)] = prow.to_dict()
            ## END if fp....
        ## END for _, prow in prev_df.iterrows()...

    rows: list[Dict[str, Any]] = []
    added = 0
    for path in paths:
        key = normalize_path_key(path)
        existing = prev_by_key.get(key)
        if existing is not None:
            rows.append(existing)
        else:
            rows.append(fmt.build_filelist_row(path, tz_name=tz_name))
            added += 1
        ## END if existing is not None....
    ## END for path in paths...

    columns: list[str] = list(FILELIST_COLUMNS)
    for col in fmt.extra_filelist_columns:
        if col not in columns:
            columns.append(col)
        ## END if col not in columns....
    ## END for col in fmt.extra_filelist_columns...

    for col in prev_df.columns:
        if col not in columns:
            columns.append(col)
        ## END if col not in columns....
    ## END for col in prev_df.columns...

    for row in rows:
        for col in row:
            if col not in columns:
                columns.append(col)
            ## END if col not in columns....
        ## END for col in row...
    ## END for row in rows...

    df = pd.DataFrame(rows, columns=columns)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False, encoding="utf-8")
    n = len(rows)
    print(f"Updated file-list CSV ({n} rows, {added} new) [{fmt.id}] -> {csv_path}")
    return n


def _cell_str(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if pd.isna(value):
        return ""
    return str(value).strip()


def _parse_float_or_neg_inf(value: object) -> float:
    raw = _cell_str(value)
    if not raw:
        return float("-inf")
    try:
        return float(raw)
    except (TypeError, ValueError):
        return float("-inf")


def _duplicate_key_series(df: pd.DataFrame) -> pd.Series:
    """
    Key for duplicate grouping: creation_time|duration|size_mb.

    Empty string when any field is missing (those rows never join a group).
    """
    ct = (
        df[COL_CREATION].map(_cell_str)
        if COL_CREATION in df.columns
        else pd.Series([""] * len(df), index=df.index)
    )
    dur = (
        df[COL_DURATION_SEC].map(_cell_str)
        if COL_DURATION_SEC in df.columns
        else pd.Series([""] * len(df), index=df.index)
    )
    size_mb = (
        df[COL_SIZE_MB].map(_cell_str)
        if COL_SIZE_MB in df.columns
        else pd.Series([""] * len(df), index=df.index)
    )
    valid = ct.ne("") & dur.ne("") & size_mb.ne("")
    key = ct + "|" + dur + "|" + size_mb
    return key.where(valid, "")


def _keeper_sort_key(row: pd.Series) -> Tuple[int, float, float, int, int, str]:
    """
    Prefer has extracted_creation_time, then longest duration, then size_mb,
    then fewer 'recovered_' prefixes / shorter name (stable).
    """
    has_ct = 1 if _cell_str(row.get(COL_CREATION)) else 0
    duration = _parse_float_or_neg_inf(row.get(COL_DURATION_SEC))
    size_mb = _parse_float_or_neg_inf(row.get(COL_SIZE_MB))
    name = _cell_str(row.get("name"))
    recovered_depth = name.lower().count("recovered_")
    return (has_ct, duration, size_mb, -recovered_depth, -len(name), name)


def choose_keeper_index(group: pd.DataFrame) -> object:
    """Return the index label of the preferred keeper row in group."""
    best_idx = group.index[0]
    best_key = _keeper_sort_key(group.loc[best_idx])
    for idx in group.index[1:]:
        key = _keeper_sort_key(group.loc[idx])
        if key > best_key:
            best_key = key
            best_idx = idx
        ## END if key > best_key....
    ## END for idx in group.index[1:]....

    return best_idx


def mark_creation_time_duplicates(df: pd.DataFrame) -> Tuple[int, int]:
    """
    Set is_duplicate from matching (creation_time, duration, size_mb).

    Rows are duplicates IFF they share the same non-empty triple. Within each
    group of size >= 2, the keeper (has creation_time, longest duration) is
    False; all other members are True. Returns (dup_groups, dup_rows).
    """
    key = _duplicate_key_series(df)
    is_dup = pd.Series(False, index=df.index)
    dup_groups = 0

    for group_key, group in df.groupby(key, sort=False):
        if not group_key or len(group) < 2:
            continue
        ## END if singleton or empty key....

        dup_groups += 1
        keeper_idx = choose_keeper_index(group)
        for idx in group.index:
            if idx != keeper_idx:
                is_dup.loc[idx] = True
            ## END if idx != keeper_idx....
        ## END for idx in group.index....
    ## END for group_key, group in df.groupby(key, sort=False)....

    df[COL_IS_DUPLICATE] = is_dup
    dup_rows = int(is_dup.sum())
    return dup_groups, dup_rows


def print_creation_time_duplicates(df: pd.DataFrame) -> None:
    """Print every group that shares creation_time + duration + size_mb."""
    key = _duplicate_key_series(df)
    counts = key[key != ""].value_counts()
    dup_keys = sorted(k for k, n in counts.items() if n >= 2)
    if not dup_keys:
        print("No creation-time duplicate groups.")
        return
    ## END if not dup_keys....

    print(f"Creation-time duplicate groups: {len(dup_keys)}")
    print()
    for group_key in dup_keys:
        group = df[key == group_key]
        creation_time, duration, size_mb = group_key.split("|", 2)
        print(
            f"* {creation_time}  dur={duration}  size_mb={size_mb}  "
            f"(x{len(group)})"
        )
        keeper_idx = choose_keeper_index(group)
        # Keeper first, then others by name.
        ordered = pd.concat(
            [
                group.loc[[keeper_idx]],
                group.drop(index=keeper_idx).sort_values(
                    by="name", key=lambda s: s.map(_cell_str)
                ),
            ]
        )
        for idx, row in ordered.iterrows():
            label = "KEEP  " if idx == keeper_idx else "DUP   "
            name = _cell_str(row.get("name")) or "?"
            parts = [f"    {label}{name}"]
            ct_raw = row.get(COL_CREATION)
            if _cell_str(ct_raw):
                parts.append(f"extracted_creation_time={_cell_str(ct_raw)}")
            ## END if creation_time present....

            size_raw = row.get("size_bytes")
            if _cell_str(size_raw):
                parts.append(f"size_bytes={_cell_str(size_raw)}")
            ## END if size_bytes present....

            dur_raw = row.get(COL_DURATION_SEC)
            if _cell_str(dur_raw):
                parts.append(f"dur={_cell_str(dur_raw)}")
            ## END if duration present....

            print("  ".join(parts))
        ## END for idx, row in ordered.iterrows()....

        print()
    ## END for group_key in dup_keys....


def _unique_dest_path(dest_dir: Path, filename: str) -> Path:
    """Return dest_dir/filename, or dest_dir/stem_N.suffix if that name exists."""
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate
    ## END if not candidate.exists....

    stem = Path(filename).stem
    suffix = Path(filename).suffix
    n = 2
    while True:
        candidate = dest_dir / f"{stem}_{n}{suffix}"
        if not candidate.exists():
            return candidate
        ## END if not candidate.exists....

        n += 1
    ## END while True....


def move_duplicates_to_dup_dir(
    df: pd.DataFrame,
    audio_dir: Path,
) -> Tuple[int, int, int]:
    """
    Move is_duplicate rows into audio_dir/_DUP/.

    Updates full_path (and name if renamed for collision) on moved rows.
    Returns (moved, skipped, fail).
    """
    if COL_IS_DUPLICATE not in df.columns:
        return 0, 0, 0
    ## END if COL_IS_DUPLICATE not in df.columns....

    dup_dir = audio_dir / DUP_DIR_NAME
    dup_dir_resolved = dup_dir.resolve()
    moved = 0
    skipped = 0
    fail = 0

    dup_mask = df[COL_IS_DUPLICATE].fillna(False).astype(bool)
    if not dup_mask.any():
        print(f"No duplicates to move -> {dup_dir}")
        return 0, 0, 0
    ## END if not dup_mask.any()....

    dup_dir.mkdir(parents=True, exist_ok=True)
    print(f"Moving duplicates -> {dup_dir}")

    for idx in df.index[dup_mask]:
        row = df.loc[idx]
        source = resolve_audio_path(row, audio_dir)
        if source is None:
            name = row.get("name", "?")
            print(f"  ! Skip missing duplicate name={name!r}")
            skipped += 1
            continue
        ## END if source is None....

        try:
            source_resolved = source.resolve()
        except OSError as exc:
            print(f"  ! Resolve failed for {source}: {exc}")
            fail += 1
            continue
        ## END try resolve....

        if source_resolved.parent == dup_dir_resolved or dup_dir_resolved in source_resolved.parents:
            print(f"  ~ Already in {DUP_DIR_NAME}/: {source.name}")
            skipped += 1
            continue
        ## END if already under _DUP....

        dest = _unique_dest_path(dup_dir, source.name)
        try:
            source.rename(dest)
        except OSError as exc:
            print(f"  ! Move failed {source.name} -> {dest.name}: {exc}")
            fail += 1
            continue
        ## END try rename....

        df.at[idx, "full_path"] = str(dest)
        if "name" in df.columns:
            df.at[idx, "name"] = dest.name
        ## END if name column....

        moved += 1
        if dest.name != source.name:
            print(f"  moved {source.name} -> {DUP_DIR_NAME}/{dest.name}")
        else:
            print(f"  moved {source.name} -> {DUP_DIR_NAME}/")
        ## END if dest.name != source.name....
    ## END for idx in df.index[dup_mask]....

    print(f"moved={moved} skipped={skipped} fail={fail} -> {dup_dir}")
    return moved, skipped, fail


def extract_for_csv(
    csv_path: Path,
    output_path: Path,
    audio_dir: Path,
    tz_name: str,
    move_duplicates: bool = False,
    fmt: Optional[RecordingsFormat] = None,
    *,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[int, int, int, int, int, int, int, int, int, int, int, int, int]:
    """
    Probe each row, set Windows creation time when present, write CSV columns.

    Rows that already have ``extracted_creation_time`` and
    ``duration (seconds)`` and whose ``size_bytes`` matches the file on disk
    are reused without calling ``ffprobe`` or ``set_windows_creation_time``.

    When *cancel_event* is set, raises ``ScanCancelled`` before writing so a
    partial probe is not persisted.

    Returns
    (probed, creation_ok, duration_ok, missing_file, ffprobe_fail,
     fs_set_ok, fs_set_fail, dup_groups, dup_rows, moved, skipped, fail, reused).
    """
    if cancel_event is not None and cancel_event.is_set():
        raise ScanCancelled("scan cancelled")
    if fmt is None:
        fmt = detect_format(audio_dir) or get_format("ios_whisper_app")
    ## END if fmt is None....

    df = pd.read_csv(csv_path)
    creations: list[str] = []
    durations_sec: list[str] = []
    durations_hms: list[str] = []
    size_updates: list[Tuple[object, int]] = []
    probed = 0
    reused = 0
    creation_ok = 0
    duration_ok = 0
    missing_file = 0
    ffprobe_fail = 0
    fs_set_ok = 0
    fs_set_fail = 0

    for idx, row in df.iterrows():
        if cancel_event is not None and cancel_event.is_set():
            raise ScanCancelled("scan cancelled")
        path = resolve_audio_path(row, audio_dir)
        if path is None:
            name = row.get("name", "?")
            print(f"  ! Missing file for row name={name!r}")
            creations.append("")
            durations_sec.append("")
            durations_hms.append("")
            missing_file += 1
            continue
        ## END if path is None....

        actual_size: Optional[int] = None
        try:
            actual_size = int(path.stat().st_size)
        except OSError:
            actual_size = None
        ## END try stat....

        stored_size: Optional[int] = None
        raw_size = _cell_str(row.get("size_bytes"))
        if raw_size:
            try:
                stored_size = int(float(raw_size))
            except ValueError:
                stored_size = None
            ## END try parse size_bytes....
        ## END if raw_size....

        stored_ct = _cell_str(row.get(COL_CREATION))
        stored_dur = _cell_str(row.get(COL_DURATION_SEC))
        if stored_ct and stored_dur and actual_size is not None and stored_size == actual_size:
            creations.append(stored_ct)
            durations_sec.append(stored_dur)
            stored_hms = _cell_str(row.get(COL_DURATION_HMS))
            if not stored_hms:
                try:
                    stored_hms = format_duration_hms(float(stored_dur))
                except ValueError:
                    stored_hms = ""
                ## END try format_duration_hms....
            ## END if not stored_hms....
            durations_hms.append(stored_hms)
            creation_ok += 1
            duration_ok += 1
            reused += 1
            continue
        ## END if reuse cached row....

        if actual_size is not None and stored_size != actual_size:
            size_updates.append((idx, actual_size))
        ## END if size changed....

        probed += 1
        utc_dt, duration_sec = probe_format_metadata(path)
        format_creation = fmt.extract_creation_time(path, tz_name=tz_name)

        if utc_dt is None and duration_sec is None:
            # Likely ffprobe failure or empty format; count once when both absent
            # after a successful path resolve (probe already logged on failure).
            ffprobe_fail += 1

        if format_creation is not None:
            resolved_creation = format_creation
            if utc_dt is not None and fmt.id == "ios_whisper_app" and format_creation.endswith(":00"):
                probe_local = utc_to_local_str(utc_dt, tz_name)
                if probe_local[:16] == format_creation[:16]:
                    resolved_creation = probe_local
            creations.append(resolved_creation)
            creation_ok += 1
            if sys.platform == "win32":
                try:
                    set_windows_creation_time(
                        path, local_str_to_utc(resolved_creation, tz_name)
                    )
                    fs_set_ok += 1
                except OSError as exc:
                    print(f"  ! SetFileTime failed for {path.name}: {exc}")
                    fs_set_fail += 1
            ## END if win32....
        elif utc_dt is not None:
            creations.append(utc_to_local_str(utc_dt, tz_name))
            creation_ok += 1
            if sys.platform == "win32":
                try:
                    set_windows_creation_time(path, utc_dt)
                    fs_set_ok += 1
                except OSError as exc:
                    print(f"  ! SetFileTime failed for {path.name}: {exc}")
                    fs_set_fail += 1
            ## END if win32....
        else:
            creations.append("")
        ## END if format_creation / utc_dt....

        if duration_sec is not None:
            durations_sec.append(format_duration_seconds(duration_sec))
            durations_hms.append(format_duration_hms(duration_sec))
            duration_ok += 1
        else:
            durations_sec.append("")
            durations_hms.append("")
        ## END if duration_sec....
    ## END for idx, row in df.iterrows()...

    if cancel_event is not None and cancel_event.is_set():
        raise ScanCancelled("scan cancelled")

    if size_updates:
        if "size_bytes" not in df.columns:
            df["size_bytes"] = pd.NA
        if COL_SIZE_MB not in df.columns:
            df[COL_SIZE_MB] = ""
        df[COL_SIZE_MB] = df[COL_SIZE_MB].astype(object)
        for row_idx, new_size in size_updates:
            df.at[row_idx, "size_bytes"] = new_size
            df.at[row_idx, COL_SIZE_MB] = f"{new_size / 1_048_576:.3f}"
        ## END for row_idx, new_size in size_updates...

    df[COL_CREATION] = creations
    df[COL_DURATION_SEC] = durations_sec
    df[COL_DURATION_HMS] = durations_hms
    dup_groups, dup_rows = mark_creation_time_duplicates(df)
    print_creation_time_duplicates(df)

    moved = 0
    skipped = 0
    fail = 0
    if move_duplicates:
        moved, skipped, fail = move_duplicates_to_dup_dir(df, audio_dir)
    ## END if move_duplicates....

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    return (
        probed,
        creation_ok,
        duration_ok,
        missing_file,
        ffprobe_fail,
        fs_set_ok,
        fs_set_fail,
        dup_groups,
        dup_rows,
        moved,
        skipped,
        fail,
        reused,
    )


def _resolve_cli_format(
    format_id: Optional[str],
    audio_dir: Path,
) -> RecordingsFormat:
    if format_id:
        return get_format(format_id)
    detected = detect_format(audio_dir)
    if detected is not None:
        return detected
    return get_format("ios_whisper_app")


def main() -> None:
    known = ", ".join(list_format_ids())
    parser = argparse.ArgumentParser(
        description=(
            "Extract creation_time / duration columns into a file-list CSV "
            f"({COL_CREATION}, {COL_DURATION_SEC!r}, {COL_DURATION_HMS}, "
            f"{COL_IS_DUPLICATE}). "
            "If the input CSV is missing, builds it from --audio-dir using "
            "the selected recordings format (--format or auto-detect). "
            "Flags non-keeper rows that share the same non-empty "
            f"{COL_CREATION} + {COL_DURATION_SEC!r} + {COL_SIZE_MB} as "
            "duplicates (keeper prefers creation_time present and longest "
            "duration). Pass --move-duplicates to move non-keepers into "
            f"--audio-dir/{DUP_DIR_NAME}/. "
            "On Windows, also sets each file's Explorer Date created "
            "(Creation Time) column."
        )
    )
    parser.add_argument(
        "csv_path",
        type=Path,
        nargs="?",
        default=None,
        help=(
            "Input CSV (default: format's dated filelist path); "
            "created from --audio-dir if missing"
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (default: overwrite input in place)",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=None,
        help=(
            "Audio directory for missing-CSV bootstrap and when full_path "
            "is missing (default: selected format's default_recordings_dir)"
        ),
    )
    parser.add_argument(
        "--format",
        dest="format_id",
        default=None,
        help=f"Recordings format id (known: {known}); default: auto-detect",
    )
    parser.add_argument(
        "--tz",
        default=DEFAULT_TZ,
        help=f"Target timezone for extracted_creation_time (default: {DEFAULT_TZ})",
    )
    parser.add_argument(
        "--move-duplicates",
        action="store_true",
        help=(
            f"Move rows marked is_duplicate into --audio-dir/{DUP_DIR_NAME}/ "
            "(created as needed); keepers stay in place"
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Scan all enabled sources in a *.arm.config JSON file "
            "(multi-directory); writes csv_path back into the config"
        ),
    )
    args = parser.parse_args()

    if args.config is not None:
        from scripts.scan_from_config import main as scan_config_main

        raise SystemExit(
            scan_config_main([str(args.config), "--write-back"])
        )
    ## END if args.config....

    audio_dir_for_detect = args.audio_dir or DEFAULT_AUDIO_DIR
    fmt = _resolve_cli_format(args.format_id, audio_dir_for_detect)
    audio_dir: Path = args.audio_dir or fmt.default_recordings_dir
    csv_path: Path = args.csv_path or fmt.default_filelist_csv_path(
        datetime.now(ZoneInfo(args.tz)).replace(tzinfo=None)
    )
    output_path: Path = args.output if args.output is not None else csv_path

    if not csv_path.is_file():
        print(f"CSV not found: {csv_path}")
        print(f"Building from audio dir: {audio_dir} (format={fmt.id})")
        build_file_list_from_audio_dir(
            audio_dir=audio_dir,
            csv_path=csv_path,
            tz_name=args.tz,
            fmt=fmt,
        )
    ## END if not csv_path.is_file()....

    if sys.platform != "win32":
        print(
            "Warning: not Windows; filesystem creation times will not be updated."
        )

    print(f"Format: {fmt.id} ({fmt.label})")
    print(f"Input:  {csv_path}")
    print(f"Output: {output_path}")
    print(f"TZ:     {args.tz}")
    print(f"Move duplicates: {args.move_duplicates}")

    (
        probed,
        creation_ok,
        duration_ok,
        missing_file,
        ffprobe_fail,
        fs_set_ok,
        fs_set_fail,
        dup_groups,
        dup_rows,
        moved,
        skipped,
        fail,
        reused,
    ) = extract_for_csv(
        csv_path=csv_path,
        output_path=output_path,
        audio_dir=audio_dir,
        tz_name=args.tz,
        move_duplicates=args.move_duplicates,
        fmt=fmt,
    )

    print(
        f"Done. probed={probed} reused={reused} creation_ok={creation_ok} "
        f"duration_ok={duration_ok} missing_file={missing_file} "
        f"ffprobe_fail={ffprobe_fail} "
        f"fs_set_ok={fs_set_ok} fs_set_fail={fs_set_fail} "
        f"dup_groups={dup_groups} dup_rows={dup_rows} "
        f"moved={moved} skipped={skipped} fail={fail} -> {output_path}"
    )


if __name__ == "__main__":
    main()
