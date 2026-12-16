#!/usr/bin/env python3
"""Discover recordings lacking any Cohere transcript and re-transcribe them.

Scans GUI watch folders / sources (or an ``.arm.config``). A row is skipped
when a Cohere-family transcript exists in any candidate transcript folder
(active or archived); otherwise it is queued. Writes a resumable queue CSV,
then promotes archived Cohere under the write dir or re-runs inference.
"""

from __future__ import annotations

import argparse
import platform
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Keep Cohere-family detection importable without PyQt6 (tests / --from-queue).
# Mirrors scripts.gui.preferences.COHERE_LIKE_BACKENDS.
_IS_APPLE_SILICON = sys.platform == "darwin" and platform.machine() == "arm64"
COHERE_LIKE_BACKENDS = (
    "cohere",
    "cohere-transcribe",
    "mlx",
    "mlx-cohere",
    "mlx-audio",
)
DEFAULT_TRANSCRIBE_BACKEND = "mlx" if _IS_APPLE_SILICON else "cohere"
DEFAULT_TRANSCRIBE_MODEL = (
    "cohere-transcribe-2-8bit" if _IS_APPLE_SILICON else "cohere-transcribe-2"
)
DEFAULT_TRANSCRIBE_MODE = "verbatim"


def is_cohere_like_backend(backend: str | None) -> bool:
    return (backend or "").strip() in COHERE_LIKE_BACKENDS


from scripts.transcript_outputs import (
    VERSION_POLICY_SKIP_IF_EXISTS,
    base_name_from_row,
    csv_derived_output_dir,
    enrich_transcription_params,
    find_version_for_params,
    host_path,
    list_transcript_versions,
    load_transcription_params,
    params_fingerprint,
    promote_version_to_active,
)
from whisper_timestamped.app_config import (
    SourceSpec,
    fill_missing_output_dirs,
    load_app_config,
    normalize_audio_dir,
    resolve_source_output_dir,
    sources_to_watch_folders,
)
from whisper_timestamped.recording_formats import get_format
from whisper_timestamped.recording_formats.completeness import (
    normalize_watch_folders,
    output_dir_for_format,
)
from whisper_timestamped.recording_formats.registry import canonical_format_id

QUEUE_COLUMNS: Tuple[str, ...] = (
    "full_path",
    "name",
    "format_id",
    "output_dir",
    "old_backend",
    "old_model",
    "old_params_hash",
    "action",
    "promote_hash",
    "reprocess_status",
    "reprocess_error",
    "reprocess_started_at",
    "reprocess_finished_at",
)

STATUS_PENDING = "pending"
STATUS_DONE = "done"
STATUS_SKIPPED = "skipped"
STATUS_FAILED = "failed"

ACTION_RETRANSCRIBE = "retranscribe"
ACTION_PROMOTE = "promote"

DEFAULT_QUEUE_CSV = Path("filelists") / "reprocess_non_cohere_queue.csv"


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def target_run_params(
    *,
    backend: str = DEFAULT_TRANSCRIBE_BACKEND,
    model_name: str = DEFAULT_TRANSCRIBE_MODEL,
    cohere_transcript_mode: str = DEFAULT_TRANSCRIBE_MODE,
) -> Dict[str, Any]:
    """Canonical params used to detect / create the target Cohere version."""
    return enrich_transcription_params(
        {
            "backend": backend,
            "model_name": model_name,
            "crisper_mode": "",
            "crisper_runtime": "auto",
            "cohere_transcript_mode": cohere_transcript_mode,
            "language": "en",
            "vad": "silero",
            "remove_empty_words": True,
            "hotwords": [],
            "initial_prompt": None,
        }
    )


def _dedupe_existing_dirs(dirs: Sequence[Path]) -> List[Path]:
    out: List[Path] = []
    seen: set[str] = set()
    for raw in dirs:
        try:
            p = host_path(raw)
            if not p.is_dir():
                continue
            key = str(p.resolve()).replace("\\", "/").lower()
        except OSError:
            continue
        if key in seen:
            continue
        seen.add(key)
        out.append(p.resolve())
    ## END for raw in dirs....

    return out


def iter_cohere_versions(
    search_dirs: Sequence[Path],
    base_name: str,
) -> List[Tuple[Path, Any]]:
    """``(output_dir, VersionInfo)`` for every Cohere-like version under *search_dirs*."""
    hits: List[Tuple[Path, Any]] = []
    for output_dir in _dedupe_existing_dirs(search_dirs):
        for ver in list_transcript_versions(output_dir, base_name):
            backend = str((ver.params or {}).get("backend") or "").strip()
            if is_cohere_like_backend(backend):
                hits.append((output_dir, ver))
            ## END if cohere-like....
        ## END for ver....
    ## END for output_dir....

    return hits


def candidate_transcript_dirs(
    *,
    write_output_dir: Path,
    audio_dir: Path,
    format_id: str,
    filelist_csv: Optional[Path],
    prefs_output_dir: Optional[Path] = None,
) -> List[Path]:
    """All folders to search for an existing Cohere transcript for a source."""
    dirs: List[Path] = [write_output_dir, audio_dir / "transcriptions"]
    try:
        fmt = get_format(canonical_format_id(format_id) or format_id)
        if fmt.default_output_dir is not None:
            dirs.append(Path(fmt.default_output_dir))
        dirs.append(output_dir_for_format(fmt, audio_dir))
    except KeyError:
        pass
    if filelist_csv is not None:
        dirs.append(csv_derived_output_dir(filelist_csv))
    if prefs_output_dir is not None and str(prefs_output_dir).strip():
        dirs.append(Path(prefs_output_dir))
    return _dedupe_existing_dirs(dirs)


def decide_queue_action(
    output_dir: Path,
    base_name: str,
    *,
    target_params: Mapping[str, Any],
    search_dirs: Optional[Sequence[Path]] = None,
) -> Optional[Dict[str, str]]:
    """Return a queue-row action dict, or ``None`` if no reprocess is needed.

    Searches *search_dirs* (default: just *output_dir*). If any Cohere-family
    transcript exists in any of those folders (active or archived), skip
    re-inference — promote when an archived Cohere version lives under the
    write *output_dir*. Otherwise queue a retranscribe (including never
    transcribed).
    """
    dirs = list(search_dirs) if search_dirs is not None else [output_dir]
    write_dir = host_path(output_dir)
    try:
        write_dir = write_dir.resolve()
    except OSError:
        pass

    cohere_hits = iter_cohere_versions(dirs, base_name)
    params = load_transcription_params(write_dir, base_name) or {}
    backend = str(params.get("backend") or "").strip()
    old_model = str(params.get("model_name") or "").strip()
    old_hash = str(params.get("params_hash") or "").strip() or (
        params_fingerprint(params) if params else "legacy"
    )

    if cohere_hits:
        # Free promote: archived Cohere under the write dir → make it active.
        for hit_dir, ver in cohere_hits:
            try:
                same_write = hit_dir.resolve() == write_dir
            except OSError:
                same_write = hit_dir == write_dir
            if same_write and not ver.is_active:
                return {
                    "old_backend": backend,
                    "old_model": old_model,
                    "old_params_hash": old_hash,
                    "action": ACTION_PROMOTE,
                    "promote_hash": ver.params_hash,
                    "reprocess_status": STATUS_PENDING,
                    "reprocess_error": "",
                    "reprocess_started_at": "",
                    "reprocess_finished_at": "",
                }
            ## END if archived cohere in write dir....
        ## END for hit_dir, ver....

        return None
    ## END if cohere_hits....

    matching = find_version_for_params(write_dir, base_name, target_params)
    if matching is not None and matching.is_active:
        return None
    if matching is not None and not matching.is_active:
        return {
            "old_backend": backend,
            "old_model": old_model,
            "old_params_hash": old_hash,
            "action": ACTION_PROMOTE,
            "promote_hash": matching.params_hash,
            "reprocess_status": STATUS_PENDING,
            "reprocess_error": "",
            "reprocess_started_at": "",
            "reprocess_finished_at": "",
        }

    return {
        "old_backend": backend,
        "old_model": old_model,
        "old_params_hash": old_hash,
        "action": ACTION_RETRANSCRIBE,
        "promote_hash": "",
        "reprocess_status": STATUS_PENDING,
        "reprocess_error": "",
        "reprocess_started_at": "",
        "reprocess_finished_at": "",
    }


def _truthy_duplicate(value: Any) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    if value is True:
        return True
    return str(value).strip().lower() in ("true", "1", "yes")


def _inventory_from_filelist(csv_path: Path) -> List[Dict[str, str]]:
    if not csv_path.is_file():
        return []
    df = pd.read_csv(csv_path)
    if "full_path" not in df.columns:
        return []
    rows: List[Dict[str, str]] = []
    for _, row in df.iterrows():
        if "is_duplicate" in df.columns and _truthy_duplicate(row.get("is_duplicate")):
            continue
        full_path = str(row.get("full_path") or "").strip()
        if not full_path:
            continue
        name = ""
        if "name" in df.columns:
            name = str(row.get("name") or "").strip()
        if not name:
            name = Path(full_path).name
        rows.append({"full_path": full_path, "name": name})
    ## END for _, row in df.iterrows()....

    return rows


def _inventory_from_media(format_id: str, audio_dir: Path) -> List[Dict[str, str]]:
    try:
        fmt = get_format(canonical_format_id(format_id) or format_id)
    except KeyError:
        return []
    rows: List[Dict[str, str]] = []
    for path in fmt.discover_media(audio_dir):
        rows.append(
            {
                "full_path": str(path),
                "name": fmt.transcript_name(path),
            }
        )
    ## END for path in fmt.discover_media....

    return rows


def _resolve_source_filelist(format_id: str, audio_dir: Path, csv_path: str = "") -> Optional[Path]:
    text = (csv_path or "").strip()
    if text:
        p = host_path(text)
        if p.is_file():
            return p.resolve()
    try:
        fmt = get_format(canonical_format_id(format_id) or format_id)
    except KeyError:
        return None
    candidate = fmt.resolve_watch_filelist_csv(audio_dir)
    if candidate.is_file():
        return candidate.resolve()
    return None


def _resolve_output_dir(
    format_id: str,
    audio_dir: Path,
    filelist_csv: Optional[Path],
    prefs_output_dir: Optional[Path] = None,
    source_default_output_dir: str = "",
) -> Path:
    # Per-source config wins over Settings fallback.
    raw = (source_default_output_dir or "").strip()
    if raw:
        provisional = SourceSpec(
            id="_",
            audio_dir=str(audio_dir),
            format_id=format_id or "ios_whisper_app",
            default_output_dir=raw,
        )
        resolved = resolve_source_output_dir(provisional)
        if resolved is not None:
            return host_path(resolved).resolve()
    if prefs_output_dir is not None and str(prefs_output_dir).strip():
        resolved = host_path(prefs_output_dir)
        return resolved.resolve() if resolved.exists() else resolved
    try:
        fmt = get_format(canonical_format_id(format_id) or format_id)
        out = output_dir_for_format(fmt, audio_dir)
        return host_path(out).resolve()
    except KeyError:
        pass
    if filelist_csv is not None:
        return host_path(csv_derived_output_dir(filelist_csv)).resolve()
    return host_path(audio_dir / "transcriptions").resolve()


def watch_specs_from_prefs(prefs: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Build enabled watch specs from GUI prefs (sources win over watch_folders)."""
    sources = prefs.get("sources") or {}
    if isinstance(sources, dict) and sources:
        fill_missing_output_dirs(
            sources,
            prefs_output_dir=prefs.get("transcribe_output_dir") or None,
        )
        folders = sources_to_watch_folders(sources)
        # Attach csv_path / default_output_dir from SourceSpec when present.
        by_path: Dict[str, SourceSpec] = {}
        for spec in sources.values():
            if isinstance(spec, SourceSpec) and spec.enabled and (spec.audio_dir or "").strip():
                by_path[normalize_audio_dir(spec.audio_dir)] = spec
        enriched: List[Dict[str, Any]] = []
        for folder in folders:
            item = dict(folder)
            key = normalize_audio_dir(item.get("path") or "")
            spec = by_path.get(key)
            item["csv_path"] = (spec.csv_path if spec is not None else "") or item.get(
                "csv_path", ""
            )
            item["default_output_dir"] = (
                (spec.default_output_dir if spec is not None else "")
                or item.get("default_output_dir", "")
            )
            enriched.append(item)
        if enriched:
            return enriched
    folders = normalize_watch_folders(prefs.get("watch_folders") or [])
    return [f for f in folders if f.get("enabled", True)]


def watch_specs_from_config(config_path: Path) -> List[Dict[str, Any]]:
    cfg = load_app_config(config_path)
    fill_missing_output_dirs(cfg.sources)
    specs: List[Dict[str, Any]] = []
    for spec in cfg.enabled_sources():
        audio = (spec.audio_dir or "").strip()
        if not audio:
            continue
        recursive = False
        try:
            recursive = bool(
                get_format(canonical_format_id(spec.format_id) or spec.format_id).nest_one_level
            )
        except KeyError:
            recursive = False
        specs.append(
            {
                "format_id": canonical_format_id(spec.format_id) or spec.format_id,
                "path": audio,
                "enabled": True,
                "recursive": recursive,
                "csv_path": spec.csv_path or "",
                "default_output_dir": spec.default_output_dir or "",
            }
        )
    ## END for spec in cfg.enabled_sources()....

    return specs


def discover_non_cohere_rows(
    watch_specs: Sequence[Mapping[str, Any]],
    *,
    target_params: Mapping[str, Any],
    prefs_output_dir: Optional[Path] = None,
) -> List[Dict[str, str]]:
    """Scan watch specs; queue rows with no Cohere transcript in any candidate folder."""
    found: List[Dict[str, str]] = []
    seen_keys: set[str] = set()

    for spec in watch_specs:
        if not spec.get("enabled", True):
            continue
        format_id = str(spec.get("format_id") or "").strip()
        path_raw = str(spec.get("path") or "").strip()
        if not format_id or not path_raw:
            continue
        audio_dir = host_path(path_raw)
        if not audio_dir.is_dir():
            print(f"  ~ Skipping missing watch dir: {audio_dir}")
            continue

        filelist = _resolve_source_filelist(
            format_id, audio_dir, str(spec.get("csv_path") or "")
        )
        if filelist is not None:
            inventory = _inventory_from_filelist(filelist)
            print(f"  · {format_id}: {len(inventory)} row(s) from {filelist.name}")
        else:
            inventory = _inventory_from_media(format_id, audio_dir)
            print(f"  · {format_id}: {len(inventory)} media file(s) under {audio_dir}")

        output_dir = _resolve_output_dir(
            format_id,
            audio_dir,
            filelist,
            prefs_output_dir=prefs_output_dir,
            source_default_output_dir=str(spec.get("default_output_dir") or ""),
        )
        search_dirs = candidate_transcript_dirs(
            write_output_dir=output_dir,
            audio_dir=audio_dir,
            format_id=format_id,
            filelist_csv=filelist,
            prefs_output_dir=prefs_output_dir,
        )

        for item in inventory:
            full_path = str(item.get("full_path") or "").strip()
            name = str(item.get("name") or "").strip() or Path(full_path).name
            base_name = base_name_from_row({"full_path": full_path, "name": name})
            if not base_name:
                continue
            key = f"{output_dir.resolve().as_posix()}::{base_name}"
            if key in seen_keys:
                continue
            seen_keys.add(key)

            action = decide_queue_action(
                output_dir,
                base_name,
                target_params=target_params,
                search_dirs=search_dirs,
            )
            if action is None:
                continue

            found.append(
                {
                    "full_path": full_path,
                    "name": name,
                    "format_id": format_id,
                    "output_dir": str(output_dir.resolve()),
                    **action,
                }
            )
        ## END for item in inventory....
    ## END for spec in watch_specs....

    return found


def empty_queue_df() -> pd.DataFrame:
    return pd.DataFrame(columns=list(QUEUE_COLUMNS))


def ensure_queue_columns(df: pd.DataFrame) -> pd.DataFrame:
    for col in QUEUE_COLUMNS:
        if col not in df.columns:
            df[col] = ""
        elif df[col].dtype != "object":
            df[col] = df[col].astype("object")
    return df[list(QUEUE_COLUMNS)]


def merge_queue_rows(
    existing: pd.DataFrame,
    discovered: Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    """Merge discovered rows into *existing*, preserving done/failed when same key."""
    df = ensure_queue_columns(existing.copy() if existing is not None else empty_queue_df())
    index_by_key: Dict[str, int] = {}
    for idx, row in df.iterrows():
        key = f"{row.get('output_dir', '')}::{base_name_from_row(row)}"
        index_by_key[key] = idx

    for item in discovered:
        row = {col: str(item.get(col, "") or "") for col in QUEUE_COLUMNS}
        key = f"{row['output_dir']}::{base_name_from_row(row)}"
        if key in index_by_key:
            idx = index_by_key[key]
            prev_status = str(df.at[idx, "reprocess_status"] or "").strip()
            for col in (
                "full_path",
                "name",
                "format_id",
                "output_dir",
                "old_backend",
                "old_model",
                "old_params_hash",
                "action",
                "promote_hash",
            ):
                df.at[idx, col] = row[col]
            if prev_status not in (STATUS_DONE, STATUS_SKIPPED, STATUS_FAILED, STATUS_PENDING):
                df.at[idx, "reprocess_status"] = STATUS_PENDING
            elif prev_status == "":
                df.at[idx, "reprocess_status"] = STATUS_PENDING
            # Keep prior status/error/timestamps for resume.
        else:
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
            index_by_key[key] = df.index[-1]
        ## END if key in index_by_key....
    ## END for item in discovered....

    return ensure_queue_columns(df)


def write_queue_csv(df: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = ensure_queue_columns(df)
    out.to_csv(path, index=False, encoding="utf-8")
    return path


def load_queue_csv(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        return empty_queue_df()
    return ensure_queue_columns(pd.read_csv(path))


def load_gui_prefs() -> Dict[str, Any]:
    """Load Audio Recording Manager QSettings prefs (requires PyQt6)."""
    from PyQt6.QtCore import QCoreApplication

    app = QCoreApplication.instance()
    if app is None:
        app = QCoreApplication([])
    app.setOrganizationName("whisper-timestamped")
    app.setApplicationName("AudioRecordingManager")
    from scripts.gui.preferences import load_prefs

    return load_prefs()


def _update_queue_row(
    df: pd.DataFrame,
    idx: Any,
    *,
    status: str,
    error: str = "",
    started: bool = False,
    finished: bool = False,
) -> None:
    df.at[idx, "reprocess_status"] = status
    if error:
        df.at[idx, "reprocess_error"] = error
    elif status == STATUS_DONE:
        df.at[idx, "reprocess_error"] = ""
    if started:
        df.at[idx, "reprocess_started_at"] = _now_iso()
    if finished:
        df.at[idx, "reprocess_finished_at"] = _now_iso()


def rows_to_process(df: pd.DataFrame, *, force_all: bool = False) -> List[Any]:
    indices: List[Any] = []
    for idx, row in df.iterrows():
        status = str(row.get("reprocess_status") or "").strip().lower()
        if force_all:
            if status != STATUS_SKIPPED:
                indices.append(idx)
            continue
        if status in (STATUS_PENDING, STATUS_FAILED, ""):
            indices.append(idx)
    return indices


def run_promote_rows(
    df: pd.DataFrame,
    indices: Sequence[Any],
    queue_path: Path,
) -> int:
    done = 0
    for idx in indices:
        row = df.loc[idx]
        if str(row.get("action") or "") != ACTION_PROMOTE:
            continue
        output_dir = host_path(str(row.get("output_dir") or ""))
        base_name = base_name_from_row(row)
        promote_hash = str(row.get("promote_hash") or "").strip()
        _update_queue_row(df, idx, status=STATUS_PENDING, started=True)
        write_queue_csv(df, queue_path)
        try:
            if not base_name or not promote_hash:
                raise ValueError("promote requires base_name and promote_hash")
            promote_version_to_active(output_dir, base_name, promote_hash)
            _update_queue_row(df, idx, status=STATUS_DONE, finished=True)
            done += 1
            print(f"  ✓ Promoted {base_name} ({promote_hash})")
        except Exception as exc:
            _update_queue_row(
                df, idx, status=STATUS_FAILED, error=str(exc), finished=True
            )
            print(f"  ✗ Promote failed {base_name}: {exc}")
        write_queue_csv(df, queue_path)
    ## END for idx in indices....

    return done


def run_retranscribe_groups(
    df: pd.DataFrame,
    indices: Sequence[Any],
    queue_path: Path,
    *,
    backend: str,
    model_name: str,
    cohere_transcript_mode: str,
) -> Tuple[int, int]:
    """Process retranscribe rows grouped by output_dir. Returns (done, failed)."""
    # Lazy: process_recordings pulls torch/whisper.
    from scripts.process_recordings import process_recordings
    from scripts.transcribe_queue import ARM_DF_INDEX_COL

    # Map callback index (0..n-1 within a group filelist) → queue df index
    groups: Dict[str, List[Any]] = {}
    for idx in indices:
        row = df.loc[idx]
        if str(row.get("action") or "") != ACTION_RETRANSCRIBE:
            continue
        out_key = str(row.get("output_dir") or "").strip()
        groups.setdefault(out_key, []).append(idx)
    ## END for idx in indices....

    total_done = 0
    total_failed = 0
    overall_total = sum(len(v) for v in groups.values())
    overall_finished = 0

    for out_key, group_indices in groups.items():
        output_dir = host_path(out_key)
        output_dir.mkdir(parents=True, exist_ok=True)
        slice_rows = []
        for i, qidx in enumerate(group_indices):
            row = df.loc[qidx]
            slice_rows.append(
                {
                    "full_path": row.get("full_path"),
                    "name": row.get("name"),
                    ARM_DF_INDEX_COL: i,
                }
            )
        slice_df = pd.DataFrame(slice_rows)
        with tempfile.TemporaryDirectory(prefix="reprocess_non_cohere_") as tmp:
            tmp_csv = Path(tmp) / "group_filelist.csv"
            slice_df.to_csv(tmp_csv, index=False, encoding="utf-8")

            def on_file_start(callback_idx, base_name, job_i, n_jobs) -> None:
                if callback_idx is None or callback_idx < 0 or callback_idx >= len(group_indices):
                    return
                qidx = group_indices[int(callback_idx)]
                _update_queue_row(df, qidx, status=STATUS_PENDING, started=True)
                write_queue_csv(df, queue_path)
                print(
                    f"  → [{overall_finished + 1}/{overall_total}] "
                    f"transcribing {base_name} → {output_dir}"
                )

            def on_file_done(callback_idx, transcript_cols) -> None:
                nonlocal total_done, overall_finished
                if callback_idx is None or callback_idx < 0 or callback_idx >= len(group_indices):
                    return
                qidx = group_indices[int(callback_idx)]
                _update_queue_row(df, qidx, status=STATUS_DONE, finished=True)
                write_queue_csv(df, queue_path)
                total_done += 1
                overall_finished += 1
                print(f"  ✓ [{overall_finished}/{overall_total}] done")

            def on_file_skip(callback_idx, reason) -> None:
                nonlocal overall_finished
                if callback_idx is None or callback_idx < 0 or callback_idx >= len(group_indices):
                    return
                qidx = group_indices[int(callback_idx)]
                # skip_if_exists with matching Cohere means already satisfied
                status = STATUS_DONE if reason != "cancelled" else STATUS_FAILED
                err = "" if status == STATUS_DONE else str(reason or "skipped")
                _update_queue_row(
                    df, qidx, status=status, error=err, finished=True
                )
                write_queue_csv(df, queue_path)
                overall_finished += 1
                print(f"  ~ [{overall_finished}/{overall_total}] skipped ({reason})")

            def on_file_error(callback_idx, message) -> None:
                nonlocal total_failed, overall_finished
                if callback_idx is None or callback_idx < 0 or callback_idx >= len(group_indices):
                    return
                qidx = group_indices[int(callback_idx)]
                _update_queue_row(
                    df,
                    qidx,
                    status=STATUS_FAILED,
                    error=str(message or "error"),
                    finished=True,
                )
                write_queue_csv(df, queue_path)
                total_failed += 1
                overall_finished += 1
                print(f"  ✗ [{overall_finished}/{overall_total}] failed: {message}")

            print(
                f"\nRetranscribing {len(group_indices)} file(s) → {output_dir} "
                f"(backend={backend}, model={model_name})"
            )
            try:
                process_recordings(
                    filelist_csv=tmp_csv,
                    output_dir=output_dir,
                    backend=backend,
                    model_name=model_name,
                    cohere_transcript_mode=cohere_transcript_mode,
                    version_policy=VERSION_POLICY_SKIP_IF_EXISTS,
                    on_file_start=on_file_start,
                    on_file_done=on_file_done,
                    on_file_skip=on_file_skip,
                    on_file_error=on_file_error,
                )
            except KeyboardInterrupt:
                write_queue_csv(df, queue_path)
                raise
        ## END with tempfile....
    ## END for out_key, group_indices....

    return total_done, total_failed


def run_queue(
    queue_path: Path,
    *,
    backend: str = DEFAULT_TRANSCRIBE_BACKEND,
    model_name: str = DEFAULT_TRANSCRIBE_MODEL,
    cohere_transcript_mode: str = DEFAULT_TRANSCRIBE_MODE,
    force_all: bool = False,
) -> int:
    df = load_queue_csv(queue_path)
    if df.empty:
        print(f"Queue is empty: {queue_path}")
        return 0

    indices = rows_to_process(df, force_all=force_all)
    if not indices:
        print("Nothing to process (all rows done/skipped).")
        return 0

    print(f"Processing {len(indices)} / {len(df)} queue row(s) from {queue_path}")
    promote_n = run_promote_rows(df, indices, queue_path)
    done_n, failed_n = run_retranscribe_groups(
        df,
        indices,
        queue_path,
        backend=backend,
        model_name=model_name,
        cohere_transcript_mode=cohere_transcript_mode,
    )
    write_queue_csv(df, queue_path)
    print(
        f"\nFinished: promoted={promote_n}, retranscribed_done={done_n}, "
        f"failed={failed_n}. Queue: {queue_path}"
    )
    return 0 if failed_n == 0 else 1


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Find active non-Cohere transcripts across watch folders and "
            "re-transcribe them with Cohere (resumable queue CSV)."
        )
    )
    parser.add_argument(
        "--queue",
        type=Path,
        default=DEFAULT_QUEUE_CSV,
        help=f"Queue CSV path (default: {DEFAULT_QUEUE_CSV.as_posix()})",
    )
    parser.add_argument(
        "--discover-only",
        action="store_true",
        help="Write/update the queue CSV and exit without re-transcribing",
    )
    parser.add_argument(
        "--from-queue",
        action="store_true",
        help="Skip discovery; process an existing queue CSV only",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional *.arm.config to use instead of GUI watch folders",
    )
    parser.add_argument(
        "--force-all",
        action="store_true",
        help="Re-run all non-skipped queue rows (including previously done)",
    )
    parser.add_argument(
        "--backend",
        default=DEFAULT_TRANSCRIBE_BACKEND,
        help=f"Target backend (default: {DEFAULT_TRANSCRIBE_BACKEND})",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_TRANSCRIBE_MODEL,
        help=f"Target model (default: {DEFAULT_TRANSCRIBE_MODEL})",
    )
    parser.add_argument(
        "--transcript-mode",
        default=DEFAULT_TRANSCRIBE_MODE,
        help=f"Cohere transcript mode (default: {DEFAULT_TRANSCRIBE_MODE})",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    queue_path = Path(args.queue)
    target = target_run_params(
        backend=args.backend,
        model_name=args.model,
        cohere_transcript_mode=args.transcript_mode,
    )

    if not args.from_queue:
        print("Discovering non-Cohere active transcripts…")
        prefs_output_dir: Optional[Path] = None
        if args.config is not None:
            watch_specs = watch_specs_from_config(host_path(args.config))
        else:
            try:
                prefs = load_gui_prefs()
            except ImportError as exc:
                print(
                    "error: PyQt6 is required to read GUI watch folders "
                    "(uv run --extra gui …) or pass --config / --from-queue.\n"
                    f"  {exc}",
                    file=sys.stderr,
                )
                return 1
            watch_specs = watch_specs_from_prefs(prefs)
            out_pref = str(prefs.get("transcribe_output_dir") or "").strip()
            if out_pref:
                prefs_output_dir = Path(out_pref)

        if not watch_specs:
            print("No enabled watch folders/sources found.", file=sys.stderr)
            return 1

        print(f"Watch specs: {len(watch_specs)}")
        discovered = discover_non_cohere_rows(
            watch_specs,
            target_params=target,
            prefs_output_dir=prefs_output_dir,
        )
        existing = load_queue_csv(queue_path)
        merged = merge_queue_rows(existing, discovered)
        write_queue_csv(merged, queue_path)
        print(
            f"Queue updated: {len(discovered)} candidate(s) this scan, "
            f"{len(merged)} total row(s) → {queue_path.resolve()}"
        )
        if args.discover_only:
            return 0
    elif args.discover_only:
        print("error: --discover-only cannot be combined with --from-queue", file=sys.stderr)
        return 2
    ## END if not from_queue....

    if not queue_path.is_file():
        print(f"error: queue CSV not found: {queue_path}", file=sys.stderr)
        return 1

    try:
        return run_queue(
            queue_path,
            backend=args.backend,
            model_name=args.model,
            cohere_transcript_mode=args.transcript_mode,
            force_all=args.force_all,
        )
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
