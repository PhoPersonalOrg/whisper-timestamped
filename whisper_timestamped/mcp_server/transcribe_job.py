"""Subprocess entrypoint for offline transcription triggered by the MCP server.

This is the only module in ``whisper_timestamped.mcp_server`` that imports
``scripts.process_recordings`` (and therefore torch / ASR backends).
"""

from __future__ import annotations

import json
import signal
import sys
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from whisper_timestamped.mcp_server import ensure_repo_on_path


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write_status(status_path: Path, status: Dict[str, Any]) -> None:
    tmp = status_path.with_suffix(status_path.suffix + ".tmp")
    tmp.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(status_path)


def _apply_low_priority() -> None:
    try:
        from scripts.gui.idle import apply_current_thread_low_priority

        apply_current_thread_low_priority()
    except Exception:
        pass
    try:
        import psutil

        proc = psutil.Process()
        if sys.platform == "win32":
            proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            proc.nice(10)
    except Exception:
        pass


def run_job(spec_path: Path) -> int:
    ensure_repo_on_path()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    status_path = Path(spec["status_path"])
    status: Dict[str, Any] = json.loads(status_path.read_text(encoding="utf-8"))
    status["status"] = "running"
    status["started_at"] = _now_iso()
    _write_status(status_path, status)

    if spec.get("low_priority", True):
        _apply_low_priority()

    from scripts.export_transcript_archive import maybe_export_archive
    from scripts.process_recordings import process_recordings
    from whisper_timestamped.recording_formats.completeness import upsert_filelist_csv_row
    from whisper_timestamped.recording_formats.registry import get_format

    cancelled = False

    def _handle_term(signum: int, _frame: Any) -> None:
        nonlocal cancelled
        cancelled = True
        print(f"Received signal {signum}; cancelling job.", flush=True)
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, _handle_term)

    items: List[Dict[str, Any]] = list(spec.get("items") or [])
    params: Dict[str, Any] = dict(spec.get("params") or {})
    version_policy = str(spec.get("version_policy") or "skip_if_exists")
    promote_hash = spec.get("promote_hash")

    # Group by (output_dir, format_id) so each batch writes to the right folder.
    batches: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for item in items:
        batches[(str(item["output_dir"]), str(item.get("format_id") or ""))].append(item)

    try:
        for (output_dir_str, format_id), batch_items in batches.items():
            if cancelled:
                break
            rows = []
            for idx, item in enumerate(batch_items):
                rows.append(
                    {
                        "full_path": item["full_path"],
                        "name": item.get("name") or Path(item["full_path"]).name,
                        "_mcp_idx": idx,
                    }
                )
            started_indices: set[int] = set()

            def _item_for(row_index: Any) -> Optional[Tuple[int, Dict[str, Any]]]:
                try:
                    i = int(row_index)
                except (TypeError, ValueError):
                    return None
                if 0 <= i < len(batch_items):
                    return i, batch_items[i]
                return None

            def _on_start(row_index: Any, base_name: Any, _i: Any, _n: Any) -> None:
                found = _item_for(row_index)
                if found is None:
                    return
                idx, item = found
                started_indices.add(idx)
                status["current_file"] = str(item["full_path"])
                _write_status(status_path, status)

            def _on_done(row_index: Any, transcript_cols: Any) -> None:
                found = _item_for(row_index)
                if found is None:
                    return
                idx, item = found
                path_str = str(item["full_path"])
                if idx in started_indices or version_policy == "promote":
                    if path_str not in status["done"]:
                        status["done"].append(path_str)
                else:
                    if path_str not in status["skipped"]:
                        status["skipped"].append({"path": path_str, "reason": "already_exists"})

                csv_path_str = str(item.get("csv_path") or "").strip()
                if csv_path_str and isinstance(transcript_cols, dict) and transcript_cols:
                    csv_path = Path(csv_path_str)
                    if csv_path.is_file():
                        merge_row = {"full_path": path_str}
                        merge_row.update(transcript_cols)
                        extra_cols = ()
                        if format_id:
                            try:
                                extra_cols = get_format(format_id).extra_filelist_columns
                            except KeyError:
                                pass
                        try:
                            upsert_filelist_csv_row(csv_path, merge_row, extra_cols)
                        except OSError as exc:
                            print(f"Warning: could not update {csv_path}: {exc}", flush=True)

                status["current_file"] = None
                _write_status(status_path, status)

            def _on_skip(row_index: Any, reason: Any) -> None:
                found = _item_for(row_index)
                if found is None:
                    return
                _, item = found
                status["skipped"].append(
                    {"path": str(item["full_path"]), "reason": str(reason or "skipped")}
                )
                status["current_file"] = None
                _write_status(status_path, status)

            def _on_error(row_index: Any, message: Any) -> None:
                found = _item_for(row_index)
                if found is None:
                    return
                _, item = found
                status["failed"].append(
                    {"path": str(item["full_path"]), "error": str(message or "error")}
                )
                status["current_file"] = None
                _write_status(status_path, status)

            tmp = tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".csv",
                delete=False,
                prefix="mcp_transcribe_",
                encoding="utf-8",
            )
            tmp_path = Path(tmp.name)
            pd.DataFrame(rows).to_csv(tmp_path, index=False, encoding="utf-8")
            tmp.close()

            try:
                process_recordings(
                    filelist_csv=tmp_path,
                    output_dir=Path(output_dir_str),
                    backend=str(params.get("backend") or "cohere"),
                    model_name=params.get("model_name"),
                    crisper_mode=str(params.get("crisper_mode") or "verbatim"),
                    crisper_runtime=str(params.get("crisper_runtime") or "auto"),
                    cohere_transcript_mode=str(params.get("cohere_transcript_mode") or "verbatim"),
                    version_policy=version_policy,
                    promote_hash=promote_hash,
                    format_id=format_id or None,
                    on_file_start=_on_start,
                    on_file_done=_on_done,
                    on_file_skip=_on_skip,
                    on_file_error=_on_error,
                )
            finally:
                tmp_path.unlink(missing_ok=True)

        if status["done"]:
            try:
                maybe_export_archive()
            except Exception as exc:
                print(f"Warning: archive export failed: {exc}", flush=True)

        status["status"] = "cancelled" if cancelled else (
            "failed" if status["failed"] and not status["done"] and not status["skipped"] else "completed"
        )
        status["current_file"] = None
        status["finished_at"] = _now_iso()
        _write_status(status_path, status)
        return 0
    except KeyboardInterrupt:
        status["status"] = "cancelled"
        status["current_file"] = None
        status["finished_at"] = _now_iso()
        _write_status(status_path, status)
        return 130
    except Exception as exc:
        print(f"Job failed: {exc}", flush=True)
        status["status"] = "failed"
        status["error"] = str(exc)
        status["current_file"] = None
        status["finished_at"] = _now_iso()
        _write_status(status_path, status)
        return 1


def main(argv: Optional[List[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        sys.stderr.write("Usage: python -m whisper_timestamped.mcp_server.transcribe_job <spec.json>\n")
        return 2
    return run_job(Path(args[0]))


if __name__ == "__main__":
    raise SystemExit(main())
