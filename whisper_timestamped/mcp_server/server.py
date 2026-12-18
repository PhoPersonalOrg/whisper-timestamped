"""FastMCP stdio server for Audio Recording Manager watch folders."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from mcp.server.fastmcp import FastMCP

from whisper_timestamped.mcp_server import ensure_repo_on_path
from whisper_timestamped.mcp_server.catalog import (
    add_new_recordings,
    filter_recordings,
    format_hms,
    format_local_12h,
    get_transcript,
    load_gui_prefs,
    run_params_from_prefs,
    save_gui_prefs,
    scan_all_folders,
    search_transcripts,
)
from whisper_timestamped.mcp_server.jobs import JobManager
from whisper_timestamped.path_keys import normalize_path_key

INSTRUCTIONS = """\
Access to the Audio Recording Manager's watch folders, offline transcription queue, and transcripts.

- Times are shown in local 12-hour format, newest first.
- Start with recordings_status for folder counts, the configured backend/model, and any active job.
- recordings_add registers complete, unindexed recordings in existing watch folders into each folder's filelist CSV (it does not copy external files in).
- recordings_transcribe queues a background subprocess and returns a job id immediately; poll transcription_job or stop it with transcription_cancel. Only one job runs at a time.
- transcript_get returns plain text plus h:mm:ss segment lines for the active transcript; transcript_search searches active .txt files and TRANSCRIPT_ARCHIVE_DB when configured.
"""


def _fmt_size_mb(size_bytes: int) -> str:
    return f"{size_bytes / 1_048_576:.1f} MB"


def build_server(
    *,
    load_prefs_fn: Callable[[], Dict[str, Any]] = load_gui_prefs,
    save_prefs_fn: Callable[[Dict[str, Any]], None] = save_gui_prefs,
    job_manager: Optional[JobManager] = None,
) -> FastMCP:
    """Create the FastMCP instance with injectable prefs/job manager for testing."""
    mcp = FastMCP("whisper-recordings", instructions=INSTRUCTIONS)
    jobs = job_manager if job_manager is not None else JobManager()

    @mcp.tool(structured_output=False)
    def recordings_status() -> str:
        """Enabled watch folders, recording counts, configured GUI backend/model, and any active job."""
        prefs = load_prefs_fn()
        params = run_params_from_prefs(prefs)
        folders, entries = scan_all_folders(prefs, params)

        by_folder: Dict[str, List[Any]] = {}
        for e in entries:
            by_folder.setdefault(f"{e.format_id}|{e.watch_root}", []).append(e)

        lines = [
            f"now: {format_local_12h(datetime.now())}",
            f"backend: {params['backend']} | model: {params['model_name']} | mode: {params['crisper_mode']}",
            f"watch folders ({len(folders)} enabled):",
        ]
        for f in folders:
            rows = by_folder.get(f"{f.format_id}|{f.path}", [])
            n_total = len(rows)
            n_new = sum(1 for r in rows if r.complete and not r.in_filelist)
            n_incomplete = sum(1 for r in rows if not r.complete)
            n_missing = sum(1 for r in rows if r.complete and not r.has_matching_transcript)
            exists_note = "" if f.path.is_dir() else " [MISSING]"
            lines.append(
                f"  - {f.format_id}: {f.path}{exists_note}\n"
                f"    out: {f.output_dir}\n"
                f"    media={n_total}, new={n_new}, incomplete={n_incomplete}, missing_transcript={n_missing}"
            )

        active = jobs.active_job()
        if active is not None:
            lines.append(
                f"active job: {active['job_id']} ({active['status']}, pid={active.get('pid')}, "
                f"done={len(active.get('done') or [])}/{active.get('total', 0)}, "
                f"current={active.get('current_file') or '(starting)'})"
            )
        else:
            lines.append("active job: none")
        return "\n".join(lines)

    @mcp.tool(structured_output=False)
    def recordings_find(
        folder: str = "",
        format_id: str = "",
        name: str = "",
        date_from: str = "",
        date_to: str = "",
        status: str = "all",
        limit: int = 30,
    ) -> str:
        """Find recordings in watch folders. status: new | incomplete | missing_transcript | has_transcript | all."""
        prefs = load_prefs_fn()
        params = run_params_from_prefs(prefs)
        _, entries = scan_all_folders(
            prefs,
            params,
            folder_filter=folder or None,
            format_filter=format_id or None,
        )
        matched = filter_recordings(
            entries,
            name=name or None,
            date_from=date_from or None,
            date_to=date_to or None,
            status=status or "all",
        )
        cap = max(1, int(limit))
        shown = matched[:cap]
        lines = [f"Found {len(matched)} recording(s) (showing {len(shown)}):"]
        for e in shown:
            lines.append(
                f"- {format_local_12h(e.recorded_at)} | [{e.status_label}] | "
                f"{e.format_id} | {e.name} ({_fmt_size_mb(e.size_bytes)}) | {e.full_path}"
            )
        if len(matched) > cap:
            lines.append(f"… {len(matched) - cap} more omitted (pass a larger limit to view).")
        return "\n".join(lines)

    @mcp.tool(structured_output=False)
    def recordings_add(folder: str = "", format_id: str = "") -> str:
        """Register complete, unindexed media files from one or all enabled watch folders into their filelist CSVs."""
        prefs = load_prefs_fn()
        res = add_new_recordings(
            prefs,
            folder_filter=folder or None,
            format_filter=(format_id or "").strip() or None,
            save_fn=save_prefs_fn,
        )
        lines = [
            f"Checked {res['folders_checked']} folder(s): "
            f"added={len(res['added'])}, skipped_incomplete={len(res['skipped_incomplete'])}, "
            f"already_present={res['already_present']}, prefs_updated={res['prefs_updated']}"
        ]
        for item in res["added"]:
            lines.append(f"+ [{item['format_id']}] {item['path']} -> {item['csv_path']}")
        for path in res["skipped_incomplete"]:
            lines.append(f"~ skipped incomplete: {path}")
        return "\n".join(lines)

    @mcp.tool(structured_output=False)
    def recordings_transcribe(
        paths: Optional[List[str]] = None,
        folder: str = "",
        format_id: str = "",
        backend: str = "",
        model: str = "",
        mode: str = "",
        version_policy: str = "skip_if_exists",
    ) -> str:
        """Queue offline transcription for explicit paths or all missing_transcript recordings. Returns a job id."""
        prefs = load_prefs_fn()
        params = run_params_from_prefs(
            prefs,
            backend=backend or None,
            model_name=model or None,
            mode=mode or None,
        )
        _, entries = scan_all_folders(
            prefs,
            params,
            folder_filter=folder or None,
            format_filter=(format_id or "").strip() or None,
        )

        selected: List[Any] = []
        missing_paths: List[str] = []
        if paths:
            ensure_repo_on_path()
            from scripts.transcript_outputs import host_path

            by_key = {normalize_path_key(e.full_path): e for e in entries}
            for raw in paths:
                key = normalize_path_key(host_path(raw))
                entry = by_key.get(key)
                if entry is None:
                    missing_paths.append(raw)
                elif entry.complete:
                    selected.append(entry)
                else:
                    missing_paths.append(f"{raw} (incomplete)")
        else:
            selected = filter_recordings(entries, status="missing_transcript")

        if not selected:
            note = f" Unmatched/incomplete: {', '.join(missing_paths)}." if missing_paths else ""
            return f"Nothing queued.{note}"

        items = [
            {
                "full_path": str(e.full_path),
                "name": e.name,
                "format_id": e.format_id,
                "output_dir": str(e.output_dir),
                "csv_path": str(e.csv_path),
            }
            for e in selected
        ]
        status = jobs.enqueue(
            items,
            params,
            version_policy=version_policy or "skip_if_exists",
            low_priority=bool(prefs.get("watch_low_priority", True)),
        )
        lines = [
            f"Queued job {status['job_id']} ({len(items)} file(s), pid={status.get('pid')})",
            f"backend={params['backend']}, model={params['model_name']}, mode={params['crisper_mode']}, policy={status['version_policy']}",
        ]
        if missing_paths:
            lines.append(f"Skipped unmatched/incomplete: {', '.join(missing_paths)}")
        return "\n".join(lines)

    @mcp.tool(structured_output=False)
    def transcription_job(job_id: str = "", log_lines: int = 40) -> str:
        """Inspect status, counts, and recent log lines for a transcription job (default: most recent)."""
        info = jobs.get_status(job_id or None, log_lines=log_lines)
        if info is None:
            return "No transcription jobs found."
        lines = [
            f"job: {info['job_id']}",
            f"status: {info['status']} (pid={info.get('pid')})",
            f"backend: {info.get('backend')} | model: {info.get('model_name')} | mode: {info.get('mode')}",
            f"counts: total={info.get('total', 0)}, done={len(info.get('done') or [])}, "
            f"skipped={len(info.get('skipped') or [])}, failed={len(info.get('failed') or [])}",
            f"current: {info.get('current_file') or '(none)'}",
        ]
        if info.get("error"):
            lines.append(f"error: {info['error']}")
        if info.get("failed"):
            lines.append("failed files:")
            for f in info["failed"]:
                lines.append(f"  - {f.get('path')}: {f.get('error')}")
        tail = info.get("log_tail") or []
        if tail:
            lines.append(f"log tail ({len(tail)} lines):")
            lines.extend(tail)
        return "\n".join(lines)

    @mcp.tool(structured_output=False)
    def transcription_cancel(job_id: str = "") -> str:
        """Cancel the active transcription job (or a specific job_id)."""
        info = jobs.cancel(job_id or None)
        return f"Job {info['job_id']} is now {info['status']}."

    @mcp.tool(structured_output=False)
    def transcript_get(recording: str, max_segments: int = 200) -> str:
        """Return plain text and h:mm:ss segment lines for the active transcript of a recording path or base name."""
        prefs = load_prefs_fn()
        doc = get_transcript(prefs, recording, max_segments=max_segments)
        if doc is None:
            return f"No transcript found for {recording!r}."
        header = [
            f"base_name: {doc['base_name']}",
            f"source: {doc['source']} | language: {doc['language'] or '(unknown)'} | segments: {doc['total_segments']}",
        ]
        if doc["recording_start"] is not None:
            header.append(f"recorded_at: {format_local_12h(doc['recording_start'])}")
        if doc["output_dir"]:
            header.append(f"output_dir: {doc['output_dir']}")
        parts = ["\n".join(header), "", "--- Plain text ---", doc["plain_text"]]
        if doc["segment_lines"]:
            parts.extend(["", "--- Segments ---", "\n".join(doc["segment_lines"])])
            if doc["truncated"]:
                parts.append(
                    f"… truncated to {len(doc['segment_lines'])} of {doc['total_segments']} segments."
                )
        return "\n".join(parts)

    @mcp.tool(structured_output=False)
    def transcript_search(query: str, limit: int = 30) -> str:
        """Case-insensitive substring search over active .txt transcripts (plus TRANSCRIPT_ARCHIVE_DB FTS5 if set)."""
        prefs = load_prefs_fn()
        res = search_transcripts(prefs, query, limit=limit)
        lines = [
            f"Live .txt hits for {res['query']!r}: {res['live_total']} (showing {len(res['live_hits'])})"
        ]
        for h in res["live_hits"]:
            lines.append(
                f"- {format_local_12h(h['mtime'])} | {h['format_id']} | {h['base_name']}: {h['snippet']}"
            )
        if res["archive_path"]:
            exported = res["archive_exported_at"] or "unknown"
            lines.append("")
            lines.append(
                f"Archive DB ({res['archive_path']}, exported {exported}): {len(res['archive_hits'])} hit(s)"
            )
            for h in res["archive_hits"]:
                lines.append(
                    f"- {format_local_12h(h['recorded_at'])} @ {format_hms(h['start_s'])} | "
                    f"{h['source']} | {h['base_name']}: {h['snippet']}"
                )
        return "\n".join(lines)

    return mcp


def main() -> None:
    build_server().run(transport="stdio")


if __name__ == "__main__":
    main()
