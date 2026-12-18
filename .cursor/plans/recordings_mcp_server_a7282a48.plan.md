---
name: Recordings MCP server
overview: Add a stdio MCP server in whisper-timestamped that lists and registers new media in the Audio Recording Manager watch folders, queues offline transcription with the GUI’s backend settings, and returns or searches transcripts.
todos:
  - id: gui-init
    content: Stop scripts/gui/__init__.py from importing MainWindow so prefs and transcript helpers can load headlessly
    status: completed
  - id: mcp-package
    content: Add whisper_timestamped/mcp_server with status/find/add, queued transcribe, and transcript get/search
    status: completed
  - id: wire-up
    content: Add the mcp extra and script to pyproject.toml and register whisper-recordings in Cursor mcp.json
    status: completed
  - id: tests
    content: Test catalog and job enqueue against temp watch folders without loading a model
    status: completed
isProject: false
---

# Recordings MCP server

A new stdio server in this repo, registered in Cursor the same way as pho-behavioral: Windows `uv.exe` plus a project script. It reads the Audio Recording Manager prefs (org `whisper-timestamped`, app `AudioRecordingManager`) and uses the existing scan, filelist, and transcript helpers. It does not load torch in the server process.

```mermaid
flowchart LR
  agent[Cursor agent] --> mcp[whisper-timestamped-mcp]
  mcp --> prefs[QSettings watch folders and backend]
  mcp --> disk[Watch folder media and filelist CSVs]
  mcp --> jobs[One transcription subprocess]
  jobs --> outputs[transcriptions beside each folder]
  mcp --> text[Active words.json or txt]
```

## Tools

All tools return plain text. Times are local 12-hour, newest first. Lists cap at 30 rows unless a limit is passed.

- `recordings_status` — enabled watch folders (format, path, output dir), counts of on-disk media / not-in-filelist / incomplete / missing a transcript for the current backend, the GUI backend and model, and any running job.
- `recordings_find` — filter by folder or format, name substring, local date range, and status `new` | `incomplete` | `missing_transcript` | `has_transcript` | `all`.
- `recordings_add` — for one folder or every enabled folder, skip incomplete files (`is_recording_complete` in [whisper_timestamped/recording_formats/completeness.py](whisper_timestamped/recording_formats/completeness.py)), and insert new rows with `upsert_filelist_csv_row` into the same CSV the GUI uses (`SourceSpec.csv_path`, else `resolve_watch_filelist_csv`). Round-trip the full prefs so a new source is visible on the next GUI launch. Does not copy files in from outside a watch folder.
- `recordings_transcribe` — queue those paths, or every `missing_transcript` row. Returns a job id immediately. Default policy is `skip_if_exists` for the current GUI params (`find_matching_transcript` in [scripts/transcript_outputs.py](scripts/transcript_outputs.py)). Optional backend/model/mode overrides. One job at a time.
- `transcription_job` — status, last log lines, files done/skipped/failed. `transcription_cancel` stops the subprocess.
- `transcript_get` — active transcript for a recording path or base name: plain text plus `h:mm:ss` segment lines, truncated past 200 segments.
- `transcript_search` — case-insensitive substring over active `.txt` files under each watch folder’s output dir. If `TRANSCRIPT_ARCHIVE_DB` points at the browser SQLite archive, also query `segments_fts` and say when that archive was exported.

## How transcription runs

The server writes a temp filelist CSV and starts:

`sys.executable -m whisper_timestamped.mcp_server.transcribe_job <job.json>`

That child is the only process that imports [scripts/process_recordings.py](scripts/process_recordings.py). It uses the GUI defaults from [scripts/gui/preferences.py](scripts/gui/preferences.py): Cohere `cohere-transcribe-2` verbatim on Windows, MLX on Apple Silicon, `crisper_runtime=auto`, low priority when psutil is present. Job state and logs go under `%LOCALAPPDATA%\whisper-timestamped\mcp`.

## Code layout

- Empty out the eager `MainWindow` import in [scripts/gui/__init__.py](scripts/gui/__init__.py) so the server can import `scripts.gui.preferences` and `scripts.gui.transcript_format` without building the window. Nothing currently does `from scripts.gui import MainWindow`.
- New package `whisper_timestamped/mcp_server/` (`server.py`, `catalog.py`, `jobs.py`, `transcribe_job.py`). The server sets the QSettings org/app on a `QCoreApplication` before `load_prefs()`, matching [scripts/reprocess_non_cohere.py](scripts/reprocess_non_cohere.py).
- [pyproject.toml](pyproject.toml): extra `mcp` = `mcp>=1.12,<2`, `PyQt6`, `psutil`; script `whisper-timestamped-mcp`.
- Register `whisper-recordings` in `C:\Users\pho\.cursor\mcp.json` with `uv.exe run --project <this repo> --extra mcp whisper-timestamped-mcp`.
- Tests in `tests/test_recordings_mcp.py` use temp folders and a fake filelist. They cover find/add/get/search and job enqueue with the subprocess mocked. No model load.

Cursor must be reloaded (or the MCP server restarted) before the new tools appear.