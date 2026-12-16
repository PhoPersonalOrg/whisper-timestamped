---
name: Reprocess non-Cohere script
overview: Add a CLI script that scans GUI watch folders / sources for active non-Cohere transcripts, writes a resumable queue CSV, then batch-retranscribes with Cohere while updating status/progress in that CSV.
todos:
  - id: discover-queue
    content: Implement watch-folder/source discovery + non-Cohere filter + queue CSV writer/merger
    status: completed
  - id: run-progress
    content: Implement promote vs grouped process_recordings run with per-row CSV status/progress + resume flags
    status: completed
  - id: tests-docs
    content: Add unit tests for filter/action decision and README_RUNNING_CLI usage note
    status: completed
isProject: false
---

# Reprocess non-Cohere transcripts script

## Goal

New script [`scripts/reprocess_non_cohere.py`](scripts/reprocess_non_cohere.py) that:

1. Discovers recordings whose **active** transcript was produced by a non-Cohere backend.
2. Writes/updates a queue CSV.
3. Re-transcribes the queue with Cohere, tracking per-row status and overall progress (resumable).

## Defaults (locked)

- **Cohere family already done**: backends in `COHERE_LIKE_BACKENDS` from [`scripts/gui/preferences.py`](scripts/gui/preferences.py) (`cohere`, `cohere-transcribe`, `mlx`, `mlx-cohere`, `mlx-audio`). Active transcript with any of these is skipped.
- **Needs reprocess**: active transcript exists and backend is missing/legacy/other (e.g. `crisperwhisper`, `openai-whisper`), OR artifacts exist with no usable backend field.
- **Target run**: platform defaults from prefs (`cohere` + `cohere-transcribe-2` on Windows; `mlx` + `cohere-transcribe-2-8bit` on Apple Silicon).
- **Versioning**: archive previous active (normal `prepare_active_for_new_version` path). If a matching Cohere version already exists in `_transcriptVERSIONS`, **promote** it instead of re-inferring.
- **Watch scope**: enabled GUI watch folders / sources from QSettings (`whisper-timestamped` / `AudioRecordingManager`), with optional `--config path.arm.config` override.

## Flow

```mermaid
flowchart TD
  loadPrefs[Load watch folders and sources]
  buildInventory[Build inventory rows from filelists or media globs]
  inspectActive[Load active params per base_name]
  filterNonCohere[Keep non-Cohere active transcripts]
  writeQueue[Write or merge queue CSV]
  splitWork{Per row action}
  promote[Promote archived Cohere]
  retranscribe[process_recordings by output_dir group]
  updateStatus[Update CSV status and progress]
  loadPrefs --> buildInventory --> inspectActive --> filterNonCohere --> writeQueue --> splitWork
  splitWork -->|Cohere archive exists| promote --> updateStatus
  splitWork -->|needs inference| retranscribe --> updateStatus
```

## Discovery

For each enabled watch folder / source:

- Resolve `format_id`, audio `path`, and best filelist CSV (`SourceSpec.csv_file()` if present, else `fmt.resolve_watch_filelist_csv(Path(audio_dir))`).
- Resolve transcript `output_dir` via `output_dir_for_format` / `csv_derived_output_dir` (same idea as GUI discovery).
- Inventory rows: prefer filelist `full_path` rows (skip duplicates); if no CSV, glob format media extensions under the watch path (respect `recursive` / nest-one-level).
- For each row, use [`load_transcription_params`](scripts/transcript_outputs.py) / artifact presence on the resolved `output_dir` + `base_name_from_row`.
- Emit queue rows only when an active transcript exists and backend is **not** Cohere-like.

Queue CSV columns (minimum):

- `full_path`, `name`, `format_id`, `output_dir`
- `old_backend`, `old_model`, `old_params_hash`
- `action` (`retranscribe` | `promote`), `promote_hash` (when applicable)
- `reprocess_status` (`pending` | `done` | `skipped` | `failed`)
- `reprocess_error`, `reprocess_started_at`, `reprocess_finished_at`

Default queue path: `./filelists/reprocess_non_cohere_queue.csv` under the repo cwd (create parent).

## Re-transcribe + progress

- Support `--discover-only`, `--from-queue PATH` (skip rediscovery / resume), and default **discover then run**.
- Resume: only process rows with `reprocess_status` in (`pending`, `failed`) unless `--force-all`.
- **Promote batch**: call `promote_version_to_active` per promote row; mark done in CSV.
- **Retranscribe batch**: group remaining rows by `output_dir`; for each group write a temp filelist slice and call existing [`process_recordings`](scripts/process_recordings.py) with:
  - `backend` / `model_name` / `cohere_transcript_mode="verbatim"`
  - `version_policy=VERSION_POLICY_SKIP_IF_EXISTS` (no Cohere match → archive old active and write new)
  - callbacks `on_file_start` / `on_file_done` / `on_file_error` to update the master queue CSV after each file and print `done/total`
- Soft Ctrl+C behavior already in `process_recordings` remains; on interrupt flush CSV statuses.

CLI sketch:

```bash
uv run --extra gui python scripts/reprocess_non_cohere.py
uv run --extra gui python scripts/reprocess_non_cohere.py --discover-only
uv run --extra gui python scripts/reprocess_non_cohere.py --from-queue filelists/reprocess_non_cohere_queue.csv
```

(`--extra gui` only needed to read QSettings via PyQt; if `--config` / `--from-queue` alone, core deps suffice.)

## Implementation notes

- Prefer reusing helpers: `load_prefs`, `normalize_watch_folders`, `output_dir_for_format`, `host_path`, `base_name_from_row`, `list_transcript_versions`, `find_version_for_params`, `promote_version_to_active`, `process_recordings`.
- Prefs bootstrap: `QCoreApplication` + `setOrganizationName("whisper-timestamped")` + `setApplicationName("AudioRecordingManager")` before `load_prefs()` (same as GUI in [`scripts/gui/main_window.py`](scripts/gui/main_window.py)).
- Do **not** change GUI or hardcode Crisper in `process_recordings` `__main__`; this script is the Cohere batch entrypoint.
- Small focused unit test for the filter helper (Cohere-like skip / legacy include / promote vs retranscribe decision), e.g. [`tests/test_reprocess_non_cohere.py`](tests/test_reprocess_non_cohere.py) with temp dirs + fake `.params.json`.

## Files

- Add [`scripts/reprocess_non_cohere.py`](scripts/reprocess_non_cohere.py)
- Add [`tests/test_reprocess_non_cohere.py`](tests/test_reprocess_non_cohere.py)
- Short usage note in [`README_RUNNING_CLI.md`](README_RUNNING_CLI.md)