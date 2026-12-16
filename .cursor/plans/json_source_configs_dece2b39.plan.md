---
name: JSON source configs
overview: Add portable JSON `.arm.config` files that define a multi-directory source set (dir + format + timezone + CSV), with GUI load/save/update and Scan All that merges one filelist per source—replacing the current single-scan / one-CSV-per-format_id model.
todos:
  - id: app-config-module
    content: "Add whisper_timestamped/app_config.py: schema, load/save/validate, unique CSV path helper"
    status: completed
  - id: sources-datamodel
    content: Replace format_id-keyed _loaded_csvs with source-id map; update merge_format_csvs + prefs migrate/serialize
    status: completed
  - id: gui-file-menu
    content: File menu Open/Save/Save As + dirty title; load replaces sources and loads existing CSVs
    status: completed
  - id: sources-dialog-scan-all
    content: Sources editor dialog + sequential Scan All; single Scan upserts one source
    status: completed
  - id: watch-sync
    content: On config load, sync enabled sources into watch_folders
    status: completed
  - id: cli-config-scan
    content: CLI --config (or small script) to scan all enabled sources via shared module
    status: completed
  - id: tests-docs
    content: test_app_config.py round-trips + same-format multi-dir; brief README example
    status: completed
isProject: false
---

# JSON multi-source `.arm.config` support

## Locked decisions

- **Format:** JSON files with extension `.arm.config` (filter also accepts `*.config`).
- **Load behavior (A):** Opening a config **replaces** the active source set. Existing CSV paths in the file are loaded into the table when present; otherwise **Scan All** rebuilds filelists and merges them.
- **QSettings stays** for UI chrome (window, last-opened config path, watch idle knobs). The **source set** is owned by the config file when one is active.

## Schema

Example `my_sources.arm.config`:

```json
{
  "version": 1,
  "name": "Phone + LSL raw",
  "timezone": "America/Los_Angeles",
  "sources": [
    {
      "id": "whisper_active",
      "audio_dir": "H:/backups/.../WhisperApp/Audio/ACTIVE",
      "format_id": "ios_whisper_app",
      "timezone": "America/Los_Angeles",
      "csv_path": "H:/backups/.../WhisperApp/filelists/2026-12-07_audio_file_list.csv",
      "enabled": true
    },
    {
      "id": "pholog_raw",
      "audio_dir": "E:/Dropbox (Personal)/Databases/UnparsedData/PhoLogToLabStreamingLayer_logs/raw_audio",
      "format_id": "ios_whisper_app",
      "enabled": true
    }
  ]
}
```

Rules:

- `sources[].id` — stable string; if omitted on load, derive from normalized `audio_dir` (so two dirs with the same `format_id` do not collide).
- `csv_path` optional until first scan; after scan, write it back into the in-memory config (and on Save).
- Top-level `timezone` is default for sources that omit their own.
- Unknown keys ignored; invalid `format_id` / missing `audio_dir` reported and skipped with a clear status message.

## Data-model change (required for multi-dir)

Today [`_loaded_csvs: Dict[str, Path]`](scripts/gui/main_window.py) and [`merge_format_csvs`](scripts/gui/table_model.py) are keyed only by `format_id`, so a second directory of the same format overwrites the first.

Replace with an in-memory **source list**:

```python
# source_id -> {format_id, audio_dir, timezone, csv_path, enabled}
self._sources: Dict[str, SourceSpec]
```

- [`merge_format_csvs`](scripts/gui/table_model.py) → accept `Iterable[Tuple[str, Path]]` or `List[SourceSpec]` (one frame per **source** with that source’s `format_id` + `source_csv`).
- Prefs `loaded_csvs` migrate once: each `{format_id: path}` becomes a source with `id=format_id`, `csv_path=path`, empty/`""` `audio_dir` until the user saves a real config.
- Scan finish / Load CSV attach by **source id**, not format id. Single-dir Scan dialog creates/updates one source (match by `audio_dir` or create new id).

```mermaid
flowchart LR
  configFile["*.arm.config"] --> loadCfg[load_app_config]
  loadCfg --> sources[sources by id]
  sources --> scanAll[Scan All enabled]
  scanAll --> csvs[per-source CSV]
  csvs --> merge[merge_format_csvs]
  merge --> table[Recording table]
  sources --> saveCfg[save_app_config]
  saveCfg --> configFile
```

## Shared module (across the app)

Add [`whisper_timestamped/app_config.py`](whisper_timestamped/app_config.py) (importable from GUI and CLI):

- `SourceSpec` dataclass / TypedDict
- `load_app_config(path) -> AppConfig`
- `save_app_config(path, config)`
- `validate_sources(...)` (paths exist warnings, format registry check via `get_format` / `canonical_format_id`)
- `sources_to_loaded_csv_entries(config) -> list of (source_id, format_id, csv_path)` for merge
- `default_csv_path_for_source(spec)` — prefer format `default_filelist_csv_path`, but if that would collide across sources of the same format, nest under a per-dir subfolder or include a short dir slug in the filename so multi-root same-format scans stay unique

Keep [`preferences.py`](scripts/gui/preferences.py) for QSettings; add keys `config/last_path` and serialize `sources` (JSON list) instead of / in addition to legacy `loaded_csvs` for restore-without-file.

## GUI wiring

| Touchpoint | Change |
|---|---|
| [`main_window.py`](scripts/gui/main_window.py) `_build_menu` | Add **File** menu: Open Config…, Save Config, Save Config As…, Scan All Sources |
| Toolbar | Optional compact **Open Config** / **Scan All** next to Scan Audio Dir |
| New dialog [`scripts/gui/sources_dialog.py`](scripts/gui/sources_dialog.py) | Table of sources (enabled, id, format, audio_dir, csv_path); Add/Remove/Edit; driven by current config — opened from File → Edit Sources… or Settings tab |
| [`ScanConfigDialog`](scripts/gui/dialogs.py) | Keep for one-off scan; on accept, upsert into `_sources` by `audio_dir` |
| Scan All | Queue `ScanWorker` per enabled source (sequential to avoid ffprobe pile-up); update each source’s `csv_path`; then `_reload_merged_data()` |
| Window title | Show `name` / config basename when a file is loaded; mark dirty after edits/scans until Save |
| Watch folders | On config load, **optionally sync** enabled sources into `watch_folders` (`format_id` + `path=audio_dir`, `recursive` from format `nest_one_level`) so auto-watch matches the source set — default **on** when loading a config |

Do **not** put full transcription backend/model into v1 config (out of scope for A); only sources + timezone + name.

## CLI (light “across the app”)

In [`extract_m4a_creation_times.py`](scripts/iOSWhisperAppHelpers/extract_m4a_creation_times.py) or a tiny `scripts/scan_from_config.py`: accept `--config path.arm.config` and scan all enabled sources (reuse shared helpers). Skip wiring `process_recordings` multi-root in this pass unless trivial—transcription still goes through merged filelists / GUI.

## Tests

- `tests/test_app_config.py`: round-trip JSON; missing file; invalid format_id; two sources same `format_id` different dirs → two merge entries; migration from legacy `loaded_csvs` shape.
- Extend prefs tests if `sources` is persisted in QSettings.

## Docs

Short subsection in [`README_RUNNING_CLI.md`](README_RUNNING_CLI.md) or GUI blurb: example config with two directories, Open Config → Scan All.

## Out of scope

- New recording format class for PhoLog LSL (use existing format_id until a dedicated format exists).
- Embedding watch idle / autostart / hidden columns in the config file.
- Parallel ScanWorkers / changing `process_recordings` to take multiple roots natively.