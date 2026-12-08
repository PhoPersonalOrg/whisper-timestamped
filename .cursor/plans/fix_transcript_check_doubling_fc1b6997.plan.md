---
name: Fix transcript check doubling
overview: Your filelist CSVs were power-of-two duplicated on disk (52416 rows vs ~1565 unique). Fix by repairing those CSVs, collapsing duplicate sources, and hardening load/save/upsert so discovery can never rewrite a doubled filelist again.
todos:
  - id: dedupe-rows
    content: Add dedupe_filelist_rows() and use it on CSV load in table_model.py
    status: completed
  - id: harden-write
    content: Dedupe + normalize paths in _write_source_csv; dirty-only discovery save
    status: completed
  - id: collapse-sources
    content: Add collapse_duplicate_csv_sources() and run on prefs load/save
    status: completed
  - id: harden-upsert
    content: Normalize full_path in upsert_filelist_csv_row and upsert_row
    status: completed
  - id: repair-csvs
    content: Backup and dedupe the two bloated on-disk filelist CSVs
    status: completed
  - id: tests
    content: Tests for merge once, row collapse, source collapse, upsert match
    status: completed
isProject: false
---

# Fix filelist doubling / Checking transcripts bloat

## Root cause (confirmed on disk)

- The status total is `len(jobs)` from the table DataFrame ([`scripts/gui/discover_worker.py`](whisper-timestamped/scripts/gui/discover_worker.py), [`_discovery_jobs_from_model`](whisper-timestamped/scripts/gui/main_window.py)).
- QSettings has duplicate sources sharing the same CSV (legacy format-only entry + later `audio_dir` entry), e.g. `ios_whisper_app` and `whisperapp_audio_active` both point at the WhisperApp filelist.
- Before yesterday’s `seen_paths` guard in [`merge_source_csvs`](whisper-timestamped/scripts/gui/table_model.py), that loaded the CSV twice. Discovery then called [`_save_all_loaded_csvs`](whisper-timestamped/scripts/gui/main_window.py) → [`_write_source_csv`](whisper-timestamped/scripts/gui/main_window.py), rewriting all in-memory rows for that `source_csv` → exact 2× growth per launch.
- Measured: WhisperApp 64× (608 unique → 38912), REC continuous 16× (837 unique → 13384). Sum = **52416**.

Uniform power-of-two multiplicity across every `full_path` confirms whole-CSV doubling as the primary cause. Literal `full_path` string mismatch in upsert remains a secondary append risk and should still be hardened.

```mermaid
flowchart TD
  prefs[Duplicate sources same csv_path] --> merge[merge_source_csvs loads N times]
  merge --> discover[Discovery finds transcripts]
  discover --> save[_save_all_loaded_csvs]
  save --> disk[CSV rewritten with Nx rows]
  disk --> prefs
```

## Approach

- Keep path-level load dedupe already in `merge_source_csvs`.
- Add row-level `full_path` dedupe on load and write.
- Collapse duplicate source prefs that share a resolved CSV (prefer the entry with `audio_dir`).
- Persist after discovery only when row columns actually changed.
- Normalize `full_path` in upsert paths so watch/folder updates cannot append slash/case variants.
- One-time repair of the two bloated CSVs (write `.bak`, then keep last row per `full_path`).

## Code changes

1. [`scripts/gui/table_model.py`](whisper-timestamped/scripts/gui/table_model.py): add `dedupe_filelist_rows(df)` (keep last by normalized `full_path`); call from `load_format_csv` / merge so startup never surfaces 64× rows. Normalize `full_path` in `upsert_row`.
2. [`scripts/gui/main_window.py`](whisper-timestamped/scripts/gui/main_window.py): dedupe in `_write_source_csv` before `to_csv`; normalize `source_csv` path matching; only `_save_all_loaded_csvs` when discovery dirty.
3. [`whisper_timestamped/app_config.py`](whisper-timestamped/whisper_timestamped/app_config.py) + prefs load/save: add `collapse_duplicate_csv_sources()`; run on restore/save so legacy+new pairs do not stick.
4. [`whisper_timestamped/recording_formats/completeness.py`](whisper-timestamped/whisper_timestamped/recording_formats/completeness.py): normalize `full_path` in `upsert_filelist_csv_row` before match/append.
5. Repair on disk (with `.bak`):
   - WhisperApp `2026-11-26_audio_file_list.csv` → ~608 rows
   - REC continuous `2026-10-23_rec_continuous_video_recorder_file_list.csv` → ~837 rows
6. Tests: same CSV on two sources loads once; duplicated `full_path` rows collapse on load/write; source collapse prefers `audio_dir`; upsert matches slash variants.

## Out of scope

- Full re-scan of audio dirs.
- Changing discovery search paths beyond the dirty-save guard.
