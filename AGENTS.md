## Learned User Preferences

- Do not introduce single-use helper functions; inline them or nest them in their only caller unless they genuinely simplify or generalize the code.
- Fix the root cause of warnings and log noise where possible instead of only suppressing them.
- Timestamp accuracy and audio/video alignment are critical; prefer approaches that preserve exact timing.
- Show datetimes in local 12-hour time, e.g. `2026-10-07 (Wed) 4:56pm`; recording tables default to newest-first, with unparseable or empty dates at the bottom.
- Everything must keep working on both native Windows PowerShell and WSL2 (auto-convert Windows/WSL paths, support offline model loading when models are cached).
- When asked how to run something, give exact copy-paste PowerShell command lines.
- GUI state (selected directories/files, column visibility, settings) should persist across launches.

## Learned Workspace Facts

- Python project managed with `uv` (`uv sync`); the GUI runs via `uv run --extra gui whisper_timestamped_gui` or `Launch GUI.bat`, and `Build GUI.exe.bat` (`scripts/build_gui_exe.py`) builds `dist/whisper_timestamped_gui.exe`.
- Transcription backends: OpenAI Whisper, `crisperwhisper` (transformers runtime on Windows, CT2 runtime on WSL2; modes are `verbatim`/`intended`), and `cohere` (e.g. `cohere-transcribe-2`).
- Recording formats are classes in `whisper_timestamped/recording_formats/` (registered in `registry.py`), e.g. Debut, `REC_continuous_video_recorder` (`CAM_*` videos), iOSWhisperApp, Just Press Record, Apple VoiceMemos, PhoLog raw audio.
- `scripts/process_recordings.py` is the batch transcriber; CLI flags `--format`, `--filelist`, `--recordings_dir`, `--output_dir`, `--video_extensions` (examples in `README_RUNNING_CLI.md`); filelist CSVs use a `full_path` column and get `transcript_*` columns written back.
- `*.arm.config` ("Audio Recording Manager") files are portable JSON multi-source configs (`whisper_timestamped/app_config.py`, `scripts/scan_from_config.py`), with per-source `default_output_dir`.
- `scripts/reprocess_non_cohere.py` queues and re-transcribes recordings lacking a Cohere transcript in any transcript folder (`--from-queue` to resume).
- `transcript_browser_rs/` is a Rust (egui) transcript browser; `transcript_browser export --db <path>` (or `Export Transcript DB.bat`, defaulting to `TRANSCRIPT_ARCHIVE_DB`) writes a portable SQLite+FTS5 archive that the browser can open without the original files.
- iOS export helpers (file lists, m4a/caf creation-time extraction, dedupe, `--move-duplicates` to `_DUP/`) live in `scripts/iOSWhisperAppHelpers/`.
