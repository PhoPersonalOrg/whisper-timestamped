# Running Via CLI

On WSL, paths below use `/mnt/h/...`. Windows / `H:/...` also work — `host_path` remaps them. Native macOS and Linux use POSIX defaults (Dropbox, `~/Movies`, `~/.cache/whisper`) and reject Windows drive-letter paths.

```bash
## 1) Build a filelist for a dated WhisperApp folder
uv run python scripts/iOSWhisperAppHelpers/extract_m4a_creation_times.py \
  --format ios_whisper_app \
  --audio-dir "/mnt/h/backups/2026-09-21_iPhone15Pro/WhisperApp/Audio/2026-10-07" \
  "/mnt/h/backups/2026-09-21_iPhone15Pro/WhisperApp/filelists/2026-10-07_audio_file_list.csv"

## 2) Transcribe from that filelist (--format + --filelist + --output_dir)
uv run python scripts/process_recordings.py \
  --format ios_whisper_app \
  --filelist "/mnt/h/backups/2026-09-21_iPhone15Pro/WhisperApp/filelists/2026-10-07_audio_file_list.csv" \
  --output_dir "/mnt/h/backups/2026-09-21_iPhone15Pro/WhisperApp/transcriptions"

## 3) Glob a directory instead of a filelist (--recordings_dir + --video_extensions)
uv run python scripts/process_recordings.py \
  --format ios_whisper_app \
  --recordings_dir "/mnt/h/backups/2026-09-21_iPhone15Pro/WhisperApp/Audio/2026-10-07" \
  --video_extensions ".m4a,.caf" \
  --output_dir "/mnt/h/backups/2026-09-21_iPhone15Pro/WhisperApp/transcriptions"

## 4) Format defaults only (no --filelist / --recordings_dir)
##    ios_whisper_app → newest *file_list*.csv under WhisperApp/filelists/
uv run python scripts/process_recordings.py --format ios_whisper_app

## 5) Another format (VoiceMemos filelist mode)
uv run python scripts/process_recordings.py \
  --format voice_memos \
  --filelist "/mnt/h/backups/2026-09-21_iPhone15Pro/VoiceMemos/filelists/2026-09-29_voicememos_audio_file_list.csv"
```

macOS / Linux examples (Just Press Record lives under Dropbox Audio Recordings on this layout):

```bash
uv run python scripts/process_recordings.py \
  --format just_press_record \
  --recordings_dir "$HOME/Dropbox (Personal)/Databases/Audio Recordings" \
  --video_extensions ".m4a,.caf" \
  --output_dir "$HOME/Dropbox (Personal)/Databases/Audio Recordings/TRANSCRIPTIONS"

uv run python scripts/process_recordings.py \
  --format rec_continuous_video_recorder \
  --recordings_dir "$HOME/Movies/REC_continuous_video_recorder" \
  --output_dir "$HOME/Movies/REC_continuous_video_recorder/transcriptions"

## Format defaults only — no H:/ or F:/ paths on native macOS/Linux
uv run python scripts/process_recordings.py --format just_press_record
```

### `process_recordings.py` flags

| Flag | Purpose |
|------|---------|
| `--format` / `-f` | Format id: `debut`, `ios_whisper_app`, `just_press_record`, `pholog_raw_audio`, `rec_continuous_video_recorder` (alias `rec_continuous`), `voice_memos` (default: `ios_whisper_app`) |
| `--filelist` | CSV with a `full_path` column; mutually exclusive with `--recordings_dir` |
| `--recordings_dir` | Directory to glob for media; mutually exclusive with `--filelist` |
| `--output_dir` | Where transcripts are written (default: format’s `default_output_dir`) |
| `--video_extensions` | Comma-separated extensions for directory mode, e.g. `.m4a,.caf` (default: format’s `media_extensions`) |

Provide **at most one** of `--filelist` or `--recordings_dir`. When neither is set, the format’s default input mode is used (filelist formats pick the newest matching CSV by mtime).

## Reprocess non-Cohere transcripts

Scan GUI watch folders / sources for **active** transcripts that were not produced by a Cohere-family backend (`cohere` / `mlx`), write a resumable queue CSV, then re-transcribe (or promote an archived Cohere version) with progress tracked in that CSV.

```bash
## Discover + re-transcribe (reads Audio Recording Manager QSettings watch folders)
uv run --extra gui python scripts/reprocess_non_cohere.py

## Discover only → filelists/reprocess_non_cohere_queue.csv
uv run --extra gui python scripts/reprocess_non_cohere.py --discover-only

## Resume / run from an existing queue (no PyQt / GUI extra required)
uv run python scripts/reprocess_non_cohere.py --from-queue \
  --queue filelists/reprocess_non_cohere_queue.csv

## Use a portable *.arm.config instead of GUI prefs
uv run python scripts/reprocess_non_cohere.py --config path/to/sources.arm.config
```

Useful flags: `--queue PATH`, `--force-all` (retry done rows too), `--backend` / `--model` / `--transcript-mode` (defaults match the GUI Cohere/MLX platform defaults).

## Multi-directory `.arm.config`

`.arm` means **Audio Recording Manager** (the GUI app), not ARM hardware/CPU. Files named `*.arm.config` are portable JSON source-set configs for that app.

Index several recordings folders (different formats or the same format) via a portable JSON config:

```json
{
  "version": 1,
  "name": "Phone + LSL raw",
  "timezone": "America/Los_Angeles",
  "sources": [
    {
      "id": "whisper_active",
      "audio_dir": "H:/backups/2026-09-21_iPhone15Pro/WhisperApp/Audio/ACTIVE",
      "format_id": "ios_whisper_app",
      "default_output_dir": "transcriptions",
      "enabled": true
    },
    {
      "id": "pholog_raw",
      "audio_dir": "E:/Dropbox (Personal)/Databases/UnparsedData/PhoLogToLabStreamingLayer_logs/raw_audio",
      "format_id": "pholog_raw_audio",
      "default_output_dir": "transcriptions",
      "enabled": true
    }
  ]
}
```

`default_output_dir` is per-source (relative to `audio_dir`, or absolute). It wins over Settings → Default output dir; Settings is only a fallback when the field is empty. Opening a config / Scan All with `--write-back` infers missing values from existing transcript folders on disk.

On native macOS/Linux, put POSIX paths in `.arm.config` (for example `$HOME/Dropbox (Personal)/Databases/Audio Recordings` or `$HOME/Dropbox (Personal)/Databases/UnparsedData/PhoLogToLabStreamingLayer_logs/raw_audio`). Drive-letter paths such as `H:/...` are rejected.

```bash
## Scan every enabled source (writes per-source filelist CSVs)
uv run python scripts/scan_from_config.py path/to/sources.arm.config --write-back

## Same via extract_m4a_creation_times
uv run python scripts/iOSWhisperAppHelpers/extract_m4a_creation_times.py \
  --config path/to/sources.arm.config
```

In the GUI: **File → Open Config…** (loads/replaces the source set), then **Scan All Sources** if CSVs are missing. **File → Save Config** / **Edit Sources…** update the same file. Opening a config also syncs enabled sources into Watch folders.

## Running via GUI

On Windows, double-click `Launch GUI.bat` in the repo root. It runs `uv` with the `gui` extra (PyQt6) and opens the Audio Recording Manager.

From a terminal in the repo root:

```bash
uv run --extra gui whisper_timestamped_gui
# equivalent:
uv run --extra gui python -m scripts.gui
```

### Single-file Windows executable

Double-click `Build GUI.exe.bat`, or from a terminal:

```bash
uv run --extra gui python scripts/build_gui_exe.py
```

That writes `dist/whisper_timestamped_gui.exe` (one file, console window kept so startup and transcribe errors stay visible). First unpack on launch is slow, and with CUDA PyTorch the exe is typically several GB.

`ffmpeg` / `ffprobe` must still be on PATH (scan, playback fallback, and decode). Whisper / Hugging Face weights are **not** bundled; they download into the user cache on first transcribe.