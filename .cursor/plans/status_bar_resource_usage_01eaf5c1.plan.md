---
name: Status bar resource usage
overview: Add a right-side footer readout of system CPU, RAM, and (when CUDA is available) GPU utilization/VRAM that polls only while a transcription job is running.
todos:
  - id: dep-psutil
    content: Add psutil to gui (and full) extras in pyproject.toml
    status: completed
  - id: resource-monitor
    content: Add scripts/gui/resource_monitor.py sampler + formatter
    status: completed
  - id: wire-statusbar
    content: Wire _resource_label + 1s QTimer start/stop around transcription in main_window.py
    status: completed
isProject: false
---

# Status-bar CPU / GPU / RAM during transcription

## Feasibility

Yes. Transcription already drives the footer via [`_refresh_transcribe_status_bar`](whisper-timestamped/scripts/gui/main_window.py) / [`_update_status_bar`](whisper-timestamped/scripts/gui/main_window.py). Work runs **in-process** in [`TranscribeWorker`](whisper-timestamped/scripts/gui/transcribe_worker.py) (QThread → `process_recordings`), so the GUI process can read CPU/RAM with `psutil` and GPU with `torch.cuda` without talking to a child process.

## Approach

Keep job progress on the existing left/permanent `_status_label`. Add a second permanent widget `_resource_label` on the right so progress text and resource stats never overwrite each other.

```mermaid
flowchart LR
  start[Transcribe start] --> timer[QTimer 1s]
  timer --> sample[sample_resources]
  sample --> label[_resource_label]
  done[Transcribe done/error] --> stop[Stop timer + clear label]
```

**Defaults (no extra prefs):**
- Show metrics **only while transcribing** (start timer when the worker starts; stop/clear on done/error/cancel completion).
- **System-wide** CPU % and RAM used/total (more useful than process-only under multi-threaded Torch).
- **GPU** when `torch.cuda.is_available()`: utilization % (best-effort via `torch.cuda.utilization`) + VRAM used/total from `torch.cuda.mem_get_info()`. If CUDA is absent or queries fail, omit the GPU segment (no hard NVML dependency).

Example footer right side: `CPU 87%  │  RAM 24.1/31.9 GB  │  GPU 92%  6.2/8.0 GB`

## Code changes

1. **[`pyproject.toml`](whisper-timestamped/pyproject.toml)** — add `psutil` to the `gui` optional-dependencies (and `full` if that extra is meant to cover the GUI).

2. **New [`scripts/gui/resource_monitor.py`](whisper-timestamped/scripts/gui/resource_monitor.py)** — small pure helper:
   - `sample_resources() -> str` formatting the status string
   - `psutil.cpu_percent(interval=None)` after a one-time prime
   - `psutil.virtual_memory()` for RAM
   - optional CUDA block wrapped in try/except so missing/broken CUDA never breaks the UI

3. **[`scripts/gui/main_window.py`](whisper-timestamped/scripts/gui/main_window.py)**:
   - In `_build_status_bar`: create `_resource_label` (empty, right-aligned), `addPermanentWidget` after `_status_label`
   - Add `_resource_timer = QTimer` (~1000 ms) → `_refresh_resource_label`
   - Start timer + immediate refresh when launching the worker (near where status is set to `Transcribing 0/N…`)
   - Stop timer and clear `_resource_label` in `_on_transcription_done` / `_on_transcription_error` (and any path that returns the bar to idle counts)

No style overhaul needed; existing [`QStatusBar`](whisper-timestamped/scripts/gui/style.py) rules apply. Optional monospace/`setMinimumWidth` only if the label jitter is noticeable.

## Out of scope

- Always-on idle monitoring
- Settings toggle / graphing
- Per-process-only CPU (can add later if useful)
- New NVIDIA package dependency (`pynvml`) — rely on Torch’s CUDA helpers first
