import argparse
import gc
import json
import os
import re
import signal
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import pandas as pd
import torch
from whisper.utils import str2bool, optional_float, optional_int
import whisper_timestamped as whisper
from whisper_timestamped.transcribe import write_csv, flatten, remove_keys, get_vad_segments
from whisper_timestamped.parse_video_filename import build_EDF_compatible_video_filename, parse_video_filename
from whisper_timestamped.recording_formats import get_format, list_format_ids
# from whisper_timestamped import remove_non_speech
from whisper_timestamped.transcribe import remove_non_speech
from scripts.transcript_outputs import (
    TRANSCRIPTION_PARAMS_KEY,
    VERSION_POLICY_FORCE_NEW,
    VERSION_POLICY_OVERWRITE_ACTIVE,
    VERSION_POLICY_PROMOTE,
    VERSION_POLICY_SKIP_IF_EXISTS,
    _discard_transcript_outputs,
    collect_extant_status_cols,
    enrich_transcription_params,
    ensure_transcript_status_columns,
    find_matching_transcript,
    flatten_write_results_to_transcript_cols,
    list_transcript_artifact_paths,
    params_sidecar_path,
    params_to_filelist_cols,
    prepare_active_for_new_version,
    promote_version_to_active,
    row_paths_for_version,
    write_params_sidecar,
)
from scripts.transcribe_queue import (
    callback_row_index,
    coerce_row_index,
    job_loop_action,
)
from scripts.strip_repetition_loops import strip_trailing_repetition_loops
from scripts.label_media_speakers import (
    attach_label_meta,
    is_pholog_format_id,
    label_dense_media_speakers,
)
from scripts.export_transcript_archive import maybe_export_archive


DEFAULT_FORMAT = "ios_whisper_app"


def _parse_video_extensions(value: str) -> List[str]:
    """Comma-separated extensions → list with leading dots, lowercased."""
    exts: List[str] = []
    for part in value.split(","):
        part = part.strip().lower()
        if not part:
            continue
        if not part.startswith("."):
            part = f".{part}"
        exts.append(part)
    ## END for part in value.split(",")....
    if not exts:
        raise argparse.ArgumentTypeError(
            "video_extensions must be a non-empty comma-separated list "
            "(e.g. .m4a,.caf)"
        )
    return exts


def _running_in_wsl() -> bool:
    """True when running inside WSL (not native Windows or bare Linux)."""
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
        return True
    try:
        with open("/proc/version", encoding="utf-8") as f:
            return "microsoft" in f.read().lower()
    except OSError:
        return False


def host_path(path: Union[str, Path]) -> Path:
    """Map Windows drive paths ↔ WSL ``/mnt/<drive>/...`` for the current host.

    Convert before ``.resolve()``. Unrelated paths are returned unchanged.
    """
    s = str(path).replace("\\", "/")
    drive_m = re.match(r"^([A-Za-z]):/(.*)$", s)
    if drive_m:
        letter, rest = drive_m.group(1), drive_m.group(2)
        if _running_in_wsl():
            return Path(f"/mnt/{letter.lower()}/{rest}")
        return Path(f"{letter}:/{rest}")

    mnt_m = re.match(r"^/mnt/([a-zA-Z])/(.*)$", s)
    if mnt_m and sys.platform == "win32" and not _running_in_wsl():
        letter, rest = mnt_m.group(1).upper(), mnt_m.group(2)
        return Path(f"{letter}:/{rest}")

    return Path(path)

try:
    # Old whisper version # Before https://github.com/openai/whisper/commit/da600abd2b296a5450770b872c3765d0a5a5c769
    from whisper.utils import write_txt, write_srt, write_vtt
    write_tsv = lambda transcript, file: write_csv(transcript, file, sep="\t", header=True, text_first=False, format_timestamps=lambda x: round(1000 * x))

except ImportError:
    # New whisper version
    from whisper.utils import get_writer

    def do_write(transcript, file, output_format):
        writer = get_writer(output_format, os.path.curdir)
        try:
            return writer.write_result({"segments": list(transcript)}, file, {
                "highlight_words": False,
                "max_line_width": None,
                "max_line_count": None,
            })
        except TypeError:
            # Version <= 20230314
            return writer.write_result({"segments": transcript}, file)
    def get_do_write(output_format):
        return lambda transcript, file: do_write(transcript, file, output_format)

    write_txt = get_do_write("txt")
    write_srt = get_do_write("srt")
    write_vtt = get_do_write("vtt")
    write_tsv = get_do_write("tsv")


# Ctrl+C: 1× soft-stop after current file; 3× within this window force-aborts.
_SIGINT_WINDOW_S = 2.0


class _GracefulInterruptState:
    """SIGINT: soft-stop after current recording; 3 quick presses force-abort."""

    def __init__(self) -> None:
        self.stop_after_current = False
        self.force_abort = False
        self.skip_indices: set = set()
        self._press_times: List[float] = []
        self.current_base_name: Optional[str] = None
        self.output_dir: Optional[Path] = None
        self._prev_handler = None

    def install(self) -> None:
        try:
            self._prev_handler = signal.signal(signal.SIGINT, self._on_sigint)
        except (ValueError, AttributeError):
            # Not in main thread of main interpreter (e.g. GUI worker thread)
            self._prev_handler = None


    def restore(self) -> None:
        if self._prev_handler is not None:
            try:
                signal.signal(signal.SIGINT, self._prev_handler)
            except (ValueError, AttributeError):
                pass
            self._prev_handler = None

    def _on_sigint(self, signum, frame) -> None:
        now = time.monotonic()
        self._press_times = [t for t in self._press_times if now - t < _SIGINT_WINDOW_S]
        self._press_times.append(now)
        n = len(self._press_times)
        if n >= 3:
            self.force_abort = True
            self.stop_after_current = True
            print(
                "\n  ! Force-abort: discarding in-flight work and stopping...",
                file=sys.stderr,
                flush=True,
            )
            # Restore default so a stuck abort can still be killed.
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            raise KeyboardInterrupt
        self.stop_after_current = True
        if n == 1:
            print(
                "\n  ! Ctrl+C: finishing current recording, then stopping. "
                "Press Ctrl+C twice more quickly to force-abort.",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(
                "\n  ! Ctrl+C again (quickly) to force-abort current recording.",
                file=sys.stderr,
                flush=True,
            )


def _register_output(output_files: dict, key: str, base_name: str, path: Path) -> None:
    output_files.setdefault(key, {})[base_name] = path


def write_results(
    result,
    output_dir: Path,
    base_name: str,
    output_formats=['json', 'csv', 'srt', 'vtt', 'txt'],
    params: Optional[Dict] = None,
):
    """ Writes the results object out to disk
    base_name = video_file.stem
    output_files = write_results(result, output_dir=output_dir, base_name=base_name)

    """
    output_file_path: Path = output_dir.joinpath(base_name)
    print(F'building output files for output_file_path: "{output_file_path.as_posix()}"')
    output_files: dict = {}

    if "json" in output_formats:
        try:
            a_file = output_file_path.with_suffix(".words.json")
            payload = dict(result) if isinstance(result, dict) else result
            if params and isinstance(payload, dict):
                payload = dict(payload)
                payload[TRANSCRIPTION_PARAMS_KEY] = params
            ## END if params and isinstance(payload, dict)....

            with open(a_file, "w", encoding="utf-8") as js:
                json.dump(payload, js, indent=2, ensure_ascii=False)
            _register_output(output_files, "json", base_name, a_file)
            print(f"  ✓ Saved: {a_file.name}")
        except Exception as e:
            print(f"  ✗ Error saving JSON: {e}")

    if "csv" in output_formats:
        try:
            a_file = output_file_path.with_suffix(".csv")
            with open(a_file, "w", encoding="utf-8") as csv:
                write_csv(result["segments"], file=csv, header=True)
            _register_output(output_files, "csv", base_name, a_file)
            print(f"  ✓ Saved: {a_file.name}")
        except Exception as e:
            print(f"  ✗ Error saving CSV: {e}")

        try:
            a_file = output_file_path.with_suffix(".words.csv")
            with open(a_file, "w", encoding="utf-8") as csv:
                write_csv(flatten(result["segments"], "words"), file=csv, header=True)
            _register_output(output_files, "words.csv", base_name, a_file)
            print(f"  ✓ Saved: {a_file.name}")
        except Exception as e:
            print(f"  ✗ Error saving words CSV: {e}")

    if "txt" in output_formats:
        try:
            a_file = output_file_path.with_suffix(".txt")
            with open(a_file, "w", encoding="utf-8") as txt:
                write_txt(result["segments"], file=txt)
            _register_output(output_files, "txt", base_name, a_file)
            print(f"  ✓ Saved: {a_file.name}")
        except Exception as e:
            print(f"  ✗ Error saving TXT: {e}")

    if "vtt" in output_formats:
        try:
            a_file = output_file_path.with_suffix(".vtt")
            with open(a_file, "w", encoding="utf-8") as vtt:
                write_vtt(remove_keys(result["segments"], "words"), file=vtt)
            _register_output(output_files, "vtt", base_name, a_file)
            print(f"  ✓ Saved: {a_file.name}")
        except Exception as e:
            print(f"  ✗ Error saving VTT: {e}")

        try:
            a_file = output_file_path.with_suffix(".words.vtt")
            with open(a_file, "w", encoding="utf-8") as vtt:
                write_vtt(flatten(result["segments"], "words"), file=vtt)
            _register_output(output_files, "words.vtt", base_name, a_file)
            print(f"  ✓ Saved: {a_file.name}")
        except Exception as e:
            print(f"  ✗ Error saving words VTT: {e}")

    if "srt" in output_formats:
        try:
            a_file = output_file_path.with_suffix(".srt")
            with open(a_file, "w", encoding="utf-8") as srt:
                write_srt(remove_keys(result["segments"], "words"), file=srt)
            _register_output(output_files, "srt", base_name, a_file)
            print(f"  ✓ Saved: {a_file.name}")
        except Exception as e:
            print(f"  ✗ Error saving SRT: {e}")

        try:
            a_file = output_file_path.with_suffix(".words.srt")
            with open(a_file, "w", encoding="utf-8") as srt:
                write_srt(flatten(result["segments"], "words"), file=srt)
            _register_output(output_files, "words.srt", base_name, a_file)
            print(f"  ✓ Saved: {a_file.name}")
        except Exception as e:
            print(f"  ✗ Error saving words SRT: {e}")

    if "tsv" in output_formats:
        try:
            a_file = output_file_path.with_suffix(".tsv")
            with open(a_file, "w", encoding="utf-8") as csv:
                write_tsv(result["segments"], file=csv)
            _register_output(output_files, "tsv", base_name, a_file)
            print(f"  ✓ Saved: {a_file.name}")
        except Exception as e:
            print(f"  ✗ Error saving TSV: {e}")

        try:
            a_file = output_file_path.with_suffix(".words.tsv")
            with open(a_file, "w", encoding="utf-8") as csv:
                write_tsv(flatten(result["segments"], "words"), file=csv)
            _register_output(output_files, "words.tsv", base_name, a_file)
            print(f"  ✓ Saved: {a_file.name}")
        except Exception as e:
            print(f"  ✗ Error saving words TSV: {e}")

    if params:
        try:
            sidecar = write_params_sidecar(output_dir, base_name, params)
            _register_output(output_files, "params", base_name, sidecar)
            print(f"  ✓ Saved: {sidecar.name}")
        except Exception as e:
            print(f"  ✗ Error saving params: {e}")
        ## END try write params sidecar....
    ## END if params....

    return output_files


def _invoke_job_cb(callback: Optional[Callable], *args) -> None:
    """Call an optional job callback, swallowing callback errors."""
    if callback is None:
        return
    try:
        callback(*args)
    except Exception as exc:
        print(f"  ~ Job callback error: {type(exc).__name__}: {exc}")


# One loaded model per process: repeated process_recordings() calls (reprocess
# groups, GUI batches, watcher events) must not reload multi-GB weights each time.
_MODEL_CACHE: Dict[tuple, object] = {}


def release_memory() -> None:
    """Collect Python garbage and return cached CUDA blocks to the driver."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def release_cached_models() -> None:
    """Drop the cached transcription model and free its memory."""
    _MODEL_CACHE.clear()
    release_memory()


def _get_or_load_model(
    *,
    backend: str,
    model_name: str,
    model_path_root: Path,
    device: str,
    crisper_runtime: str,
    show_root: bool,
):
    key = (backend, model_name, str(model_path_root), device, crisper_runtime)
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        print(f"Reusing loaded model {model_name!r} (backend={backend}, device={device})")
        return cached
    ## END if cached....

    if _MODEL_CACHE:
        release_cached_models()
    ## END if other model cached....

    print(
        f"Loading Whisper model {model_name!r} (backend={backend}, device={device}"
        + (f", model_path_root='{model_path_root.as_posix()}'" if show_root else "")
        + ")..."
    )
    t0_model = time.perf_counter()
    model = whisper.load_model(
        model_name,
        download_root=str(model_path_root),
        device=device,
        backend=backend,
        crisper_runtime=crisper_runtime,
    )
    runtime_note = ""
    if backend == "crisperwhisper" and hasattr(model, "runtime"):
        runtime_note = f" crisper_runtime={model.runtime!r}"
    print(
        f"Whisper model loaded.{runtime_note} "
        f"(Model load: {time.perf_counter() - t0_model:.1f}s)"
    )
    _MODEL_CACHE[key] = model
    return model


def _resolve_job_format_id(format_id: Optional[str], filelist_df: Optional[pd.DataFrame], persist_idx) -> Optional[str]:
    """Prefer per-row ``format_id`` from the filelist when present; else the batch format."""
    if filelist_df is not None and persist_idx is not None and "format_id" in filelist_df.columns:
        try:
            raw = filelist_df.loc[persist_idx, "format_id"]
        except Exception:
            raw = None
        if raw is not None and pd.notna(raw) and str(raw).strip():
            return str(raw).strip()
        ## END if row format_id....
    ## END if filelist has format_id....

    if format_id is not None and str(format_id).strip():
        return str(format_id).strip()
    return None


def _should_label_dense_media(label_dense_media: Optional[bool], job_format_id: Optional[str]) -> bool:
    """Auto-enable dense-media speaker labeling for PhoLog jobs unless explicitly overridden."""
    if label_dense_media is True:
        return True
    if label_dense_media is False:
        return False
    return is_pholog_format_id(job_format_id)


def process_recordings(
    recordings_dir: Optional[Path] = None,
    output_dir=None,
    video_extensions=['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.m4v'],
    model_path_root: Path = Path(r'F:\AITEMP\whisper_models'),
    backend: str = "openai-whisper",
    model_name: str = None,
    crisper_mode: str = "verbatim",
    crisper_runtime: str = "auto",
    cohere_transcript_mode: str = "verbatim",
    filelist_csv: Optional[Path] = None,
    interrupt: Optional[_GracefulInterruptState] = None,
    on_file_start: Optional[Callable] = None,
    on_file_done: Optional[Callable] = None,
    on_file_skip: Optional[Callable] = None,
    on_file_error: Optional[Callable] = None,
    on_progress: Optional[Callable] = None,
    hotwords: Optional[List[str]] = None,
    initial_prompt: Optional[str] = None,
    result_corrector: Optional[Callable] = None,
    version_policy: str = VERSION_POLICY_SKIP_IF_EXISTS,
    promote_hash: Optional[str] = None,
    format_id: Optional[str] = None,
    label_dense_media: Optional[bool] = None,
):
    has_filelist = filelist_csv is not None
    has_dir = recordings_dir is not None
    if has_filelist == has_dir:
        raise ValueError(
            "Provide exactly one of filelist_csv or recordings_dir "
            f"(got filelist_csv={filelist_csv!r}, recordings_dir={recordings_dir!r})"
        )
    ## END if has_filelist == has_dir....

    filelist_df: Optional[pd.DataFrame] = None
    filelist_path: Optional[Path] = None
    # jobs: (audio_path, base_name, persist_idx, callback_idx)
    jobs: List[Tuple[Path, str, Optional[object], Optional[int]]] = []
    handled_callback_indices: set = set()

    if has_filelist:
        filelist_path = host_path(filelist_csv).resolve()
        if not filelist_path.is_file():
            raise FileNotFoundError(f"filelist_csv not found: {filelist_path}")
        filelist_df = pd.read_csv(filelist_path)
        if "full_path" not in filelist_df.columns:
            raise ValueError(
                f"filelist_csv missing required 'full_path' column: {filelist_path}"
            )
        print(f'processing_recordings for filelist_csv: "{filelist_path.as_posix()}"...')

        if output_dir is None:
            # filelists/foo.csv → sibling transcriptions/; else beside the CSV
            if filelist_path.parent.name.lower() == "filelists":
                output_dir = filelist_path.parent.parent / "transcriptions"
            else:
                output_dir = filelist_path.parent / "transcriptions"
            ## END if under filelists/....

            output_dir = host_path(output_dir).resolve()
        else:
            output_dir = host_path(output_dir).resolve()
        ## END if output_dir is None....

        output_dir.mkdir(parents=True, exist_ok=True)
        print(f'\t transcriptions will output to output_dir: "{output_dir.as_posix()}"')

        alias_dir = output_dir.parent / "edf_video_aliases"

        for idx, row in filelist_df.iterrows():
            callback_idx = callback_row_index(idx, row)
            # Skip non-keepers flagged by extract_m4a_creation_times (bool or "true"/"1"/"yes")
            if "is_duplicate" in filelist_df.columns:
                dup_raw = row.get("is_duplicate")
                if pd.notna(dup_raw) and (
                    dup_raw is True
                    or str(dup_raw).strip().lower() in ("true", "1", "yes")
                ):
                    print(f"  ~ Skipping duplicate row index={idx}")
                    if callback_idx is not None:
                        handled_callback_indices.add(callback_idx)
                    _invoke_job_cb(on_file_skip, callback_idx, "duplicate")
                    continue
                ## END if truthy is_duplicate....
            ## END if is_duplicate column....

            full_path_raw = row.get("full_path")
            if pd.isna(full_path_raw) or not str(full_path_raw).strip():
                print(f"  ! Missing full_path for row index={idx}")
                if callback_idx is not None:
                    handled_callback_indices.add(callback_idx)
                _invoke_job_cb(on_file_error, callback_idx, "Missing full_path")
                continue
            ## END if full_path missing....

            audio_path = host_path(str(full_path_raw).strip()).resolve()
            if not audio_path.is_file():
                print(f"  ! Missing audio file: {audio_path}")
                if callback_idx is not None:
                    handled_callback_indices.add(callback_idx)
                _invoke_job_cb(on_file_error, callback_idx, f"Missing audio file: {audio_path}")
                continue
            ## END if audio missing....

            name_raw = row.get("name") if "name" in filelist_df.columns else None
            if name_raw is not None and pd.notna(name_raw) and str(name_raw).strip():
                base_name = Path(str(name_raw).strip()).stem
            else:
                base_name = audio_path.stem
            ## END if name present....

            jobs.append((audio_path, base_name, idx, callback_idx))
        ## END for idx, row in filelist_df.iterrows()....

        ensure_transcript_status_columns(filelist_df)
    else:
        recordings_dir = host_path(recordings_dir).resolve()
        print(f'processing_recordings for recordings_dir: "{recordings_dir.as_posix()}"...')
        if output_dir is None:
            output_dir = recordings_dir.joinpath('transcriptions').resolve()
        else:
            output_dir = host_path(output_dir).resolve()
        ## END if output_dir is None....

        output_dir.mkdir(parents=True, exist_ok=True)
        print(f'\t transcriptions will output to output_dir: "{output_dir.as_posix()}"')

        video_files: List[Path] = []
        for ext in video_extensions:
            video_files.extend(recordings_dir.glob(f"*{ext}"))
            video_files.extend(recordings_dir.glob(f"*{ext.upper()}"))
        ## END for ext in video_extensions....

        alias_dir = recordings_dir.parent / "edf_video_aliases"

        for video_file in video_files:
            jobs.append((video_file, video_file.stem, None, None))
        ## END for video_file in video_files....
    ## END if has_filelist....

    if not jobs:
        print("No audio/video files to process")
        return {}

    print(f"Found {len(jobs)} file(s) to process")

    # Load the model once (after file discovery so progress is visible sooner)
    _hf_backends = (
        "crisperwhisper",
        "cohere",
        "cohere-transcribe",
        "mlx",
        "mlx-cohere",
        "mlx-audio",
    )
    if model_name is None:
        if backend == "crisperwhisper":
            model_name = "turbo"
        elif backend in ("cohere", "cohere-transcribe"):
            model_name = "cohere-transcribe-2"
        elif backend in ("mlx", "mlx-cohere", "mlx-audio"):
            model_name = "cohere-transcribe-2-8bit"
        else:
            model_name = "medium.en"
    model_path_root = host_path(model_path_root).resolve()
    # CrisperWhisper / Cohere weights come from HuggingFace cache, not model_path_root.
    if backend not in _hf_backends:
        assert model_path_root.exists()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _get_or_load_model(
        backend=backend,
        model_name=model_name,
        model_path_root=model_path_root,
        device=device,
        crisper_runtime=crisper_runtime,
        show_root=backend not in _hf_backends,
    )

    # Preload Silero VAD so first-file transcribe does not stall with no progress
    print("Loading Silero VAD...")
    get_vad_segments(torch.zeros(16000, dtype=torch.float32), method="silero")  # 1s at 16kHz (Whisper SAMPLE_RATE)
    print("Done.")

    run_params = enrich_transcription_params({
        "backend": backend,
        "model_name": model_name,
        "crisper_mode": crisper_mode,
        "crisper_runtime": crisper_runtime,
        "cohere_transcript_mode": cohere_transcript_mode,
        "language": "en",
        "vad": "silero",
        "remove_empty_words": True,
        "device": device,
        "hotwords": hotwords,
        "initial_prompt": initial_prompt,
    })
    policy = (version_policy or VERSION_POLICY_SKIP_IF_EXISTS).strip().lower()
    if policy not in (
        VERSION_POLICY_SKIP_IF_EXISTS,
        VERSION_POLICY_FORCE_NEW,
        VERSION_POLICY_OVERWRITE_ACTIVE,
        VERSION_POLICY_PROMOTE,
    ):
        policy = VERSION_POLICY_SKIP_IF_EXISTS
    ## END if policy invalid....


    output_files: dict = {}
    first_file_timed = True
    failed_files: List[Path] = []
    if interrupt is None:
        interrupt = _GracefulInterruptState()
    ## END if interrupt is None....

    interrupt.output_dir = output_dir
    interrupt.install()

    def _persist_filelist_row(row_index: object, transcript_cols: Dict[str, str]) -> None:
        if filelist_df is None or filelist_path is None:
            return
        for col, path_str in transcript_cols.items():
            if col not in filelist_df.columns:
                filelist_df[col] = pd.Series(dtype="object")
            elif filelist_df[col].dtype != "object":
                filelist_df[col] = filelist_df[col].astype("object")
            filelist_df.at[row_index, col] = path_str
        ## END for col, path_str in transcript_cols.items()....

        filelist_df.to_csv(filelist_path, index=False, encoding="utf-8")

    def _mark_handled(callback_idx: Optional[int]) -> None:
        coerced = coerce_row_index(callback_idx)
        if coerced is not None:
            handled_callback_indices.add(coerced)

    def _progress_hook(fraction: float) -> None:
        _invoke_job_cb(on_progress, fraction)

    n_jobs = len(jobs)
    try:
        from whisper_timestamped.crisperwhisper.longform.progress import (
            audio_progress_hook,
        )

        for job_i, (audio_path, base_name, persist_idx, callback_idx) in enumerate(jobs, start=1):
            action = job_loop_action(
                interrupt.stop_after_current,
                interrupt.skip_indices,
                callback_idx,
            )
            if action == "stop":
                print("\nSoft-stop: not starting further recordings after cancel.")
                break
            ## END if action == "stop"....

            if action == "skip":
                print(f"  ~ Skipping cancelled job {audio_path.name} (index={callback_idx})")
                _mark_handled(callback_idx)
                _invoke_job_cb(on_file_skip, callback_idx, "cancelled")
                continue
            ## END if action == "skip"....

            print(f"\nProcessing: {audio_path.name} (base_name={base_name!r})")
            interrupt.current_base_name = base_name
            transcribed = False
            try:
                ## try making a symlink with an EDF+ compatible formatted name: https://www.edfplus.info/specs/video.html
                try:
                    edf_compatible_name = build_EDF_compatible_video_filename(audio_path.name)
                    print(f'\tedf_compatible_name: "{edf_compatible_name}"')
                    alias_dir.mkdir(exist_ok=True)
                    edf_compatible_path = alias_dir / edf_compatible_name
                    if not edf_compatible_path.exists():
                        edf_compatible_path.symlink_to(audio_path.resolve())
                except (ValueError, OSError) as e:
                    print(f"  ~ Skipping EDF alias for {audio_path.name}: {e}")

                # Promote an archived version to active (no re-inference).
                if policy == VERSION_POLICY_PROMOTE:
                    target_hash = (promote_hash or "").strip() or str(
                        run_params.get("params_hash") or ""
                    )
                    if not target_hash:
                        raise ValueError("promote policy requires promote_hash or run params")
                    print(
                        f"  ↕ Promoting archive {target_hash!r} to active for {audio_path.name}"
                    )
                    transcript_cols = promote_version_to_active(
                        output_dir, base_name, target_hash
                    )
                    if persist_idx is not None:
                        _persist_filelist_row(persist_idx, transcript_cols)
                    ## END if persist_idx is not None....

                    interrupt.current_base_name = None
                    _mark_handled(callback_idx)
                    _invoke_job_cb(on_file_done, callback_idx, transcript_cols)
                    continue
                ## END if policy == promote....

                matching = find_matching_transcript(output_dir, base_name, run_params)
                if matching is not None and policy == VERSION_POLICY_SKIP_IF_EXISTS:
                    where = "active" if matching.is_active else f"archive/{matching.params_hash}"
                    print(
                        f"  ✗ Skipping {audio_path.name}: same params already exist "
                        f"({where}, hash={matching.params_hash})"
                    )
                    if matching.is_active:
                        transcript_cols = collect_extant_status_cols(output_dir, base_name)
                    else:
                        # Leave active as-is; refresh filelist from current active if present.
                        if list_transcript_artifact_paths(output_dir, base_name):
                            transcript_cols = collect_extant_status_cols(
                                output_dir, base_name
                            )
                        else:
                            transcript_cols = row_paths_for_version(matching)
                        ## END if active artifacts....
                    ## END if matching.is_active....

                    if persist_idx is not None:
                        _persist_filelist_row(persist_idx, transcript_cols)
                    ## END if persist_idx is not None....

                    interrupt.current_base_name = None
                    _mark_handled(callback_idx)
                    _invoke_job_cb(on_file_done, callback_idx, transcript_cols)
                    continue
                ## END if matching skip....

                # Prepare top-level for a new write (archive or discard previous active).
                if list_transcript_artifact_paths(output_dir, base_name):
                    overwrite = policy == VERSION_POLICY_OVERWRITE_ACTIVE
                    print(
                        f"  ↔ Preparing active outputs for {base_name!r} "
                        f"({'overwrite' if overwrite else 'archive previous'})…"
                    )
                    prepare_active_for_new_version(
                        output_dir,
                        base_name,
                        overwrite_active=overwrite,
                    )
                ## END if active artifacts....

                _invoke_job_cb(on_file_start, callback_idx, base_name, job_i, n_jobs)

                if first_file_timed:
                    print("  Running VAD and transcription...")
                print("  Loading audio...")
                transcribed = True
                t0_audio = time.perf_counter()
                audio = whisper.load_audio(str(audio_path))
                print("  Audio loaded.")
                if first_file_timed:
                    print(f"  First file load_audio: {time.perf_counter() - t0_audio:.1f}s")

                t0_transcribe = time.perf_counter()
                with audio_progress_hook(_progress_hook if on_progress else None):
                    result = whisper.transcribe(
                        model,
                        audio,
                        language="en",
                        vad="silero",
                        remove_empty_words=True,
                        crisper_mode=crisper_mode,
                        cohere_transcript_mode=cohere_transcript_mode,
                        hotwords=hotwords,
                        initial_prompt=initial_prompt,
                    )
                ## END with audio_progress_hook....

                result, strip_info = strip_trailing_repetition_loops(result)
                if strip_info.changed:
                    print(
                        f"  ~ Stripped trailing repetition loop: removed "
                        f"{strip_info.removed} segments "
                        f"(kept {strip_info.kept_reps}× {strip_info.phrase!r})"
                    )
                ## END if strip_info.changed....

                job_format_id = _resolve_job_format_id(format_id, filelist_df, persist_idx)
                if _should_label_dense_media(label_dense_media, job_format_id):
                    result, media_info = label_dense_media_speakers(result)
                    result = attach_label_meta(result, media_info)
                    if media_info.changed:
                        print(
                            f"  ~ Labeled dense media speakers: "
                            f"YouTube={media_info.youtube_words} "
                            f"User={media_info.user_words} words "
                            f"({len(media_info.media_intervals)} interval(s); "
                            f"{media_info.original_segments} → "
                            f"{media_info.final_segments} segments)"
                        )
                    else:
                        print(
                            f"  ~ Labeled speakers: User={media_info.user_words} words "
                            f"(no dense media / YouTube detected)"
                        )
                    ## END if media_info.changed....
                ## END if dense media labeling....

                if result_corrector is not None:
                    result = result_corrector(result)

                if first_file_timed:
                    print(f"  First file transcribe: {time.perf_counter() - t0_transcribe:.1f}s")
                    first_file_timed = False

                curr_output_files_dict = write_results(
                    result,
                    output_dir=output_dir,
                    base_name=base_name,
                    params=run_params,
                )
                for k, curr_out_files_dict in curr_output_files_dict.items():
                    if k not in output_files:
                        output_files[k] = dict()
                    output_files[k].update(**curr_out_files_dict)
                ## END for k, curr_out_files_dict in curr_output_files_dict.items()....

                transcript_cols: Dict[str, str] = {}
                if persist_idx is not None:
                    transcript_cols = flatten_write_results_to_transcript_cols(
                        curr_output_files_dict, base_name
                    )
                    sidecar = params_sidecar_path(output_dir, base_name)
                    transcript_cols.update(
                        params_to_filelist_cols(
                            run_params,
                            sidecar if sidecar.is_file() else None,
                        )
                    )
                    _persist_filelist_row(persist_idx, transcript_cols)
                else:
                    transcript_cols = flatten_write_results_to_transcript_cols(
                        curr_output_files_dict, base_name
                    )
                ## END if persist_idx is not None....

                interrupt.current_base_name = None
                _mark_handled(callback_idx)
                _invoke_job_cb(on_file_done, callback_idx, transcript_cols)
                if interrupt.stop_after_current:
                    print("\nSoft-stop: finished current recording after cancel; stopping.")
                    break
                ## END if interrupt.stop_after_current....

            except KeyboardInterrupt:
                # Force-abort (3× Ctrl+C) or interrupt that escaped soft-stop handling.
                if interrupt.current_base_name is not None:
                    removed = _discard_transcript_outputs(
                        output_dir, interrupt.current_base_name
                    )
                    if removed:
                        print(
                            f"  Discarded partial outputs for {interrupt.current_base_name!r}: "
                            f"{[p.name for p in removed]}"
                        )
                    else:
                        print(
                            f"  No transcript outputs to discard for "
                            f"{interrupt.current_base_name!r} (safe to reprocess)."
                        )
                    ## END if removed....

                    interrupt.current_base_name = None
                ## END if interrupt.current_base_name....

                raise
            except Exception as e:
                failed_files.append(audio_path)
                print(f"  ✗ Error processing {audio_path.name}: [{type(e).__name__}] {e}")
                if persist_idx is not None and filelist_df is not None and filelist_path is not None:
                    # Leave transcript_* empty / unchanged for this failure; still flush CSV.
                    filelist_df.to_csv(filelist_path, index=False, encoding="utf-8")
                ## END if persist_idx is not None....

                interrupt.current_base_name = None
                _mark_handled(callback_idx)
                _invoke_job_cb(
                    on_file_error, callback_idx, f"{type(e).__name__}: {e}"
                )
                continue
            finally:
                if transcribed:
                    audio = result = None
                    release_memory()
                ## END if transcribed....
            ## END try/except per file....
        ## END for job_i, (audio_path, base_name, persist_idx, callback_idx) in enumerate....

        for _audio_path, _base_name, _persist_idx, leftover_idx in jobs:
            coerced = coerce_row_index(leftover_idx)
            if coerced is None or coerced in handled_callback_indices:
                continue
            handled_callback_indices.add(coerced)
            _invoke_job_cb(on_file_skip, leftover_idx, "cancelled")
        ## END for _audio_path, _base_name, _persist_idx, leftover_idx in jobs....

    finally:
        interrupt.restore()
    ## END try/finally interrupt handler....

    if failed_files:
        print(f"\nProcessing complete with {len(failed_files)} failed file(s): {[f.name for f in failed_files]}")
    if filelist_path is not None:
        print(f"Filelist updated: {filelist_path}")
    if interrupt.stop_after_current and not interrupt.force_abort:
        print(f"\nStopped after cancel. Output files saved to: {output_dir.resolve()}")
    else:
        print(f"\nProcessing complete! Output files saved to: {output_dir.resolve()}")
    ## END if soft-stop vs complete....

    return output_files


if __name__ == "__main__":
    known_formats = ", ".join(list_format_ids())
    parser = argparse.ArgumentParser(
        description=(
            "Batch-transcribe recordings for a selected format. "
            "Provide at most one of --filelist or --recordings_dir; "
            "when neither is set, uses the format's default input mode."
        )
    )
    parser.add_argument(
        "--format",
        "-f",
        dest="format_id",
        default=DEFAULT_FORMAT,
        choices=list_format_ids(),
        help=f"Recordings format id (known: {known_formats}; default: {DEFAULT_FORMAT})",
    )
    parser.add_argument(
        "--filelist",
        type=Path,
        default=None,
        help="Filelist CSV path (sets filelist_csv; mutually exclusive with --recordings_dir)",
    )
    parser.add_argument(
        "--recordings_dir",
        type=Path,
        default=None,
        help="Directory of media to glob (mutually exclusive with --filelist)",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Transcript output directory (default: format's default_output_dir)",
    )
    parser.add_argument(
        "--video_extensions",
        type=_parse_video_extensions,
        default=None,
        help="Comma-separated media extensions for directory mode (e.g. .m4a,.caf)",
    )
    args = parser.parse_args()

    if args.filelist is not None and args.recordings_dir is not None:
        parser.error("provide at most one of --filelist and --recordings_dir")
    ## END if both input modes....

    fmt = get_format(args.format_id)
    if args.filelist is not None:
        process_recordings_kwargs = {
            "filelist_csv": args.filelist,
            "output_dir": (
                args.output_dir
                if args.output_dir is not None
                else fmt.default_output_dir
            ),
        }
    elif args.recordings_dir is not None:
        process_recordings_kwargs = {
            "recordings_dir": args.recordings_dir,
            "output_dir": (
                args.output_dir
                if args.output_dir is not None
                else fmt.default_output_dir
            ),
            "video_extensions": (
                args.video_extensions
                if args.video_extensions is not None
                else list(fmt.media_extensions)
            ),
        }
    else:
        process_recordings_kwargs = fmt.process_recordings_kwargs(
            output_dir=args.output_dir,
            video_extensions=args.video_extensions,
        )
    ## END if filelist / recordings_dir / format defaults....

    print(
        f"Active recordings format: {fmt.id} ({fmt.label}) -> "
        f"{process_recordings_kwargs}"
    )

    try:
        output_files = process_recordings(
            **process_recordings_kwargs,
            backend="crisperwhisper",
            model_name="turbo",
            crisper_mode="verbatim",
            crisper_runtime="auto",  # CT2 on WSL2 with --extra crisper_ct2; transformers on Windows
            format_id=args.format_id,
        )
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
    print(f'All processing complete! output_files: {output_files}\n\ndone.')
    maybe_export_archive()

