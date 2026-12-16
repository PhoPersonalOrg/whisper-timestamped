"""Sample system CPU / RAM / GPU for the GUI status bar."""

from __future__ import annotations

_cpu_primed = False


def _format_gb(num_bytes: float) -> str:
    return f"{num_bytes / (1024 ** 3):.1f}"


def _gpu_segment() -> str | None:
    """Return a GPU status segment, or None when CUDA is unavailable."""
    try:
        import torch
    except Exception:
        return None
    try:
        if not torch.cuda.is_available():
            return None
        free_b, total_b = torch.cuda.mem_get_info(0)
        used_b = max(0, total_b - free_b)
        parts = [f"GPU"]
        try:
            util = int(torch.cuda.utilization(0))
            parts.append(f"{util}%")
        except Exception:
            pass
        parts.append(f"{_format_gb(used_b)}/{_format_gb(total_b)} GB")
        return " ".join(parts)
    except Exception:
        return None


def sample_resources() -> str:
    """Return a compact status-bar string for CPU, RAM, and optional GPU."""
    global _cpu_primed
    segments: list[str] = []

    try:
        import psutil

        if not _cpu_primed:
            psutil.cpu_percent(interval=None)
            _cpu_primed = True
        cpu = psutil.cpu_percent(interval=None)
        segments.append(f"CPU {cpu:.0f}%")

        mem = psutil.virtual_memory()
        segments.append(
            f"RAM {_format_gb(mem.used)}/{_format_gb(mem.total)} GB"
        )
    except Exception:
        pass

    gpu = _gpu_segment()
    if gpu:
        segments.append(gpu)

    return "  │  ".join(segments)
