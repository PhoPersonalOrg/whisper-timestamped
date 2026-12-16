"""Stable filesystem path comparison keys (slash / case / resolve)."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def normalize_path_key(path: str | Path) -> str:
    """Stable comparison key for file paths (slash / case / resolve)."""
    text = str(path or "").strip()
    if not text:
        return ""
    p = Path(text).expanduser()
    try:
        p = p.resolve()
    except OSError:
        pass
    ## END try resolve....

    key = os.path.normcase(str(p)).replace("\\", "/")
    if sys.platform == "win32":
        key = key.lower()
    ## END if win32....

    return key
