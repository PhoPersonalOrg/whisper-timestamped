"""Headless stdio MCP server for Audio Recording Manager watch folders."""

from __future__ import annotations

import sys
from pathlib import Path


def repo_root() -> Path:
    """Return the source checkout root containing ``scripts/``."""
    return Path(__file__).resolve().parent.parent


def ensure_repo_on_path() -> Path:
    """Ensure the repository root is on ``sys.path`` for ``scripts.*`` imports."""
    root = repo_root()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root
