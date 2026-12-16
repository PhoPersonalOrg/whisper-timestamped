"""Refresh the portable transcript archive (SQLite + full-text index) after a batch.

Runs ``transcript_browser export --db <path>`` from ``transcript_browser_rs``.
The post-batch hook is opt-in: set ``TRANSCRIPT_ARCHIVE_DB`` to the archive path
(ideally inside a synced folder). ``TRANSCRIPT_BROWSER_EXE`` overrides the
exporter binary location.

Usage::

    python -m scripts.export_transcript_archive --db "%OneDrive%/Transcripts/transcripts.sqlite"
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

ARCHIVE_DB_ENV = "TRANSCRIPT_ARCHIVE_DB"
EXE_ENV = "TRANSCRIPT_BROWSER_EXE"

_REPO_ROOT = Path(__file__).resolve().parent.parent
_EXE_NAME = "transcript_browser.exe" if os.name == "nt" else "transcript_browser"


def find_exporter() -> Optional[Path]:
    override = os.environ.get(EXE_ENV)
    if override:
        return Path(override) if Path(override).is_file() else None
    for profile in ("release", "debug"):
        candidate = _REPO_ROOT / "transcript_browser_rs" / "target" / profile / _EXE_NAME
        if candidate.is_file():
            return candidate
    on_path = shutil.which("transcript_browser")
    return Path(on_path) if on_path else None


def export_archive(db: Path, extra_args: Optional[List[str]] = None) -> int:
    exe = find_exporter()
    if exe is None:
        print(
            "transcript archive: exporter not found; build it with "
            "`cargo build --release` in transcript_browser_rs or set "
            f"{EXE_ENV}",
            file=sys.stderr,
        )
        return 1
    cmd = [str(exe), "export", "--db", str(db), *(extra_args or [])]
    print(f"transcript archive: {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=_REPO_ROOT).returncode


def maybe_export_archive() -> None:
    """Post-batch hook: export only when ``TRANSCRIPT_ARCHIVE_DB`` is set."""
    db = os.environ.get(ARCHIVE_DB_ENV)
    if not db:
        return
    try:
        code = export_archive(Path(os.path.expandvars(db)))
        if code != 0:
            print(f"transcript archive: export exited with code {code}", file=sys.stderr)
    except OSError as e:
        print(f"transcript archive: export failed: {e}", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--db",
        type=Path,
        default=os.environ.get(ARCHIVE_DB_ENV),
        help=f"Archive path (default: ${ARCHIVE_DB_ENV})",
    )
    args, rest = parser.parse_known_args()
    if args.db is None:
        parser.error(f"pass --db or set {ARCHIVE_DB_ENV}")
    sys.exit(export_archive(Path(os.path.expandvars(str(args.db))), rest))
