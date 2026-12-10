#!/usr/bin/env python3
"""Scan all enabled sources listed in a ``*.arm.config`` JSON file.

``.arm`` = Audio Recording Manager (the GUI app), not ARM/CPU.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from whisper_timestamped.app_config import (
    fill_missing_output_dirs,
    load_app_config,
    save_app_config,
    scan_source_to_csv,
    validate_sources,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build/probe filelist CSVs for every enabled source in an "
            ".arm.config file (multi-directory indexing)."
        )
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to a *.arm.config JSON file",
    )
    parser.add_argument(
        "--write-back",
        action="store_true",
        help="Update csv_path fields in the config file after scanning",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and list sources without scanning",
    )
    args = parser.parse_args(argv)

    try:
        cfg = load_app_config(args.config)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    filled = fill_missing_output_dirs(cfg.sources)
    if filled:
        print(f"Inferred default_output_dir for {filled} source(s)")

    warnings = validate_sources(cfg.sources)
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)

    enabled = cfg.enabled_sources()
    if not enabled:
        print("No enabled sources in config.", file=sys.stderr)
        return 1

    print(f"Config: {args.config} ({cfg.name or 'unnamed'})")
    print(f"Sources: {len(enabled)} enabled / {len(cfg.sources)} total")

    if args.dry_run:
        for spec in enabled:
            print(
                f"  - {spec.id}: format={spec.format_id} "
                f"dir={spec.audio_dir or '(none)'} csv={spec.csv_path or '(auto)'} "
                f"out={spec.default_output_dir or '(none)'}"
            )
        if args.write_back and filled:
            save_app_config(args.config, cfg)
            print(f"Updated {args.config} (output dirs only)")
        return 0

    failures = 0
    for spec in enabled:
        if not (spec.audio_dir or "").strip():
            print(f"skip {spec.id}: no audio_dir", file=sys.stderr)
            continue
        print(f"Scanning {spec.id} ({spec.format_id}) → {spec.audio_dir}")
        try:
            csv_path = scan_source_to_csv(spec, default_tz=cfg.timezone)
            spec.csv_path = str(csv_path)
        except Exception as exc:
            print(f"  FAILED: {exc}", file=sys.stderr)
            failures += 1
            continue
        print(f"  wrote {csv_path}")
        if not (spec.default_output_dir or "").strip():
            fill_missing_output_dirs({spec.id: spec})
    ## END for spec in enabled....

    if args.write_back:
        save_app_config(args.config, cfg)
        print(f"Updated {args.config}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
