"""Tests for whisper_timestamped.mcp_server without loading ASR models or torch."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pandas as pd
import pytest

from whisper_timestamped.app_config import SourceSpec
from whisper_timestamped.mcp_server.catalog import (
    add_new_recordings,
    filter_recordings,
    format_hms,
    format_local_12h,
    get_transcript,
    resolve_watch_folders,
    run_params_from_prefs,
    scan_all_folders,
    search_transcripts,
)
from whisper_timestamped.mcp_server.jobs import JobManager


def _touch_media(path: Path, *, size: int = 1024, mtime: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    os.utime(path, (mtime, mtime))
    return path


def _make_prefs(
    root: Path,
    *,
    format_id: str = "ios_whisper_app",
    csv_path: Path | None = None,
) -> Dict[str, Any]:
    audio_dir = root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    sources: Dict[str, SourceSpec] = {}
    if csv_path is not None:
        sources["src_1"] = SourceSpec(
            id="src_1",
            format_id=format_id,
            audio_dir=str(audio_dir),
            csv_path=str(csv_path),
            default_output_dir="transcriptions",
            timezone="America/Los_Angeles",
            enabled=True,
        )
    return {
        "scan_timezone": "America/Los_Angeles",
        "transcribe_backend": "cohere",
        "transcribe_model": "cohere-transcribe-2",
        "transcribe_crisper_mode": "verbatim",
        "transcribe_output_dir": "",
        "watch_low_priority": True,
        "watch_folders": [
            {
                "format_id": format_id,
                "path": str(audio_dir),
                "enabled": True,
                "recursive": False,
                "default_output_dir": "transcriptions",
            }
        ],
        "sources": sources,
    }


def _write_matching_transcript(
    out_dir: Path,
    base_name: str,
    params: Dict[str, Any],
    *,
    segments: List[Dict[str, Any]] | None = None,
    txt: str | None = None,
) -> None:
    from scripts.transcript_outputs import write_params_sidecar

    out_dir.mkdir(parents=True, exist_ok=True)
    write_params_sidecar(out_dir, base_name, params)
    if segments is not None:
        payload = {
            "text": " ".join(s["text"] for s in segments),
            "language": "en",
            "segments": segments,
        }
        (out_dir / f"{base_name}.words.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
    if txt is not None:
        (out_dir / f"{base_name}.txt").write_text(txt, encoding="utf-8")


def test_gui_init_does_not_eagerly_import_mainwindow() -> None:
    assert "scripts.gui.main_window" not in sys.modules
    assert "torch" not in sys.modules
    import scripts.gui  # noqa: F401
    import scripts.gui.transcript_format  # noqa: F401

    assert "scripts.gui.main_window" not in sys.modules
    assert "torch" not in sys.modules


def test_formatting_helpers() -> None:
    assert format_local_12h(datetime(2026, 10, 7, 16, 56)) == "2026-10-07 (Wed) 4:56pm"
    assert format_local_12h(datetime(2026, 10, 7, 0, 5)) == "2026-10-07 (Wed) 12:05am"
    assert format_local_12h(None) == "(unknown date)"
    assert format_hms(0) == "0:00:00"
    assert format_hms(3723.4) == "1:02:03"


def test_scan_find_and_add_new_recordings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from whisper_timestamped.recording_formats.registry import get_format

    # Keep resolve_watch_filelist_csv inside tmp_path instead of the user's real filelists dir.
    monkeypatch.setattr(get_format("ios_whisper_app"), "default_filelists_dir", None)
    now = time.time()
    old_t = now - 3600
    older_t = now - 7200
    fresh_t = now - 1  # younger than DEFAULT_MIN_AGE_S -> incomplete

    prefs = _make_prefs(tmp_path)
    audio_dir = tmp_path / "audio"
    out_dir = audio_dir / "transcriptions"
    params = run_params_from_prefs(prefs)

    done_file = _touch_media(audio_dir / "2026-10-06_done.m4a", mtime=older_t)
    new_file = _touch_media(audio_dir / "2026-10-07_new_note.m4a", mtime=old_t)
    incomplete_file = _touch_media(audio_dir / "2026-10-07_recording.m4a", mtime=fresh_t)
    zero_file = _touch_media(audio_dir / "2026-10-07_empty.m4a", size=0, mtime=old_t)

    _write_matching_transcript(
        out_dir,
        done_file.stem,
        params,
        txt="Finished note about coffee.",
    )

    folders = resolve_watch_folders(prefs)
    assert len(folders) == 1
    assert folders[0].output_dir == out_dir

    # Initially nothing is in the CSV.
    _, entries = scan_all_folders(prefs, params, now=now)
    assert len(entries) == 4
    assert len(filter_recordings(entries, status="incomplete")) == 2
    assert {e.full_path for e in filter_recordings(entries, status="new")} == {
        done_file,
        new_file,
    }
    assert {e.full_path for e in filter_recordings(entries, status="has_transcript")} == {
        done_file
    }
    assert {
        e.full_path for e in filter_recordings(entries, status="missing_transcript")
    } == {new_file}

    # Add new recordings: skips incomplete/empty, writes CSV, updates prefs sources.
    saved: List[Dict[str, Any]] = []
    res = add_new_recordings(prefs, save_fn=lambda p: saved.append(dict(p)), now=now)
    assert len(res["added"]) == 2
    assert set(res["skipped_incomplete"]) == {str(incomplete_file), str(zero_file)}
    assert res["prefs_updated"] is True
    assert len(saved) == 1
    csv_path = Path(res["added"][0]["csv_path"])
    assert csv_path.is_file()
    df = pd.read_csv(csv_path)
    assert len(df) == 2

    # Re-scan: now done_file is has_transcript and new_file is missing_transcript.
    _, entries_after = scan_all_folders(prefs, params, now=now)
    assert len(filter_recordings(entries_after, status="new")) == 0
    assert {
        e.full_path for e in filter_recordings(entries_after, status="missing_transcript")
    } == {new_file}
    assert [e.full_path for e in filter_recordings(entries_after, name="new_note")] == [
        new_file
    ]
    assert csv_path.is_relative_to(tmp_path)
    # Re-adding is a no-op.
    res2 = add_new_recordings(prefs, save_fn=lambda p: saved.append(dict(p)), now=now)
    assert len(res2["added"]) == 0
    assert res2["already_present"] == 2
    assert res2["prefs_updated"] is False


def test_get_transcript_and_truncation(tmp_path: Path) -> None:
    prefs = _make_prefs(tmp_path)
    out_dir = tmp_path / "audio" / "transcriptions"
    params = run_params_from_prefs(prefs)
    segments = [
        {"id": i, "start": float(i * 2), "end": float(i * 2 + 1.5), "text": f"line {i}"}
        for i in range(10)
    ]
    _write_matching_transcript(out_dir, "demo_rec", params, segments=segments)

    doc = get_transcript(prefs, "demo_rec", max_segments=3)
    assert doc is not None
    assert doc["total_segments"] == 10
    assert doc["truncated"] is True
    assert len(doc["segment_lines"]) == 3
    assert doc["segment_lines"][0] == "0:00:00  line 0"
    assert doc["segment_lines"][2] == "0:00:04  line 2"
    assert "line 9" in doc["plain_text"]

    assert get_transcript(prefs, "does_not_exist") is None


def test_search_transcripts_live_and_archive(tmp_path: Path) -> None:
    prefs = _make_prefs(tmp_path)
    out_dir = tmp_path / "audio" / "transcriptions"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "note_a.txt").write_text("We talked about Quantum Espresso today.", encoding="utf-8")
    (out_dir / "note_a.words.txt").write_text("Quantum Espresso", encoding="utf-8")
    (out_dir / "note_b.txt").write_text("Grocery list: apples.", encoding="utf-8")

    # Build a minimal archive SQLite DB matching transcript_browser_rs schema.
    db_path = tmp_path / "archive.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        INSERT INTO meta(key, value) VALUES ('exported_at', '2026-10-08T12:00:00Z');
        CREATE TABLE recordings (
            id INTEGER PRIMARY KEY,
            source TEXT,
            base TEXT,
            start REAL,
            exported_at TEXT
        );
        INSERT INTO recordings(id, source, base, start, exported_at)
            VALUES (1, 'voice_memos', 'old_talk', 1760000000, '2026-10-08T12:00:00Z');
        CREATE TABLE segments (
            id INTEGER PRIMARY KEY,
            recording_id INTEGER,
            idx INTEGER,
            start_s REAL,
            text TEXT
        );
        INSERT INTO segments(id, recording_id, idx, start_s, text)
            VALUES (1, 1, 0, 42.0, 'Historical quantum espresso benchmark.');
        CREATE VIRTUAL TABLE segments_fts USING fts5(text, content='segments', content_rowid='id');
        INSERT INTO segments_fts(rowid, text) VALUES (1, 'Historical quantum espresso benchmark.');
        """
    )
    conn.close()

    res = search_transcripts(prefs, "quantum espresso", archive_db=db_path)
    assert res["live_total"] == 1
    assert res["live_hits"][0]["base_name"] == "note_a"
    assert res["archive_exported_at"] == "2026-10-08T12:00:00Z"
    assert len(res["archive_hits"]) == 1
    assert res["archive_hits"][0]["base_name"] == "old_talk"


def test_job_manager_enqueue_single_slot_and_cancel(tmp_path: Path) -> None:
    spawned: List[Dict[str, Any]] = []
    alive = {"pid": 43210, "running": True}

    def fake_popen(cmd: List[str], **kwargs: Any) -> Any:
        spawned.append({"cmd": cmd, "kwargs": kwargs})
        return SimpleNamespace(pid=alive["pid"])

    mgr = JobManager(
        tmp_path / "mcp_state",
        popen_fn=fake_popen,
        pid_alive_fn=lambda pid: pid == alive["pid"] and alive["running"],
    )
    params = {"backend": "cohere", "model_name": "cohere-transcribe-2", "crisper_mode": "verbatim"}
    items = [
        {
            "full_path": str(tmp_path / "a.m4a"),
            "name": "a.m4a",
            "format_id": "voice_memos",
            "output_dir": str(tmp_path / "out"),
            "csv_path": "",
        }
    ]

    status = mgr.enqueue(items, params)
    assert status["status"] == "queued"
    assert status["pid"] == 43210
    assert len(spawned) == 1
    assert "-m" in spawned[0]["cmd"]
    assert "whisper_timestamped.mcp_server.transcribe_job" in spawned[0]["cmd"]
    spec_path = Path(spawned[0]["cmd"][-1])
    assert spec_path.is_file()

    # Second enqueue while active is rejected.
    with pytest.raises(RuntimeError, match="already"):
        mgr.enqueue(items, params)

    # Append a log line and verify get_status reads the tail.
    Path(status["log_path"]).write_text("line 1\nline 2\nline 3\n", encoding="utf-8")
    info = mgr.get_status(status["job_id"], log_lines=2)
    assert info is not None
    assert info["log_tail"] == ["line 2", "line 3"]

    # Cancel transitions status to cancelled.
    cancelled = mgr.cancel(status["job_id"])
    assert cancelled["status"] == "cancelled"
    assert mgr.active_job() is None

    # Dead PID without final status is reconciled to failed.
    alive["pid"] = 43211
    alive["running"] = True
    s2 = mgr.enqueue(items, params)
    alive["running"] = False
    reconciled = mgr.get_status(s2["job_id"])
    assert reconciled is not None
    assert reconciled["status"] == "failed"


def test_server_registers_all_tools(tmp_path: Path) -> None:
    mcp_mod = pytest.importorskip("mcp.server.fastmcp")
    assert mcp_mod is not None
    from whisper_timestamped.mcp_server.server import build_server

    prefs = _make_prefs(tmp_path)
    mgr = JobManager(tmp_path / "mcp_state")
    server = build_server(load_prefs_fn=lambda: prefs, save_prefs_fn=lambda _: None, job_manager=mgr)
    tool_names = set(server._tool_manager._tools.keys())
    assert tool_names == {
        "recordings_status",
        "recordings_find",
        "recordings_add",
        "recordings_transcribe",
        "transcription_job",
        "transcription_cancel",
        "transcript_get",
        "transcript_search",
    }
    assert "torch" not in sys.modules
