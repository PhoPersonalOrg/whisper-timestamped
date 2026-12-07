"""Tests for portable *.arm.config multi-source configs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from whisper_timestamped.app_config import (
    SourceSpec,
    app_config_from_sources,
    default_csv_path_for_source,
    load_app_config,
    save_app_config,
    source_id_from_audio_dir,
    sources_from_legacy_loaded_csvs,
    sources_to_loaded_csv_entries,
    sources_to_watch_folders,
    upsert_source,
    validate_sources,
)
from scripts.gui.table_model import merge_source_csvs


class TestAppConfigRoundTrip(unittest.TestCase):
    def test_round_trip_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d1 = root / "whisper" / "ACTIVE"
            d2 = root / "pholog" / "raw_audio"
            d1.mkdir(parents=True)
            d2.mkdir(parents=True)
            cfg_path = root / "my_sources.arm.config"
            sources = {}
            upsert_source(
                sources,
                audio_dir=d1,
                format_id="ios_whisper_app",
                timezone="America/Los_Angeles",
                source_id="whisper_active",
            )
            upsert_source(
                sources,
                audio_dir=d2,
                format_id="pholog_raw_audio",
                timezone="America/Los_Angeles",
                source_id="pholog_raw",
            )
            cfg = app_config_from_sources(
                sources, name="Phone + LSL raw", timezone="America/Los_Angeles"
            )
            save_app_config(cfg_path, cfg)
            loaded = load_app_config(cfg_path)

        self.assertEqual(loaded.name, "Phone + LSL raw")
        self.assertEqual(loaded.timezone, "America/Los_Angeles")
        self.assertEqual(set(loaded.sources), {"whisper_active", "pholog_raw"})
        self.assertEqual(
            loaded.sources["pholog_raw"].format_id, "pholog_raw_audio"
        )
        self.assertTrue(loaded.sources["whisper_active"].audio_dir)

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_app_config(Path("/nonexistent/path/foo.arm.config"))

    def test_invalid_format_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "audio"
            audio.mkdir()
            cfg_path = root / "bad.arm.config"
            cfg_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "sources": [
                            {
                                "id": "ok",
                                "audio_dir": str(audio),
                                "format_id": "ios_whisper_app",
                            },
                            {
                                "id": "bad",
                                "audio_dir": str(audio),
                                "format_id": "not_a_real_format",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            loaded = load_app_config(cfg_path)

        self.assertIn("ok", loaded.sources)
        self.assertNotIn("bad", loaded.sources)
        warnings = getattr(loaded, "_load_warnings", [])
        self.assertTrue(any("unknown format_id" in w for w in warnings))


class TestMultiDirSameFormat(unittest.TestCase):
    def test_two_sources_same_format_distinct_csv_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d1 = root / "dir_a"
            d2 = root / "dir_b"
            d1.mkdir()
            d2.mkdir()
            s1 = SourceSpec(
                id="a",
                audio_dir=str(d1),
                format_id="ios_whisper_app",
            )
            s2 = SourceSpec(
                id="b",
                audio_dir=str(d2),
                format_id="ios_whisper_app",
            )
            p1 = default_csv_path_for_source(s1)
            p2 = default_csv_path_for_source(s2)

        self.assertNotEqual(p1, p2)
        self.assertIn("dir_a", str(p1))
        self.assertIn("dir_b", str(p2))

    def test_merge_two_csvs_same_format_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1 = root / "a.csv"
            c2 = root / "b.csv"
            c1.write_text("name,full_path\none,/tmp/one.m4a\n", encoding="utf-8")
            c2.write_text("name,full_path\ntwo,/tmp/two.m4a\n", encoding="utf-8")
            sources = {
                "a": SourceSpec(
                    id="a",
                    audio_dir="",
                    format_id="ios_whisper_app",
                    csv_path=str(c1),
                ),
                "b": SourceSpec(
                    id="b",
                    audio_dir="",
                    format_id="ios_whisper_app",
                    csv_path=str(c2),
                ),
            }
            entries = sources_to_loaded_csv_entries(sources)
            df = merge_source_csvs(entries)

        self.assertEqual(len(df), 2)
        self.assertEqual(set(df["format_id"]), {"ios_whisper_app"})
        self.assertEqual(set(df["name"]), {"one", "two"})


class TestLegacyMigration(unittest.TestCase):
    def test_sources_from_legacy_loaded_csvs(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "list.csv"
            csv_path.write_text("name\nx\n", encoding="utf-8")
            sources = sources_from_legacy_loaded_csvs(
                {"voice_memos": csv_path, "ios_whisper_app": csv_path}
            )

        self.assertEqual(len(sources), 2)
        self.assertIn("voice_memos", sources)
        self.assertEqual(sources["voice_memos"].csv_path, str(csv_path))
        self.assertEqual(sources["voice_memos"].audio_dir, "")


class TestWatchSync(unittest.TestCase):
    def test_sources_to_watch_folders(self):
        sources = {
            "a": SourceSpec(
                id="a",
                audio_dir=r"H:\backups\WhisperApp\Audio\ACTIVE",
                format_id="ios_whisper_app",
                enabled=True,
            ),
            "b": SourceSpec(
                id="b",
                audio_dir=r"E:\Dropbox\raw_audio",
                format_id="ios_whisper_app",
                enabled=False,
            ),
        }
        folders = sources_to_watch_folders(sources)
        self.assertEqual(len(folders), 1)
        self.assertEqual(folders[0]["format_id"], "ios_whisper_app")
        self.assertIn("ACTIVE", folders[0]["path"])


class TestValidate(unittest.TestCase):
    def test_unknown_format(self):
        sources = {
            "x": SourceSpec(
                id="x",
                audio_dir="/tmp",
                format_id="nope",
            )
        }
        msgs = validate_sources(sources)
        self.assertTrue(any("unknown format_id" in m for m in msgs))

    def test_source_id_from_audio_dir_stable(self):
        a = source_id_from_audio_dir(r"E:\Dropbox\raw_audio")
        b = source_id_from_audio_dir(r"E:\Dropbox\raw_audio")
        self.assertEqual(a, b)
        self.assertTrue(a)


if __name__ == "__main__":
    unittest.main()
