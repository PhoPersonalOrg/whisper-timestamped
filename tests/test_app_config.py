"""Tests for portable *.arm.config multi-source configs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from whisper_timestamped.app_config import (
    SourceSpec,
    app_config_from_sources,
    collapse_duplicate_csv_sources,
    default_csv_path_for_source,
    fill_missing_output_dirs,
    infer_default_output_dir,
    load_app_config,
    resolve_source_output_dir,
    save_app_config,
    serialize_output_dir_for_source,
    source_id_from_audio_dir,
    sources_from_legacy_loaded_csvs,
    sources_to_loaded_csv_entries,
    sources_to_watch_folders,
    upsert_source,
    validate_sources,
)
from scripts.gui.table_model import dedupe_filelist_rows, load_format_csv, merge_source_csvs
from whisper_timestamped.path_keys import normalize_path_key
from whisper_timestamped.recording_formats.completeness import upsert_filelist_csv_row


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

        # Same csv_path collapses to one source (avoids load/save doubling).
        self.assertEqual(len(sources), 1)
        only = next(iter(sources.values()))
        self.assertEqual(only.csv_path, str(csv_path))
        self.assertEqual(only.audio_dir, "")


class TestCollapseAndDedupe(unittest.TestCase):
    def test_collapse_duplicate_csv_sources_prefers_audio_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "list.csv"
            csv_path.write_text("name,full_path\na,/tmp/a.m4a\n", encoding="utf-8")
            sources = {
                "legacy": SourceSpec(
                    id="legacy",
                    audio_dir="",
                    format_id="ios_whisper_app",
                    csv_path=str(csv_path),
                ),
                "with_dir": SourceSpec(
                    id="with_dir",
                    audio_dir=str(Path(tmp) / "ACTIVE"),
                    format_id="ios_whisper_app",
                    csv_path=str(csv_path),
                    timezone="America/Los_Angeles",
                ),
            }
            collapsed = collapse_duplicate_csv_sources(sources)

        self.assertEqual(len(collapsed), 1)
        kept = next(iter(collapsed.values()))
        self.assertEqual(kept.id, "with_dir")
        self.assertTrue(kept.audio_dir)
        self.assertEqual(kept.timezone, "America/Los_Angeles")

    def test_merge_same_csv_path_twice_loads_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "shared.csv"
            csv_path.write_text(
                "name,full_path\n"
                "one,/tmp/one.m4a\n"
                "one_dup,/tmp/one.m4a\n"
                "two,/tmp/two.m4a\n",
                encoding="utf-8",
            )
            sources = {
                "a": SourceSpec(
                    id="a",
                    audio_dir="",
                    format_id="ios_whisper_app",
                    csv_path=str(csv_path),
                ),
                "b": SourceSpec(
                    id="b",
                    audio_dir=str(root / "audio"),
                    format_id="ios_whisper_app",
                    csv_path=str(csv_path),
                ),
            }
            entries = sources_to_loaded_csv_entries(sources)
            df = merge_source_csvs(entries)

        self.assertEqual(len(df), 2)
        self.assertEqual(df["full_path"].map(normalize_path_key).nunique(), 2)

    def test_dedupe_filelist_rows_keeps_last(self):
        import pandas as pd

        df = pd.DataFrame(
            {
                "name": ["a", "a2", "b"],
                "full_path": [
                    r"C:\audio\rec.m4a",
                    r"C:/audio/rec.m4a",
                    r"C:\audio\other.m4a",
                ],
                "transcript_txt": ["old.txt", "new.txt", ""],
            }
        )
        out = dedupe_filelist_rows(df)
        self.assertEqual(len(out), 2)
        kept = out[out["name"].isin(["a", "a2"])].iloc[0]
        self.assertEqual(kept["transcript_txt"], "new.txt")

    def test_load_format_csv_dedupes_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "dup.csv"
            csv_path.write_text(
                "name,full_path,transcript_txt\n"
                "a,/tmp/a.m4a,old.txt\n"
                "a,/tmp/a.m4a,new.txt\n"
                "b,/tmp/b.m4a,\n",
                encoding="utf-8",
            )
            df = load_format_csv(csv_path, "ios_whisper_app")

        self.assertEqual(len(df), 2)
        a_row = df[df["full_path"].astype(str).str.contains("a.m4a")].iloc[0]
        self.assertEqual(a_row["transcript_txt"], "new.txt")

    def test_upsert_filelist_matches_slash_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "list.csv"
            csv_path.write_text(
                "name,full_path,size_bytes\nrec," + str(Path(tmp) / "rec.m4a").replace("\\", "/") + ",1\n",
                encoding="utf-8",
            )
            media = Path(tmp) / "rec.m4a"
            media.write_bytes(b"x")
            upsert_filelist_csv_row(
                csv_path,
                {
                    "name": "rec",
                    "full_path": str(media),  # native separators
                    "size_bytes": "2",
                },
            )
            import pandas as pd

            df = pd.read_csv(csv_path)
            self.assertEqual(len(df), 1)
            self.assertEqual(str(df.iloc[0]["size_bytes"]), "2")


class TestWatchSync(unittest.TestCase):
    def test_sources_to_watch_folders(self):
        sources = {
            "a": SourceSpec(
                id="a",
                audio_dir=r"H:\backups\WhisperApp\Audio\ACTIVE",
                format_id="ios_whisper_app",
                enabled=True,
                default_output_dir="transcriptions",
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
        self.assertEqual(folders[0]["default_output_dir"], "transcriptions")


class TestDefaultOutputDir(unittest.TestCase):
    def test_round_trip_default_output_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "raw_audio"
            audio.mkdir()
            cfg_path = root / "sources.arm.config"
            sources = {}
            upsert_source(
                sources,
                audio_dir=audio,
                format_id="pholog_raw_audio",
                source_id="pholog",
                default_output_dir="transcriptions",
            )
            save_app_config(
                cfg_path,
                app_config_from_sources(sources, name="test"),
            )
            loaded = load_app_config(cfg_path)
        self.assertEqual(
            loaded.sources["pholog"].default_output_dir, "transcriptions"
        )

    def test_resolve_relative_against_audio_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "raw"
            audio.mkdir()
            spec = SourceSpec(
                id="s",
                audio_dir=str(audio),
                format_id="pholog_raw_audio",
                default_output_dir="transcriptions",
            )
            resolved = resolve_source_output_dir(spec)
            self.assertEqual(resolved, audio / "transcriptions")

    def test_resolve_absolute(self):
        spec = SourceSpec(
            id="s",
            audio_dir=r"E:\audio",
            format_id="ios_whisper_app",
            default_output_dir=r"D:\transcripts",
        )
        resolved = resolve_source_output_dir(spec)
        self.assertEqual(resolved, Path(r"D:\transcripts"))

    def test_infer_prefers_audio_transcriptions_with_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "raw_audio"
            out = audio / "transcriptions"
            out.mkdir(parents=True)
            (out / "session.words.json").write_text("{}", encoding="utf-8")
            (out / "session.params.json").write_text("{}", encoding="utf-8")
            spec = SourceSpec(
                id="s",
                audio_dir=str(audio),
                format_id="pholog_raw_audio",
            )
            inferred = infer_default_output_dir(spec)
            self.assertEqual(inferred, "transcriptions")
            self.assertEqual(
                serialize_output_dir_for_source(audio, out.resolve()),
                "transcriptions",
            )

    def test_infer_from_filelist_transcript_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "Audio" / "ACTIVE"
            audio.mkdir(parents=True)
            elsewhere = root / "elsewhere_transcriptions"
            elsewhere.mkdir()
            (elsewhere / "clip.words.json").write_text("{}", encoding="utf-8")
            filelists = root / "filelists"
            filelists.mkdir()
            csv_path = filelists / "list.csv"
            csv_path.write_text(
                "name,full_path,transcript_json\n"
                f"clip.m4a,{audio / 'clip.m4a'},{elsewhere / 'clip.words.json'}\n",
                encoding="utf-8",
            )
            spec = SourceSpec(
                id="s",
                audio_dir=str(audio),
                format_id="ios_whisper_app",
                csv_path=str(csv_path),
            )
            inferred = infer_default_output_dir(spec)
            self.assertTrue(
                Path(inferred).is_absolute() or inferred == str(elsewhere.resolve())
            )
            # Absolute path outside audio_dir.
            self.assertEqual(
                Path(inferred).resolve(), elsewhere.resolve()
            )

    def test_fill_missing_output_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "raw"
            (audio / "transcriptions").mkdir(parents=True)
            (
                audio / "transcriptions" / "a.txt"
            ).write_text("hi", encoding="utf-8")
            sources = {
                "s": SourceSpec(
                    id="s",
                    audio_dir=str(audio),
                    format_id="pholog_raw_audio",
                )
            }
            n = fill_missing_output_dirs(sources)
            self.assertEqual(n, 1)
            self.assertEqual(sources["s"].default_output_dir, "transcriptions")
            # Second call leaves filled value alone.
            self.assertEqual(fill_missing_output_dirs(sources), 0)

    def test_infer_fallback_transcriptions(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "empty_audio"
            audio.mkdir()
            spec = SourceSpec(
                id="s",
                audio_dir=str(audio),
                format_id="pholog_raw_audio",
            )
            self.assertEqual(infer_default_output_dir(spec), "transcriptions")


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
