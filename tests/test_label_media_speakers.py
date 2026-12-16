"""Unit tests for dense-media speaker labeling (User / YouTube)."""

from __future__ import annotations

import unittest

from scripts.label_media_speakers import (
    SPEAKER_USER,
    SPEAKER_YOUTUBE,
    LabelInfo,
    attach_label_meta,
    find_dense_media_intervals,
    flatten_words,
    is_pholog_format_id,
    label_dense_media_speakers,
    merge_intervals,
    overlaps_any,
)


def _word(text: str, start: float, dur: float = 0.3) -> dict:
    return {"text": f" {text}", "start": start, "end": start + dur}


def _segment_from_words(words: list, seg_id: int = 0) -> dict:
    return {
        "id": seg_id,
        "start": words[0]["start"],
        "end": words[-1]["end"],
        "text": "".join(w["text"] for w in words),
        "words": words,
    }


def _dense_words(t0: float, duration_sec: float, wps: float = 2.0) -> list:
    """Synthetic continuous speech at *wps* words per second starting at *t0*."""
    words = []
    n = int(duration_sec * wps)
    for i in range(n):
        start = t0 + (i / wps)
        words.append(_word(f"w{i}", start, dur=min(0.25, 0.9 / wps)))
    ## END for i in range(n)....

    return words


class TestHelpers(unittest.TestCase):
    def test_is_pholog_format_id(self):
        self.assertTrue(is_pholog_format_id("pholog_raw_audio"))
        self.assertFalse(is_pholog_format_id("ios_whisper_app"))
        self.assertFalse(is_pholog_format_id(None))
        self.assertFalse(is_pholog_format_id(""))

    def test_merge_intervals(self):
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(
            merge_intervals([(0.0, 10.0), (8.0, 20.0), (30.0, 40.0)]),
            [(0.0, 20.0), (30.0, 40.0)],
        )

    def test_overlaps_any(self):
        ivs = [(100.0, 200.0)]
        self.assertTrue(overlaps_any(150.0, 160.0, ivs))
        self.assertTrue(overlaps_any(90.0, 110.0, ivs))
        self.assertFalse(overlaps_any(50.0, 60.0, ivs))


class TestFindDenseIntervals(unittest.TestCase):
    def test_short_span_no_media(self):
        words = _dense_words(0.0, 30.0, wps=2.0)
        self.assertEqual(
            find_dense_media_intervals(words, window_sec=300.0, min_words_per_sec=1.0),
            [],
        )

    def test_youtube_like_dense_run(self):
        words = _dense_words(0.0, 360.0, wps=2.0)
        intervals = find_dense_media_intervals(
            words, window_sec=300.0, min_words_per_sec=1.0, hop_sec=10.0
        )
        self.assertEqual(len(intervals), 1)
        start, end = intervals[0]
        self.assertLessEqual(start, 10.0)
        self.assertGreaterEqual(end - start, 300.0)

    def test_sparse_personal_log_kept(self):
        words = (
            _dense_words(10.0, 3.0, wps=2.0)
            + _dense_words(1200.0, 2.0, wps=2.0)
            + _dense_words(3000.0, 4.0, wps=2.0)
        )
        intervals = find_dense_media_intervals(
            words, window_sec=300.0, min_words_per_sec=1.0, hop_sec=10.0
        )
        self.assertEqual(intervals, [])


class TestLabelDenseMediaSpeakers(unittest.TestCase):
    def test_labels_personal_and_youtube_and_splits(self):
        personal = _dense_words(5.0, 4.0, wps=2.0)
        youtube = _dense_words(60.0, 360.0, wps=2.0)
        result = {
            "text": "",
            "segments": [
                _segment_from_words(personal, 0),
                _segment_from_words(youtube, 1),
            ],
            "speech_activity": [
                {"start": 5.0, "end": 9.0},
                {"start": 60.0, "end": 420.0},
            ],
        }
        labeled, info = label_dense_media_speakers(result)
        self.assertTrue(info.changed)
        self.assertGreater(info.youtube_words, 100)
        self.assertGreater(info.user_words, 0)
        # Speech activity preserved (labeling does not drop media).
        self.assertEqual(len(labeled["speech_activity"]), 2)
        speakers = {s.get("speaker") for s in labeled["segments"]}
        self.assertEqual(speakers, {SPEAKER_USER, SPEAKER_YOUTUBE})
        # Personal segment still present.
        user_segs = [s for s in labeled["segments"] if s.get("speaker") == SPEAKER_USER]
        self.assertTrue(user_segs)
        self.assertIn("w0", user_segs[0]["text"])
        yt_segs = [s for s in labeled["segments"] if s.get("speaker") == SPEAKER_YOUTUBE]
        self.assertTrue(yt_segs)
        # No word loss.
        n_words = sum(len(s.get("words") or []) for s in labeled["segments"])
        self.assertEqual(n_words, len(personal) + len(youtube))

    def test_sparse_only_labels_user(self):
        words = _dense_words(0.0, 5.0, wps=2.0)
        result = {"text": "x", "segments": [_segment_from_words(words)]}
        labeled, info = label_dense_media_speakers(result)
        self.assertFalse(info.changed)
        self.assertEqual(info.youtube_words, 0)
        self.assertEqual(info.user_words, len(words))
        self.assertEqual(labeled["segments"][0]["speaker"], SPEAKER_USER)
        self.assertTrue(all(w.get("speaker") == SPEAKER_USER for w in labeled["segments"][0]["words"]))

    def test_cohere_single_segment_split_by_speaker(self):
        personal = _dense_words(0.0, 3.0, wps=2.0)
        youtube = _dense_words(20.0, 360.0, wps=2.0)
        all_words = personal + youtube
        result = {
            "text": "".join(w["text"] for w in all_words),
            "segments": [_segment_from_words(all_words, 0)],
        }
        labeled, info = label_dense_media_speakers(result)
        self.assertTrue(info.changed)
        self.assertGreaterEqual(len(labeled["segments"]), 2)
        self.assertEqual(labeled["segments"][0]["speaker"], SPEAKER_USER)
        self.assertTrue(
            all(s.get("speaker") == SPEAKER_YOUTUBE for s in labeled["segments"][1:])
        )
        n_words = sum(len(s.get("words") or []) for s in labeled["segments"])
        self.assertEqual(n_words, len(all_words))

    def test_attach_label_meta(self):
        words = _dense_words(0.0, 360.0, wps=2.0)
        result = {"segments": [_segment_from_words(words)], "transcription_params": {}}
        labeled, info = label_dense_media_speakers(result)
        labeled = attach_label_meta(labeled, info)
        meta = labeled["transcription_params"]["dense_media_speakers_labeled"]
        self.assertGreater(meta["youtube_words"], 0)
        self.assertIsInstance(meta["media_intervals"], list)
        self.assertGreaterEqual(len(meta["media_intervals"]), 1)
        self.assertIsInstance(meta["media_intervals"][0], list)

    def test_label_info_changed(self):
        info = LabelInfo(youtube_words=10, media_intervals=((1.0, 2.0),))
        self.assertTrue(info.changed)
        self.assertFalse(LabelInfo(user_words=5).changed)

    def test_flatten_words_falls_back_to_segment(self):
        segs = [{"start": 1.0, "end": 2.0, "text": "hello", "words": []}]
        flat = flatten_words(segs)
        self.assertEqual(len(flat), 1)
        self.assertEqual(flat[0]["text"], "hello")


class TestProcessRecordingsGating(unittest.TestCase):
    def test_should_label_helpers(self):
        from scripts.process_recordings import _should_label_dense_media

        self.assertTrue(_should_label_dense_media(None, "pholog_raw_audio"))
        self.assertFalse(_should_label_dense_media(None, "ios_whisper_app"))
        self.assertTrue(_should_label_dense_media(True, "ios_whisper_app"))
        self.assertFalse(_should_label_dense_media(False, "pholog_raw_audio"))


if __name__ == "__main__":
    unittest.main()
