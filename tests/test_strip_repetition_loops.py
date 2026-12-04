"""Unit tests for trailing Whisper repetition-loop stripping."""

from __future__ import annotations

import unittest

from scripts.strip_repetition_loops import (
    find_trailing_loop_cut,
    normalize_segment_text,
    strip_trailing_repetition_loops,
    texts_same_family,
)


def _segs(*texts: str):
    out = []
    t = 0.0
    for i, text in enumerate(texts):
        out.append(
            {
                "id": i,
                "start": t,
                "end": t + 1.0,
                "text": text,
            }
        )
        t += 1.0
    return out


class TestNormalizeAndFamily(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_segment_text(" Yeah. "), "yeah")
        self.assertEqual(
            normalize_segment_text("yeah like how is the window still open?"),
            "yeah like how is the window still open",
        )

    def test_family_prefix(self):
        full = normalize_segment_text("yeah like how is the window still open?")
        short = normalize_segment_text("yeah like how is the window")
        stub = normalize_segment_text("yeah like")
        self.assertTrue(texts_same_family(full, short))
        self.assertTrue(texts_same_family(full, stub))
        self.assertFalse(texts_same_family("yeah", "yeah like how is the window"))


class TestFindAndStrip(unittest.TestCase):
    def test_no_loop(self):
        segs = _segs("Hello.", "How are you?", "Fine thanks.")
        self.assertIsNone(find_trailing_loop_cut(segs))

    def test_short_filler_needs_many_reps(self):
        segs = _segs("Hi.", *(["Yeah."] * 5))
        self.assertIsNone(find_trailing_loop_cut(segs))  # default min for short = 8
        segs8 = _segs("Hi.", *(["Yeah."] * 8))
        found = find_trailing_loop_cut(segs8)
        self.assertIsNotNone(found)
        cut, phrase, run_len = found
        self.assertEqual(run_len, 8)
        self.assertEqual(cut, 2)  # keep 1 copy after "Hi."

    def test_long_phrase_lower_threshold(self):
        phrase = "yeah like how is the window still open?"
        segs = _segs("real talk.", *([phrase] * 4))
        found = find_trailing_loop_cut(segs)
        self.assertIsNotNone(found)
        cut, _, run_len = found
        self.assertEqual(run_len, 4)
        self.assertEqual(cut, 2)

    def test_truncated_variants_in_run(self):
        full = "I'm not obsessed with couch crumbs."
        segs = _segs(
            "Working with both.",
            full,
            full,
            "I'm not obsessed with",
            full,
            full,
            full,
            full,
        )
        found = find_trailing_loop_cut(segs)
        self.assertIsNotNone(found)
        cut, _, run_len = found
        self.assertEqual(run_len, 7)
        self.assertEqual(cut, 2)

    def test_strip_updates_text_and_ids(self):
        phrase = "yeah like how is the window still open?"
        result = {
            "text": "hello " + " ".join([phrase] * 6),
            "segments": _segs("hello", *([phrase] * 6)),
            "speech_activity": [
                {"start": 0.0, "end": 1.0},
                {"start": 50.0, "end": 51.0},
            ],
        }
        cleaned, info = strip_trailing_repetition_loops(result)
        self.assertTrue(info.changed)
        self.assertEqual(info.removed, 5)
        self.assertEqual(len(cleaned["segments"]), 2)
        self.assertEqual(cleaned["segments"][0]["text"], "hello")
        self.assertEqual(cleaned["segments"][1]["text"], phrase)
        self.assertEqual(cleaned["segments"][1]["id"], 1)
        self.assertEqual(len(cleaned["speech_activity"]), 1)


if __name__ == "__main__":
    unittest.main()
