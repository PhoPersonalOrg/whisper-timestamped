"""Label sustained dense media speech (e.g. YouTube) as a speaker on PhoLog transcripts.

Personal logs are typically short sparse bursts (1–2 sentences). A playing
YouTube video produces highly dense speech sustained for many minutes. This
module detects that pattern via local word-density bins and assigns
``speaker="YouTube"`` / ``speaker="User"`` without dropping words. Segments are
split so each has a single speaker.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from scripts.strip_repetition_loops import _rewrite_outputs_from_result

# Defaults: 5+ minutes of ~1+ words/sec (~60 WPM). Conversational/YouTube is
# ~2–3 wps; a personal log with a few sentences in any 5-min window is ~0.05 wps.
DEFAULT_WINDOW_SEC = 300.0
DEFAULT_MIN_WORDS_PER_SEC = 1.0
DEFAULT_HOP_SEC = 10.0
# Quiet gaps shorter than this still count as part of one sustained media run
# (YouTube pauses / ads), so a long video is not split below the duration gate.
DEFAULT_MAX_GAP_SEC = 30.0

SPEAKER_USER = "User"
SPEAKER_YOUTUBE = "YouTube"

PHOLOG_FORMAT_IDS = frozenset({"pholog_raw_audio"})


@dataclass(frozen=True)
class LabelInfo:
    """Summary of dense-media speaker labeling (JSON-serializable via ``asdict``)."""

    youtube_words: int = 0
    user_words: int = 0
    original_words: int = 0
    original_segments: int = 0
    final_segments: int = 0
    media_intervals: Tuple[Tuple[float, float], ...] = ()
    window_sec: float = DEFAULT_WINDOW_SEC
    min_words_per_sec: float = DEFAULT_MIN_WORDS_PER_SEC

    @property
    def changed(self) -> bool:
        """True when any YouTube media was detected (labels applied)."""
        return self.youtube_words > 0 or len(self.media_intervals) > 0


def is_pholog_format_id(format_id: Optional[str]) -> bool:
    """True when *format_id* is a PhoLog recording format."""
    if not format_id:
        return False
    return str(format_id).strip() in PHOLOG_FORMAT_IDS


def _word_start(w: Mapping[str, Any]) -> float:
    return float(w.get("start") or 0.0)


def _word_end(w: Mapping[str, Any]) -> float:
    start = _word_start(w)
    end_raw = w.get("end")
    if end_raw is None:
        return start
    return float(end_raw)


def flatten_words(segments: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Collect word dicts from segments; fall back to the segment itself when words are missing."""
    out: List[Dict[str, Any]] = []
    for seg in segments:
        words = seg.get("words") or []
        if words:
            for w in words:
                if isinstance(w, Mapping):
                    out.append(dict(w))
            ## END for w in words....
        else:
            out.append(
                {
                    "text": seg.get("text") or "",
                    "start": float(seg.get("start") or 0.0),
                    "end": float(seg.get("end") or seg.get("start") or 0.0),
                }
            )
        ## END if words....
    ## END for seg in segments....

    out.sort(key=_word_start)
    return out


def merge_intervals(intervals: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Merge overlapping/adjacent ``(start, end)`` intervals."""
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda iv: (iv[0], iv[1]))
    merged: List[Tuple[float, float]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
        ## END if overlapping....
    ## END for start, end in ordered[1:]....

    return merged


def overlaps_any(start: float, end: float, intervals: Sequence[Tuple[float, float]]) -> bool:
    """True when ``[start, end)`` overlaps any media interval."""
    if end < start:
        end = start
    for iv_start, iv_end in intervals:
        if start < iv_end and end > iv_start:
            return True
        ## END if overlap....
    ## END for iv_start, iv_end in intervals....

    return False


def _run_len_left(flags: Sequence[bool], idx: int) -> int:
    """Length of the contiguous True run ending at *idx* (inclusive)."""
    n = 0
    i = idx
    while i >= 0 and flags[i]:
        n += 1
        i -= 1
    ## END while i....
    return n


def _run_len_right(flags: Sequence[bool], idx: int) -> int:
    """Length of the contiguous True run starting at *idx* (inclusive)."""
    n = 0
    i = idx
    while i < len(flags) and flags[i]:
        n += 1
        i += 1
    ## END while i....
    return n


def _close_flag_gaps(flags: List[bool], max_gap: int, *, min_flank_bins: int = 6) -> List[bool]:
    """Fill short False runs between substantial True runs (YouTube pauses).

    Gaps are only closed when both flanking dense runs are already long
    (``min_flank_bins``, default ~60s at hop=10). A short personal-log burst
    next to later media is therefore not glued into the media run.
    """
    if max_gap <= 0 or not flags:
        return list(flags)
    out = list(flags)
    n = len(out)
    i = 0
    while i < n:
        if out[i]:
            i += 1
            continue
        j = i
        while j < n and not out[j]:
            j += 1
        ## END while j....
        gap = j - i
        has_left = i > 0 and out[i - 1]
        has_right = j < n and out[j]
        if (
            has_left
            and has_right
            and gap <= max_gap
            and _run_len_left(out, i - 1) >= min_flank_bins
            and _run_len_right(out, j) >= min_flank_bins
        ):
            for k in range(i, j):
                out[k] = True
            ## END for k in range(i, j)....
        ## END if fill gap....
        i = j
    ## END while i < n....

    return out


def find_dense_media_intervals(words: Sequence[Mapping[str, Any]], *, window_sec: float = DEFAULT_WINDOW_SEC, min_words_per_sec: float = DEFAULT_MIN_WORDS_PER_SEC, hop_sec: float = DEFAULT_HOP_SEC, max_gap_sec: float = DEFAULT_MAX_GAP_SEC) -> List[Tuple[float, float]]:
    """Return merged time intervals of sustained high local word density.

    Time is binned at *hop_sec*. A bin is dense when it has at least
    ``min_words_per_sec * hop_sec`` word starts. Contiguous dense runs (with
    quiet gaps up to *max_gap_sec* closed) lasting at least *window_sec* are
    returned as media intervals. Short personal-log bursts stay unmarked
    because their dense runs are far shorter than *window_sec*.
    """
    if not words or window_sec <= 0 or hop_sec <= 0 or min_words_per_sec <= 0:
        return []

    starts = [_word_start(w) for w in words]
    t_min = min(starts)
    t_max = max(_word_end(w) for w in words)
    if t_max - t_min < window_sec:
        return []

    n_bins = int((t_max - t_min) / hop_sec) + 1
    counts = [0] * n_bins
    for s in starts:
        idx = int((s - t_min) / hop_sec)
        if idx < 0:
            idx = 0
        elif idx >= n_bins:
            idx = n_bins - 1
        counts[idx] += 1
    ## END for s in starts....

    min_words_per_bin = min_words_per_sec * hop_sec
    dense_flags = [c >= min_words_per_bin for c in counts]
    max_gap_bins = max(0, int(max_gap_sec / hop_sec)) if max_gap_sec > 0 else 0
    dense_flags = _close_flag_gaps(dense_flags, max_gap_bins)

    min_bins = max(1, int(window_sec / hop_sec))
    intervals: List[Tuple[float, float]] = []
    i = 0
    while i < n_bins:
        if not dense_flags[i]:
            i += 1
            continue
        j = i
        while j < n_bins and dense_flags[j]:
            j += 1
        ## END while j dense....
        if (j - i) >= min_bins:
            start = t_min + i * hop_sec
            end = t_min + j * hop_sec
            intervals.append((start, end))
        ## END if sustained run....
        i = j
    ## END while i < n_bins....

    return merge_intervals(intervals)


def _join_word_texts(words: Sequence[Mapping[str, Any]]) -> str:
    """Rebuild segment text from words, preserving Whisper leading-space style when present."""
    parts = [str(w.get("text") or "") for w in words]
    if not parts:
        return ""
    if any(p[:1] in (" ", "\n") for p in parts[1:]):
        return "".join(parts)
    return " ".join(p.strip() for p in parts if str(p).strip())


def _segment_from_word_run(words: Sequence[Mapping[str, Any]], *, speaker: str, template: Optional[Mapping[str, Any]] = None, seg_id: int = 0) -> Dict[str, Any]:
    """Build one single-speaker segment from a contiguous word run."""
    word_dicts = [dict(w) for w in words]
    for w in word_dicts:
        w["speaker"] = speaker
    ## END for w in word_dicts....

    seg: Dict[str, Any] = dict(template) if template is not None else {}
    seg["id"] = seg_id
    seg["words"] = word_dicts
    seg["start"] = _word_start(word_dicts[0])
    seg["end"] = _word_end(word_dicts[-1])
    seg["text"] = _join_word_texts(word_dicts)
    seg["speaker"] = speaker
    return seg


def split_segments_by_speaker(segments: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Split segments wherever consecutive words change ``speaker``."""
    out: List[Dict[str, Any]] = []
    for seg in segments:
        if not isinstance(seg, Mapping):
            continue
        words = [dict(w) for w in (seg.get("words") or []) if isinstance(w, Mapping)]
        if not words:
            new_seg = dict(seg)
            if "speaker" not in new_seg and seg.get("speaker"):
                new_seg["speaker"] = seg.get("speaker")
            out.append(new_seg)
            continue

        run: List[Dict[str, Any]] = [words[0]]
        run_speaker = str(words[0].get("speaker") or SPEAKER_USER)
        for w in words[1:]:
            sp = str(w.get("speaker") or SPEAKER_USER)
            if sp == run_speaker:
                run.append(w)
            else:
                out.append(
                    _segment_from_word_run(
                        run, speaker=run_speaker, template=seg, seg_id=len(out)
                    )
                )
                run = [w]
                run_speaker = sp
            ## END if same speaker....
        ## END for w in words[1:]....

        out.append(
            _segment_from_word_run(run, speaker=run_speaker, template=seg, seg_id=len(out))
        )
    ## END for seg in segments....

    for idx, seg in enumerate(out):
        if isinstance(seg, dict):
            seg["id"] = idx
        ## END if dict....
    ## END for idx, seg in enumerate(out)....

    return out


def label_dense_media_speakers(result: Mapping[str, Any], *, window_sec: float = DEFAULT_WINDOW_SEC, min_words_per_sec: float = DEFAULT_MIN_WORDS_PER_SEC, hop_sec: float = DEFAULT_HOP_SEC, max_gap_sec: float = DEFAULT_MAX_GAP_SEC, user_speaker: str = SPEAKER_USER, youtube_speaker: str = SPEAKER_YOUTUBE) -> Tuple[Dict[str, Any], LabelInfo]:
    """Return a copy of *result* with User/YouTube speaker labels; never drops words.

    When no dense media intervals are found, words/segments are still labeled
    ``user_speaker`` so PhoLog transcripts consistently carry a speaker field.
    """
    segments = list(result.get("segments") or [])
    original_segments = len(segments)
    flat = flatten_words(segments)
    original_words = len(flat)

    intervals = find_dense_media_intervals(
        flat,
        window_sec=window_sec,
        min_words_per_sec=min_words_per_sec,
        hop_sec=hop_sec,
        max_gap_sec=max_gap_sec,
    )

    labeled_segments: List[Dict[str, Any]] = []
    youtube_words = 0
    user_words = 0

    for seg in segments:
        if not isinstance(seg, Mapping):
            labeled_segments.append(seg)  # type: ignore[arg-type]
            continue

        seg_words = list(seg.get("words") or [])
        if seg_words:
            new_words: List[Dict[str, Any]] = []
            for w in seg_words:
                if not isinstance(w, Mapping):
                    continue
                nw = dict(w)
                if intervals and overlaps_any(_word_start(nw), _word_end(nw), intervals):
                    nw["speaker"] = youtube_speaker
                    youtube_words += 1
                else:
                    nw["speaker"] = user_speaker
                    user_words += 1
                ## END if media overlap....
                new_words.append(nw)
            ## END for w in seg_words....

            new_seg = dict(seg)
            new_seg["words"] = new_words
            if new_words:
                # Provisional; split_segments_by_speaker sets per-run speaker.
                speakers = {str(w.get("speaker")) for w in new_words}
                if len(speakers) == 1:
                    new_seg["speaker"] = next(iter(speakers))
                ## END if single speaker....
            labeled_segments.append(new_seg)
        else:
            new_seg = dict(seg)
            start = float(seg.get("start") or 0.0)
            end = float(seg.get("end") or start)
            if intervals and overlaps_any(start, end, intervals):
                new_seg["speaker"] = youtube_speaker
                youtube_words += 1
            else:
                new_seg["speaker"] = user_speaker
                user_words += 1
            ## END if media overlap....
            labeled_segments.append(new_seg)
        ## END if seg_words....
    ## END for seg in segments....

    split = split_segments_by_speaker(labeled_segments)

    out = dict(result)
    out["segments"] = split
    out["text"] = "".join(str(s.get("text") or "") for s in split)

    info = LabelInfo(
        youtube_words=youtube_words,
        user_words=user_words,
        original_words=original_words,
        original_segments=original_segments,
        final_segments=len(split),
        media_intervals=tuple(intervals),
        window_sec=window_sec,
        min_words_per_sec=min_words_per_sec,
    )
    return out, info


def attach_label_meta(result: Dict[str, Any], info: LabelInfo) -> Dict[str, Any]:
    """Store labeling summary under ``transcription_params``."""
    if not info.changed and info.user_words == 0:
        return result
    out = dict(result)
    meta = dict(out.get("transcription_params") or {})
    payload = asdict(info)
    payload["media_intervals"] = [list(iv) for iv in info.media_intervals]
    meta["dense_media_speakers_labeled"] = payload
    out["transcription_params"] = meta
    return out


def cleanup_words_json(words_json: Path, *, dry_run: bool = False, window_sec: float = DEFAULT_WINDOW_SEC, min_words_per_sec: float = DEFAULT_MIN_WORDS_PER_SEC, hop_sec: float = DEFAULT_HOP_SEC, max_gap_sec: float = DEFAULT_MAX_GAP_SEC, rewrite_all_formats: bool = True) -> LabelInfo:
    """Label dense media speakers in one ``.words.json`` and optionally rewrite siblings."""
    data = json.loads(words_json.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected object in {words_json}")

    cleaned, info = label_dense_media_speakers(
        data,
        window_sec=window_sec,
        min_words_per_sec=min_words_per_sec,
        hop_sec=hop_sec,
        max_gap_sec=max_gap_sec,
    )
    # Always rewrite when we applied User labels (PhoLog cleanup path).
    if info.user_words == 0 and info.youtube_words == 0:
        return info

    cleaned = attach_label_meta(cleaned, info)

    if dry_run:
        return info

    base_name = words_json.name
    if base_name.endswith(".words.json"):
        base_name = base_name[: -len(".words.json")]
    else:
        base_name = words_json.stem

    output_dir = words_json.parent
    params = cleaned.get("transcription_params") if rewrite_all_formats else None

    if rewrite_all_formats:
        _rewrite_outputs_from_result(cleaned, output_dir, base_name, params=params)
    else:
        words_json.write_text(
            json.dumps(cleaned, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    ## END if rewrite_all_formats....

    return info


def cleanup_directory(output_dir: Path, *, dry_run: bool = False, window_sec: float = DEFAULT_WINDOW_SEC, min_words_per_sec: float = DEFAULT_MIN_WORDS_PER_SEC, hop_sec: float = DEFAULT_HOP_SEC, max_gap_sec: float = DEFAULT_MAX_GAP_SEC, rewrite_all_formats: bool = True, limit: Optional[int] = None) -> List[Tuple[Path, LabelInfo]]:
    """Label every ``*.words.json`` under *output_dir*."""
    files = sorted(output_dir.glob("*.words.json"))
    results: List[Tuple[Path, LabelInfo]] = []
    changed = 0
    for path in files:
        info = cleanup_words_json(
            path,
            dry_run=dry_run,
            window_sec=window_sec,
            min_words_per_sec=min_words_per_sec,
            hop_sec=hop_sec,
            max_gap_sec=max_gap_sec,
            rewrite_all_formats=rewrite_all_formats,
        )
        if info.youtube_words > 0 or info.changed:
            results.append((path, info))
            changed += 1
            if limit is not None and changed >= limit:
                break
            ## END if limit....
        ## END if youtube labeled....
    ## END for path in files....

    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Label sustained dense media speech as speaker 'YouTube' "
            "(and other speech as 'User') on PhoLog-style transcripts."
        )
    )
    parser.add_argument(
        "path",
        type=Path,
        help="A .words.json file or a directory of transcript outputs",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be labeled without rewriting files",
    )
    parser.add_argument(
        "--window-sec",
        type=float,
        default=DEFAULT_WINDOW_SEC,
        help=f"Sustained-density window length in seconds (default: {DEFAULT_WINDOW_SEC})",
    )
    parser.add_argument(
        "--min-words-per-sec",
        type=float,
        default=DEFAULT_MIN_WORDS_PER_SEC,
        help=f"Density threshold inside the window (default: {DEFAULT_MIN_WORDS_PER_SEC})",
    )
    parser.add_argument(
        "--hop-sec",
        type=float,
        default=DEFAULT_HOP_SEC,
        help=f"Density bin size in seconds (default: {DEFAULT_HOP_SEC})",
    )
    parser.add_argument(
        "--max-gap-sec",
        type=float,
        default=DEFAULT_MAX_GAP_SEC,
        help=(
            "Max quiet gap still treated as one media run "
            f"(default: {DEFAULT_MAX_GAP_SEC})"
        ),
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Only rewrite .words.json, not sibling srt/vtt/csv",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Stop after labeling this many YouTube-containing files (directory mode)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    path: Path = args.path
    if not path.exists():
        print(f"Path not found: {path}", file=sys.stderr)
        return 1

    rewrite_all = not args.json_only
    kwargs = dict(
        dry_run=args.dry_run,
        window_sec=args.window_sec,
        min_words_per_sec=args.min_words_per_sec,
        hop_sec=args.hop_sec,
        max_gap_sec=args.max_gap_sec,
        rewrite_all_formats=rewrite_all,
    )

    if path.is_file():
        info = cleanup_words_json(path, **kwargs)
        if not info.changed:
            print(f"OK (no dense media / YouTube): {path.name} (User words={info.user_words})")
            return 0
        verb = "Would label" if args.dry_run else "Labeled"
        print(
            f"{verb} YouTube={info.youtube_words} User={info.user_words} words in "
            f"{path.name} ({info.original_segments} → {info.final_segments} segments; "
            f"{len(info.media_intervals)} interval(s))"
        )
        return 0

    hits = cleanup_directory(path, limit=args.limit, **kwargs)
    if not hits:
        print(f"No dense media (YouTube) found under {path}")
        return 0

    verb = "Would label" if args.dry_run else "Labeled"
    total_yt = 0
    for file_path, info in hits:
        total_yt += info.youtube_words
        print(
            f"{verb} YouTube={info.youtube_words:5d} User={info.user_words:5d} "
            f"in {file_path.name} ({len(info.media_intervals)} interval(s))"
        )
    ## END for file_path, info in hits....

    print(
        f"\n{len(hits)} file(s), {total_yt} YouTube word(s) "
        f"{'would be labeled' if args.dry_run else 'labeled'}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
