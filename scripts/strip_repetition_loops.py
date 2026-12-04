"""Strip Whisper trailing repetition-loop hallucinations from transcript results.

OpenAI Whisper (especially large-v3 with ``condition_on_previous_text=True``)
often gets stuck repeating the same phrase for the remainder of a file.
CrisperWhisper blocks this at decode time; this module is a post-hoc safety
net for openai-whisper outputs and a batch cleaner for already-written files.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_PUNCT_RE = re.compile(r"[^\w\s']+", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class StripInfo:
    """Summary of a strip operation (also JSON-serializable via ``asdict``)."""

    removed: int = 0
    kept_reps: int = 0
    cut_index: Optional[int] = None
    phrase: str = ""
    original_segments: int = 0
    final_segments: int = 0

    @property
    def changed(self) -> bool:
        return self.removed > 0


def normalize_segment_text(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    t = _PUNCT_RE.sub(" ", (text or "").lower())
    return _SPACE_RE.sub(" ", t).strip()


def texts_same_family(a: str, b: str, *, min_prefix_words: int = 2) -> bool:
    """True when *a* and *b* are the same loop phrase (incl. truncated variants).

    Single-token fillers (``yeah``, ``mm hmm``) only match exactly so a lone
    ``yeah`` does not glue onto a longer looping sentence.  Multi-word
    prefixes (``yeah like`` vs ``yeah like how is the window still open``)
    still count as the same family.
    """
    if not a or not b:
        return False
    if a == b:
        return True
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    if not longer.startswith(shorter):
        return False
    return len(shorter.split()) >= min_prefix_words


def _min_reps_for_phrase(norm: str) -> int:
    """Longer phrases need fewer consecutive copies to count as a loop."""
    n_words = len(norm.split()) if norm else 0
    if n_words >= 6:
        return 4
    if n_words >= 3:
        return 5
    return 8


def find_trailing_loop_cut(
    segments: Sequence[Mapping[str, Any]],
    *,
    keep_reps: int = 1,
    min_reps: Optional[int] = None,
) -> Optional[Tuple[int, str, int]]:
    """Locate a trailing same-family segment run worth trimming.

    Returns ``(cut_index, phrase, run_len)`` where ``segments[:cut_index]``
    should be kept (already including ``keep_reps`` copies of the loop),
    or ``None`` if no trailing loop is detected.
    """
    if keep_reps < 0:
        raise ValueError("keep_reps must be >= 0")
    n = len(segments)
    if n == 0:
        return None

    norms = [normalize_segment_text(str(s.get("text") or "")) for s in segments]

    # Anchor on the last non-empty normalized segment; prefer the longest
    # member of the trailing family so truncated tails still match.
    end = n - 1
    while end >= 0 and not norms[end]:
        end -= 1
    if end < 0:
        return None

    anchor = norms[end]
    i = end
    while i >= 0:
        cur = norms[i]
        if not cur:
            i -= 1
            continue
        if texts_same_family(cur, anchor):
            if len(cur) > len(anchor):
                anchor = cur
            i -= 1
            continue
        break
    ## END while i >= 0....

    run_start = i + 1
    # Skip leading empties inside the run for counting / phrase display.
    while run_start <= end and not norms[run_start]:
        run_start += 1
    run_len = n - run_start
    if run_len <= 0:
        return None

    threshold = min_reps if min_reps is not None else _min_reps_for_phrase(anchor)
    if run_len < threshold:
        return None

    keep = min(keep_reps, run_len)
    cut_index = run_start + keep
    phrase = str(segments[run_start].get("text") or "").strip() or anchor
    return cut_index, phrase, run_len


def strip_trailing_repetition_loops(
    result: Mapping[str, Any],
    *,
    keep_reps: int = 1,
    min_reps: Optional[int] = None,
    max_passes: int = 8,
) -> Tuple[Dict[str, Any], StripInfo]:
    """Return a copy of *result* with trailing repetition loops removed.

    Runs multiple passes so truncated stubs that previously split one loop
    into several runs are cleaned in one call.
    """
    segments = list(result.get("segments") or [])
    original_n = len(segments)
    total_removed = 0
    phrase = ""
    kept_reps_actual = 0
    cut_index: Optional[int] = None

    for _ in range(max_passes):
        found = find_trailing_loop_cut(
            segments, keep_reps=keep_reps, min_reps=min_reps
        )
        if found is None:
            break
        cut_index, phrase, run_len = found
        removed = len(segments) - cut_index
        kept_reps_actual = run_len - removed
        total_removed += removed
        segments = segments[:cut_index]
    ## END for _ in range(max_passes)....

    if total_removed == 0:
        info = StripInfo(original_segments=original_n, final_segments=original_n)
        return dict(result), info

    new_segments: List[Any] = []
    for idx, seg in enumerate(segments):
        if isinstance(seg, dict) and "id" in seg:
            seg = dict(seg)
            seg["id"] = idx
        new_segments.append(seg)
    ## END for idx, seg in enumerate(segments)....

    out = dict(result)
    out["segments"] = new_segments
    out["text"] = "".join(str(s.get("text") or "") for s in new_segments)

    if new_segments and "speech_activity" in out and isinstance(out["speech_activity"], list):
        end_t = float(new_segments[-1].get("end") or 0.0)
        out["speech_activity"] = [
            sa
            for sa in out["speech_activity"]
            if isinstance(sa, Mapping) and float(sa.get("start") or 0.0) <= end_t + 0.5
        ]
    ## END if speech_activity....

    info = StripInfo(
        removed=total_removed,
        kept_reps=kept_reps_actual,
        cut_index=cut_index,
        phrase=phrase,
        original_segments=original_n,
        final_segments=len(new_segments),
    )
    return out, info


def _format_ts(seconds: float, *, always_hours: bool = True) -> str:
    """Format seconds as ``HH:MM:SS.mmm`` (SRT/VTT style)."""
    if seconds < 0:
        seconds = 0.0
    total_ms = int(round(seconds * 1000.0))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    if always_hours or hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"
    return f"{minutes:02d}:{secs:02d}.{ms:03d}"


def _iter_word_rows(segments: Sequence[Mapping[str, Any]]):
    for seg in segments:
        words = seg.get("words") or []
        if words:
            for w in words:
                yield w
        else:
            yield seg
        ## END if words....
    ## END for seg in segments....


def _write_txt(segments: Sequence[Mapping[str, Any]], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for seg in segments:
            fh.write(str(seg.get("text") or "").strip() + "\n")
        ## END for seg in segments....
    ## END with open....


def _write_srt(segments: Sequence[Mapping[str, Any]], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for i, seg in enumerate(segments, start=1):
            start = _format_ts(float(seg.get("start") or 0.0)).replace(".", ",")
            end = _format_ts(float(seg.get("end") or 0.0)).replace(".", ",")
            text = str(seg.get("text") or "").strip()
            fh.write(f"{i}\n{start} --> {end}\n{text}\n\n")
        ## END for i, seg in enumerate....
    ## END with open....


def _write_vtt(segments: Sequence[Mapping[str, Any]], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("WEBVTT\n\n")
        for seg in segments:
            start = _format_ts(float(seg.get("start") or 0.0))
            end = _format_ts(float(seg.get("end") or 0.0))
            text = str(seg.get("text") or "").strip()
            fh.write(f"{start} --> {end}\n{text}\n\n")
        ## END for seg in segments....
    ## END with open....


def _write_csv(segments: Sequence[Mapping[str, Any]], path: Path, *, sep: str = ",") -> None:
    import csv

    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter=sep)
        writer.writerow(["text", "start", "end"])
        for seg in segments:
            writer.writerow(
                [
                    str(seg.get("text") or "").strip(),
                    seg.get("start"),
                    seg.get("end"),
                ]
            )
        ## END for seg in segments....
    ## END with open....


def _rewrite_outputs_from_result(
    result: Mapping[str, Any],
    output_dir: Path,
    base_name: str,
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Path]:
    """Rewrite transcript sidecars without importing torch/whisper."""
    segments = list(result.get("segments") or [])
    stem = output_dir / base_name
    written: Dict[str, Path] = {}

    words_json = stem.with_name(stem.name + ".words.json")
    payload = dict(result)
    if params is not None:
        payload["transcription_params"] = params
    words_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    written["json"] = words_json

    # Only rewrite sibling formats that already exist (avoid creating new ones).
    siblings = {
        "txt": (stem.with_suffix(".txt"), lambda p: _write_txt(segments, p)),
        "srt": (
            stem.with_suffix(".srt"),
            lambda p: _write_srt(segments, p),
        ),
        "vtt": (
            stem.with_suffix(".vtt"),
            lambda p: _write_vtt(segments, p),
        ),
        "csv": (
            stem.with_suffix(".csv"),
            lambda p: _write_csv(segments, p),
        ),
        "tsv": (
            stem.with_suffix(".tsv"),
            lambda p: _write_csv(segments, p, sep="\t"),
        ),
        "words.srt": (
            stem.with_name(stem.name + ".words.srt"),
            lambda p: _write_srt(list(_iter_word_rows(segments)), p),
        ),
        "words.vtt": (
            stem.with_name(stem.name + ".words.vtt"),
            lambda p: _write_vtt(list(_iter_word_rows(segments)), p),
        ),
        "words.csv": (
            stem.with_name(stem.name + ".words.csv"),
            lambda p: _write_csv(list(_iter_word_rows(segments)), p),
        ),
        "words.tsv": (
            stem.with_name(stem.name + ".words.tsv"),
            lambda p: _write_csv(list(_iter_word_rows(segments)), p, sep="\t"),
        ),
    }
    for key, (path, writer) in siblings.items():
        if path.is_file():
            writer(path)
            written[key] = path
        ## END if path.is_file()....
    ## END for key, (path, writer)....

    if params is not None:
        params_path = stem.with_suffix(".params.json")
        params_path.write_text(
            json.dumps(dict(params), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        written["params"] = params_path

    return written


def cleanup_words_json(
    words_json: Path,
    *,
    dry_run: bool = False,
    keep_reps: int = 1,
    min_reps: Optional[int] = None,
    rewrite_all_formats: bool = True,
) -> StripInfo:
    """Strip loops in one ``.words.json`` and optionally rewrite sibling formats."""
    data = json.loads(words_json.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected object in {words_json}")

    cleaned, info = strip_trailing_repetition_loops(
        data, keep_reps=keep_reps, min_reps=min_reps
    )
    if not info.changed:
        return info

    # Audit trail inside the JSON payload.
    meta = dict(cleaned.get("transcription_params") or {})
    meta["repetition_loop_stripped"] = asdict(info)
    cleaned["transcription_params"] = meta

    if dry_run:
        return info

    base_name = words_json.name
    if base_name.endswith(".words.json"):
        base_name = base_name[: -len(".words.json")]
    else:
        base_name = words_json.stem

    output_dir = words_json.parent
    params = meta if rewrite_all_formats else None

    if rewrite_all_formats:
        _rewrite_outputs_from_result(cleaned, output_dir, base_name, params=params)
    else:
        words_json.write_text(
            json.dumps(cleaned, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        txt_path = output_dir / f"{base_name}.txt"
        if txt_path.is_file():
            _write_txt(cleaned["segments"], txt_path)
        ## END if txt_path....
    ## END if rewrite_all_formats....

    return info


def cleanup_directory(
    output_dir: Path,
    *,
    dry_run: bool = False,
    keep_reps: int = 1,
    min_reps: Optional[int] = None,
    rewrite_all_formats: bool = True,
    limit: Optional[int] = None,
) -> List[Tuple[Path, StripInfo]]:
    """Clean every ``*.words.json`` under *output_dir* that has a trailing loop."""
    files = sorted(output_dir.glob("*.words.json"))
    results: List[Tuple[Path, StripInfo]] = []
    changed = 0
    for path in files:
        info = cleanup_words_json(
            path,
            dry_run=dry_run,
            keep_reps=keep_reps,
            min_reps=min_reps,
            rewrite_all_formats=rewrite_all_formats,
        )
        if info.changed:
            results.append((path, info))
            changed += 1
            if limit is not None and changed >= limit:
                break
            ## END if limit....
        ## END if info.changed....
    ## END for path in files....

    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Strip trailing Whisper repetition loops from transcript outputs."
    )
    parser.add_argument(
        "path",
        type=Path,
        help="A .words.json file or a directory of transcript outputs",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be stripped without rewriting files",
    )
    parser.add_argument(
        "--keep-reps",
        type=int,
        default=1,
        help="How many copies of the looping phrase to keep (default: 1)",
    )
    parser.add_argument(
        "--min-reps",
        type=int,
        default=None,
        help="Override auto min consecutive reps threshold",
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Only rewrite .words.json (+.txt if present), not srt/vtt/csv",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Stop after cleaning this many files (directory mode)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    path: Path = args.path
    if not path.exists():
        print(f"Path not found: {path}", file=sys.stderr)
        return 1

    rewrite_all = not args.json_only

    if path.is_file():
        info = cleanup_words_json(
            path,
            dry_run=args.dry_run,
            keep_reps=args.keep_reps,
            min_reps=args.min_reps,
            rewrite_all_formats=rewrite_all,
        )
        if not info.changed:
            print(f"OK (no trailing loop): {path.name}")
            return 0
        verb = "Would strip" if args.dry_run else "Stripped"
        print(
            f"{verb} {info.removed} segments from {path.name} "
            f"(kept {info.kept_reps}× {info.phrase!r}; "
            f"{info.original_segments} → {info.final_segments})"
        )
        return 0

    hits = cleanup_directory(
        path,
        dry_run=args.dry_run,
        keep_reps=args.keep_reps,
        min_reps=args.min_reps,
        rewrite_all_formats=rewrite_all,
        limit=args.limit,
    )
    if not hits:
        print(f"No trailing loops found under {path}")
        return 0

    verb = "Would strip" if args.dry_run else "Stripped"
    total_removed = 0
    for file_path, info in hits:
        total_removed += info.removed
        print(
            f"{verb} {info.removed:5d} from {file_path.name} "
            f"({info.original_segments} → {info.final_segments}) "
            f"{info.phrase[:60]!r}"
        )
    ## END for file_path, info in hits....

    print(f"\n{len(hits)} file(s), {total_removed} segment(s) "
          f"{'would be removed' if args.dry_run else 'removed'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
