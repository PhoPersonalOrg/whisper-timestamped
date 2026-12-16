"""Deprecated: use ``scripts.label_media_speakers`` (label User/YouTube, do not discard).

Kept as a thin re-export so older imports/CLIs keep working.
"""

from __future__ import annotations

from scripts.label_media_speakers import (  # noqa: F401
    DEFAULT_HOP_SEC,
    DEFAULT_MAX_GAP_SEC,
    DEFAULT_MIN_WORDS_PER_SEC,
    DEFAULT_WINDOW_SEC,
    PHOLOG_FORMAT_IDS,
    SPEAKER_USER,
    SPEAKER_YOUTUBE,
    LabelInfo,
    attach_label_meta,
    cleanup_directory,
    cleanup_words_json,
    find_dense_media_intervals,
    flatten_words,
    is_pholog_format_id,
    label_dense_media_speakers,
    main,
    merge_intervals,
    overlaps_any,
)

# Back-compat aliases
ExcludeInfo = LabelInfo
attach_exclude_meta = attach_label_meta
exclude_dense_media_speech = label_dense_media_speakers


if __name__ == "__main__":
    raise SystemExit(main())
