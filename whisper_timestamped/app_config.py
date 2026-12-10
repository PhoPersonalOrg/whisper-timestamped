"""Portable JSON ``.arm.config`` source sets for multi-directory indexing.

``.arm`` stands for **Audio Recording Manager** (this app’s GUI name), not
ARM/CPU. The extension marks portable source-set configs for that app.

A config owns the active list of recording sources (directory + format +
timezone + optional filelist CSV). GUI and CLI both load/save via this module.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from whisper_timestamped.path_keys import normalize_path_key
from whisper_timestamped.recording_formats.registry import (
    FORMATS,
    canonical_format_id,
    get_format,
)

# Transcript artifacts used when inferring an existing output directory.
_INFER_ARTIFACT_SUFFIXES = (".params.json", ".words.json", ".txt")

APP_CONFIG_VERSION = 1
DEFAULT_TIMEZONE = "America/Los_Angeles"
CONFIG_FILE_FILTER = (
    "Audio Recording Manager configs (*.arm.config *.config);;"
    "JSON (*.json);;All files (*)"
)


@dataclass
class SourceSpec:
    """One recordings directory to scan/index."""

    id: str
    audio_dir: str
    format_id: str
    timezone: str = ""
    csv_path: str = ""
    enabled: bool = True
    # Relative to audio_dir (e.g. "transcriptions") or absolute.
    default_output_dir: str = ""

    def resolved_timezone(self, default_tz: str = DEFAULT_TIMEZONE) -> str:
        tz = (self.timezone or "").strip()
        return tz if tz else (default_tz or DEFAULT_TIMEZONE)

    def audio_path(self) -> Path:
        return Path(self.audio_dir) if self.audio_dir else Path()

    def csv_file(self) -> Optional[Path]:
        text = (self.csv_path or "").strip()
        return Path(text) if text else None


@dataclass
class AppConfig:
    """In-memory representation of a ``*.arm.config`` file."""

    version: int = APP_CONFIG_VERSION
    name: str = ""
    timezone: str = DEFAULT_TIMEZONE
    sources: Dict[str, SourceSpec] = field(default_factory=dict)

    def enabled_sources(self) -> List[SourceSpec]:
        return [s for s in self.sources.values() if s.enabled]


def normalize_audio_dir(audio_dir: str | Path) -> str:
    """Stable absolute-ish string for matching / id derivation."""
    text = str(audio_dir or "").strip()
    if not text:
        return ""
    try:
        return str(Path(text).expanduser().resolve())
    except OSError:
        return str(Path(text).expanduser())


def source_id_from_audio_dir(audio_dir: str | Path) -> str:
    """Derive a stable source id from a directory path when ``id`` is omitted."""
    normalized = normalize_audio_dir(audio_dir)
    if not normalized:
        return "source"
    path = Path(normalized)
    parts = [p for p in path.parts if p not in ("/", "\\") and not re.match(r"^[A-Za-z]:\\?$", p)]
    if not parts:
        parts = [path.name or "source"]
    slug = "_".join(parts[-3:])
    slug = re.sub(r"[^\w.\-]+", "_", slug, flags=re.UNICODE).strip("_")
    return slug.lower() or "source"


def dir_slug(audio_dir: str | Path) -> str:
    """Short filesystem-safe slug for nesting per-source filelists."""
    path = Path(str(audio_dir or "").strip() or "source")
    name = path.name or "source"
    slug = re.sub(r"[^\w.\-]+", "_", name, flags=re.UNICODE).strip("_")
    return (slug or "source")[:80]


def default_csv_path_for_source(
    spec: SourceSpec,
    *,
    when: Optional[datetime] = None,
    default_tz: str = DEFAULT_TIMEZONE,
) -> Path:
    """
    Filelist CSV path for *spec*.

    Uses the format's ``default_filelists_dir`` when set, nested under a
    per-directory slug so two roots with the same ``format_id`` do not collide.
    Otherwise writes under ``{audio_dir}/filelists/``.
    """
    fmt = get_format(canonical_format_id(spec.format_id) or spec.format_id)
    day = (when or datetime.now()).strftime("%Y-%m-%d")
    filename = f"{day}_{fmt.filelist_name_prefix}_file_list.csv"
    slug = dir_slug(spec.audio_dir)
    if fmt.default_filelists_dir is not None:
        return Path(fmt.default_filelists_dir) / slug / filename
    root = Path(spec.audio_dir) if spec.audio_dir else Path(".")
    return root / "filelists" / filename


def ensure_unique_source_id(
    desired: str,
    existing: Iterable[str],
    *,
    audio_dir: str = "",
) -> str:
    """Return *desired* or a suffixed variant that is not in *existing*."""
    base = (desired or "").strip() or source_id_from_audio_dir(audio_dir)
    taken = set(existing)
    if base not in taken:
        return base
    n = 2
    while f"{base}_{n}" in taken:
        n += 1
    return f"{base}_{n}"


def parse_source_dict(
    raw: Dict[str, Any],
    *,
    default_tz: str = DEFAULT_TIMEZONE,
    existing_ids: Optional[Iterable[str]] = None,
) -> SourceSpec:
    """Build a ``SourceSpec`` from a JSON object; derive id if missing."""
    audio_dir = str(raw.get("audio_dir") or raw.get("path") or "").strip()
    format_raw = str(raw.get("format_id") or "").strip()
    format_id = canonical_format_id(format_raw) if format_raw else ""
    desired_id = str(raw.get("id") or "").strip()
    if not desired_id:
        desired_id = source_id_from_audio_dir(audio_dir) if audio_dir else "source"
    source_id = ensure_unique_source_id(
        desired_id,
        existing_ids or (),
        audio_dir=audio_dir,
    )
    tz = str(raw.get("timezone") or "").strip()
    csv_path = str(raw.get("csv_path") or "").strip()
    default_output_dir = str(
        raw.get("default_output_dir") or raw.get("output_dir") or ""
    ).strip()
    enabled = raw.get("enabled", True)
    if isinstance(enabled, str):
        enabled = enabled.strip().lower() not in ("0", "false", "no")
    return SourceSpec(
        id=source_id,
        audio_dir=audio_dir,
        format_id=format_id or "ios_whisper_app",
        timezone=tz,
        csv_path=csv_path,
        enabled=bool(enabled),
        default_output_dir=default_output_dir,
    )


def sources_from_legacy_loaded_csvs(
    loaded: Dict[str, Any],
) -> Dict[str, SourceSpec]:
    """Migrate ``format_id -> csv_path`` prefs into a source map."""
    result: Dict[str, SourceSpec] = {}
    for format_id, path in (loaded or {}).items():
        if not format_id or not path:
            continue
        fid = canonical_format_id(str(format_id)) or str(format_id)
        sid = ensure_unique_source_id(fid, result.keys())
        result[sid] = SourceSpec(
            id=sid,
            audio_dir="",
            format_id=fid,
            csv_path=str(path),
            enabled=True,
        )
    ## END for format_id, path in loaded....

    return collapse_duplicate_csv_sources(result)


def collapse_duplicate_csv_sources(
    sources: Dict[str, SourceSpec],
) -> Dict[str, SourceSpec]:
    """
    Merge sources that share the same resolved ``csv_path``.

    Prefers the entry with a non-empty ``audio_dir`` (and timezone). Sources
    without a ``csv_path`` are kept as-is.
    """
    if not sources:
        return {}
    ## END if empty....

    by_csv: Dict[str, List[SourceSpec]] = {}
    kept: Dict[str, SourceSpec] = {}
    for spec in sources.values():
        csv_text = (spec.csv_path or "").strip()
        if not csv_text:
            kept[spec.id] = spec
            continue
        ## END if no csv....

        key = normalize_path_key(csv_text) or csv_text.replace("\\", "/").lower()
        by_csv.setdefault(key, []).append(spec)
    ## END for spec in sources.values()....

    for group in by_csv.values():
        if len(group) == 1:
            kept[group[0].id] = group[0]
            continue
        ## END if single....

        def _rank(s: SourceSpec) -> tuple:
            return (
                1 if (s.audio_dir or "").strip() else 0,
                1 if (s.timezone or "").strip() else 0,
                s.id,
            )

        best = max(group, key=_rank)
        for other in group:
            if other is best:
                continue
            if not (best.audio_dir or "").strip() and (other.audio_dir or "").strip():
                best.audio_dir = other.audio_dir
            if not (best.timezone or "").strip() and (other.timezone or "").strip():
                best.timezone = other.timezone
            if not (best.format_id or "").strip() and (other.format_id or "").strip():
                best.format_id = other.format_id
            ## END if merge fields from other....

        ## END for other in group....

        kept[best.id] = best
    ## END for group in by_csv.values()....

    return kept


def sources_from_prefs_list(
    raw_list: Any,
    *,
    default_tz: str = DEFAULT_TIMEZONE,
) -> Dict[str, SourceSpec]:
    """Deserialize a JSON list of source objects from QSettings."""
    if not isinstance(raw_list, list):
        return {}
    result: Dict[str, SourceSpec] = {}
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        spec = parse_source_dict(
            item,
            default_tz=default_tz,
            existing_ids=result.keys(),
        )
        result[spec.id] = spec
    ## END for item in raw_list....

    return collapse_duplicate_csv_sources(result)


def sources_to_prefs_list(sources: Dict[str, SourceSpec]) -> List[Dict[str, Any]]:
    """Serialize sources for QSettings (order stable by id)."""
    return [asdict(sources[key]) for key in sorted(sources.keys())]


def validate_sources(
    sources: Dict[str, SourceSpec],
    *,
    require_audio_dir: bool = False,
) -> List[str]:
    """Return human-readable warnings/errors (empty list if clean)."""
    messages: List[str] = []
    for sid, spec in sources.items():
        if not spec.format_id:
            messages.append(f"Source {sid!r}: missing format_id")
        elif canonical_format_id(spec.format_id) not in FORMATS and spec.format_id not in FORMATS:
            messages.append(f"Source {sid!r}: unknown format_id {spec.format_id!r}")
        if require_audio_dir and not (spec.audio_dir or "").strip():
            messages.append(f"Source {sid!r}: missing audio_dir")
        elif spec.audio_dir:
            path = Path(spec.audio_dir)
            if not path.is_dir():
                messages.append(f"Source {sid!r}: audio_dir does not exist: {spec.audio_dir}")
        if spec.csv_path:
            csv = Path(spec.csv_path)
            if not csv.is_file():
                messages.append(f"Source {sid!r}: csv_path missing on disk: {spec.csv_path}")
    ## END for sid, spec in sources.items()....

    return messages


def sources_to_loaded_csv_entries(
    sources: Dict[str, SourceSpec],
    *,
    enabled_only: bool = True,
) -> List[Tuple[str, str, Path]]:
    """
    Entries for table merge: ``(source_id, format_id, csv_path)``.

    Skips sources without an existing CSV file.
    """
    entries: List[Tuple[str, str, Path]] = []
    for sid, spec in sources.items():
        if enabled_only and not spec.enabled:
            continue
        csv = spec.csv_file()
        if csv is None or not csv.is_file():
            continue
        fid = canonical_format_id(spec.format_id) or spec.format_id
        entries.append((sid, fid, csv))
    ## END for sid, spec in sources.items()....

    return entries


def sources_to_watch_folders(
    sources: Dict[str, SourceSpec],
) -> List[Dict[str, Any]]:
    """Build watch-folder specs from enabled sources that have an audio_dir."""
    folders: List[Dict[str, Any]] = []
    seen_paths: set[str] = set()
    for spec in sources.values():
        if not spec.enabled:
            continue
        audio = (spec.audio_dir or "").strip()
        if not audio:
            continue
        key = normalize_audio_dir(audio) or audio
        if key in seen_paths:
            continue
        seen_paths.add(key)
        fid = canonical_format_id(spec.format_id) or spec.format_id
        recursive = False
        try:
            recursive = bool(get_format(fid).nest_one_level)
        except KeyError:
            recursive = False
        folders.append(
            {
                "format_id": fid,
                "path": audio,
                "enabled": True,
                "recursive": recursive,
                "default_output_dir": (spec.default_output_dir or "").strip(),
                "csv_path": (spec.csv_path or "").strip(),
            }
        )
    ## END for spec in sources.values()....

    return folders


def find_source_id_by_audio_dir(
    sources: Dict[str, SourceSpec],
    audio_dir: str | Path,
) -> Optional[str]:
    """Match an existing source by normalized audio_dir."""
    target = normalize_audio_dir(audio_dir)
    if not target:
        return None
    for sid, spec in sources.items():
        if normalize_audio_dir(spec.audio_dir) == target:
            return sid
    return None


def upsert_source(
    sources: Dict[str, SourceSpec],
    *,
    audio_dir: str | Path,
    format_id: str,
    timezone: str = "",
    csv_path: str | Path = "",
    enabled: bool = True,
    source_id: Optional[str] = None,
    default_output_dir: str | Path = "",
) -> SourceSpec:
    """Insert or update a source keyed by audio_dir (or explicit id)."""
    audio_str = str(audio_dir or "").strip()
    out_str = str(default_output_dir or "").strip()
    existing_id = source_id or find_source_id_by_audio_dir(sources, audio_str)
    if existing_id and existing_id in sources:
        prev = sources[existing_id]
        prev.format_id = canonical_format_id(format_id) or format_id
        if audio_str:
            prev.audio_dir = audio_str
        if timezone:
            prev.timezone = timezone
        if csv_path:
            prev.csv_path = str(csv_path)
        if out_str:
            prev.default_output_dir = out_str
        prev.enabled = enabled
        return prev
    ## END if existing_id....

    desired = source_id or (
        source_id_from_audio_dir(audio_str) if audio_str else "source"
    )
    sid = ensure_unique_source_id(desired, sources.keys(), audio_dir=audio_str)
    spec = SourceSpec(
        id=sid,
        audio_dir=audio_str,
        format_id=canonical_format_id(format_id) or format_id,
        timezone=timezone or "",
        csv_path=str(csv_path) if csv_path else "",
        enabled=enabled,
        default_output_dir=out_str,
    )
    sources[sid] = spec
    return spec


def _path_is_absolute(path_text: str) -> bool:
    text = (path_text or "").strip()
    if not text:
        return False
    p = Path(text)
    if p.is_absolute():
        return True
    # Windows drive path that Path may not treat as absolute on POSIX.
    return bool(re.match(r"^[A-Za-z]:[\\/]", text))


def resolve_source_output_dir(spec: SourceSpec) -> Optional[Path]:
    """Expand ``default_output_dir`` (relative to ``audio_dir`` or absolute).

    Returns ``None`` when the field is empty.
    """
    raw = (spec.default_output_dir or "").strip()
    if not raw:
        return None
    if _path_is_absolute(raw):
        return Path(raw)
    audio = (spec.audio_dir or "").strip()
    if not audio:
        return Path(raw)
    return Path(audio) / raw


def _count_transcript_artifacts(directory: Path) -> int:
    """Count top-level transcript-like files in *directory*."""
    if not directory.is_dir():
        return 0
    count = 0
    try:
        entries = list(directory.iterdir())
    except OSError:
        return 0
    for path in entries:
        if not path.is_file():
            continue
        name = path.name
        lower = name.lower()
        if lower.endswith(".params.json") or lower.endswith(".words.json"):
            count += 1
            continue
        if lower.endswith(".txt") and not lower.endswith(".words.txt"):
            count += 1
        ## END if artifact suffix....
    ## END for path in entries....

    return count


def _basenames_for_source(spec: SourceSpec, limit: int = 200) -> List[str]:
    """Recording basenames from filelist ``full_path`` / ``name``, if available."""
    csv_path = spec.csv_file()
    if csv_path is None or not csv_path.is_file():
        return []
    names: List[str] = []
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if len(names) >= limit:
                    break
                name = str(row.get("name") or "").strip()
                if name:
                    names.append(Path(name).stem)
                    continue
                full = str(row.get("full_path") or "").strip()
                if full:
                    names.append(Path(full).stem)
                ## END if full....
            ## END for row....
    except OSError:
        return []
    return names


def _count_matching_basenames(directory: Path, basenames: Iterable[str]) -> int:
    if not directory.is_dir():
        return 0
    wanted = {b for b in basenames if b}
    if not wanted:
        return _count_transcript_artifacts(directory)
    hits = 0
    for base in wanted:
        for suffix in _INFER_ARTIFACT_SUFFIXES:
            if (directory / f"{base}{suffix}").is_file():
                hits += 1
                break
            ## END if artifact for base....
        ## END for suffix....
    ## END for base in wanted....

    return hits


def _filelist_transcript_parents(csv_path: Path) -> Counter:
    """Count parent dirs of non-empty ``transcript_*`` path cells in a filelist."""
    counts: Counter = Counter()
    if not csv_path.is_file():
        return counts
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            # Path-like transcript columns (exclude backend/model meta).
            path_cols = [
                c
                for c in fields
                if c.startswith("transcript_")
                and c
                not in (
                    "transcript_backend",
                    "transcript_model",
                    "transcript_crisper_mode",
                )
            ]
            for row in reader:
                for col in path_cols:
                    raw = str(row.get(col) or "").strip()
                    if not raw:
                        continue
                    parent = Path(raw).parent
                    if str(parent) not in (".", ""):
                        counts[str(parent)] += 1
                    ## END if parent usable....
                ## END for col in path_cols....
            ## END for row....
    except OSError:
        return counts
    return counts


def _csv_derived_transcriptions_dir(csv_path: Path) -> Path:
    """Sibling ``transcriptions/`` for a filelist CSV (mirrors transcript_outputs)."""
    if csv_path.parent.name.lower() == "filelists":
        return csv_path.parent.parent / "transcriptions"
    return csv_path.parent / "transcriptions"


def serialize_output_dir_for_source(audio_dir: str | Path, output_dir: Path) -> str:
    """Store relative to *audio_dir* when possible; otherwise absolute."""
    audio_text = str(audio_dir or "").strip()
    try:
        out_res = output_dir.expanduser().resolve()
    except OSError:
        out_res = Path(output_dir)
    if not audio_text:
        return str(out_res)
    try:
        audio_res = Path(audio_text).expanduser().resolve()
        rel = out_res.relative_to(audio_res)
        text = rel.as_posix()
        return text if text else "."
    except (ValueError, OSError):
        return str(out_res)


def infer_default_output_dir(
    spec: SourceSpec,
    *,
    prefs_output_dir: Optional[str | Path] = None,
) -> str:
    """Infer a portable ``default_output_dir`` string from disk / prior outputs.

    Returns a relative path when under ``audio_dir``, else absolute. Falls back
    to ``\"transcriptions\"`` when nothing is found.
    """
    audio = Path(spec.audio_dir) if (spec.audio_dir or "").strip() else None
    audio_res: Optional[Path] = None
    if audio is not None:
        try:
            audio_res = audio.expanduser().resolve()
        except OSError:
            audio_res = audio
    basenames = _basenames_for_source(spec)
    # (under_audio 1/0, hits, priority lower=better, path)
    candidates: List[Tuple[int, int, int, Path]] = []
    seen: set[str] = set()

    def _under_audio(resolved: Path) -> int:
        if audio_res is None:
            return 0
        try:
            resolved.relative_to(audio_res)
            return 1
        except ValueError:
            return 0

    def _add_candidate(
        path: Optional[Path],
        priority: int,
        *,
        require_hits: bool = True,
        hit_boost: int = 0,
    ) -> None:
        if path is None:
            return
        try:
            resolved = path.expanduser()
            if resolved.exists():
                resolved = resolved.resolve()
            else:
                return
        except OSError:
            return
        if not resolved.is_dir():
            return
        key = str(resolved).replace("\\", "/").lower()
        if key in seen:
            return
        hits = (
            _count_matching_basenames(resolved, basenames)
            if basenames
            else _count_transcript_artifacts(resolved)
        )
        hits = max(hits, hit_boost)
        if require_hits and hits <= 0:
            return
        seen.add(key)
        candidates.append((_under_audio(resolved), hits, priority, resolved))

    if audio is not None:
        _add_candidate(audio / "transcriptions", priority=0)

    csv_path = spec.csv_file()
    if csv_path is not None and csv_path.is_file():
        parents = _filelist_transcript_parents(csv_path)
        for parent_str, count in parents.most_common(8):
            _add_candidate(Path(parent_str), priority=1, hit_boost=count)
        ## END for parent_str, count....

        _add_candidate(_csv_derived_transcriptions_dir(csv_path), priority=2)
    ## END if csv_path....

    try:
        fmt = get_format(canonical_format_id(spec.format_id) or spec.format_id)
        if fmt.default_output_dir is not None:
            fmt_out = Path(fmt.default_output_dir)
            # Foreign format defaults (other machines' absolute roots) only count
            # when they contain transcripts for this source's basenames.
            if audio_res is not None and not basenames:
                try:
                    fmt_out.expanduser().resolve().relative_to(audio_res)
                except (ValueError, OSError):
                    fmt_out = None  # skip unrelated absolute format default
            if fmt_out is not None:
                _add_candidate(
                    fmt_out,
                    priority=3,
                    require_hits=bool(basenames) or audio_res is None,
                )
    except KeyError:
        pass

    prefs_text = str(prefs_output_dir or "").strip()
    if prefs_text:
        # Prefs only as inference evidence when matching this source's files.
        _add_candidate(
            Path(prefs_text),
            priority=4,
            require_hits=True,
        )

    if candidates:
        # Prefer under this source's audio_dir, then more hits, then priority.
        candidates.sort(key=lambda t: (-t[0], -t[1], t[2], str(t[3]).lower()))
        winner = candidates[0][3]
        if audio is not None:
            return serialize_output_dir_for_source(audio, winner)
        return str(winner)

    return "transcriptions"


def fill_missing_output_dirs(
    sources: Mapping[str, SourceSpec],
    *,
    prefs_output_dir: Optional[str | Path] = None,
    overwrite: bool = False,
) -> int:
    """Infer and set ``default_output_dir`` on sources that lack one.

    Returns the number of sources updated.
    """
    updated = 0
    for spec in sources.values():
        if (spec.default_output_dir or "").strip() and not overwrite:
            continue
        inferred = infer_default_output_dir(spec, prefs_output_dir=prefs_output_dir)
        if inferred != (spec.default_output_dir or "").strip():
            spec.default_output_dir = inferred
            updated += 1
        ## END if inferred changed....
    ## END for spec in sources.values()....

    return updated


def load_app_config(path: Path | str) -> AppConfig:
    """Load and validate a ``*.arm.config`` JSON file."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be an object: {config_path}")

    version = int(raw.get("version") or APP_CONFIG_VERSION)
    name = str(raw.get("name") or "").strip()
    timezone = str(raw.get("timezone") or DEFAULT_TIMEZONE).strip() or DEFAULT_TIMEZONE
    sources: Dict[str, SourceSpec] = {}
    skipped: List[str] = []
    for item in raw.get("sources") or []:
        if not isinstance(item, dict):
            skipped.append("non-object source entry")
            continue
        audio_dir = str(item.get("audio_dir") or item.get("path") or "").strip()
        format_raw = str(item.get("format_id") or "").strip()
        if not audio_dir and not item.get("csv_path"):
            skipped.append("source missing audio_dir and csv_path")
            continue
        if format_raw:
            fid = canonical_format_id(format_raw) or format_raw
            if fid not in FORMATS:
                skipped.append(f"unknown format_id {format_raw!r}")
                continue
        else:
            # Allow load without format; GUI/CLI can detect later — default
            # ios_whisper_app only when still empty after parse.
            pass
        spec = parse_source_dict(
            item,
            default_tz=timezone,
            existing_ids=sources.keys(),
        )
        sources[spec.id] = spec
    ## END for item in sources....

    config = AppConfig(
        version=version,
        name=name,
        timezone=timezone,
        sources=sources,
    )
    # Attach skip notes for callers that care (attribute, not in schema).
    config._load_warnings = skipped  # type: ignore[attr-defined]
    return config


def save_app_config(path: Path | str, config: AppConfig) -> None:
    """Write *config* as JSON (UTF-8, indented)."""
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": int(config.version or APP_CONFIG_VERSION),
        "name": config.name or "",
        "timezone": config.timezone or DEFAULT_TIMEZONE,
        "sources": [
            asdict(config.sources[key]) for key in sorted(config.sources.keys())
        ],
    }
    config_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def app_config_from_sources(
    sources: Dict[str, SourceSpec],
    *,
    name: str = "",
    timezone: str = DEFAULT_TIMEZONE,
) -> AppConfig:
    """Wrap an in-memory source map as an ``AppConfig``."""
    return AppConfig(
        version=APP_CONFIG_VERSION,
        name=name,
        timezone=timezone or DEFAULT_TIMEZONE,
        sources=dict(sources),
    )


def scan_source_to_csv(
    spec: SourceSpec,
    *,
    default_tz: str = DEFAULT_TIMEZONE,
    when: Optional[datetime] = None,
) -> Path:
    """
    Build/probe a filelist CSV for one source (CLI / shared helper).

    Returns the CSV path written. Mutates ``spec.csv_path``.
    """
    from scripts.iOSWhisperAppHelpers.extract_m4a_creation_times import (
        build_file_list_from_audio_dir,
        extract_for_csv,
    )

    fid = canonical_format_id(spec.format_id) or spec.format_id
    fmt = get_format(fid)
    audio_dir = Path(spec.audio_dir)
    if not audio_dir.is_dir():
        raise FileNotFoundError(f"Audio directory not found: {audio_dir}")
    tz = spec.resolved_timezone(default_tz)
    csv_path = spec.csv_file() or default_csv_path_for_source(
        spec, when=when, default_tz=default_tz
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    build_file_list_from_audio_dir(
        audio_dir=audio_dir,
        csv_path=csv_path,
        tz_name=tz,
        fmt=fmt,
    )
    extract_for_csv(
        csv_path=csv_path,
        output_path=csv_path,
        audio_dir=audio_dir,
        tz_name=tz,
        fmt=fmt,
    )
    spec.csv_path = str(csv_path)
    return csv_path
