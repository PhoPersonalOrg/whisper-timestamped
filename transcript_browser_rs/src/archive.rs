//! Self-contained SQLite archive of transcripts (metadata, segments, words and
//! an FTS5 index) that can be synced as a single file and browsed without the
//! original artifacts.
//!
//! One machine writes (`export`), every other machine only reads. Exports are
//! staged in `<db>.tmp` and renamed over the target so file-sync clients never
//! see a half-written database, and readers open a fresh read-only connection
//! per call so they never hold the file open while a sync client replaces it.

use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use rayon::prelude::*;
use rusqlite::{Connection, OpenFlags, OptionalExtension, Transaction, params};

use serde::{Deserialize, Serialize};

use crate::model::{Artifact, ArtifactKind, RecordSummary, Segment, TimeSource, Transcript, Word};
use crate::parse;

pub const SCHEMA_VERSION: i64 = 2;

/// Bincode layout for archived words — intentionally omits ``speaker`` so
/// databases written before speaker labels remain readable.
#[derive(Serialize, Deserialize)]
struct ArchiveWord {
    text: String,
    start: f64,
    end: f64,
    conf: Option<f32>,
}

fn words_to_archive(words: &[Word]) -> Vec<ArchiveWord> {
    words
        .iter()
        .map(|w| ArchiveWord {
            text: w.text.clone(),
            start: w.start,
            end: w.end,
            conf: w.conf,
        })
        .collect()
}

fn words_from_archive(words: Vec<ArchiveWord>, speaker: Option<&str>) -> Vec<Word> {
    let sp = speaker.map(str::to_string);
    words
        .into_iter()
        .map(|w| Word {
            text: w.text,
            start: w.start,
            end: w.end,
            conf: w.conf,
            speaker: sp.clone(),
        })
        .collect()
}

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS recordings (
    id            INTEGER PRIMARY KEY,
    source        TEXT NOT NULL,
    origin_dir    TEXT NOT NULL,
    base          TEXT NOT NULL,
    start         REAL NOT NULL,
    time_source   TEXT NOT NULL,
    duration      REAL NOT NULL,
    n_segments    INTEGER NOT NULL,
    n_words       INTEGER NOT NULL,
    mean_conf     REAL,
    preview       TEXT NOT NULL,
    language      TEXT,
    backend       TEXT,
    model         TEXT,
    archived      INTEGER NOT NULL,
    primary_kind  TEXT NOT NULL,
    origin_path   TEXT NOT NULL,
    origin_size   INTEGER NOT NULL,
    origin_mtime  INTEGER NOT NULL,
    artifacts     TEXT NOT NULL,
    exported_at   TEXT NOT NULL,
    UNIQUE (source, origin_dir, base)
);
CREATE INDEX IF NOT EXISTS recordings_start ON recordings(start);
CREATE TABLE IF NOT EXISTS segments (
    id            INTEGER PRIMARY KEY,
    recording_id  INTEGER NOT NULL REFERENCES recordings(id),
    idx           INTEGER NOT NULL,
    start_s       REAL NOT NULL,
    end_s         REAL NOT NULL,
    text          TEXT NOT NULL,
    conf          REAL,
    speaker       TEXT
);
CREATE INDEX IF NOT EXISTS segments_recording ON segments(recording_id, idx);
CREATE TABLE IF NOT EXISTS words (
    recording_id  INTEGER PRIMARY KEY REFERENCES recordings(id),
    data          BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS raw_artifacts (
    recording_id  INTEGER PRIMARY KEY REFERENCES recordings(id),
    kind          TEXT NOT NULL,
    file_name     TEXT NOT NULL,
    data          BLOB NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
    text, content='segments', content_rowid='id', tokenize='unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS segments_ai AFTER INSERT ON segments BEGIN
    INSERT INTO segments_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS segments_ad AFTER DELETE ON segments BEGIN
    INSERT INTO segments_fts(segments_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS segments_au AFTER UPDATE ON segments BEGIN
    INSERT INTO segments_fts(segments_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO segments_fts(rowid, text) VALUES (new.id, new.text);
END;
"#;

const PARSE_CHUNK: usize = 128;

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Canonicalized Windows paths carry a `\\?\` prefix that plain paths to the
/// same folder lack; strip it so both forms map to one archive key.
fn path_str(p: &Path) -> String {
    let s = p.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        rest.to_owned()
    } else {
        s.into_owned()
    }
}

fn time_source_str(ts: TimeSource) -> String {
    serde_json::to_value(ts)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_default()
}

fn time_source_from(s: &str) -> TimeSource {
    serde_json::from_value(serde_json::Value::String(s.to_owned())).unwrap_or(TimeSource::FileMtime)
}

fn kind_str(k: ArtifactKind) -> String {
    serde_json::to_value(k)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_default()
}

fn compress(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(bytes).map_err(err)?;
    enc.finish().map_err(err)
}

fn decompress(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    ZlibDecoder::new(bytes).read_to_end(&mut out).map_err(err)?;
    Ok(out)
}

/// Identity of a recording inside the archive (`UNIQUE (source, origin_dir, base)`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RecordKey {
    pub source: String,
    pub dir: String,
    pub base: String,
}

impl RecordKey {
    pub fn of(r: &RecordSummary) -> Self {
        RecordKey {
            source: r.source.clone(),
            dir: path_str(&r.dir),
            base: r.base.clone(),
        }
    }
}

// ---- export -------------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct ExportOptions {
    /// Also store the compressed primary artifact bytes.
    pub include_raw: bool,
    /// Drop recordings that were not part of this export.
    pub prune: bool,
    /// Re-parse every recording even when its primary artifact is unchanged.
    pub force: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ExportStats {
    pub total: usize,
    pub inserted: usize,
    pub replaced: usize,
    pub metadata_updated: usize,
    pub unchanged: usize,
    pub pruned: usize,
    pub failed: Vec<String>,
    /// False when nothing changed and the target file was left untouched.
    pub wrote_file: bool,
    pub elapsed: Duration,
}

impl ExportStats {
    pub fn summary(&self) -> String {
        format!(
            "{} recordings: {} new, {} re-parsed, {} metadata updated, {} unchanged, {} pruned, {} failed{} in {:.1}s",
            self.total,
            self.inserted,
            self.replaced,
            self.metadata_updated,
            self.unchanged,
            self.pruned,
            self.failed.len(),
            if self.wrote_file { "" } else { " (file not rewritten)" },
            self.elapsed.as_secs_f32()
        )
    }
}

struct Existing {
    id: i64,
    origin_path: String,
    origin_size: i64,
    origin_mtime: i64,
    start: f64,
    time_source: String,
    artifacts: String,
    archived: bool,
}

enum Action {
    Unchanged,
    Metadata,
    Content { replaced: bool },
}

fn hostname() -> String {
    std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .unwrap_or_default()
}

fn init_schema(conn: &Connection) -> Result<(), String> {
    conn.pragma_update(None, "journal_mode", "DELETE").map_err(err)?;
    conn.pragma_update(None, "synchronous", "NORMAL").map_err(err)?;
    conn.execute_batch(SCHEMA).map_err(err)?;
    let found: Option<String> = conn
        .query_row("SELECT value FROM meta WHERE key = 'schema_version'", [], |r| r.get(0))
        .optional()
        .map_err(err)?;
    let version = found.and_then(|v| v.parse::<i64>().ok()).unwrap_or(0);
    if version > SCHEMA_VERSION {
        return Err(format!(
            "archive schema v{version} is newer than this build (v{SCHEMA_VERSION})"
        ));
    }
    if version > 0 && version < 2 {
        // v1 → v2: nullable speaker on segments (word blobs unchanged).
        let has_speaker: bool = conn
            .prepare("PRAGMA table_info(segments)")
            .map_err(err)?
            .query_map([], |r| r.get::<_, String>(1))
            .map_err(err)?
            .filter_map(|c| c.ok())
            .any(|name| name == "speaker");
        if !has_speaker {
            conn.execute("ALTER TABLE segments ADD COLUMN speaker TEXT", [])
                .map_err(err)?;
        }
        conn.execute(
            "INSERT INTO meta (key, value) VALUES ('schema_version', ?1) \
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![SCHEMA_VERSION.to_string()],
        )
        .map_err(err)?;
    }
    Ok(())
}

fn load_existing(conn: &Connection) -> Result<HashMap<RecordKey, Existing>, String> {
    let mut stmt = conn
        .prepare(
            "SELECT id, source, origin_dir, base, origin_path, origin_size, origin_mtime, start, \
             time_source, artifacts, archived FROM recordings",
        )
        .map_err(err)?;
    let rows = stmt
        .query_map([], |r| {
            Ok((
                RecordKey {
                    source: r.get(1)?,
                    dir: r.get(2)?,
                    base: r.get(3)?,
                },
                Existing {
                    id: r.get(0)?,
                    origin_path: r.get(4)?,
                    origin_size: r.get(5)?,
                    origin_mtime: r.get(6)?,
                    start: r.get(7)?,
                    time_source: r.get(8)?,
                    artifacts: r.get(9)?,
                    archived: r.get(10)?,
                },
            ))
        })
        .map_err(err)?;
    rows.collect::<Result<_, _>>().map_err(err)
}

fn upsert_recording(tx: &Transaction<'_>, r: &RecordSummary, now: &str) -> Result<i64, String> {
    let a = r.primary_artifact();
    let artifacts = serde_json::to_string(&r.artifacts).map_err(err)?;
    tx.prepare_cached(
        "INSERT INTO recordings (source, origin_dir, base, start, time_source, duration, n_segments, \
         n_words, mean_conf, preview, language, backend, model, archived, primary_kind, origin_path, \
         origin_size, origin_mtime, artifacts, exported_at) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20) \
         ON CONFLICT (source, origin_dir, base) DO UPDATE SET \
         start = excluded.start, time_source = excluded.time_source, duration = excluded.duration, \
         n_segments = excluded.n_segments, n_words = excluded.n_words, mean_conf = excluded.mean_conf, \
         preview = excluded.preview, language = excluded.language, backend = excluded.backend, \
         model = excluded.model, archived = excluded.archived, primary_kind = excluded.primary_kind, \
         origin_path = excluded.origin_path, origin_size = excluded.origin_size, \
         origin_mtime = excluded.origin_mtime, artifacts = excluded.artifacts, \
         exported_at = excluded.exported_at \
         RETURNING id",
    )
    .map_err(err)?
    .query_row(
        params![
            r.source,
            path_str(&r.dir),
            r.base,
            r.start,
            time_source_str(r.time_source),
            r.duration,
            r.n_segments,
            r.n_words,
            r.mean_conf,
            r.preview,
            r.language,
            r.backend,
            r.model,
            r.archived,
            kind_str(a.kind),
            path_str(&a.path),
            a.size as i64,
            a.mtime,
            artifacts,
            now,
        ],
        |row| row.get(0),
    )
    .map_err(err)
}

fn delete_content(tx: &Transaction<'_>, id: i64) -> Result<(), String> {
    for sql in [
        "DELETE FROM segments WHERE recording_id = ?1",
        "DELETE FROM words WHERE recording_id = ?1",
        "DELETE FROM raw_artifacts WHERE recording_id = ?1",
    ] {
        tx.prepare_cached(sql).map_err(err)?.execute([id]).map_err(err)?;
    }
    Ok(())
}

struct Parsed {
    segments: Vec<Segment>,
    raw: Option<(String, String, Vec<u8>)>,
}

fn parse_record(r: &RecordSummary, include_raw: bool) -> Result<Parsed, String> {
    let a = r.primary_artifact();
    let segments = parse::read_segments(&a.path, a.kind)?;
    let raw = if include_raw {
        let bytes = std::fs::read(&a.path).map_err(|e| format!("{}: {e}", a.path.display()))?;
        let name = a
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        Some((kind_str(a.kind), name, compress(&bytes)?))
    } else {
        None
    };
    Ok(Parsed { segments, raw })
}

fn write_content(tx: &Transaction<'_>, id: i64, p: Parsed) -> Result<(), String> {
    delete_content(tx, id)?;
    let mut words: Vec<Vec<ArchiveWord>> = Vec::with_capacity(p.segments.len());
    {
        let mut ins = tx
            .prepare_cached(
                "INSERT INTO segments (recording_id, idx, start_s, end_s, text, conf, speaker) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )
            .map_err(err)?;
        for (i, s) in p.segments.into_iter().enumerate() {
            ins.execute(params![
                id,
                i as i64,
                s.start,
                s.end,
                s.text,
                s.conf,
                s.speaker
            ])
            .map_err(err)?;
            words.push(words_to_archive(&s.words));
        }
    }
    if words.iter().any(|w| !w.is_empty()) {
        let blob = compress(&bincode::serialize(&words).map_err(err)?)?;
        tx.prepare_cached("INSERT INTO words (recording_id, data) VALUES (?1, ?2)")
            .map_err(err)?
            .execute(params![id, blob])
            .map_err(err)?;
    }
    if let Some((kind, name, data)) = p.raw {
        tx.prepare_cached(
            "INSERT INTO raw_artifacts (recording_id, kind, file_name, data) VALUES (?1, ?2, ?3, ?4)",
        )
        .map_err(err)?
        .execute(params![id, kind, name, data])
        .map_err(err)?;
    }
    Ok(())
}

fn staging_path(db: &Path) -> PathBuf {
    let mut name = db.file_name().unwrap_or_default().to_os_string();
    name.push(".tmp");
    db.with_file_name(name)
}

/// Incrementally write `records` (as produced by the folder scan) into `db`.
pub fn export(
    db: &Path,
    records: &[RecordSummary],
    opts: &ExportOptions,
    progress: &(dyn Fn(usize, usize) + Sync),
) -> Result<ExportStats, String> {
    let t0 = Instant::now();
    if let Some(dir) = db.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(err)?;
    }
    let tmp = staging_path(db);
    let _ = std::fs::remove_file(&tmp);
    if db.exists() {
        std::fs::copy(db, &tmp).map_err(|e| format!("copy {} -> {}: {e}", db.display(), tmp.display()))?;
    }
    let result = export_into(&tmp, records, opts, progress);
    let mut stats = match result {
        Ok(s) => s,
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
    };
    let changed = stats.inserted + stats.replaced + stats.metadata_updated + stats.pruned > 0;
    if changed || !db.exists() {
        std::fs::rename(&tmp, db).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("replace {}: {e} (is it open in another program?)", db.display())
        })?;
        stats.wrote_file = true;
    } else {
        let _ = std::fs::remove_file(&tmp);
    }
    stats.elapsed = t0.elapsed();
    Ok(stats)
}

fn export_into(
    path: &Path,
    records: &[RecordSummary],
    opts: &ExportOptions,
    progress: &(dyn Fn(usize, usize) + Sync),
) -> Result<ExportStats, String> {
    let mut conn = Connection::open(path).map_err(err)?;
    init_schema(&conn)?;
    let existing = load_existing(&conn)?;
    let now = chrono::Local::now().to_rfc3339();
    let mut stats = ExportStats {
        total: records.len(),
        ..Default::default()
    };

    let mut seen: HashSet<RecordKey> = HashSet::with_capacity(records.len());
    let mut actions: Vec<(usize, Action)> = Vec::with_capacity(records.len());
    for (i, r) in records.iter().enumerate() {
        let key = RecordKey::of(r);
        if !seen.insert(key.clone()) {
            continue;
        }
        let a = r.primary_artifact();
        let action = match existing.get(&key) {
            None => Action::Content { replaced: false },
            Some(e)
                if opts.force
                    || e.origin_path != path_str(&a.path)
                    || e.origin_size != a.size as i64
                    || e.origin_mtime != a.mtime =>
            {
                Action::Content { replaced: true }
            }
            Some(e) => {
                let artifacts = serde_json::to_string(&r.artifacts).map_err(err)?;
                if e.start != r.start
                    || e.time_source != time_source_str(r.time_source)
                    || e.artifacts != artifacts
                    || e.archived != r.archived
                {
                    Action::Metadata
                } else {
                    Action::Unchanged
                }
            }
        };
        actions.push((i, action));
    }

    let tx = conn.transaction().map_err(err)?;
    let mut content: Vec<(usize, bool)> = Vec::new();
    for (i, action) in &actions {
        match action {
            Action::Unchanged => stats.unchanged += 1,
            Action::Metadata => {
                upsert_recording(&tx, &records[*i], &now)?;
                stats.metadata_updated += 1;
            }
            Action::Content { replaced } => content.push((*i, *replaced)),
        }
    }
    let total = content.len();
    progress(0, total);
    let mut done = 0;
    for chunk in content.chunks(PARSE_CHUNK) {
        let parsed: Vec<Result<Parsed, String>> = chunk
            .par_iter()
            .map(|(i, _)| parse_record(&records[*i], opts.include_raw))
            .collect();
        for ((i, replaced), p) in chunk.iter().zip(parsed) {
            let r = &records[*i];
            match p {
                Ok(p) => {
                    let id = upsert_recording(&tx, r, &now)?;
                    write_content(&tx, id, p)?;
                    if *replaced {
                        stats.replaced += 1;
                    } else {
                        stats.inserted += 1;
                    }
                }
                Err(e) => stats.failed.push(format!("{}: {e}", r.base)),
            }
        }
        done += chunk.len();
        progress(done, total);
    }

    if opts.prune {
        for (key, e) in &existing {
            if !seen.contains(key) {
                delete_content(&tx, e.id)?;
                tx.execute("DELETE FROM recordings WHERE id = ?1", [e.id])
                    .map_err(err)?;
                stats.pruned += 1;
            }
        }
    }

    let changed = stats.inserted + stats.replaced + stats.metadata_updated + stats.pruned > 0;
    if changed {
        for (k, v) in [
            ("schema_version", SCHEMA_VERSION.to_string()),
            ("exported_at", now.clone()),
            ("exported_by_host", hostname()),
            ("app_version", env!("CARGO_PKG_VERSION").to_string()),
        ] {
            tx.execute(
                "INSERT INTO meta (key, value) VALUES (?1, ?2) \
                 ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                params![k, v],
            )
            .map_err(err)?;
        }
    }
    tx.commit().map_err(err)?;
    if changed {
        conn.execute_batch("INSERT INTO segments_fts(segments_fts) VALUES ('optimize'); PRAGMA optimize;")
            .map_err(err)?;
        if stats.pruned > 0 || stats.replaced > 0 {
            conn.execute_batch("VACUUM").map_err(err)?;
        }
    }
    Ok(stats)
}

// ---- reading ------------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct ArchiveInfo {
    pub recordings: usize,
    pub exported_at: Option<String>,
    pub exported_by_host: Option<String>,
}

#[derive(Clone, Debug)]
pub struct SearchHit {
    pub key: RecordKey,
    /// Offset (s) of the first matching segment within the recording.
    pub offset: f64,
    pub snippet: String,
}

/// Read-only access to an exported archive. Every call opens (and closes) its
/// own connection so the file is never held open between calls.
#[derive(Clone, Debug)]
pub struct ArchiveReader {
    pub path: PathBuf,
}

impl ArchiveReader {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        ArchiveReader { path: path.into() }
    }

    fn open(&self) -> Result<Connection, String> {
        if !self.path.is_file() {
            return Err(format!("archive not found: {}", self.path.display()));
        }
        Connection::open_with_flags(
            &self.path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .map_err(|e| format!("{}: {e}", self.path.display()))
    }

    pub fn info(&self) -> Result<ArchiveInfo, String> {
        let conn = self.open()?;
        let meta = |k: &str| -> Result<Option<String>, String> {
            conn.query_row("SELECT value FROM meta WHERE key = ?1", [k], |r| r.get(0))
                .optional()
                .map_err(err)
        };
        Ok(ArchiveInfo {
            recordings: conn
                .query_row("SELECT COUNT(*) FROM recordings", [], |r| r.get::<_, i64>(0))
                .map_err(err)? as usize,
            exported_at: meta("exported_at")?,
            exported_by_host: meta("exported_by_host")?,
        })
    }

    pub fn load_summaries(&self) -> Result<Vec<RecordSummary>, String> {
        let conn = self.open()?;
        let mut stmt = conn
            .prepare(
                "SELECT source, origin_dir, base, start, time_source, duration, n_segments, n_words, \
                 mean_conf, preview, language, backend, model, archived, primary_kind, origin_path, \
                 origin_size, origin_mtime, artifacts FROM recordings",
            )
            .map_err(err)?;
        let rows = stmt
            .query_map([], |r| {
                let primary_kind: String = r.get(14)?;
                let origin_path: String = r.get(15)?;
                let artifacts_json: String = r.get(18)?;
                let mut artifacts: Vec<Artifact> =
                    serde_json::from_str(&artifacts_json).unwrap_or_default();
                let primary = match artifacts
                    .iter()
                    .position(|a| path_str(&a.path) == origin_path)
                {
                    Some(i) => i,
                    None => {
                        let kind = serde_json::from_value(serde_json::Value::String(primary_kind))
                            .unwrap_or(ArtifactKind::Txt);
                        artifacts.push(Artifact {
                            kind,
                            path: PathBuf::from(&origin_path),
                            size: r.get::<_, i64>(16)? as u64,
                            mtime: r.get(17)?,
                        });
                        artifacts.len() - 1
                    }
                };
                Ok(RecordSummary {
                    source: r.get(0)?,
                    dir: PathBuf::from(r.get::<_, String>(1)?),
                    base: r.get(2)?,
                    start: r.get(3)?,
                    time_source: time_source_from(&r.get::<_, String>(4)?),
                    duration: r.get(5)?,
                    n_segments: r.get(6)?,
                    n_words: r.get(7)?,
                    mean_conf: r.get(8)?,
                    preview: r.get(9)?,
                    language: r.get(10)?,
                    backend: r.get(11)?,
                    model: r.get(12)?,
                    archived: r.get(13)?,
                    artifacts,
                    primary,
                })
            })
            .map_err(err)?;
        rows.collect::<Result<_, _>>().map_err(err)
    }

    pub fn load_segments(&self, key: &RecordKey) -> Result<Vec<Segment>, String> {
        let conn = self.open()?;
        let id: i64 = conn
            .query_row(
                "SELECT id FROM recordings WHERE source = ?1 AND origin_dir = ?2 AND base = ?3",
                params![key.source, key.dir, key.base],
                |r| r.get(0),
            )
            .optional()
            .map_err(err)?
            .ok_or_else(|| format!("{} is not in the archive", key.base))?;
        let mut stmt = conn
            .prepare(
                "SELECT start_s, end_s, text, conf, speaker FROM segments \
                 WHERE recording_id = ?1 ORDER BY idx",
            )
            .map_err(err)?;
        let mut segments: Vec<Segment> = stmt
            .query_map([id], |r| {
                Ok(Segment {
                    start: r.get(0)?,
                    end: r.get(1)?,
                    text: r.get(2)?,
                    conf: r.get(3)?,
                    words: Vec::new(),
                    speaker: r.get(4)?,
                })
            })
            .map_err(err)?
            .collect::<Result<_, _>>()
            .map_err(err)?;
        let blob: Option<Vec<u8>> = conn
            .query_row("SELECT data FROM words WHERE recording_id = ?1", [id], |r| r.get(0))
            .optional()
            .map_err(err)?;
        if let Some(blob) = blob {
            let words: Vec<Vec<ArchiveWord>> =
                bincode::deserialize(&decompress(&blob)?).map_err(err)?;
            for (s, w) in segments.iter_mut().zip(words) {
                let sp = s.speaker.as_deref();
                s.words = words_from_archive(w, sp);
            }
        }
        Ok(segments)
    }

    pub fn load_transcript(&self, key: &RecordKey) -> Result<Transcript, String> {
        self.load_segments(key).map(Transcript::from_segments)
    }

    /// Full-text search. Each whitespace-separated word must appear in the same
    /// segment; the last word also matches as a prefix. One hit per recording,
    /// at its earliest matching segment.
    pub fn search(&self, query: &str) -> Result<Vec<SearchHit>, String> {
        let Some(fts) = fts_query(query) else {
            return Ok(Vec::new());
        };
        let conn = self.open()?;
        let mut stmt = conn
            .prepare(
                "SELECT r.source, r.origin_dir, r.base, s.start_s, \
                 snippet(segments_fts, 0, '[', ']', '...', 12) \
                 FROM segments_fts JOIN segments s ON s.id = segments_fts.rowid \
                 JOIN recordings r ON r.id = s.recording_id \
                 WHERE segments_fts MATCH ?1 ORDER BY s.recording_id, s.idx",
            )
            .map_err(err)?;
        let rows = stmt
            .query_map([fts], |r| {
                Ok(SearchHit {
                    key: RecordKey {
                        source: r.get(0)?,
                        dir: r.get(1)?,
                        base: r.get(2)?,
                    },
                    offset: r.get(3)?,
                    snippet: r.get(4)?,
                })
            })
            .map_err(err)?;
        let mut seen = HashSet::new();
        let mut hits = Vec::new();
        for h in rows {
            let h = h.map_err(err)?;
            if seen.insert(h.key.clone()) {
                hits.push(h);
            }
        }
        Ok(hits)
    }
}

fn fts_query(query: &str) -> Option<String> {
    let terms: Vec<String> = query
        .split_whitespace()
        .map(|t| format!("\"{}\"", t.replace('"', "\"\"")))
        .collect();
    let last = terms.len().checked_sub(1)?;
    Some(
        terms
            .iter()
            .enumerate()
            .map(|(i, t)| if i == last { format!("{t}*") } else { t.clone() })
            .collect::<Vec<_>>()
            .join(" "),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::ScanRoot;
    use crate::scan::{ScanMsg, ScanRequest, run_scan};
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;

    fn scan(dir: &Path) -> Vec<RecordSummary> {
        let req = ScanRequest {
            roots: vec![ScanRoot::from_dir(dir.to_path_buf())],
            include_archived: false,
            use_cache: false,
            cache_path: None,
            generation: 1,
        };
        let out = Mutex::new(Vec::new());
        run_scan(&req, &AtomicBool::new(false), &|m| {
            if let ScanMsg::Records { records, .. } = m {
                out.lock().unwrap().extend(records);
            }
        });
        let mut v = out.into_inner().unwrap();
        v.sort_by(|a, b| a.base.cmp(&b.base));
        v
    }

    #[test]
    fn round_trip_incremental_and_search() {
        let src = tempfile::tempdir().unwrap();
        crate::synthetic::generate(src.path(), 12).unwrap();
        let db = src.path().join("out").join("transcripts.sqlite");
        let records = scan(src.path());
        assert_eq!(records.len(), 12);

        let s = export(&db, &records, &ExportOptions::default(), &|_, _| {}).unwrap();
        assert_eq!((s.inserted, s.unchanged, s.failed.len()), (12, 0, 0));
        assert!(s.wrote_file && db.is_file() && !staging_path(&db).exists());

        let reader = ArchiveReader::new(&db);
        assert_eq!(reader.info().unwrap().recordings, 12);
        let summaries = reader.load_summaries().unwrap();
        assert_eq!(summaries.len(), 12);
        let rec = &records[3];
        let back = summaries.iter().find(|r| r.base == rec.base).unwrap();
        assert_eq!(back.start, rec.start);
        assert_eq!(back.n_words, rec.n_words);
        assert_eq!(back.primary_artifact().path, rec.primary_artifact().path);

        let a = rec.primary_artifact();
        let original = parse::read_segments(&a.path, a.kind).unwrap();
        let archived = reader.load_segments(&RecordKey::of(rec)).unwrap();
        assert_eq!(archived.len(), original.len());
        assert_eq!(archived[2].text, original[2].text);
        assert_eq!(archived[2].words, original[2].words);
        assert_eq!(
            reader.load_transcript(&RecordKey::of(rec)).unwrap().utterances.len(),
            Transcript::from_segments(original.clone()).utterances.len()
        );

        let s = export(&db, &records, &ExportOptions::default(), &|_, _| {}).unwrap();
        assert_eq!((s.inserted, s.replaced, s.unchanged), (0, 0, 12));
        assert!(!s.wrote_file);

        let word = original[1].words[0].text.trim().to_lowercase();
        let hits = reader.search(&word[..word.len().min(4)]).unwrap();
        let hit = hits.iter().find(|h| h.key == RecordKey::of(rec)).unwrap();
        assert!(hit.offset <= original[1].start + 1e-9);
        assert!(hit.snippet.contains('['));
        assert!(reader.search("zzzz-not-a-word").unwrap().is_empty());

        // Originals gone: the archive alone still serves the transcript.
        let mut fewer = records.clone();
        fewer.remove(0);
        for r in &records {
            std::fs::remove_file(&r.primary_artifact().path).unwrap();
        }
        assert_eq!(reader.load_segments(&RecordKey::of(rec)).unwrap().len(), original.len());

        let s = export(
            &db,
            &fewer,
            &ExportOptions {
                prune: true,
                ..Default::default()
            },
            &|_, _| {},
        )
        .unwrap();
        assert_eq!(s.pruned, 1);
        assert_eq!(reader.info().unwrap().recordings, 11);
    }

    #[test]
    fn verbatim_prefix_does_not_change_key() {
        assert_eq!(path_str(Path::new(r"\\?\C:\a\b")), r"C:\a\b");
        assert_eq!(path_str(Path::new(r"\\?\UNC\srv\share\x")), r"\\srv\share\x");
        assert_eq!(path_str(Path::new("H:/x/y")), "H:/x/y");
    }

    #[test]
    fn fts_query_quotes_terms() {
        assert_eq!(fts_query("  "), None);
        assert_eq!(fts_query("sig"), Some("\"sig\"*".into()));
        assert_eq!(fts_query("a \"b"), Some("\"a\" \"\"\"b\"*".into()));
    }
}
