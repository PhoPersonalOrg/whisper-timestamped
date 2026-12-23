//! Where transcripts live: `*.arm.config` sources, user folders, known format
//! defaults; plus parallel enumeration and grouping of artifacts by base name.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::UNIX_EPOCH;

use chrono::NaiveDateTime;
use serde::{Deserialize, Serialize};

use crate::model::{Artifact, ArtifactKind};
use crate::timeparse::parse_datetime_flexible;

pub const ARCHIVE_DIR_NAME: &str = "_transcriptVERSIONS";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ScanRoot {
    pub path: PathBuf,
    pub label: String,
    /// Recordings folder (where timing sidecars live), when known.
    pub audio_dir: Option<PathBuf>,
    /// Extra filelist CSVs carrying `extracted_creation_time`.
    pub filelists: Vec<PathBuf>,
}

impl ScanRoot {
    pub fn from_dir(path: PathBuf) -> Self {
        let label = label_for_dir(&path);
        let audio_dir = path.parent().map(Path::to_path_buf);
        ScanRoot {
            path,
            label,
            audio_dir,
            filelists: Vec::new(),
        }
    }
}

pub fn label_for_dir(path: &Path) -> String {
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let generic = [
        "transcriptions",
        "transcripts",
        "output",
        "outputs",
        "live_transcripts",
    ];
    if generic.iter().any(|g| g.eq_ignore_ascii_case(name))
        && let Some(parent) = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
    {
        return format!("{parent}/{name}");
    }
    if name.is_empty() {
        path.display().to_string()
    } else {
        name.to_string()
    }
}

#[derive(Deserialize)]
struct ArmConfig {
    #[serde(default)]
    sources: Vec<ArmSource>,
}

#[derive(Deserialize)]
struct ArmSource {
    #[serde(default)]
    id: String,
    #[serde(default, alias = "path")]
    audio_dir: String,
    #[serde(default)]
    format_id: String,
    #[serde(default)]
    csv_path: String,
    #[serde(default = "default_true")]
    enabled: serde_json::Value,
    #[serde(default, alias = "output_dir")]
    default_output_dir: String,
}

fn default_true() -> serde_json::Value {
    serde_json::Value::Bool(true)
}

fn is_enabled(v: &serde_json::Value) -> bool {
    match v {
        serde_json::Value::Bool(b) => *b,
        serde_json::Value::String(s) => {
            !matches!(s.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no")
        }
        serde_json::Value::Number(n) => n.as_f64() != Some(0.0),
        _ => true,
    }
}

fn is_absolute_like(text: &str) -> bool {
    Path::new(text).is_absolute()
        || text.starts_with(['/', '\\'])
        || (text.len() > 2
            && text.as_bytes()[1] == b':'
            && matches!(text.as_bytes()[2], b'\\' | b'/'))
}

/// Mirrors `resolve_source_output_dir` in `whisper_timestamped/app_config.py`.
fn resolve_output_dir(audio_dir: &str, raw: &str) -> Option<PathBuf> {
    let raw = raw.trim();
    if raw.is_empty() {
        return None;
    }
    if is_absolute_like(raw) || audio_dir.trim().is_empty() {
        return Some(PathBuf::from(raw));
    }
    Some(Path::new(audio_dir.trim()).join(raw))
}

/// Scan roots for every enabled source of a whisper-timestamped `*.arm.config`.
pub fn roots_from_arm_config(path: &Path) -> Result<Vec<ScanRoot>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let cfg: ArmConfig =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut roots = Vec::new();
    for (i, s) in cfg.sources.into_iter().enumerate() {
        if !is_enabled(&s.enabled) {
            continue;
        }
        let audio = s.audio_dir.trim();
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(p) = resolve_output_dir(audio, &s.default_output_dir) {
            candidates.push(p);
        }
        if !audio.is_empty() {
            candidates.push(Path::new(audio).join("transcriptions"));
            candidates.push(PathBuf::from(audio));
        }
        let Some(dir) = candidates.into_iter().find(|p| p.is_dir()) else {
            continue;
        };
        let label = if !s.id.trim().is_empty() {
            s.id.trim().to_string()
        } else if !s.format_id.trim().is_empty() {
            s.format_id.trim().to_string()
        } else {
            format!("source{i}")
        };
        let mut filelists = Vec::new();
        if !s.csv_path.trim().is_empty() {
            filelists.push(PathBuf::from(s.csv_path.trim()));
        }
        roots.push(ScanRoot {
            path: dir,
            label,
            audio_dir: (!audio.is_empty()).then(|| PathBuf::from(audio)),
            filelists,
        });
    }
    Ok(roots)
}

fn running_in_wsl() -> bool {
    if std::env::var_os("WSL_DISTRO_NAME").is_some() || std::env::var_os("WSL_INTEROP").is_some() {
        return true;
    }
    std::fs::read_to_string("/proc/version")
        .map(|s| s.to_ascii_lowercase().contains("microsoft"))
        .unwrap_or(false)
}

fn uses_windows_drive_defaults() -> bool {
    cfg!(windows) || running_in_wsl()
}

fn home_dir() -> PathBuf {
    directories::UserDirs::new()
        .map(|u| u.home_dir().to_path_buf())
        .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
        .or_else(|| std::env::var_os("USERPROFILE").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."))
}

fn first_existing(candidates: &[PathBuf]) -> PathBuf {
    for candidate in candidates {
        if candidate.exists() {
            return candidate.clone();
        }
    }
    candidates
        .first()
        .cloned()
        .unwrap_or_else(|| PathBuf::from("."))
}

fn dropbox_databases_root() -> PathBuf {
    if uses_windows_drive_defaults() {
        return PathBuf::from("E:/Dropbox (Personal)/Databases");
    }
    let home = home_dir();
    let mut candidates = vec![
        home.join("Dropbox (Personal)").join("Databases"),
        home.join("Dropbox").join("Databases"),
    ];
    if cfg!(target_os = "linux") {
        candidates.push(home.join("Recordings"));
    }
    first_existing(&candidates)
}

fn audio_recordings_root() -> PathBuf {
    if let Some(raw) = std::env::var_os("WHISPER_AUDIO_RECORDINGS_ROOT") {
        return PathBuf::from(raw);
    }
    if uses_windows_drive_defaults() {
        return PathBuf::from("H:/backups/2026-09-21_iPhone15Pro/Just Press Record");
    }
    let home = home_dir();
    let mut candidates = vec![
        dropbox_databases_root().join("Audio Recordings"),
        home.join("Dropbox (Personal)")
            .join("Databases")
            .join("Audio Recordings"),
        home.join("Dropbox").join("Databases").join("Audio Recordings"),
    ];
    if cfg!(target_os = "linux") {
        candidates.push(home.join("Recordings").join("Audio Recordings"));
    }
    first_existing(&candidates)
}

fn iphone_backup_root() -> PathBuf {
    if let Some(raw) = std::env::var_os("WHISPER_IPHONE_BACKUP_ROOT") {
        return PathBuf::from(raw);
    }
    if uses_windows_drive_defaults() {
        return PathBuf::from("H:/backups/2026-09-21_iPhone15Pro");
    }
    audio_recordings_root()
}

fn posix_iphone_layout_override() -> bool {
    !uses_windows_drive_defaults() && std::env::var_os("WHISPER_IPHONE_BACKUP_ROOT").is_some()
}

fn jpr_recordings_dir() -> PathBuf {
    if uses_windows_drive_defaults() || posix_iphone_layout_override() {
        return iphone_backup_root().join("Just Press Record");
    }
    audio_recordings_root()
}

fn jpr_output_dir() -> PathBuf {
    let root = jpr_recordings_dir();
    if uses_windows_drive_defaults() || posix_iphone_layout_override() {
        return root.join("transcriptions");
    }
    let existing = root.join("TRANSCRIPTIONS");
    if existing.is_dir() {
        return existing;
    }
    root.join("transcriptions")
}

fn whisper_app_root() -> PathBuf {
    if uses_windows_drive_defaults() || posix_iphone_layout_override() {
        return iphone_backup_root().join("WhisperApp");
    }
    audio_recordings_root().join("WhisperApp")
}

fn voice_memos_root() -> PathBuf {
    if uses_windows_drive_defaults() || posix_iphone_layout_override() {
        return iphone_backup_root().join("VoiceMemos");
    }
    audio_recordings_root().join("VoiceMemos")
}

fn rec_continuous_dir() -> PathBuf {
    if uses_windows_drive_defaults() {
        return PathBuf::from("H:/ScreenRecordings/REC_continuous_video_recorder");
    }
    let home = home_dir();
    let mut candidates = vec![home.join("Movies").join("REC_continuous_video_recorder")];
    if cfg!(target_os = "linux") {
        candidates.push(home.join("Videos").join("REC_continuous_video_recorder"));
        candidates.push(home.join("Recordings").join("REC_continuous_video_recorder"));
    }
    first_existing(&candidates)
}

fn pholog_raw_audio_dir() -> PathBuf {
    if uses_windows_drive_defaults() {
        return PathBuf::from(
            "E:/Dropbox (Personal)/Databases/UnparsedData/PhoLogToLabStreamingLayer_logs/raw_audio",
        );
    }
    dropbox_databases_root()
        .join("UnparsedData")
        .join("PhoLogToLabStreamingLayer_logs")
        .join("raw_audio")
}

/// Default output folders of the formats in `whisper_timestamped/recording_formats`
/// that exist on this machine.
pub fn known_format_default_roots() -> Vec<ScanRoot> {
    let voice = voice_memos_root();
    let whisper = whisper_app_root();
    let jpr = jpr_recordings_dir();
    let pholog = pholog_raw_audio_dir();
    let rec = rec_continuous_dir();
    let defaults: [(&str, PathBuf, PathBuf); 5] = [
        (
            "voice_memos",
            voice.join("transcriptions"),
            voice.join("audio"),
        ),
        (
            "ios_whisper_app",
            whisper.join("transcriptions"),
            whisper.join("Audio").join("ACTIVE"),
        ),
        (
            "just_press_record",
            jpr_output_dir(),
            jpr,
        ),
        (
            "pholog_raw_audio",
            pholog.join("transcriptions"),
            pholog,
        ),
        (
            "rec_continuous_video_recorder",
            rec.join("transcriptions"),
            rec,
        ),
    ];
    defaults
        .into_iter()
        .filter(|(_, out, _)| out.is_dir())
        .map(|(label, path, audio)| ScanRoot {
            path,
            label: label.to_string(),
            audio_dir: Some(audio),
            filelists: Vec::new(),
        })
        .collect()
}

/// One recording's artifacts found side by side in a directory.
#[derive(Clone, Debug)]
pub struct FileGroup {
    pub root: usize,
    pub dir: PathBuf,
    pub base: String,
    pub artifacts: Vec<Artifact>,
    pub primary: usize,
    pub archived: bool,
}

struct DirListing {
    dir: PathBuf,
    archived: bool,
    files: Vec<(String, u64, i64)>,
}

fn skip_dir(name: &str, include_archived: bool) -> bool {
    if name == ARCHIVE_DIR_NAME {
        return !include_archived;
    }
    name.starts_with('.')
        || matches!(
            name,
            "__pycache__"
                | "node_modules"
                | "target"
                | "$RECYCLE.BIN"
                | "System Volume Information"
        )
}

fn walk_dir<'s>(
    scope: &rayon::Scope<'s>,
    dir: PathBuf,
    archived: bool,
    include_archived: bool,
    cancel: &'s AtomicBool,
    out: &'s Mutex<Vec<DirListing>>,
) {
    if cancel.load(Ordering::Relaxed) {
        return;
    }
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return;
    };
    let mut files = Vec::new();
    for entry in rd.flatten() {
        let Ok(ft) = entry.file_type() else { continue };
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if ft.is_dir() {
            if skip_dir(name, include_archived) {
                continue;
            }
            let sub = entry.path();
            let sub_archived = archived || name == ARCHIVE_DIR_NAME;
            scope.spawn(move |s| walk_dir(s, sub, sub_archived, include_archived, cancel, out));
        } else if ft.is_file() && ArtifactKind::classify(name).is_some() {
            let (size, mtime) = entry
                .metadata()
                .map(|m| {
                    let mt = m
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_secs() as i64)
                        .unwrap_or(0);
                    (m.len(), mt)
                })
                .unwrap_or((0, 0));
            files.push((name.to_string(), size, mtime));
        }
    }
    if !files.is_empty() {
        out.lock().unwrap().push(DirListing {
            dir,
            archived,
            files,
        });
    }
}

/// Recursively enumerate `root` in parallel and group artifacts by base name.
pub fn enumerate(
    root_idx: usize,
    root: &Path,
    include_archived: bool,
    cancel: &AtomicBool,
) -> Vec<FileGroup> {
    let listings = Mutex::new(Vec::new());
    let root_archived = root.components().any(|c| c.as_os_str() == ARCHIVE_DIR_NAME);
    rayon::scope(|s| {
        walk_dir(
            s,
            root.to_path_buf(),
            root_archived,
            include_archived,
            cancel,
            &listings,
        )
    });
    let mut groups = Vec::new();
    for listing in listings.into_inner().unwrap() {
        group_listing(root_idx, listing, &mut groups);
    }
    groups
}

fn group_listing(root_idx: usize, listing: DirListing, out: &mut Vec<FileGroup>) {
    let mut by_base: HashMap<String, (String, Vec<Artifact>)> = HashMap::new();
    for (name, size, mtime) in listing.files {
        let Some((base, kind)) = ArtifactKind::classify(&name) else {
            continue;
        };
        let entry = by_base
            .entry(base.to_lowercase())
            .or_insert_with(|| (base.to_string(), Vec::new()));
        entry.1.push(Artifact {
            kind,
            path: listing.dir.join(&name),
            size,
            mtime,
        });
    }
    for (_, (base, mut artifacts)) in by_base {
        artifacts.sort_by_key(|a| a.kind);
        let has_params = artifacts.iter().any(|a| a.kind == ArtifactKind::ParamsJson);
        let primary = artifacts
            .iter()
            .enumerate()
            .filter(|(_, a)| match a.kind {
                ArtifactKind::Txt => has_params,
                k => k.timed_priority().is_some(),
            })
            .min_by_key(|(_, a)| a.kind.timed_priority())
            .map(|(i, _)| i);
        let Some(primary) = primary else { continue };
        out.push(FileGroup {
            root: root_idx,
            dir: listing.dir.clone(),
            base,
            artifacts,
            primary,
            archived: listing.archived,
        });
    }
}

/// Filelist CSVs next to a scan root (`../filelists`, `./filelists`, `<audio>/filelists`).
pub fn find_filelist_csvs(root: &ScanRoot) -> Vec<PathBuf> {
    let mut dirs = vec![root.path.join("filelists")];
    if let Some(parent) = root.path.parent() {
        dirs.push(parent.join("filelists"));
    }
    if let Some(a) = &root.audio_dir {
        dirs.push(a.join("filelists"));
    }
    let mut out: Vec<PathBuf> = root
        .filelists
        .iter()
        .filter(|p| p.is_file())
        .cloned()
        .collect();
    for d in dirs {
        collect_csvs(&d, 3, &mut out);
    }
    out.sort();
    out.dedup();
    out
}

fn collect_csvs(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let p = e.path();
        match e.file_type() {
            Ok(ft) if ft.is_dir() && depth > 0 => collect_csvs(&p, depth - 1, out),
            Ok(ft)
                if ft.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("csv")) =>
            {
                out.push(p)
            }
            _ => {}
        }
    }
}

fn stem_lower(name: &str) -> String {
    let n = name.rsplit(['/', '\\']).next().unwrap_or(name);
    Path::new(n)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(n)
        .to_lowercase()
}

/// Map of lowercase recording name / stem -> `extracted_creation_time`.
pub fn load_filelist_times(csvs: &[PathBuf]) -> HashMap<String, NaiveDateTime> {
    use rayon::prelude::*;
    let maps: Vec<Vec<(String, NaiveDateTime)>> =
        csvs.par_iter().map(|p| read_filelist(p)).collect();
    let mut out = HashMap::new();
    for m in maps {
        out.extend(m);
    }
    out
}

fn read_filelist(path: &Path) -> Vec<(String, NaiveDateTime)> {
    let Ok(mut rdr) = csv::ReaderBuilder::new().flexible(true).from_path(path) else {
        return Vec::new();
    };
    let Ok(headers) = rdr.headers().cloned() else {
        return Vec::new();
    };
    let col = |n: &str| {
        headers
            .iter()
            .position(|h| h.trim().eq_ignore_ascii_case(n))
    };
    let Some(time_col) = col("extracted_creation_time") else {
        return Vec::new();
    };
    let name_col = col("name");
    let path_col = col("full_path");
    let mut out = Vec::new();
    for rec in rdr.records().flatten() {
        let Some(dt) = rec.get(time_col).and_then(parse_datetime_flexible) else {
            continue;
        };
        for c in [name_col, path_col].into_iter().flatten() {
            if let Some(v) = rec.get(c).filter(|v| !v.trim().is_empty()) {
                let file = v.rsplit(['/', '\\']).next().unwrap_or(v).to_lowercase();
                out.push((stem_lower(&file), dt));
                out.push((file, dt));
            }
        }
    }
    out
}

pub fn filelist_lookup(map: &HashMap<String, NaiveDateTime>, base: &str) -> Option<NaiveDateTime> {
    let lower = base.to_lowercase();
    map.get(&lower)
        .or_else(|| map.get(&stem_lower(&lower)))
        .copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("tb_disc_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn groups_by_base_and_skips_archives() {
        let d = tmp("group");
        for f in [
            "a.mp4.words.json",
            "a.mp4.srt",
            "a.mp4.txt",
            "b.srt",
            "notes.txt",
            "c.params.json",
            "c.txt",
        ] {
            std::fs::write(d.join(f), "x").unwrap();
        }
        std::fs::create_dir_all(d.join(ARCHIVE_DIR_NAME).join("a").join("h1")).unwrap();
        std::fs::write(
            d.join(ARCHIVE_DIR_NAME)
                .join("a")
                .join("h1")
                .join("a.words.json"),
            "x",
        )
        .unwrap();
        let cancel = AtomicBool::new(false);
        let mut g = enumerate(0, &d, false, &cancel);
        g.sort_by(|x, y| x.base.cmp(&y.base));
        let bases: Vec<_> = g.iter().map(|x| x.base.as_str()).collect();
        assert_eq!(bases, ["a.mp4", "b", "c"]);
        assert_eq!(g[0].artifacts[g[0].primary].kind, ArtifactKind::WordsJson);
        assert_eq!(g[0].artifacts.len(), 3);
        assert_eq!(g[2].artifacts[g[2].primary].kind, ArtifactKind::Txt);

        let g2 = enumerate(0, &d, true, &cancel);
        assert!(g2.iter().any(|x| x.archived && x.base == "a"));
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn arm_config_resolution() {
        let d = tmp("cfg");
        let audio = d.join("audio");
        std::fs::create_dir_all(audio.join("transcriptions")).unwrap();
        let cfg = d.join("x.arm.config");
        let json = serde_json::json!({
            "version": 1,
            "sources": [
                {"id": "mine", "audio_dir": audio.to_string_lossy(), "format_id": "voice_memos", "default_output_dir": "transcriptions"},
                {"id": "off", "audio_dir": audio.to_string_lossy(), "enabled": false},
                {"id": "missing", "audio_dir": d.join("nope").to_string_lossy()}
            ]
        });
        std::fs::write(&cfg, json.to_string()).unwrap();
        let roots = roots_from_arm_config(&cfg).unwrap();
        assert_eq!(roots.len(), 1);
        assert_eq!(roots[0].label, "mine");
        assert_eq!(roots[0].path, audio.join("transcriptions"));
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn filelist_times() {
        let d = tmp("fl");
        let csv = d.join("list.csv");
        std::fs::write(
            &csv,
            "name,size_bytes,full_path,extracted_creation_time\n01A5C93D.m4a,1,H:\\x\\01A5C93D.m4a,2026-09-11 18:15:51\n",
        )
        .unwrap();
        let m = load_filelist_times(&[csv]);
        assert!(filelist_lookup(&m, "01a5c93d").is_some());
        assert!(filelist_lookup(&m, "01A5C93D.m4a").is_some());
        assert!(filelist_lookup(&m, "zzz").is_none());
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn labels() {
        assert_eq!(
            label_for_dir(Path::new("/x/VoiceMemos/transcriptions")),
            "VoiceMemos/transcriptions"
        );
        assert_eq!(label_for_dir(Path::new("/x/Other")), "Other");
    }
}
