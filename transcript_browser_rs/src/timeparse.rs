//! Wall-clock start-time resolution, ported from
//! `whisper_timestamped/recording_formats/*` (filename patterns and timing
//! sidecars) and `whisper_timestamped/live.py` (session names).

use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use chrono::{DateTime, Local, NaiveDate, NaiveDateTime, NaiveTime, TimeZone, Utc};
use regex::Regex;

/// Debut `Name_YYYY-MM-DDTHHMMSS`, rec_continuous `CAM_YYYY-MM-DDTHHMMSS`.
static ISO_COMPACT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(\d{4}-\d{2}-\d{2})T(\d{2})(\d{2})(\d{2})").unwrap());
/// Just Press Record transcript name `YYYY-MM-DD_HH-MM-SS`, Debut-ish `YYYY-MM-DD HH-MM-SS`.
static DASHED_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(\d{4}-\d{2}-\d{2})[ _T](\d{2})[-.:](\d{2})[-.:](\d{2})").unwrap()
});
/// PhoLog `YYYYMMDD_HHMMSS_audio`, Voice Memos `YYYYMMDD HHMMSS-ID`, live `YYYYMMDD_HHMMSS`.
static COMPACT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:^|[^\d])(\d{8})[ _\-T](\d{6})(?:[^\d]|$)").unwrap());
static DATE_DIR_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\d{4}-\d{2}-\d{2}$").unwrap());
static HMS_STEM_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(\d{2})-(\d{2})-(\d{2})$").unwrap());

fn combine(date: NaiveDate, h: &str, m: &str, s: &str) -> Option<NaiveDateTime> {
    let t = NaiveTime::from_hms_opt(h.parse().ok()?, m.parse().ok()?, s.parse().ok()?)?;
    Some(date.and_time(t))
}

fn plausible(dt: NaiveDateTime) -> Option<NaiveDateTime> {
    use chrono::Datelike;
    (1990..=2100).contains(&dt.year()).then_some(dt)
}

/// Extract a naive local start datetime from a transcript base name, with the
/// parent directory name used for Just Press Record's `YYYY-MM-DD/HH-MM-SS`.
pub fn start_from_name(base: &str, parent_dir_name: Option<&str>) -> Option<NaiveDateTime> {
    if let Some(c) = ISO_COMPACT_RE.captures(base) {
        let date = NaiveDate::parse_from_str(&c[1], "%Y-%m-%d").ok()?;
        if let Some(dt) = combine(date, &c[2], &c[3], &c[4]).and_then(plausible) {
            return Some(dt);
        }
    }
    if let Some(c) = DASHED_RE.captures(base)
        && let Ok(date) = NaiveDate::parse_from_str(&c[1], "%Y-%m-%d")
        && let Some(dt) = combine(date, &c[2], &c[3], &c[4]).and_then(plausible)
    {
        return Some(dt);
    }
    if let Some(c) = COMPACT_RE.captures(base)
        && let Ok(date) = NaiveDate::parse_from_str(&c[1], "%Y%m%d")
    {
        let t = &c[2];
        if let Some(dt) = combine(date, &t[0..2], &t[2..4], &t[4..6]).and_then(plausible) {
            return Some(dt);
        }
    }
    let parent = parent_dir_name?;
    if DATE_DIR_RE.is_match(parent) {
        let stem = base.split('.').next().unwrap_or(base);
        if let Some(c) = HMS_STEM_RE.captures(stem) {
            let date = NaiveDate::parse_from_str(parent, "%Y-%m-%d").ok()?;
            return combine(date, &c[1], &c[2], &c[3]).and_then(plausible);
        }
    }
    None
}

pub fn unix_to_local_naive(unix: f64) -> Option<NaiveDateTime> {
    if !unix.is_finite() {
        return None;
    }
    let secs = unix.floor() as i64;
    let nanos = ((unix - unix.floor()) * 1e9) as u32;
    let utc: DateTime<Utc> = DateTime::from_timestamp(secs, nanos)?;
    Some(utc.with_timezone(&Local).naive_local())
}

/// Parse ISO-ish datetimes; timezone-aware values are converted to local time.
pub fn parse_datetime_flexible(text: &str) -> Option<NaiveDateTime> {
    let s = text.trim();
    if s.is_empty() {
        return None;
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        return Some(dt.with_timezone(&Local).naive_local());
    }
    for fmt in [
        "%Y-%m-%dT%H:%M:%S%.f%:z",
        "%Y-%m-%d %H:%M:%S%.f%:z",
        "%Y-%m-%d %H:%M:%S%.f%z",
    ] {
        if let Ok(dt) = DateTime::parse_from_str(s, fmt) {
            return Some(dt.with_timezone(&Local).naive_local());
        }
    }
    for fmt in [
        "%Y-%m-%dT%H:%M:%S%.f",
        "%Y-%m-%d %H:%M:%S%.f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M:%S",
        "%m/%d/%Y %H:%M:%S",
        "%m/%d/%Y %H:%M",
    ] {
        if let Ok(dt) = NaiveDateTime::parse_from_str(s, fmt) {
            return Some(dt);
        }
    }
    None
}

/// Sidecar file names that may sit next to the source recording:
/// rec_continuous `file.ext.timing.json`, PhoLog `file.json` (from `file.wav`).
fn sidecar_candidates(base: &str) -> Vec<String> {
    let mut names = vec![format!("{base}.timing.json")];
    let has_media_ext = Path::new(base)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.len() <= 4 && e.chars().all(|c| c.is_ascii_alphanumeric()));
    if has_media_ext {
        if let Some(stem) = Path::new(base).file_stem().and_then(|s| s.to_str()) {
            names.push(format!("{stem}.json"));
        }
    } else {
        for ext in ["mkv", "mp4", "wav", "m4a"] {
            names.push(format!("{base}.{ext}.timing.json"));
        }
        names.push(format!("{base}.json"));
    }
    names
}

pub fn read_sidecar_start(path: &Path) -> Option<NaiveDateTime> {
    let bytes = std::fs::read(path).ok()?;
    let v: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    if let Some(unix) = v.get("wall_clock_start_unix").and_then(|x| x.as_f64())
        && let Some(dt) = unix_to_local_naive(unix)
    {
        return Some(dt);
    }
    v.get("start_datetime")
        .and_then(|x| x.as_str())
        .and_then(parse_datetime_flexible)
}

/// Look for a timing sidecar for `base` in each of `dirs` (first hit wins).
pub fn sidecar_start(base: &str, dirs: &[PathBuf]) -> Option<NaiveDateTime> {
    let names = sidecar_candidates(base);
    for dir in dirs {
        for name in &names {
            let p = dir.join(name);
            if p.is_file()
                && let Some(dt) = read_sidecar_start(&p)
            {
                return Some(dt);
            }
        }
    }
    None
}

pub fn mtime_to_local_naive(mtime_unix: i64) -> NaiveDateTime {
    Local
        .timestamp_opt(mtime_unix, 0)
        .single()
        .map(|d| d.naive_local())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dt(s: &str) -> NaiveDateTime {
        NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M:%S").unwrap()
    }

    #[test]
    fn debut() {
        assert_eq!(
            start_from_name("Debut_2025-07-16T151243.mp4", None),
            Some(dt("2025-07-16 15:12:43"))
        );
    }

    #[test]
    fn rec_continuous() {
        assert_eq!(
            start_from_name("CAM_2026-01-02T030405.mkv", None),
            Some(dt("2026-01-02 03:04:05"))
        );
    }

    #[test]
    fn pholog() {
        assert_eq!(
            start_from_name("20250808_175523_audio", None),
            Some(dt("2025-08-08 17:55:23"))
        );
        assert_eq!(
            start_from_name("20250808_175523_audio.wav", None),
            Some(dt("2025-08-08 17:55:23"))
        );
    }

    #[test]
    fn voice_memos() {
        assert_eq!(
            start_from_name("20251008 215534-D8985FBB", None),
            Some(dt("2025-10-08 21:55:34"))
        );
        assert_eq!(
            start_from_name("20251008 215534", None),
            Some(dt("2025-10-08 21:55:34"))
        );
    }

    #[test]
    fn just_press_record() {
        assert_eq!(
            start_from_name("2023-08-10_16-12-39", None),
            Some(dt("2023-08-10 16:12:39"))
        );
        assert_eq!(
            start_from_name("16-12-39.m4a", Some("2023-08-10")),
            Some(dt("2023-08-10 16:12:39"))
        );
        assert_eq!(start_from_name("16-12-39", Some("not-a-date")), None);
    }

    #[test]
    fn live_session() {
        assert_eq!(
            start_from_name("20250808_175523", None),
            Some(dt("2025-08-08 17:55:23"))
        );
    }

    #[test]
    fn uuid_names_have_no_time() {
        assert_eq!(
            start_from_name("00256FB5-7365-4C94-B6F7-CC0DC0E94B70", None),
            None
        );
    }

    #[test]
    fn invalid_dates_rejected() {
        assert_eq!(start_from_name("20251399_256199", None), None);
        assert_eq!(start_from_name("12345678_123456", None), None);
    }

    #[test]
    fn flexible_datetimes() {
        assert_eq!(
            parse_datetime_flexible("2026-09-11 18:15:51"),
            Some(dt("2026-09-11 18:15:51"))
        );
        assert_eq!(
            parse_datetime_flexible("2025-08-08T17:55:23.250000").map(|d| d.and_utc().timestamp()),
            Some(dt("2025-08-08 17:55:23").and_utc().timestamp())
        );
        assert!(parse_datetime_flexible("2026-12-09T18:49:23-08:00").is_some());
        assert_eq!(parse_datetime_flexible("garbage"), None);
    }

    #[test]
    fn sidecar_lookup() {
        let dir = std::env::temp_dir().join(format!("tb_sidecar_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("20250808_175523_audio.json"),
            r#"{"start_datetime": "2025-08-08T17:55:24"}"#,
        )
        .unwrap();
        assert_eq!(
            sidecar_start("20250808_175523_audio", std::slice::from_ref(&dir)),
            Some(dt("2025-08-08 17:55:24"))
        );
        assert_eq!(
            sidecar_start("20250808_175523_audio.wav", std::slice::from_ref(&dir)),
            Some(dt("2025-08-08 17:55:24"))
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}
