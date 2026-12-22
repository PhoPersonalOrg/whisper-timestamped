//! Human-friendly time formatting helpers.

use chrono::Timelike;

use crate::model::{Ts, naive_from_ts};

pub fn duration(secs: f64) -> String {
    let s = secs.max(0.0).round() as u64;
    let (h, m, s) = (s / 3600, (s % 3600) / 60, s % 60);
    if h > 0 {
        format!("{h}h {m:02}m")
    } else if m > 0 {
        format!("{m}m {s:02}s")
    } else {
        format!("{s}s")
    }
}

pub fn offset(secs: f64) -> String {
    let s = secs.max(0.0).floor() as u64;
    let (h, m, s) = (s / 3600, (s % 3600) / 60, s % 60);
    if h > 0 {
        format!("+{h}:{m:02}:{s:02}")
    } else {
        format!("+{m:02}:{s:02}")
    }
}

pub fn fmt(ts: Ts, pattern: &str) -> String {
    naive_from_ts(ts).format(pattern).to_string()
}

pub fn datetime(ts: Ts) -> String {
    format!("{} {}", fmt(ts, "%Y-%m-%d"), hms(ts))
}

pub fn hm(ts: Ts) -> String {
    let dt = naive_from_ts(ts);
    let (is_pm, h) = dt.hour12();
    let suffix = if is_pm { 'p' } else { 'a' };
    format!("{h}:{:02}{suffix}", dt.minute())
}

pub fn hms(ts: Ts) -> String {
    let dt = naive_from_ts(ts);
    let (is_pm, h) = dt.hour12();
    let suffix = if is_pm { 'p' } else { 'a' };
    format!("{h}:{:02}:{:02}{suffix}", dt.minute(), dt.second())
}

pub fn long_date(ts: Ts) -> String {
    fmt(ts, "%a, %b %-d %Y")
}

pub fn human_bytes(n: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KB", "MB", "GB"];
    let mut v = n as f64;
    let mut u = 0;
    while v >= 1024.0 && u < UNITS.len() - 1 {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 {
        format!("{n} B")
    } else {
        format!("{v:.1} {}", UNITS[u])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations() {
        assert_eq!(duration(5.4), "5s");
        assert_eq!(duration(65.0), "1m 05s");
        assert_eq!(duration(3725.0), "1h 02m");
        assert_eq!(offset(3725.0), "+1:02:05");
        assert_eq!(offset(65.0), "+01:05");
        assert_eq!(human_bytes(2048), "2.0 KB");
    }

    #[test]
    fn clock_12h() {
        use chrono::NaiveDate;
        use crate::model::ts_from_naive;

        let ts = |h, m, s| {
            ts_from_naive(NaiveDate::from_ymd_opt(2026, 12, 16).unwrap().and_hms_opt(h, m, s).unwrap())
        };
        assert_eq!(hm(ts(0, 0, 0)), "12:00a");
        assert_eq!(hm(ts(6, 30, 5)), "6:30a");
        assert_eq!(hm(ts(12, 0, 0)), "12:00p");
        assert_eq!(hm(ts(22, 14, 59)), "10:14p");
        assert_eq!(hms(ts(0, 5, 9)), "12:05:09a");
        assert_eq!(hms(ts(13, 0, 0)), "1:00:00p");
        assert_eq!(datetime(ts(22, 14, 5)), "2026-12-16 10:14:05p");
    }
}
