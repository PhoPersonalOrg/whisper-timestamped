//! Human-friendly time formatting helpers.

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
    fmt(ts, "%Y-%m-%d %H:%M:%S")
}

pub fn hms(ts: Ts) -> String {
    fmt(ts, "%H:%M:%S")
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
}
