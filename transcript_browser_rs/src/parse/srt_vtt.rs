//! Minimal SRT / WebVTT cue parser (fallback when no `.words.json` exists).

use crate::model::Segment;

/// Parse `HH:MM:SS,mmm`, `HH:MM:SS.mmm` or `MM:SS.mmm` into seconds.
fn parse_timestamp(s: &str) -> Option<f64> {
    let s = s.trim();
    let (hms, frac) = match s.rfind([',', '.']) {
        Some(i) => (&s[..i], &s[i + 1..]),
        None => (s, ""),
    };
    let mut secs = 0.0f64;
    for part in hms.split(':') {
        secs = secs * 60.0 + part.trim().parse::<f64>().ok()?;
    }
    if !frac.is_empty() {
        let digits: String = frac.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() {
            secs += digits.parse::<f64>().ok()? / 10f64.powi(digits.len() as i32);
        }
    }
    Some(secs)
}

fn strip_tags(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut in_tag = false;
    for c in line.chars() {
        match c {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    out
}

pub fn parse(content: &str) -> Vec<Segment> {
    let mut segments = Vec::new();
    let mut lines = content.lines().peekable();
    while let Some(line) = lines.next() {
        let Some((a, b)) = line.split_once("-->") else {
            continue;
        };
        let b = b.split_whitespace().next().unwrap_or("");
        let (Some(start), Some(end)) = (parse_timestamp(a), parse_timestamp(b)) else {
            continue;
        };
        let mut text = String::new();
        while let Some(next) = lines.peek() {
            if next.trim().is_empty() || next.contains("-->") {
                break;
            }
            if !text.is_empty() {
                text.push(' ');
            }
            text.push_str(strip_tags(next).trim());
            lines.next();
        }
        segments.push(Segment {
            start,
            end,
            text,
            ..Default::default()
        });
    }
    segments
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srt() {
        let s = "1\n00:00:00,000 --> 00:00:04,520\nSynchronize?\n\n2\n00:00:05,180 --> 00:00:09,260\nOne\nsecond.\n";
        let segs = parse(s);
        assert_eq!(segs.len(), 2);
        assert!((segs[0].end - 4.52).abs() < 1e-9);
        assert_eq!(segs[1].text, "One second.");
    }

    #[test]
    fn vtt_with_tags_and_short_times() {
        let s = "WEBVTT\n\n00:05.180 --> 00:09.260 align:start\n<u>One</u> second.\n";
        let segs = parse(s);
        assert_eq!(segs.len(), 1);
        assert!((segs[0].start - 5.18).abs() < 1e-9);
        assert_eq!(segs[0].text, "One second.");
    }

    #[test]
    fn hours() {
        assert_eq!(parse_timestamp("01:02:03,500"), Some(3723.5));
    }
}
