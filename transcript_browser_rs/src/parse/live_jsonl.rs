//! Live-mode JSONL (`whisper_timestamped/live.py`): one emission per line with
//! relative `start`/`end` plus ISO `absolute_start`.

use serde::Deserialize;

use super::{LightInfo, ParseResult, append_preview, count_words};
use crate::model::{Segment, Ts, Word, ts_from_naive};
use crate::timeparse::parse_datetime_flexible;

#[derive(Deserialize)]
struct Emission {
    #[serde(default)]
    text: String,
    #[serde(default)]
    start: f64,
    #[serde(default)]
    end: f64,
    #[serde(default)]
    absolute_start: Option<String>,
    #[serde(default)]
    words: Vec<LiveWord>,
}

#[derive(Deserialize)]
struct LiveWord {
    #[serde(default, alias = "word")]
    text: String,
    #[serde(default)]
    start: f64,
    #[serde(default)]
    end: f64,
    #[serde(default, alias = "probability")]
    confidence: Option<f32>,
}

/// True when the first non-empty line looks like a live emission.
pub fn looks_like_live(bytes: &[u8]) -> bool {
    let text = String::from_utf8_lossy(&bytes[..bytes.len().min(64 * 1024)]);
    text.lines()
        .find(|l| !l.trim().is_empty())
        .and_then(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .is_some_and(|v| v.get("absolute_start").is_some() && v.get("text").is_some())
}

pub fn full(bytes: &[u8]) -> (Vec<Segment>, Option<Ts>) {
    let text = String::from_utf8_lossy(bytes);
    let mut segments = Vec::new();
    let mut origin = None;
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let Ok(e) = serde_json::from_str::<Emission>(line) else {
            continue;
        };
        if origin.is_none() {
            origin = e
                .absolute_start
                .as_deref()
                .and_then(parse_datetime_flexible)
                .map(|dt| ts_from_naive(dt) - e.start);
        }
        segments.push(Segment {
            start: e.start,
            end: e.end,
            text: e.text,
            conf: None,
            words: e
                .words
                .into_iter()
                .map(|w| Word {
                    text: w.text,
                    start: w.start,
                    end: w.end,
                    conf: w.confidence,
                    speaker: None,
                })
                .collect(),
            speaker: None,
        });
    }
    (segments, origin)
}

pub fn light(bytes: &[u8]) -> ParseResult<LightInfo> {
    if !looks_like_live(bytes) {
        return Err("not a whisper-timestamped live JSONL".into());
    }
    let (segments, origin) = full(bytes);
    let mut info = LightInfo {
        embedded_start: origin,
        ..Default::default()
    };
    for s in &segments {
        info.duration = info.duration.max(s.end);
        info.n_segments += 1;
        info.n_words += if s.words.is_empty() {
            count_words(&s.text)
        } else {
            s.words.len() as u32
        };
        append_preview(&mut info.preview, &s.text);
    }
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::naive_from_ts;

    #[test]
    fn parses_live_lines() {
        let s = r#"{"text": "hello world", "start": 2.0, "end": 3.0, "absolute_start": "2025-08-08T17:55:25.000000", "absolute_end": "2025-08-08T17:55:26", "words": [{"text": "hello", "start": 2.0, "end": 2.5}, {"text": "world", "start": 2.5, "end": 3.0}]}
{"text": "again", "start": 4.0, "end": 5.0, "absolute_start": "2025-08-08T17:55:27", "words": []}
"#;
        let info = light(s.as_bytes()).unwrap();
        assert_eq!(info.n_segments, 2);
        assert_eq!(info.n_words, 3);
        let origin = naive_from_ts(info.embedded_start.unwrap());
        assert_eq!(origin.to_string(), "2025-08-08 17:55:23");
    }

    #[test]
    fn rejects_other_jsonl() {
        assert!(light(br#"{"foo": 1}"#).is_err());
    }
}
