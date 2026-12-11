//! Core data types shared by the scanner, the cache and the views.
//!
//! Wall-clock times are stored as [`Ts`]: seconds since 1970-01-01 of the
//! *local naive* time (the recorder's wall clock). This keeps calendar math
//! trivial (a day is always 86 400 s) and matches how whisper-timestamped
//! recordings encode their start times (naive local datetimes).

use std::path::PathBuf;

use chrono::{DateTime, NaiveDateTime};
use serde::{Deserialize, Serialize};

pub type Ts = f64;

pub fn ts_from_naive(dt: NaiveDateTime) -> Ts {
    let utc = dt.and_utc();
    utc.timestamp() as f64 + f64::from(utc.timestamp_subsec_millis()) / 1000.0
}

pub fn naive_from_ts(ts: Ts) -> NaiveDateTime {
    let secs = ts.floor();
    let nanos = ((ts - secs) * 1e9).round().clamp(0.0, 999_999_999.0) as u32;
    DateTime::from_timestamp(secs as i64, nanos)
        .unwrap_or_default()
        .naive_utc()
}

pub fn now_ts() -> Ts {
    ts_from_naive(chrono::Local::now().naive_local())
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug, Hash, PartialOrd, Ord)]
pub enum TimeSource {
    Sidecar,
    LiveJsonl,
    Filename,
    Filelist,
    FileMtime,
}

impl TimeSource {
    pub fn label(self) -> &'static str {
        match self {
            TimeSource::Sidecar => "sidecar",
            TimeSource::LiveJsonl => "live",
            TimeSource::Filename => "filename",
            TimeSource::Filelist => "filelist",
            TimeSource::FileMtime => "mtime (est.)",
        }
    }

    pub fn is_estimated(self) -> bool {
        matches!(self, TimeSource::FileMtime)
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug, Hash, PartialOrd, Ord)]
pub enum ArtifactKind {
    WordsJson,
    LiveJsonl,
    Srt,
    Vtt,
    WordsSrt,
    WordsVtt,
    Txt,
    ParamsJson,
    Csv,
    Tsv,
    WordsCsv,
    WordsTsv,
}

impl ArtifactKind {
    /// Suffixes ordered so that compound suffixes win over simple ones.
    pub const SUFFIXES: &'static [(&'static str, ArtifactKind)] = &[
        (".words.json", ArtifactKind::WordsJson),
        (".params.json", ArtifactKind::ParamsJson),
        (".words.srt", ArtifactKind::WordsSrt),
        (".words.vtt", ArtifactKind::WordsVtt),
        (".words.csv", ArtifactKind::WordsCsv),
        (".words.tsv", ArtifactKind::WordsTsv),
        (".srt", ArtifactKind::Srt),
        (".vtt", ArtifactKind::Vtt),
        (".csv", ArtifactKind::Csv),
        (".tsv", ArtifactKind::Tsv),
        (".txt", ArtifactKind::Txt),
        (".jsonl", ArtifactKind::LiveJsonl),
    ];

    /// Split `file_name` into (`base`, kind) when it is a transcript artifact.
    pub fn classify(file_name: &str) -> Option<(&str, ArtifactKind)> {
        let lower = file_name.to_ascii_lowercase();
        for (suffix, kind) in Self::SUFFIXES {
            if lower.ends_with(suffix) && lower.len() > suffix.len() {
                return Some((&file_name[..file_name.len() - suffix.len()], *kind));
            }
        }
        None
    }

    pub fn suffix(self) -> &'static str {
        Self::SUFFIXES
            .iter()
            .find(|(_, k)| *k == self)
            .map(|(s, _)| *s)
            .unwrap_or("")
    }

    /// Lower is better as the source of timed segments.
    pub fn timed_priority(self) -> Option<u8> {
        match self {
            ArtifactKind::WordsJson => Some(0),
            ArtifactKind::LiveJsonl => Some(1),
            ArtifactKind::Srt => Some(2),
            ArtifactKind::Vtt => Some(3),
            ArtifactKind::WordsSrt => Some(4),
            ArtifactKind::WordsVtt => Some(5),
            ArtifactKind::Txt => Some(9),
            _ => None,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Artifact {
    pub kind: ArtifactKind,
    pub path: PathBuf,
    pub size: u64,
    pub mtime: i64,
}

/// Cheap, always-resident description of one transcript (one recording).
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct RecordSummary {
    /// Recording base name (artifact file name minus artifact suffix).
    pub base: String,
    pub source: String,
    pub dir: PathBuf,
    pub artifacts: Vec<Artifact>,
    /// Index into `artifacts` of the file segments are loaded from.
    pub primary: usize,
    pub start: Ts,
    pub time_source: TimeSource,
    pub duration: f64,
    pub n_segments: u32,
    pub n_words: u32,
    pub mean_conf: Option<f32>,
    pub preview: String,
    pub language: Option<String>,
    pub backend: Option<String>,
    pub model: Option<String>,
    pub archived: bool,
}

impl RecordSummary {
    pub fn end(&self) -> Ts {
        self.start + self.duration.max(0.0)
    }

    pub fn primary_artifact(&self) -> &Artifact {
        &self.artifacts[self.primary]
    }

    pub fn artifact(&self, kind: ArtifactKind) -> Option<&Artifact> {
        self.artifacts.iter().find(|a| a.kind == kind)
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub conf: Option<f32>,
}

#[derive(Clone, Debug, Default)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub conf: Option<f32>,
    pub words: Vec<Word>,
}

/// A conversation bubble: a segment, or a pause/sentence-delimited slice of a
/// long segment (Cohere-style outputs put a whole recording in one segment).
#[derive(Clone, Debug)]
pub struct Utterance {
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub conf: Option<f32>,
    pub words: std::ops::Range<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct Transcript {
    pub words: Vec<Word>,
    pub utterances: Vec<Utterance>,
}

const MAX_UNSPLIT_SEGMENT_S: f64 = 12.0;
const MAX_UNSPLIT_SEGMENT_WORDS: usize = 45;
const PAUSE_SPLIT_S: f64 = 0.8;
const SENTENCE_MIN_S: f64 = 4.0;
const CLAUSE_MIN_S: f64 = 18.0;
const HARD_MAX_S: f64 = 30.0;

impl Transcript {
    pub fn from_segments(segments: Vec<Segment>) -> Self {
        let mut out = Transcript::default();
        for seg in segments {
            let long = seg.end - seg.start > MAX_UNSPLIT_SEGMENT_S
                || seg.words.len() > MAX_UNSPLIT_SEGMENT_WORDS;
            if seg.words.is_empty() || !long {
                let w0 = out.words.len();
                out.words.extend(seg.words);
                let text = seg.text.trim().to_string();
                if text.is_empty() && w0 == out.words.len() {
                    continue;
                }
                out.utterances.push(Utterance {
                    start: seg.start,
                    end: seg.end,
                    text,
                    conf: seg.conf,
                    words: w0..out.words.len(),
                });
                continue;
            }
            let fallback_conf = seg.conf;
            let mut cur_start = out.words.len();
            for w in seg.words {
                let idx = out.words.len();
                if idx > cur_start {
                    let prev = &out.words[idx - 1];
                    let first = &out.words[cur_start];
                    let dur = prev.end - first.start;
                    let gap = w.start - prev.end;
                    let ends_sentence = prev.text.ends_with(['.', '?', '!']);
                    let ends_clause = prev.text.ends_with([',', ';', ':']);
                    if gap >= PAUSE_SPLIT_S
                        || (ends_sentence && dur >= SENTENCE_MIN_S)
                        || (ends_clause && dur >= CLAUSE_MIN_S)
                        || dur >= HARD_MAX_S
                    {
                        out.push_word_utterance(cur_start..idx, fallback_conf);
                        cur_start = idx;
                    }
                }
                out.words.push(w);
            }
            if out.words.len() > cur_start {
                out.push_word_utterance(cur_start..out.words.len(), fallback_conf);
            }
        }
        out
    }

    fn push_word_utterance(&mut self, range: std::ops::Range<usize>, fallback: Option<f32>) {
        let ws = &self.words[range.clone()];
        let mut text = String::with_capacity(ws.iter().map(|w| w.text.len() + 1).sum());
        let mut conf_sum = 0.0f32;
        let mut conf_n = 0u32;
        for w in ws {
            if !text.is_empty() {
                text.push(' ');
            }
            text.push_str(w.text.trim());
            if let Some(c) = w.conf {
                conf_sum += c;
                conf_n += 1;
            }
        }
        self.utterances.push(Utterance {
            start: ws.first().map(|w| w.start).unwrap_or(0.0),
            end: ws.last().map(|w| w.end).unwrap_or(0.0),
            text,
            conf: if conf_n > 0 {
                Some(conf_sum / conf_n as f32)
            } else {
                fallback
            },
            words: range,
        });
    }

    /// Index of the utterance active at (or nearest before) offset `t`.
    pub fn utterance_at(&self, t: f64) -> Option<usize> {
        if self.utterances.is_empty() {
            return None;
        }
        let i = self.utterances.partition_point(|u| u.start <= t);
        Some(i.saturating_sub(1))
    }

    pub fn full_text(&self) -> String {
        let mut s = String::new();
        for u in &self.utterances {
            if !s.is_empty() {
                s.push('\n');
            }
            s.push_str(&u.text);
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(text: &str, start: f64, end: f64) -> Word {
        Word {
            text: text.into(),
            start,
            end,
            conf: None,
        }
    }

    #[test]
    fn classify_suffixes() {
        assert_eq!(
            ArtifactKind::classify("Debut_2025-07-16T151243.mp4.words.json"),
            Some(("Debut_2025-07-16T151243.mp4", ArtifactKind::WordsJson))
        );
        assert_eq!(
            ArtifactKind::classify("20251008 215534-D8985FBB.words.srt"),
            Some(("20251008 215534-D8985FBB", ArtifactKind::WordsSrt))
        );
        assert_eq!(
            ArtifactKind::classify("a.SRT").map(|x| x.1),
            Some(ArtifactKind::Srt)
        );
        assert_eq!(ArtifactKind::classify(".srt"), None);
        assert_eq!(ArtifactKind::classify("foo.mp4"), None);
    }

    #[test]
    fn long_segment_splits_on_pauses_and_sentences() {
        let words = vec![
            w("Hello", 0.0, 0.5),
            w("there.", 0.5, 1.0),
            w("After", 3.0, 3.5),
            w("a", 3.5, 3.6),
            w("pause", 3.6, 4.0),
        ];
        let seg = Segment {
            start: 0.0,
            end: 100.0,
            text: String::new(),
            conf: None,
            words,
        };
        let t = Transcript::from_segments(vec![seg]);
        assert_eq!(t.utterances.len(), 2);
        assert_eq!(t.utterances[0].text, "Hello there.");
        assert_eq!(t.utterances[1].text, "After a pause");
        assert_eq!(t.utterances[1].words, 2..5);
        assert_eq!(t.utterance_at(3.2), Some(1));
        assert_eq!(t.utterance_at(-1.0), Some(0));
    }

    #[test]
    fn short_segment_kept_whole() {
        let seg = Segment {
            start: 1.0,
            end: 2.0,
            text: " Hi.".into(),
            conf: Some(0.9),
            words: vec![w("Hi.", 1.0, 2.0)],
        };
        let t = Transcript::from_segments(vec![seg]);
        assert_eq!(t.utterances.len(), 1);
        assert_eq!(t.utterances[0].text, "Hi.");
    }

    #[test]
    fn ts_roundtrip() {
        let dt = NaiveDateTime::parse_from_str("2025-07-16 15:12:43", "%Y-%m-%d %H:%M:%S").unwrap();
        assert_eq!(naive_from_ts(ts_from_naive(dt)), dt);
    }
}
