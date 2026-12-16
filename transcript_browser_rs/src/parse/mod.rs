//! Parsers for whisper-timestamped output artifacts.
//!
//! Each parser offers a *light* pass (metadata for the index, no per-word
//! allocation) and a *full* pass (segments + words for the views).

pub mod live_jsonl;
pub mod srt_vtt;
pub mod words_json;

use std::path::Path;

use crate::model::{ArtifactKind, Segment, Ts};

pub const PREVIEW_CHARS: usize = 280;

#[derive(Clone, Debug, Default)]
pub struct LightInfo {
    pub duration: f64,
    pub n_segments: u32,
    pub n_words: u32,
    pub mean_conf: Option<f32>,
    pub preview: String,
    pub language: Option<String>,
    pub backend: Option<String>,
    pub model: Option<String>,
    /// Absolute start embedded in the artifact itself (live JSONL).
    pub embedded_start: Option<Ts>,
}

pub type ParseResult<T> = Result<T, String>;

pub fn read_light(path: &Path, kind: ArtifactKind) -> ParseResult<LightInfo> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    match kind {
        ArtifactKind::WordsJson => words_json::light(&bytes),
        ArtifactKind::LiveJsonl => live_jsonl::light(&bytes),
        ArtifactKind::Srt | ArtifactKind::Vtt | ArtifactKind::WordsSrt | ArtifactKind::WordsVtt => {
            Ok(light_from_segments(&srt_vtt::parse(
                &String::from_utf8_lossy(&bytes),
            )))
        }
        ArtifactKind::Txt => Ok(light_from_text(&String::from_utf8_lossy(&bytes))),
        other => Err(format!("{other:?} is not a timed artifact")),
    }
}

pub fn read_segments(path: &Path, kind: ArtifactKind) -> ParseResult<Vec<Segment>> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    match kind {
        ArtifactKind::WordsJson => words_json::full(&bytes),
        ArtifactKind::LiveJsonl => Ok(live_jsonl::full(&bytes).0),
        ArtifactKind::Srt | ArtifactKind::Vtt | ArtifactKind::WordsSrt | ArtifactKind::WordsVtt => {
            Ok(srt_vtt::parse(&String::from_utf8_lossy(&bytes)))
        }
        ArtifactKind::Txt => {
            let text = String::from_utf8_lossy(&bytes);
            Ok(text
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(|l| Segment {
                    text: l.to_string(),
                    ..Default::default()
                })
                .collect())
        }
        other => Err(format!("{other:?} is not a timed artifact")),
    }
}

pub fn append_preview(preview: &mut String, text: &str) {
    if preview.chars().count() >= PREVIEW_CHARS {
        return;
    }
    let text = text.trim();
    if text.is_empty() {
        return;
    }
    if !preview.is_empty() {
        preview.push(' ');
    }
    let room = PREVIEW_CHARS.saturating_sub(preview.chars().count());
    preview.extend(text.chars().take(room));
}

pub fn count_words(text: &str) -> u32 {
    text.split_whitespace().count() as u32
}

fn light_from_segments(segments: &[Segment]) -> LightInfo {
    let mut info = LightInfo::default();
    for s in segments {
        info.duration = info.duration.max(s.end);
        info.n_segments += 1;
        info.n_words += count_words(&s.text);
        append_preview(&mut info.preview, &s.text);
    }
    info
}

fn light_from_text(text: &str) -> LightInfo {
    let mut info = LightInfo::default();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        info.n_segments += 1;
        info.n_words += count_words(line);
        append_preview(&mut info.preview, line);
    }
    info
}
