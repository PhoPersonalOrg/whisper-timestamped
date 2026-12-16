//! `<base>.words.json` written by whisper-timestamped (`transcribe_timestamped`
//! result dict, optionally with an embedded `transcription_params` object).

use serde::Deserialize;
use serde::de::IgnoredAny;

use super::{LightInfo, ParseResult, append_preview, count_words};
use crate::model::{Segment, Word};

#[derive(Deserialize)]
struct LightDoc {
    #[serde(default)]
    segments: Vec<LightSeg>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    transcription_params: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct LightSeg {
    #[serde(default)]
    end: f64,
    #[serde(default)]
    text: String,
    #[serde(default)]
    confidence: Option<f32>,
    #[serde(default)]
    words: Vec<IgnoredAny>,
}

#[derive(Deserialize)]
struct FullDoc {
    #[serde(default)]
    segments: Vec<FullSeg>,
}

#[derive(Deserialize)]
struct FullSeg {
    #[serde(default)]
    start: f64,
    #[serde(default)]
    end: f64,
    #[serde(default)]
    text: String,
    #[serde(default)]
    confidence: Option<f32>,
    #[serde(default)]
    speaker: Option<String>,
    #[serde(default)]
    words: Vec<FullWord>,
}

#[derive(Deserialize)]
struct FullWord {
    #[serde(default, alias = "word")]
    text: String,
    #[serde(default)]
    start: f64,
    #[serde(default)]
    end: f64,
    #[serde(default, alias = "probability")]
    confidence: Option<f32>,
    #[serde(default)]
    speaker: Option<String>,
}

pub fn params_backend_model(v: &serde_json::Value) -> (Option<String>, Option<String>) {
    let get = |k: &str| v.get(k).and_then(|x| x.as_str()).map(str::to_string);
    (get("backend"), get("model_name").or_else(|| get("model")))
}

pub fn light(bytes: &[u8]) -> ParseResult<LightInfo> {
    let doc: LightDoc = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    let mut info = LightInfo {
        language: doc.language,
        ..Default::default()
    };
    if let Some(p) = &doc.transcription_params {
        (info.backend, info.model) = params_backend_model(p);
    }
    let mut conf_sum = 0.0f64;
    let mut conf_n = 0u32;
    for seg in &doc.segments {
        info.duration = info.duration.max(seg.end);
        info.n_segments += 1;
        info.n_words += if seg.words.is_empty() {
            count_words(&seg.text)
        } else {
            seg.words.len() as u32
        };
        if let Some(c) = seg.confidence {
            conf_sum += f64::from(c);
            conf_n += 1;
        }
        append_preview(&mut info.preview, &seg.text);
    }
    if conf_n > 0 {
        info.mean_conf = Some((conf_sum / f64::from(conf_n)) as f32);
    }
    Ok(info)
}

pub fn full(bytes: &[u8]) -> ParseResult<Vec<Segment>> {
    let doc: FullDoc = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    Ok(doc
        .segments
        .into_iter()
        .map(|s| {
            let words: Vec<Word> = s
                .words
                .into_iter()
                .map(|w| Word {
                    text: w.text,
                    start: w.start,
                    end: w.end,
                    conf: w.confidence,
                    speaker: w.speaker,
                })
                .collect();
            let speaker = s.speaker.or_else(|| {
                let mut iter = words.iter().filter_map(|w| w.speaker.as_ref());
                let first = iter.next()?.clone();
                if iter.all(|sp| sp == &first) {
                    Some(first)
                } else {
                    None
                }
            });
            Segment {
                start: s.start,
                end: s.end,
                text: s.text,
                conf: s.confidence,
                words,
                speaker,
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"{
      "text": " Synchronize? One second.",
      "segments": [
        {"id": 0, "seek": 0, "start": 0.0, "end": 4.52, "text": " Synchronize?",
         "tokens": [1, 2], "confidence": 0.5,
         "words": [{"text": "Synchronize?", "start": 0.0, "end": 4.52, "confidence": 0.5}]},
        {"id": 1, "start": 5.18, "end": 9.26, "text": " One second.", "confidence": 1.0,
         "words": [{"text": "One", "start": 5.18, "end": 5.5, "confidence": 1.0},
                   {"text": "second.", "start": 5.5, "end": 9.26, "confidence": 1.0}]}
      ],
      "language": "en",
      "transcription_params": {"backend": "cohere", "model_name": "cohere-transcribe-2"}
    }"#;

    #[test]
    fn light_pass() {
        let info = light(SAMPLE.as_bytes()).unwrap();
        assert_eq!(info.n_segments, 2);
        assert_eq!(info.n_words, 3);
        assert!((info.duration - 9.26).abs() < 1e-9);
        assert_eq!(info.preview, "Synchronize? One second.");
        assert_eq!(info.language.as_deref(), Some("en"));
        assert_eq!(info.backend.as_deref(), Some("cohere"));
        assert_eq!(info.model.as_deref(), Some("cohere-transcribe-2"));
        assert!((info.mean_conf.unwrap() - 0.75).abs() < 1e-6);
    }

    #[test]
    fn full_pass() {
        let segs = full(SAMPLE.as_bytes()).unwrap();
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[1].words.len(), 2);
        assert_eq!(segs[1].words[1].text, "second.");
        assert_eq!(segs[0].words[0].conf, Some(0.5));
    }

    #[test]
    fn real_fixture_if_present() {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../transcriptions/Debut_2025-07-16T151243.mp4.words.json");
        if let Ok(bytes) = std::fs::read(&p) {
            let info = light(&bytes).unwrap();
            assert!(info.n_segments > 0);
            assert!(info.preview.starts_with("Synchronize?"));
            assert!(!full(&bytes).unwrap().is_empty());
        }
    }
}
