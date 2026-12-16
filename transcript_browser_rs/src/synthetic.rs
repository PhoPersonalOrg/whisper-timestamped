//! Synthetic `*.words.json` corpus for performance checks (`--gen-synthetic`).

use std::io::Write;
use std::path::Path;

use chrono::{Duration, NaiveDate};
use rayon::prelude::*;

const VOCAB: &[&str] = &[
    "okay",
    "so",
    "the",
    "signal",
    "looks",
    "clean",
    "today",
    "let's",
    "sync",
    "again",
    "I",
    "think",
    "we",
    "should",
    "record",
    "another",
    "session",
    "after",
    "lunch",
    "right",
    "yeah",
    "that's",
    "interesting",
    "electrode",
    "impedance",
    "is",
    "fine",
    "now",
    "one",
    "second",
    "starting",
];

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.next() % (hi - lo).max(1)
    }
}

pub fn generate(dir: &Path, count: usize) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let origin = NaiveDate::from_ymd_opt(2024, 1, 1)
        .unwrap()
        .and_hms_opt(0, 0, 0)
        .unwrap();
    let span_s = 2 * 365 * 86_400u64;
    (0..count).into_par_iter().try_for_each(|i| {
        let mut rng = Lcg(i as u64 * 7919 + 17);
        let start = origin + Duration::seconds(rng.range(0, span_s) as i64);
        let name = format!("{}_audio", start.format("%Y%m%d_%H%M%S"));
        let duration = rng.range(20, 3 * 3600) as f64;
        let n_segments = rng.range(5, 60);
        let mut t = 0.0f64;
        let step = duration / n_segments as f64;
        let mut segs = Vec::with_capacity(n_segments as usize);
        for id in 0..n_segments {
            let n_words = rng.range(3, 14);
            let mut words = Vec::with_capacity(n_words as usize);
            let mut wt = t;
            let mut text = String::new();
            for _ in 0..n_words {
                let w = VOCAB[rng.range(0, VOCAB.len() as u64) as usize];
                let d = rng.range(15, 60) as f64 / 100.0;
                words.push(serde_json::json!({"text": w, "start": wt, "end": wt + d, "confidence": rng.range(30, 100) as f64 / 100.0}));
                text.push(' ');
                text.push_str(w);
                wt += d + 0.05;
            }
            segs.push(serde_json::json!({
                "id": id, "start": t, "end": wt, "text": text,
                "confidence": rng.range(40, 100) as f64 / 100.0, "words": words
            }));
            t += step;
        }
        let doc = serde_json::json!({"text": "", "segments": segs, "language": "en"});
        let mut f = std::fs::File::create(dir.join(format!("{name}.words.json"))).map_err(|e| e.to_string())?;
        f.write_all(doc.to_string().as_bytes()).map_err(|e| e.to_string())
    })
}
