//! Background scan pipeline: enumerate roots -> resolve times -> light-parse
//! (or reuse the index cache) -> stream batches of records to the UI.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use chrono::NaiveDateTime;
use crossbeam_channel::Sender;
use rayon::prelude::*;

use crate::discovery::{self, FileGroup, ScanRoot};
use crate::index_cache::{CacheEntry, IndexCache};
use crate::model::{ArtifactKind, RecordSummary, TimeSource, ts_from_naive};
use crate::parse::{self, words_json::params_backend_model};
use crate::timeparse;

#[derive(Clone, Debug)]
pub struct ScanRequest {
    pub roots: Vec<ScanRoot>,
    pub include_archived: bool,
    pub use_cache: bool,
    pub cache_path: Option<PathBuf>,
    pub generation: u64,
}

#[derive(Clone, Debug, Default)]
pub struct ScanStats {
    pub groups: usize,
    pub records: usize,
    pub from_cache: usize,
    pub parsed: usize,
    pub failed: usize,
    pub enumerate_time: Duration,
    pub total_time: Duration,
}

pub enum ScanMsg {
    Progress {
        generation: u64,
        phase: &'static str,
        done: usize,
        total: usize,
    },
    Records {
        generation: u64,
        records: Vec<RecordSummary>,
    },
    Warning {
        generation: u64,
        message: String,
    },
    Done {
        generation: u64,
        stats: ScanStats,
    },
}

const BATCH: usize = 96;

pub fn spawn_scan(
    req: ScanRequest,
    tx: Sender<ScanMsg>,
    cancel: Arc<AtomicBool>,
    wake: Arc<dyn Fn() + Send + Sync>,
) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("transcript-scan".into())
        .spawn(move || {
            let generation = req.generation;
            let emit = |m: ScanMsg| {
                let _ = tx.send(m);
                wake();
            };
            let stats = run_scan(&req, &cancel, &emit);
            emit(ScanMsg::Done { generation, stats });
        })
        .expect("spawn scan thread")
}

/// Sidecars only exist for PhoLog raw audio and rec_continuous recordings.
fn may_have_sidecar(base: &str) -> bool {
    let lower = base.to_ascii_lowercase();
    lower.starts_with("cam_") || lower.contains("_audio")
}

struct TimeContext<'a> {
    roots: &'a [ScanRoot],
    filelists: &'a HashMap<String, NaiveDateTime>,
}

fn resolve_start(g: &FileGroup, embedded: Option<f64>, ctx: &TimeContext<'_>) -> (f64, TimeSource) {
    if let Some(ts) = embedded {
        return (ts, TimeSource::LiveJsonl);
    }
    if may_have_sidecar(&g.base) {
        let mut dirs = Vec::with_capacity(3);
        if let Some(a) = &ctx.roots[g.root].audio_dir {
            dirs.push(a.clone());
        }
        if let Some(p) = g.dir.parent() {
            dirs.push(p.to_path_buf());
        }
        dirs.push(g.dir.clone());
        if let Some(dt) = timeparse::sidecar_start(&g.base, &dirs) {
            return (ts_from_naive(dt), TimeSource::Sidecar);
        }
    }
    let parent_name = g.dir.file_name().and_then(|s| s.to_str());
    if let Some(dt) = timeparse::start_from_name(&g.base, parent_name) {
        return (ts_from_naive(dt), TimeSource::Filename);
    }
    if let Some(dt) = discovery::filelist_lookup(ctx.filelists, &g.base) {
        return (ts_from_naive(dt), TimeSource::Filelist);
    }
    let mtime = g.artifacts[g.primary].mtime;
    (
        ts_from_naive(timeparse::mtime_to_local_naive(mtime)),
        TimeSource::FileMtime,
    )
}

fn source_label(g: &FileGroup, roots: &[ScanRoot]) -> String {
    let base = &roots[g.root].label;
    if g.archived {
        format!("{base} (archived)")
    } else {
        base.clone()
    }
}

fn build_record(
    g: &FileGroup,
    cache: &IndexCache,
    ctx: &TimeContext<'_>,
) -> (Option<RecordSummary>, bool) {
    let prim = &g.artifacts[g.primary];
    if let Some(cached) = cache.get(&prim.path, prim.size, prim.mtime) {
        let mut rec = cached.clone();
        rec.artifacts = g.artifacts.clone();
        rec.primary = g.primary;
        rec.source = source_label(g, ctx.roots);
        rec.archived = g.archived;
        if rec.time_source == TimeSource::FileMtime {
            (rec.start, rec.time_source) = resolve_start(g, None, ctx);
        }
        return (Some(rec), true);
    }
    let Ok(info) = parse::read_light(&prim.path, prim.kind) else {
        return (None, false);
    };
    let (start, time_source) = resolve_start(g, info.embedded_start, ctx);
    let (mut backend, mut model) = (info.backend, info.model);
    if backend.is_none()
        && model.is_none()
        && let Some(p) = g
            .artifacts
            .iter()
            .find(|a| a.kind == ArtifactKind::ParamsJson)
        && let Some(v) = std::fs::read(&p.path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
    {
        (backend, model) = params_backend_model(&v);
    }
    let rec = RecordSummary {
        base: g.base.clone(),
        source: source_label(g, ctx.roots),
        dir: g.dir.clone(),
        artifacts: g.artifacts.clone(),
        primary: g.primary,
        start,
        time_source,
        duration: info.duration,
        n_segments: info.n_segments,
        n_words: info.n_words,
        mean_conf: info.mean_conf,
        preview: info.preview,
        language: info.language,
        backend,
        model,
        archived: g.archived,
    };
    (Some(rec), false)
}

pub fn run_scan(
    req: &ScanRequest,
    cancel: &AtomicBool,
    emit: &(dyn Fn(ScanMsg) + Sync),
) -> ScanStats {
    let t0 = Instant::now();
    let generation = req.generation;
    let mut stats = ScanStats::default();
    emit(ScanMsg::Progress {
        generation,
        phase: "enumerating",
        done: 0,
        total: req.roots.len(),
    });

    let (groups, filelists): (Vec<FileGroup>, HashMap<String, NaiveDateTime>) = rayon::join(
        || {
            req.roots
                .par_iter()
                .enumerate()
                .flat_map_iter(|(i, r)| {
                    if !r.path.is_dir() {
                        emit(ScanMsg::Warning {
                            generation,
                            message: format!("Folder not found: {}", r.path.display()),
                        });
                    }
                    discovery::enumerate(i, &r.path, req.include_archived, cancel)
                })
                .collect()
        },
        || {
            let csvs: Vec<PathBuf> = req
                .roots
                .iter()
                .flat_map(discovery::find_filelist_csvs)
                .collect();
            discovery::load_filelist_times(&csvs)
        },
    );
    stats.groups = groups.len();
    stats.enumerate_time = t0.elapsed();
    if cancel.load(Ordering::Relaxed) {
        return stats;
    }

    let cache = match (&req.cache_path, req.use_cache) {
        (Some(p), true) => IndexCache::load(p),
        _ => IndexCache::default(),
    };
    let ctx = TimeContext {
        roots: &req.roots,
        filelists: &filelists,
    };
    let done = AtomicUsize::new(0);
    let hits = AtomicUsize::new(0);
    let total = groups.len();
    emit(ScanMsg::Progress {
        generation,
        phase: "indexing",
        done: 0,
        total,
    });

    let all: Vec<RecordSummary> = groups
        .par_chunks(BATCH)
        .flat_map_iter(|chunk| {
            if cancel.load(Ordering::Relaxed) {
                return Vec::new();
            }
            let mut batch = Vec::with_capacity(chunk.len());
            for g in chunk {
                let (rec, hit) = build_record(g, &cache, &ctx);
                if hit {
                    hits.fetch_add(1, Ordering::Relaxed);
                }
                if let Some(r) = rec {
                    batch.push(r);
                }
            }
            let n = done.fetch_add(chunk.len(), Ordering::Relaxed) + chunk.len();
            emit(ScanMsg::Records {
                generation,
                records: batch.clone(),
            });
            emit(ScanMsg::Progress {
                generation,
                phase: "indexing",
                done: n,
                total,
            });
            batch
        })
        .collect();

    stats.records = all.len();
    stats.from_cache = hits.load(Ordering::Relaxed);
    stats.parsed = stats.records - stats.from_cache.min(stats.records);
    stats.failed = total - stats.records;

    if let Some(p) = &req.cache_path
        && !cancel.load(Ordering::Relaxed)
        && (stats.parsed > 0 || !p.exists())
    {
        let mut entries = cache.into_entries();
        entries.extend(all.into_iter().map(|r| {
            let a = r.primary_artifact();
            (
                a.path.clone(),
                CacheEntry {
                    size: a.size,
                    mtime: a.mtime,
                    summary: r,
                },
            )
        }));
        if let Err(e) = IndexCache::save(entries, p) {
            emit(ScanMsg::Warning {
                generation,
                message: format!("Index cache not saved: {e}"),
            });
        }
    }
    stats.total_time = t0.elapsed();
    stats
}
