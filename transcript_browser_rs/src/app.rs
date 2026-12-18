//! eframe application: shared state, background jobs and panel layout.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender, unbounded};
use egui::{Color32, RichText};
use lru::LruCache;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::archive::{self, ArchiveInfo, ArchiveReader, ExportOptions, RecordKey};
use crate::discovery::{self, ScanRoot};
use crate::index_cache;
use crate::model::{ArtifactKind, RecordSummary, Transcript, Ts};
use crate::parse;
use crate::scan::{self, ScanMsg, ScanRequest, ScanStats};
use crate::store::{Filter, RecordId, SortColumn, Store, source_hue};
use crate::timefmt;
use crate::views::conversation::ConvLayout;

pub struct LaunchOptions {
    pub roots: Vec<ScanRoot>,
    pub config_paths: Vec<PathBuf>,
    pub warnings: Vec<String>,
    pub no_cache: bool,
    pub include_archived: bool,
    /// Select the first transcript whose name contains this text once scanned.
    pub select: Option<String>,
    /// Open this exported archive instead of scanning folders.
    pub db: Option<PathBuf>,
}

pub fn run(opts: LaunchOptions) -> Result<(), String> {
    let icon = eframe::icon_data::from_png_bytes(include_bytes!("../../icon/app_icon_1024.png"))
        .expect("embedded icon/app_icon_1024.png is a valid PNG");
    let native = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Transcript Browser")
            .with_inner_size([1560.0, 940.0])
            .with_min_inner_size([900.0, 500.0])
            .with_icon(Arc::new(icon)),
        ..Default::default()
    };
    eframe::run_native(
        "transcript_browser",
        native,
        Box::new(move |cc| Ok(Box::new(BrowserApp::new(cc, opts)))),
    )
    .map_err(|e| e.to_string())
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum DataMode {
    #[default]
    Tree,
    Table,
}

#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Default, Debug)]
pub enum DataSource {
    #[default]
    Folders,
    Archive(PathBuf),
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(default)]
pub struct Settings {
    pub data_source: DataSource,
    /// Last archive written with "Export archive...".
    pub export_path: Option<PathBuf>,
    pub config_paths: Vec<PathBuf>,
    pub extra_dirs: Vec<PathBuf>,
    pub use_known_defaults: bool,
    pub include_archived: bool,
    pub data_mode: DataMode,
    pub sort: SortColumn,
    pub sort_desc: bool,
    pub timeline_t_top: Option<f64>,
    pub timeline_pps: Option<f64>,
    pub selected_path: Option<PathBuf>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            data_source: DataSource::Folders,
            export_path: None,
            config_paths: Vec::new(),
            extra_dirs: Vec::new(),
            use_known_defaults: true,
            include_archived: false,
            data_mode: DataMode::Tree,
            sort: SortColumn::Start,
            sort_desc: true,
            timeline_t_top: None,
            timeline_pps: None,
            selected_path: None,
        }
    }
}

const SETTINGS_KEY: &str = "transcript_browser_settings";
const DERIVE_INTERVAL: Duration = Duration::from_millis(250);
const TRANSCRIPT_LRU: usize = 48;

struct ScanState {
    generation: u64,
    tx: Sender<ScanMsg>,
    rx: Receiver<ScanMsg>,
    cancel: Arc<AtomicBool>,
    running: bool,
    phase: &'static str,
    done: usize,
    total: usize,
    started: Instant,
    stats: Option<ScanStats>,
    dirty: bool,
    last_derive: Instant,
}

struct LoadMsg {
    generation: u64,
    id: RecordId,
    result: Result<Transcript, String>,
}

/// Lazily parsed full transcripts, bounded by an LRU.
pub struct Loader {
    cache: LruCache<RecordId, Arc<Transcript>>,
    pending: HashSet<RecordId>,
    pub errors: HashMap<RecordId, String>,
    tx: Sender<LoadMsg>,
    rx: Receiver<LoadMsg>,
    generation: u64,
    /// When set, transcripts come from this archive instead of the artifacts.
    archive: Option<ArchiveReader>,
}

impl Loader {
    fn new() -> Self {
        let (tx, rx) = unbounded();
        Loader {
            cache: LruCache::new(NonZeroUsize::new(TRANSCRIPT_LRU).unwrap()),
            pending: HashSet::new(),
            errors: HashMap::new(),
            tx,
            rx,
            generation: 0,
            archive: None,
        }
    }

    fn reset(&mut self) {
        self.generation += 1;
        self.cache.clear();
        self.pending.clear();
        self.errors.clear();
    }

    pub fn get(&mut self, id: RecordId) -> Option<Arc<Transcript>> {
        self.cache.get(&id).cloned()
    }

    pub fn peek(&self, id: RecordId) -> Option<Arc<Transcript>> {
        self.cache.peek(&id).cloned()
    }

    pub fn is_pending(&self, id: RecordId) -> bool {
        self.pending.contains(&id)
    }

    /// Returns the transcript when resident; otherwise starts a background load.
    pub fn get_or_request(
        &mut self,
        id: RecordId,
        rec: &RecordSummary,
        ctx: &egui::Context,
    ) -> Option<Arc<Transcript>> {
        if let Some(t) = self.get(id) {
            return Some(t);
        }
        self.request(id, rec, ctx);
        None
    }

    pub fn request(&mut self, id: RecordId, rec: &RecordSummary, ctx: &egui::Context) {
        if self.cache.contains(&id) || self.pending.contains(&id) || self.errors.contains_key(&id) {
            return;
        }
        self.pending.insert(id);
        let a = rec.primary_artifact();
        let (path, kind) = (a.path.clone(), a.kind);
        let archive = self.archive.clone().map(|r| (r, RecordKey::of(rec)));
        let (tx, generation, ctx) = (self.tx.clone(), self.generation, ctx.clone());
        rayon::spawn(move || {
            let result = match archive {
                Some((reader, key)) => reader.load_transcript(&key),
                None => parse::read_segments(&path, kind).map(Transcript::from_segments),
            };
            let _ = tx.send(LoadMsg {
                generation,
                id,
                result,
            });
            ctx.request_repaint();
        });
    }

    fn poll(&mut self) {
        while let Ok(m) = self.rx.try_recv() {
            if m.generation != self.generation {
                continue;
            }
            self.pending.remove(&m.id);
            match m.result {
                Ok(t) => {
                    self.cache.put(m.id, Arc::new(t));
                }
                Err(e) => {
                    self.errors.insert(m.id, e);
                }
            }
        }
    }
}

pub struct SearchState {
    pub text: String,
    pub full_text: bool,
    applied_text: String,
    applied_full: bool,
    results: Option<HashSet<RecordId>>,
    /// Offset (s) of the first full-text hit per record (archive mode).
    hit_offsets: HashMap<RecordId, f64>,
    running: bool,
    generation: u64,
    tx: Sender<SearchMsg>,
    rx: Receiver<SearchMsg>,
}

struct SearchMsg {
    generation: u64,
    hits: HashSet<RecordId>,
    offsets: HashMap<RecordId, f64>,
}

impl SearchState {
    fn new() -> Self {
        let (tx, rx) = unbounded();
        SearchState {
            text: String::new(),
            full_text: false,
            applied_text: String::new(),
            applied_full: false,
            results: None,
            hit_offsets: HashMap::new(),
            running: false,
            generation: 0,
            tx,
            rx,
        }
    }

    pub fn is_running(&self) -> bool {
        self.running
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SelectOrigin {
    Data,
    Conversation,
    Timeline,
    Restore,
}

#[derive(Default)]
pub struct Selection {
    pub record: Option<RecordId>,
    /// Offset (s) within the record the conversation should scroll to.
    pub conv_target: Option<f64>,
    /// Utterance index highlighted in the conversation.
    pub conv_highlight: Option<usize>,
    pub reveal_in_data: bool,
    /// Wall-clock time the timeline should bring into view.
    pub timeline_reveal: Option<Ts>,
    /// Wall-clock time hovered in the conversation (drawn on the timeline).
    pub hover_ts: Option<Ts>,
}

pub struct TimelineState {
    pub t_top: Ts,
    pub pps: f64,
    pub initialized: bool,
    pub view_height: f32,
}

struct ExportJob {
    path: PathBuf,
    progress: Arc<(std::sync::atomic::AtomicUsize, std::sync::atomic::AtomicUsize)>,
    rx: Receiver<Result<archive::ExportStats, String>>,
}

pub struct BrowserApp {
    pub settings: Settings,
    pub store: Store,
    pub loader: Loader,
    pub search: SearchState,
    pub sel: Selection,
    pub timeline: TimelineState,
    pub conv_layout: Option<ConvLayout>,
    scan: ScanState,
    warnings: Vec<String>,
    show_sources: bool,
    no_cache_once: bool,
    select_on_load: Option<String>,
    archive_info: Option<ArchiveInfo>,
    export_job: Option<ExportJob>,
    export_status: Option<String>,
    /// `--db` is a per-launch override; while it is active the previously
    /// saved data source is what gets persisted.
    saved_source: DataSource,
    launch_source: Option<DataSource>,
}

impl BrowserApp {
    pub fn new(cc: &eframe::CreationContext<'_>, opts: LaunchOptions) -> Self {
        let mut settings: Settings = cc
            .storage
            .and_then(|s| eframe::get_value(s, SETTINGS_KEY))
            .unwrap_or_default();
        let first_run = cc
            .storage
            .and_then(|s| s.get_string(SETTINGS_KEY))
            .is_none();
        if first_run {
            if let Some(home) = directories::UserDirs::new().map(|u| u.home_dir().to_path_buf()) {
                let cfg = home.join("sources.arm.config");
                if cfg.is_file() {
                    settings.config_paths.push(cfg);
                }
            }
            let local = PathBuf::from("transcriptions");
            if local.is_dir()
                && let Ok(abs) = local.canonicalize()
            {
                settings.extra_dirs.push(abs);
            }
        }
        let mut warnings = opts.warnings;
        for c in opts.config_paths {
            if !settings.config_paths.contains(&c) {
                settings.config_paths.push(c);
            }
        }
        for mut r in opts.roots {
            if !r.path.is_dir() {
                warnings.push(format!(
                    "Folder not found (not saved): {}",
                    r.path.display()
                ));
                continue;
            }
            if let Ok(abs) = std::path::absolute(&r.path) {
                r.path = abs;
            }
            if !settings.extra_dirs.contains(&r.path) {
                let from_config = settings
                    .config_paths
                    .iter()
                    .filter_map(|c| discovery::roots_from_arm_config(c).ok())
                    .flatten()
                    .any(|cr| cr.path == r.path);
                let known = discovery::known_format_default_roots()
                    .iter()
                    .any(|k| k.path == r.path);
                if !from_config && !known {
                    settings.extra_dirs.push(r.path);
                }
            }
        }
        if opts.include_archived {
            settings.include_archived = true;
        }
        let saved_source = settings.data_source.clone();
        let launch_source = opts
            .db
            .map(|db| DataSource::Archive(std::path::absolute(&db).unwrap_or(db)));
        if let Some(s) = &launch_source {
            settings.data_source = s.clone();
        }

        cc.egui_ctx.all_styles_mut(|s| {
            s.interaction.selectable_labels = false;
        });

        let (tx, rx) = unbounded();
        let timeline = TimelineState {
            t_top: settings.timeline_t_top.unwrap_or(0.0),
            pps: settings.timeline_pps.unwrap_or(0.01),
            initialized: settings.timeline_t_top.is_some() && settings.timeline_pps.is_some(),
            view_height: 800.0,
        };
        let mut app = BrowserApp {
            settings,
            store: Store::default(),
            loader: Loader::new(),
            search: SearchState::new(),
            sel: Selection::default(),
            timeline,
            conv_layout: None,
            scan: ScanState {
                generation: 0,
                tx,
                rx,
                cancel: Arc::new(AtomicBool::new(false)),
                running: false,
                phase: "",
                done: 0,
                total: 0,
                started: Instant::now(),
                stats: None,
                dirty: false,
                last_derive: Instant::now(),
            },
            warnings,
            show_sources: false,
            no_cache_once: opts.no_cache,
            select_on_load: opts.select.map(|s| s.to_lowercase()),
            archive_info: None,
            export_job: None,
            export_status: None,
            saved_source,
            launch_source,
        };
        app.start_scan(&cc.egui_ctx);
        app
    }

    pub fn roots(&self) -> (Vec<ScanRoot>, Vec<String>) {
        let mut roots = Vec::new();
        let mut warnings = Vec::new();
        for c in &self.settings.config_paths {
            match discovery::roots_from_arm_config(c) {
                Ok(r) => roots.extend(r),
                Err(e) => warnings.push(e),
            }
        }
        roots.extend(
            self.settings
                .extra_dirs
                .iter()
                .cloned()
                .map(ScanRoot::from_dir),
        );
        if self.settings.use_known_defaults {
            roots.extend(discovery::known_format_default_roots());
        }
        let mut seen = HashSet::new();
        roots.retain(|r| seen.insert(r.path.to_string_lossy().to_lowercase().replace('\\', "/")));
        (roots, warnings)
    }

    pub fn start_scan(&mut self, ctx: &egui::Context) {
        self.scan.cancel.store(true, Ordering::Relaxed);
        if let Some(id) = self.sel.record {
            self.settings.selected_path = Some(self.store.get(id).primary_artifact().path.clone());
        }
        self.scan.generation += 1;
        self.scan.cancel = Arc::new(AtomicBool::new(false));
        self.scan.running = true;
        self.scan.phase = "starting";
        self.scan.done = 0;
        self.scan.total = 0;
        self.scan.started = Instant::now();
        self.scan.dirty = true;
        self.store.clear();
        self.loader.reset();
        self.sel = Selection::default();
        self.conv_layout = None;
        self.search.results = None;
        self.search.hit_offsets.clear();
        self.search.applied_full = false;
        self.archive_info = None;

        if let DataSource::Archive(path) = self.settings.data_source.clone() {
            self.start_archive_load(path, ctx);
            return;
        }
        self.loader.archive = None;

        let (roots, warnings) = self.roots();
        self.warnings.retain(|w| !w.starts_with("Folder not found"));
        self.warnings.extend(warnings);
        let req = ScanRequest {
            roots,
            include_archived: self.settings.include_archived,
            use_cache: !std::mem::take(&mut self.no_cache_once),
            cache_path: index_cache::default_cache_path(),
            generation: self.scan.generation,
        };
        let wake_ctx = ctx.clone();
        scan::spawn_scan(
            req,
            self.scan.tx.clone(),
            self.scan.cancel.clone(),
            Arc::new(move || wake_ctx.request_repaint()),
        );
    }

    fn start_archive_load(&mut self, path: PathBuf, ctx: &egui::Context) {
        let reader = ArchiveReader::new(path);
        self.loader.archive = Some(reader.clone());
        self.warnings.retain(|w| !w.starts_with("Archive:"));
        match reader.info() {
            Ok(info) => self.archive_info = Some(info),
            Err(e) => self.warnings.push(format!("Archive: {e}")),
        }
        self.scan.phase = "loading archive";
        let (tx, generation, wake) = (self.scan.tx.clone(), self.scan.generation, ctx.clone());
        std::thread::Builder::new()
            .name("archive-load".into())
            .spawn(move || {
                let t0 = Instant::now();
                let mut stats = ScanStats::default();
                match reader.load_summaries() {
                    Ok(records) => {
                        stats.records = records.len();
                        stats.from_cache = records.len();
                        let _ = tx.send(ScanMsg::Records {
                            generation,
                            records,
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(ScanMsg::Warning {
                            generation,
                            message: format!("Archive: {e}"),
                        });
                    }
                }
                stats.total_time = t0.elapsed();
                let _ = tx.send(ScanMsg::Done { generation, stats });
                wake.request_repaint();
            })
            .expect("spawn archive load thread");
    }

    pub fn is_archive_mode(&self) -> bool {
        matches!(self.settings.data_source, DataSource::Archive(_))
    }

    fn open_archive_dialog(&mut self, ctx: &egui::Context) {
        if let Some(p) = rfd::FileDialog::new()
            .add_filter("Transcript archive", &["sqlite", "db", "sqlite3"])
            .pick_file()
        {
            self.settings.data_source = DataSource::Archive(p);
            self.start_scan(ctx);
        }
    }

    fn start_export(&mut self, ctx: &egui::Context) {
        let mut dialog = rfd::FileDialog::new()
            .add_filter("Transcript archive", &["sqlite"])
            .set_file_name("transcripts.sqlite");
        if let Some(dir) = self.settings.export_path.as_ref().and_then(|p| p.parent()) {
            dialog = dialog.set_directory(dir);
        }
        let Some(path) = dialog.save_file() else {
            return;
        };
        self.settings.export_path = Some(path.clone());
        let records = self.store.records.clone();
        let progress = Arc::new((
            std::sync::atomic::AtomicUsize::new(0),
            std::sync::atomic::AtomicUsize::new(0),
        ));
        let (tx, rx) = unbounded();
        let (p, target, ctx) = (progress.clone(), path.clone(), ctx.clone());
        std::thread::Builder::new()
            .name("archive-export".into())
            .spawn(move || {
                let result = archive::export(&target, &records, &ExportOptions::default(), &|d, t| {
                    p.0.store(d, Ordering::Relaxed);
                    p.1.store(t, Ordering::Relaxed);
                    ctx.request_repaint();
                });
                let _ = tx.send(result);
                ctx.request_repaint();
            })
            .expect("spawn archive export thread");
        self.export_status = None;
        self.export_job = Some(ExportJob { path, progress, rx });
    }

    fn poll_export(&mut self) {
        let Some(job) = &self.export_job else {
            return;
        };
        if let Ok(result) = job.rx.try_recv() {
            self.export_status = Some(match result {
                Ok(s) => {
                    for f in s.failed.iter().take(20) {
                        self.warnings.push(format!("Export: {f}"));
                    }
                    format!("Exported to {}: {}", job.path.display(), s.summary())
                }
                Err(e) => format!("Export failed: {e}"),
            });
            self.export_job = None;
        }
    }

    fn poll_scan(&mut self) {
        while let Ok(msg) = self.scan.rx.try_recv() {
            match msg {
                ScanMsg::Progress {
                    generation,
                    phase,
                    done,
                    total,
                } if generation == self.scan.generation => {
                    self.scan.phase = phase;
                    self.scan.done = done;
                    self.scan.total = total;
                }
                ScanMsg::Records {
                    generation,
                    records,
                } if generation == self.scan.generation => {
                    self.store.records.extend(records);
                    self.scan.dirty = true;
                }
                ScanMsg::Warning {
                    generation,
                    message,
                } if generation == self.scan.generation => {
                    if !self.warnings.contains(&message) {
                        self.warnings.push(message);
                    }
                }
                ScanMsg::Done { generation, stats } if generation == self.scan.generation => {
                    self.scan.running = false;
                    self.scan.stats = Some(stats);
                    self.scan.dirty = true;
                }
                _ => {}
            }
        }
        if self.scan.dirty
            && (!self.scan.running || self.scan.last_derive.elapsed() >= DERIVE_INTERVAL)
        {
            self.rederive();
            if !self.scan.running {
                self.after_scan_complete();
            }
        }
    }

    fn after_scan_complete(&mut self) {
        if let Some(needle) = self.select_on_load.take()
            && let Some(id) = self
                .store
                .by_start
                .iter()
                .rev()
                .copied()
                .find(|&id| self.store.get(id).base.to_lowercase().contains(&needle))
        {
            self.select(id, None, SelectOrigin::Restore);
            self.zoom_to_record(id);
            self.timeline.initialized = true;
            return;
        }
        if self.sel.record.is_none()
            && let Some(p) = self.settings.selected_path.clone()
            && let Some(id) = self.store.find_by_primary(&p)
        {
            self.select(id, None, SelectOrigin::Restore);
        }
        if !self.timeline.initialized {
            self.fit_recent();
        }
    }

    pub fn rederive(&mut self) {
        let filter = Filter {
            text: self.search.applied_text.clone(),
            only: if self.search.applied_full {
                self.search.results.clone()
            } else {
                None
            },
        };
        self.store
            .derive(&filter, self.settings.sort, self.settings.sort_desc);
        self.scan.dirty = false;
        self.scan.last_derive = Instant::now();
        if !self.timeline.initialized && !self.store.records.is_empty() {
            self.fit_recent();
        }
    }

    /// Apply the quick filter; full-text search runs on a background pool.
    pub fn apply_search(&mut self, ctx: &egui::Context, run_full_text: bool) {
        let text = self.search.text.trim().to_lowercase();
        self.search.applied_text = text.clone();
        if self.search.full_text && run_full_text && !text.is_empty() {
            self.search.generation += 1;
            self.search.running = true;
            let generation = self.search.generation;
            if let Some(reader) = self.loader.archive.clone() {
                let keys: HashMap<RecordKey, RecordId> = self
                    .store
                    .records
                    .iter()
                    .enumerate()
                    .map(|(i, r)| (RecordKey::of(r), i as RecordId))
                    .collect();
                let (tx, ctx) = (self.search.tx.clone(), ctx.clone());
                rayon::spawn(move || {
                    let mut msg = SearchMsg {
                        generation,
                        hits: HashSet::new(),
                        offsets: HashMap::new(),
                    };
                    for h in reader.search(&text).unwrap_or_default() {
                        if let Some(&id) = keys.get(&h.key) {
                            msg.hits.insert(id);
                            msg.offsets.insert(id, h.offset);
                        }
                    }
                    let _ = tx.send(msg);
                    ctx.request_repaint();
                });
                return;
            }
            let jobs: Vec<(RecordId, PathBuf, ArtifactKind)> = self
                .store
                .records
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    let a = r
                        .artifact(ArtifactKind::Txt)
                        .unwrap_or_else(|| r.primary_artifact());
                    (i as RecordId, a.path.clone(), a.kind)
                })
                .collect();
            let (tx, ctx) = (self.search.tx.clone(), ctx.clone());
            rayon::spawn(move || {
                let hits: HashSet<RecordId> = jobs
                    .par_iter()
                    .filter(|(_, path, kind)| full_text_contains(path, *kind, &text))
                    .map(|(id, _, _)| *id)
                    .collect();
                let _ = tx.send(SearchMsg {
                    generation,
                    hits,
                    offsets: HashMap::new(),
                });
                ctx.request_repaint();
            });
        } else if !self.search.full_text || text.is_empty() {
            self.search.applied_full = false;
            self.search.results = None;
            self.search.hit_offsets.clear();
            self.search.running = false;
            self.rederive();
        } else {
            self.rederive();
        }
    }

    fn poll_search(&mut self) {
        while let Ok(m) = self.search.rx.try_recv() {
            if m.generation == self.search.generation {
                self.search.running = false;
                self.search.results = Some(m.hits);
                self.search.hit_offsets = m.offsets;
                self.search.applied_full = true;
                self.rederive();
            }
        }
    }

    pub fn select(&mut self, id: RecordId, offset: Option<f64>, origin: SelectOrigin) {
        let changed = self.sel.record != Some(id);
        let offset = offset.or(if changed && self.search.applied_full {
            self.search.hit_offsets.get(&id).copied()
        } else {
            None
        });
        self.sel.record = Some(id);
        self.sel.conv_target = offset.or(if changed { Some(0.0) } else { None });
        if changed {
            self.sel.conv_highlight = None;
        }
        if origin != SelectOrigin::Data {
            self.sel.reveal_in_data = true;
        }
        if origin != SelectOrigin::Timeline {
            let r = self.store.get(id);
            self.sel.timeline_reveal = Some(r.start + offset.unwrap_or(0.0));
        }
        self.settings.selected_path = Some(self.store.get(id).primary_artifact().path.clone());
    }

    pub fn source_color(&self, source: &str) -> Color32 {
        let hue = source_hue(&self.store, source);
        egui::ecolor::Hsva::new(hue, 0.55, 0.85, 1.0).into()
    }

    // ---- timeline navigation helpers --------------------------------------------------------

    pub fn view_secs(&self) -> f64 {
        f64::from(self.timeline.view_height.max(100.0)) / self.timeline.pps
    }

    pub fn fit_recent(&mut self) {
        let Some((_, max)) = self.store.span else {
            return;
        };
        let h = f64::from(self.timeline.view_height.max(100.0));
        self.timeline.pps = h / (3.0 * 86_400.0);
        self.timeline.t_top = max - 0.92 * h / self.timeline.pps;
        self.timeline.initialized = true;
    }

    pub fn fit_all(&mut self) {
        let Some((min, max)) = self.store.span else {
            return;
        };
        let span = (max - min).max(3600.0);
        let h = f64::from(self.timeline.view_height.max(100.0));
        self.timeline.pps = h / (span * 1.06);
        self.timeline.t_top = min - span * 0.03;
        self.timeline.initialized = true;
    }

    pub fn jump_latest(&mut self) {
        let Some((_, max)) = self.store.span else {
            return;
        };
        self.timeline.t_top = max - 0.9 * self.view_secs();
    }

    pub fn zoom_to_record(&mut self, id: RecordId) {
        let r = self.store.get(id);
        let h = f64::from(self.timeline.view_height.max(100.0));
        let span = r.duration.max(600.0);
        self.timeline.pps = (h * 0.8 / span).clamp(1e-6, crate::views::timeline::MAX_PPS);
        let mid = r.start + r.duration * 0.5;
        self.timeline.t_top = mid - h * 0.5 / self.timeline.pps;
    }

    // ---- UI chrome -------------------------------------------------------------------------

    fn toolbar_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading(RichText::new("Transcript Browser").strong());
            ui.separator();
            if let DataSource::Archive(path) = &self.settings.data_source {
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let mut hover = path.display().to_string();
                if let Some(info) = &self.archive_info {
                    hover.push_str(&format!(
                        "\n{} recordings\nexported {} from {}",
                        info.recordings,
                        info.exported_at.as_deref().unwrap_or("?"),
                        info.exported_by_host.as_deref().unwrap_or("?")
                    ));
                }
                ui.label(RichText::new(format!("Archive: {name}")).strong())
                    .on_hover_text(hover);
                if ui
                    .add_enabled(!self.scan.running, egui::Button::new("Reload"))
                    .on_hover_text("Re-read the archive file (picks up a newly synced copy)")
                    .clicked()
                {
                    self.start_scan(ui.ctx());
                }
                if ui.button("Open archive...").clicked() {
                    self.open_archive_dialog(ui.ctx());
                }
                if ui
                    .button("Use folders")
                    .on_hover_text("Go back to scanning the transcript folders")
                    .clicked()
                {
                    self.settings.data_source = DataSource::Folders;
                    self.start_scan(ui.ctx());
                }
            } else {
                if ui.button("Sources...").clicked() {
                    self.show_sources = !self.show_sources;
                }
                let rescan = ui.add_enabled(!self.scan.running, egui::Button::new("Rescan"));
                if rescan
                    .on_hover_text("Re-scan folders (unchanged files come from the index cache)")
                    .clicked()
                {
                    self.start_scan(ui.ctx());
                }
                if ui
                    .button("Open archive...")
                    .on_hover_text("Browse an exported transcript archive (.sqlite) instead of folders")
                    .clicked()
                {
                    self.open_archive_dialog(ui.ctx());
                }
                let can_export = !self.scan.running && self.export_job.is_none() && !self.store.records.is_empty();
                if ui
                    .add_enabled(can_export, egui::Button::new("Export archive..."))
                    .on_hover_text(
                        "Write every scanned transcript into one SQLite file (put it in a synced \
                         folder to browse on other computers). Unchanged recordings are skipped.",
                    )
                    .clicked()
                {
                    self.start_export(ui.ctx());
                }
                if let Some(job) = &self.export_job {
                    ui.spinner();
                    let (d, t) = (
                        job.progress.0.load(Ordering::Relaxed),
                        job.progress.1.load(Ordering::Relaxed),
                    );
                    ui.label(format!("exporting {d}/{t}"));
                } else if let Some(s) = &self.export_status {
                    let short = if s.starts_with("Export failed") { "export failed" } else { "exported" };
                    ui.label(RichText::new(short).small()).on_hover_text(s);
                }
            }
            if self.scan.running && ui.button("Cancel").clicked() {
                self.scan.cancel.store(true, Ordering::Relaxed);
            }
            ui.separator();
            if self.scan.running {
                ui.spinner();
                let pct = if self.scan.total > 0 {
                    format!(" {}/{}", self.scan.done, self.scan.total)
                } else {
                    String::new()
                };
                ui.label(format!(
                    "{}{} - {} transcripts ({:.1}s)",
                    self.scan.phase,
                    pct,
                    self.store.records.len(),
                    self.scan.started.elapsed().as_secs_f32()
                ));
            } else if let Some(s) = &self.scan.stats
                && self.is_archive_mode()
            {
                ui.label(format!(
                    "{} transcripts from archive in {:.2}s",
                    s.records,
                    s.total_time.as_secs_f32()
                ));
            } else if let Some(s) = &self.scan.stats {
                ui.label(format!(
                    "{} transcripts in {:.2}s  ({} cached, {} parsed{})",
                    s.records,
                    s.total_time.as_secs_f32(),
                    s.from_cache,
                    s.parsed,
                    if s.failed > 0 {
                        format!(", {} unreadable", s.failed)
                    } else {
                        String::new()
                    }
                ));
            }
            if !self.warnings.is_empty() {
                ui.separator();
                let n = self.warnings.len();
                ui.label(
                    RichText::new(format!("{n} warning(s)")).color(Color32::from_rgb(230, 160, 60)),
                )
                .on_hover_text(self.warnings.join("\n"));
            }
        });
    }

    fn sources_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_sources;
        let mut rescan = false;
        let mut rebuild = false;
        egui::Window::new("Sources")
            .open(&mut open)
            .default_width(620.0)
            .show(ctx, |ui| {
                ui.label(RichText::new("whisper-timestamped configs (*.arm.config)").strong());
                let mut remove_cfg = None;
                for (i, c) in self.settings.config_paths.iter().enumerate() {
                    ui.horizontal(|ui| {
                        if ui.small_button("x").on_hover_text("Remove").clicked() {
                            remove_cfg = Some(i);
                        }
                        ui.label(c.display().to_string());
                    });
                }
                if let Some(i) = remove_cfg {
                    self.settings.config_paths.remove(i);
                    rescan = true;
                }
                if ui.button("Open config...").clicked()
                    && let Some(p) = rfd::FileDialog::new()
                        .add_filter("arm.config", &["config", "json"])
                        .pick_file()
                    && !self.settings.config_paths.contains(&p)
                {
                    self.settings.config_paths.push(p);
                    rescan = true;
                }
                ui.separator();
                ui.label(RichText::new("Folders (scanned recursively)").strong());
                let mut remove_dir = None;
                for (i, d) in self.settings.extra_dirs.iter().enumerate() {
                    ui.horizontal(|ui| {
                        if ui.small_button("x").on_hover_text("Remove").clicked() {
                            remove_dir = Some(i);
                        }
                        ui.label(d.display().to_string());
                    });
                }
                if let Some(i) = remove_dir {
                    self.settings.extra_dirs.remove(i);
                    rescan = true;
                }
                if ui.button("Add folder...").clicked()
                    && let Some(p) = rfd::FileDialog::new().pick_folder()
                    && !self.settings.extra_dirs.contains(&p)
                {
                    self.settings.extra_dirs.push(p);
                    rescan = true;
                }
                ui.separator();
                rescan |= ui
                    .checkbox(
                        &mut self.settings.use_known_defaults,
                        "Include recording-format default output folders that exist",
                    )
                    .changed();
                rescan |= ui
                    .checkbox(
                        &mut self.settings.include_archived,
                        "Include archived versions (_transcriptVERSIONS)",
                    )
                    .changed();
                ui.separator();
                ui.label(RichText::new("Effective scan roots").strong());
                let (roots, _) = self.roots();
                egui::ScrollArea::vertical()
                    .max_height(180.0)
                    .show(ui, |ui| {
                        for r in roots {
                            let ok = r.path.is_dir();
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(&r.label)
                                        .color(self.source_color(&r.label))
                                        .strong(),
                                );
                                let t = RichText::new(r.path.display().to_string()).small();
                                ui.label(if ok {
                                    t
                                } else {
                                    t.color(Color32::from_rgb(220, 90, 90))
                                });
                            });
                        }
                    });
                ui.separator();
                ui.horizontal(|ui| {
                    rescan |= ui.button("Rescan").clicked();
                    rebuild |= ui.button("Rebuild index (ignore cache)").clicked();
                    if let Some(p) = index_cache::default_cache_path() {
                        ui.label(
                            RichText::new(format!("cache: {}", p.display()))
                                .small()
                                .weak(),
                        );
                    }
                });
                if !self.warnings.is_empty() {
                    ui.separator();
                    for w in &self.warnings {
                        ui.label(
                            RichText::new(w)
                                .small()
                                .color(Color32::from_rgb(230, 160, 60)),
                        );
                    }
                    if ui.small_button("Clear warnings").clicked() {
                        self.warnings.clear();
                    }
                }
            });
        self.show_sources = open;
        if rebuild {
            self.no_cache_once = true;
            rescan = true;
        }
        if rescan {
            self.start_scan(ctx);
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.memory(|m| m.focused().is_some()) {
            return;
        }
        let (up, down, f5) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::ArrowUp) && i.modifiers.alt,
                i.key_pressed(egui::Key::ArrowDown) && i.modifiers.alt,
                i.key_pressed(egui::Key::F5),
            )
        });
        if f5 && !self.scan.running {
            self.start_scan(ctx);
        }
        if let Some(id) = self.sel.record {
            let (prev, next) = self.store.neighbors(id);
            if let Some(t) = if up {
                prev
            } else if down {
                next
            } else {
                None
            } {
                self.select(t, None, SelectOrigin::Data);
                self.sel.reveal_in_data = true;
            }
        }
    }
}

fn full_text_contains(path: &Path, kind: ArtifactKind, needle: &str) -> bool {
    let text = match kind {
        ArtifactKind::Txt => std::fs::read_to_string(path).ok(),
        ArtifactKind::WordsJson => {
            #[derive(Deserialize)]
            struct TextOnly {
                #[serde(default)]
                text: String,
                #[serde(default)]
                segments: Vec<SegText>,
            }
            #[derive(Deserialize)]
            struct SegText {
                #[serde(default)]
                text: String,
            }
            std::fs::read(path)
                .ok()
                .and_then(|b| serde_json::from_slice::<TextOnly>(&b).ok())
                .map(|d| {
                    if d.text.trim().is_empty() {
                        d.segments
                            .into_iter()
                            .map(|s| s.text)
                            .collect::<Vec<_>>()
                            .join(" ")
                    } else {
                        d.text
                    }
                })
        }
        k => parse::read_segments(path, k)
            .ok()
            .map(|s| s.into_iter().map(|s| s.text).collect::<Vec<_>>().join(" ")),
    };
    text.is_some_and(|t| t.to_lowercase().contains(needle))
}

impl eframe::App for BrowserApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_scan();
        self.poll_search();
        self.poll_export();
        self.loader.poll();
        self.handle_shortcuts(&ctx);

        egui::Panel::top("toolbar").show(ui, |ui| {
            ui.add_space(2.0);
            self.toolbar_ui(ui);
            ui.add_space(2.0);
        });
        egui::Panel::left("data_view")
            .resizable(true)
            .default_size(470.0)
            .size_range(260.0..=900.0)
            .show(ui, |ui| self.data_view_ui(ui));
        egui::Panel::right("timeline_view")
            .resizable(true)
            .default_size(500.0)
            .size_range(260.0..=1200.0)
            .show(ui, |ui| self.timeline_ui(ui));
        egui::CentralPanel::default().show(ui, |ui| self.conversation_ui(ui));

        if self.show_sources {
            self.sources_window(&ctx);
        }
        if self.scan.running || self.export_job.is_some() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        self.settings.timeline_t_top = Some(self.timeline.t_top);
        self.settings.timeline_pps = Some(self.timeline.pps);
        if self.launch_source.as_ref() == Some(&self.settings.data_source) {
            let mut s = self.settings.clone();
            s.data_source = self.saved_source.clone();
            eframe::set_value(storage, SETTINGS_KEY, &s);
        } else {
            eframe::set_value(storage, SETTINGS_KEY, &self.settings);
        }
    }

    fn on_exit(&mut self) {
        self.scan.cancel.store(true, Ordering::Relaxed);
    }
}

pub fn open_in_file_manager(path: &Path) {
    #[cfg(target_os = "windows")]
    let _ = std::process::Command::new("explorer")
        .arg(format!("/select,{}", path.display()))
        .spawn();
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open")
        .arg("-R")
        .arg(path)
        .spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = std::process::Command::new("xdg-open")
        .arg(path.parent().unwrap_or(path))
        .spawn();
}

pub fn time_source_badge(ui: &mut egui::Ui, rec: &RecordSummary) {
    let ts = rec.time_source;
    let color = if ts.is_estimated() {
        Color32::from_rgb(230, 150, 50)
    } else {
        ui.visuals().weak_text_color()
    };
    ui.label(RichText::new(ts.label()).small().color(color))
        .on_hover_text(match ts {
            crate::model::TimeSource::Sidecar => {
                "Start time from the recording's timing sidecar JSON"
            }
            crate::model::TimeSource::LiveJsonl => {
                "Start time embedded in the live-transcription JSONL"
            }
            crate::model::TimeSource::Filename => "Start time parsed from the recording file name",
            crate::model::TimeSource::Filelist => {
                "Start time from a filelist CSV (extracted_creation_time)"
            }
            crate::model::TimeSource::FileMtime => {
                "No recording time found: estimated from the transcript file's modification time"
            }
        });
}

pub fn record_tooltip(ui: &mut egui::Ui, rec: &RecordSummary) {
    ui.set_max_width(420.0);
    ui.label(RichText::new(&rec.base).strong());
    ui.label(format!(
        "{}  ->  {}   ({})",
        timefmt::datetime(rec.start),
        timefmt::hms(rec.end()),
        timefmt::duration(rec.duration)
    ));
    ui.label(format!(
        "{} - {} words - {} segments",
        rec.source, rec.n_words, rec.n_segments
    ));
    if let Some(m) = rec.model.as_deref().or(rec.backend.as_deref()) {
        ui.label(RichText::new(m).small().weak());
    }
    if !rec.preview.is_empty() {
        ui.separator();
        ui.label(RichText::new(&rec.preview).italics());
    }
}
