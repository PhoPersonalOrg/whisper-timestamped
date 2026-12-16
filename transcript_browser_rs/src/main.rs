#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use transcript_browser::archive::{self, ExportOptions};
use transcript_browser::discovery::{self, ScanRoot};
use transcript_browser::index_cache;
use transcript_browser::scan::{self, ScanMsg, ScanRequest};

#[derive(Default)]
struct Cli {
    configs: Vec<PathBuf>,
    dirs: Vec<PathBuf>,
    no_cache: bool,
    known_defaults: bool,
    include_archived: bool,
    bench: bool,
    gen_synthetic: Option<(PathBuf, usize)>,
    select: Option<String>,
    export: bool,
    db: Option<PathBuf>,
    export_opts: ExportOptions,
}

const USAGE: &str = "transcript_browser [--config <x.arm.config>]... [--dir <folder>]... \
[--known-defaults] [--archived] [--no-cache] [--select <name-substring>] [--db <archive.sqlite>] \
[--bench] [--gen-synthetic <out_dir> <count>]

transcript_browser export --db <archive.sqlite> [--config <x.arm.config>]... [--dir <folder>]... \
[--known-defaults] [--archived] [--no-cache] [--include-raw] [--prune] [--force]
  Writes every scanned transcript (text, words, metadata, full-text index) into one SQLite file.
  Without --config/--dir it uses ~/sources.arm.config, ./transcriptions and the known default folders.";

fn parse_cli() -> Result<Cli, String> {
    let mut cli = Cli::default();
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().is_some_and(|a| a == "export") {
        args.next();
        cli.export = true;
    }
    while let Some(a) = args.next() {
        let mut value = |name: &str| args.next().ok_or(format!("{name} needs a value"));
        match a.as_str() {
            "--config" | "-c" => cli.configs.push(value("--config")?.into()),
            "--dir" | "-d" => cli.dirs.push(value("--dir")?.into()),
            "--no-cache" => cli.no_cache = true,
            "--known-defaults" => cli.known_defaults = true,
            "--archived" => cli.include_archived = true,
            "--bench" => cli.bench = true,
            "--select" => cli.select = Some(value("--select")?),
            "--db" => cli.db = Some(value("--db")?.into()),
            "--include-raw" => cli.export_opts.include_raw = true,
            "--prune" => cli.export_opts.prune = true,
            "--force" => cli.export_opts.force = true,
            "--gen-synthetic" => {
                let dir = value("--gen-synthetic")?;
                let n = value("--gen-synthetic")?
                    .parse()
                    .map_err(|e| format!("count: {e}"))?;
                cli.gen_synthetic = Some((dir.into(), n));
            }
            "-h" | "--help" => return Err(USAGE.into()),
            other if !other.starts_with('-') => cli.dirs.push(other.into()),
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        }
    }
    Ok(cli)
}

fn cli_roots(cli: &Cli) -> (Vec<ScanRoot>, Vec<String>) {
    let mut roots = Vec::new();
    let mut warnings = Vec::new();
    for c in &cli.configs {
        match discovery::roots_from_arm_config(c) {
            Ok(r) => roots.extend(r),
            Err(e) => warnings.push(e),
        }
    }
    roots.extend(
        cli.dirs
            .iter()
            .map(|d| std::path::absolute(d).unwrap_or_else(|_| d.clone()))
            .map(ScanRoot::from_dir),
    );
    if cli.known_defaults {
        roots.extend(discovery::known_format_default_roots());
    }
    (roots, warnings)
}

fn run_bench(cli: &Cli) {
    let (roots, warnings) = cli_roots(cli);
    for w in warnings {
        eprintln!("warning: {w}");
    }
    for r in &roots {
        println!("root [{}] {}", r.label, r.path.display());
    }
    let req = ScanRequest {
        roots,
        include_archived: cli.include_archived,
        use_cache: !cli.no_cache,
        cache_path: index_cache::default_cache_path(),
        generation: 1,
    };
    let cancel = AtomicBool::new(false);
    let batches = std::sync::atomic::AtomicUsize::new(0);
    let records = std::sync::Mutex::new(Vec::new());
    let emit = |m: ScanMsg| match m {
        ScanMsg::Records { records: r, .. } => {
            batches.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            records.lock().unwrap().extend(r);
        }
        ScanMsg::Warning { message, .. } => eprintln!("warning: {message}"),
        _ => {}
    };
    let stats = scan::run_scan(&req, &cancel, &emit);
    let records = records.into_inner().unwrap();
    println!(
        "groups={} records={} parsed={} cached={} failed={} batches={} enumerate={:?} total={:?}",
        stats.groups,
        stats.records,
        stats.parsed,
        stats.from_cache,
        stats.failed,
        batches.into_inner(),
        stats.enumerate_time,
        stats.total_time
    );
    let mut by_src = std::collections::BTreeMap::<String, usize>::new();
    for r in &records {
        *by_src.entry(r.time_source.label().to_string()).or_default() += 1;
    }
    println!("time sources: {by_src:?}");
    if let Some(r) = records.iter().max_by(|a, b| a.start.total_cmp(&b.start)) {
        println!(
            "latest: {} @ {} ({:.0}s, {} words)",
            r.base,
            transcript_browser::model::naive_from_ts(r.start),
            r.duration,
            r.n_words
        );
    }
    let t = std::time::Instant::now();
    let loaded: usize = records
        .iter()
        .take(200)
        .filter_map(|r| {
            let a = r.primary_artifact();
            transcript_browser::parse::read_segments(&a.path, a.kind).ok()
        })
        .map(|s| {
            transcript_browser::model::Transcript::from_segments(s)
                .utterances
                .len()
        })
        .sum();
    println!(
        "full-load of first 200 records: {loaded} utterances in {:?}",
        t.elapsed()
    );
}

/// Release builds use the GUI subsystem; reattach to the launching terminal so
/// CLI modes can print.
#[cfg(windows)]
fn attach_parent_console() {
    use windows_sys::Win32::System::Console::{ATTACH_PARENT_PROCESS, AttachConsole};
    unsafe {
        AttachConsole(ATTACH_PARENT_PROCESS);
    }
}

#[cfg(not(windows))]
fn attach_parent_console() {}

/// Mirrors the GUI's first-run sources when no roots were given explicitly.
fn export_roots(cli: &Cli) -> (Vec<ScanRoot>, Vec<String>) {
    if !cli.configs.is_empty() || !cli.dirs.is_empty() || cli.known_defaults {
        return cli_roots(cli);
    }
    let mut roots = Vec::new();
    let mut warnings = Vec::new();
    if let Some(home) = directories::UserDirs::new().map(|u| u.home_dir().to_path_buf()) {
        let cfg = home.join("sources.arm.config");
        if cfg.is_file() {
            match discovery::roots_from_arm_config(&cfg) {
                Ok(r) => roots.extend(r),
                Err(e) => warnings.push(e),
            }
        }
    }
    let local = PathBuf::from("transcriptions");
    if local.is_dir()
        && let Ok(abs) = std::path::absolute(&local)
    {
        roots.push(ScanRoot::from_dir(abs));
    }
    roots.extend(discovery::known_format_default_roots());
    let mut seen = std::collections::HashSet::new();
    roots.retain(|r| seen.insert(r.path.to_string_lossy().to_lowercase().replace('\\', "/")));
    (roots, warnings)
}

fn run_export(cli: &Cli) -> Result<(), String> {
    let db = cli.db.clone().ok_or("export needs --db <archive.sqlite>")?;
    let (roots, warnings) = export_roots(cli);
    for w in warnings {
        eprintln!("warning: {w}");
    }
    if roots.is_empty() {
        return Err("no transcript folders to export (pass --config or --dir)".into());
    }
    for r in &roots {
        println!("root [{}] {}", r.label, r.path.display());
    }
    let req = ScanRequest {
        roots,
        include_archived: cli.include_archived,
        use_cache: !cli.no_cache,
        cache_path: index_cache::default_cache_path(),
        generation: 1,
    };
    let records = std::sync::Mutex::new(Vec::new());
    let stats = scan::run_scan(&req, &AtomicBool::new(false), &|m| match m {
        ScanMsg::Records { records: r, .. } => records.lock().unwrap().extend(r),
        ScanMsg::Warning { message, .. } => eprintln!("warning: {message}"),
        _ => {}
    });
    let records = records.into_inner().unwrap();
    println!(
        "scanned {} transcripts ({} unreadable) in {:.1}s; exporting to {}",
        records.len(),
        stats.failed,
        stats.total_time.as_secs_f32(),
        db.display()
    );
    let last = std::sync::atomic::AtomicUsize::new(0);
    let s = archive::export(&db, &records, &cli.export_opts, &|done, total| {
        if total > 0 && (done == total || done - last.load(std::sync::atomic::Ordering::Relaxed) >= 500) {
            last.store(done, std::sync::atomic::Ordering::Relaxed);
            println!("  parsed {done}/{total}");
        }
    })?;
    for f in &s.failed {
        eprintln!("failed: {f}");
    }
    println!("{}", s.summary());
    Ok(())
}

fn main() {
    let cli = match parse_cli() {
        Ok(c) => c,
        Err(e) => {
            attach_parent_console();
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    if cli.export || cli.bench || cli.gen_synthetic.is_some() {
        attach_parent_console();
    }
    if cli.export {
        if let Err(e) = run_export(&cli) {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        return;
    }
    if let Some((dir, n)) = &cli.gen_synthetic {
        match transcript_browser::synthetic::generate(dir, *n) {
            Ok(()) => println!("wrote {n} synthetic transcripts to {}", dir.display()),
            Err(e) => eprintln!("{e}"),
        }
        return;
    }
    if cli.bench {
        run_bench(&cli);
        return;
    }
    let (roots, warnings) = cli_roots(&cli);
    if let Err(e) = transcript_browser::app::run(transcript_browser::app::LaunchOptions {
        roots,
        config_paths: cli.configs.clone(),
        warnings,
        no_cache: cli.no_cache,
        include_archived: cli.include_archived,
        select: cli.select.clone(),
        db: cli.db.clone(),
    }) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
