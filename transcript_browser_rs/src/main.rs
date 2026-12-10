#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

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
}

const USAGE: &str = "transcript_browser [--config <x.arm.config>]... [--dir <folder>]... \
[--known-defaults] [--archived] [--no-cache] [--select <name-substring>] [--bench] \
[--gen-synthetic <out_dir> <count>]";

fn parse_cli() -> Result<Cli, String> {
    let mut cli = Cli::default();
    let mut args = std::env::args().skip(1);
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
    roots.extend(cli.dirs.iter().cloned().map(ScanRoot::from_dir));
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

fn main() {
    let cli = match parse_cli() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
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
    }) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
