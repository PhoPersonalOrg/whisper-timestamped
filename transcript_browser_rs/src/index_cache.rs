//! On-disk bincode index of [`RecordSummary`] keyed by primary artifact path,
//! invalidated by the artifact's size and mtime.

use std::collections::HashMap;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::model::RecordSummary;

const CACHE_VERSION: u32 = 3;

#[derive(Serialize, Deserialize, Default)]
pub struct IndexCache {
    version: u32,
    entries: HashMap<PathBuf, CacheEntry>,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct CacheEntry {
    pub size: u64,
    pub mtime: i64,
    pub summary: RecordSummary,
}

pub fn default_cache_path() -> Option<PathBuf> {
    directories::ProjectDirs::from("", "phohale", "transcript_browser")
        .map(|d| d.cache_dir().join("index.bin"))
}

impl IndexCache {
    pub fn load(path: &Path) -> Self {
        let Ok(f) = std::fs::File::open(path) else {
            return Self::default();
        };
        match bincode::deserialize_from::<_, IndexCache>(BufReader::new(f)) {
            Ok(c) if c.version == CACHE_VERSION => c,
            _ => Self::default(),
        }
    }

    pub fn save(entries: HashMap<PathBuf, CacheEntry>, path: &Path) -> Result<(), String> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let tmp = path.with_extension(format!("bin.{}.tmp", std::process::id()));
        {
            let f = std::fs::File::create(&tmp).map_err(|e| e.to_string())?;
            let cache = IndexCache {
                version: CACHE_VERSION,
                entries,
            };
            bincode::serialize_into(BufWriter::new(f), &cache).map_err(|e| e.to_string())?;
        }
        std::fs::rename(&tmp, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            e.to_string()
        })
    }

    pub fn get(&self, path: &Path, size: u64, mtime: i64) -> Option<&RecordSummary> {
        self.entries
            .get(path)
            .filter(|e| e.size == size && e.mtime == mtime)
            .map(|e| &e.summary)
    }

    pub fn into_entries(self) -> HashMap<PathBuf, CacheEntry> {
        self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
