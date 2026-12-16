//! Resident record store plus derived indexes (time order, overlap lanes,
//! filter results, data-view tree/table orderings). UI-agnostic.

use std::collections::{BTreeMap, HashMap, HashSet};

use chrono::NaiveDate;
use serde::{Deserialize, Serialize};

use crate::model::{RecordSummary, Ts, naive_from_ts};

pub type RecordId = u32;

pub const MAX_LANES: usize = 6;

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum SortColumn {
    #[default]
    Start,
    Duration,
    Words,
    Confidence,
    Source,
    TimeSource,
    Name,
}

#[derive(Clone, Debug)]
pub struct DayNode {
    pub date: NaiveDate,
    pub ids: Vec<RecordId>,
    pub total_duration: f64,
}

#[derive(Clone, Debug)]
pub struct SourceNode {
    pub name: String,
    pub count: usize,
    pub days: Vec<DayNode>,
}

#[derive(Default)]
pub struct Filter {
    /// Lowercased quick-filter text (matched against name/source/preview/model).
    pub text: String,
    /// Restrict to these ids (full-text search results), when set.
    pub only: Option<HashSet<RecordId>>,
}

#[derive(Default)]
pub struct Store {
    pub records: Vec<RecordSummary>,
    /// Record ids ordered by start time.
    pub by_start: Vec<RecordId>,
    /// `max_end_prefix[i]` = max end over `by_start[..=i]` (for interval queries).
    pub max_end_prefix: Vec<Ts>,
    /// Per record: (lane, lanes in its overlap cluster).
    pub lanes: Vec<(u8, u8)>,
    pub visible: Vec<bool>,
    pub visible_count: usize,
    pub table_rows: Vec<RecordId>,
    pub tree: Vec<SourceNode>,
    pub span: Option<(Ts, Ts)>,
    pub source_hues: HashMap<String, f32>,
}

fn hue_for(name: &str) -> f32 {
    let mut h: u32 = 2166136261;
    for b in name.bytes() {
        h = (h ^ u32::from(b)).wrapping_mul(16777619);
    }
    (h % 360) as f32 / 360.0
}

impl Store {
    pub fn get(&self, id: RecordId) -> &RecordSummary {
        &self.records[id as usize]
    }

    pub fn find_by_primary(&self, path: &std::path::Path) -> Option<RecordId> {
        self.records
            .iter()
            .position(|r| r.primary_artifact().path == path)
            .map(|i| i as RecordId)
    }

    pub fn clear(&mut self) {
        *self = Store::default();
    }

    /// Rebuild every derived index. O(n log n); fine to run a few times per second.
    pub fn derive(&mut self, filter: &Filter, sort: SortColumn, sort_desc: bool) {
        let n = self.records.len();
        let recs = &self.records;
        let mut by_start: Vec<RecordId> = (0..n as RecordId).collect();
        by_start.sort_by(|&a, &b| {
            let (ra, rb) = (&recs[a as usize], &recs[b as usize]);
            ra.start
                .total_cmp(&rb.start)
                .then_with(|| ra.base.cmp(&rb.base))
        });
        let mut max_end_prefix = Vec::with_capacity(n);
        let mut m = f64::NEG_INFINITY;
        for &id in &by_start {
            m = m.max(recs[id as usize].end());
            max_end_prefix.push(m);
        }
        self.span = by_start.first().map(|&f| {
            (
                recs[f as usize].start,
                max_end_prefix
                    .last()
                    .copied()
                    .unwrap_or(recs[f as usize].start),
            )
        });
        self.lanes = assign_lanes(recs, &by_start);
        for r in recs {
            self.source_hues
                .entry(r.source.clone())
                .or_insert_with(|| hue_for(&r.source));
        }

        self.visible = recs
            .iter()
            .enumerate()
            .map(|(i, r)| matches(r, i as RecordId, filter))
            .collect();
        self.visible_count = self.visible.iter().filter(|v| **v).count();

        let mut rows: Vec<RecordId> = by_start
            .iter()
            .copied()
            .filter(|&id| self.visible[id as usize])
            .collect();
        sort_rows(&mut rows, recs, sort, sort_desc);
        self.table_rows = rows;
        self.tree = build_tree(recs, &by_start, &self.visible);
        self.by_start = by_start;
        self.max_end_prefix = max_end_prefix;
    }

    /// Ids overlapping `[t0, t1]`, in start order (filtered records excluded).
    pub fn query(&self, t0: Ts, t1: Ts) -> impl Iterator<Item = RecordId> + '_ {
        let first = self.max_end_prefix.partition_point(|&e| e < t0);
        let last = self
            .by_start
            .partition_point(|&id| self.records[id as usize].start <= t1);
        self.by_start[first.min(last)..last]
            .iter()
            .copied()
            .filter(move |&id| self.visible[id as usize] && self.records[id as usize].end() >= t0)
    }

    pub fn neighbors(&self, id: RecordId) -> (Option<RecordId>, Option<RecordId>) {
        let Some(pos) = self.by_start.iter().position(|&x| x == id) else {
            return (None, None);
        };
        let prev = self.by_start[..pos]
            .iter()
            .rev()
            .copied()
            .find(|&x| self.visible[x as usize]);
        let next = self.by_start[pos + 1..]
            .iter()
            .copied()
            .find(|&x| self.visible[x as usize]);
        (prev, next)
    }
}

fn matches(r: &RecordSummary, id: RecordId, f: &Filter) -> bool {
    if let Some(only) = &f.only
        && !only.contains(&id)
    {
        return false;
    }
    if f.text.is_empty() || f.only.is_some() {
        return true;
    }
    let hay = |s: &str| s.to_lowercase().contains(&f.text);
    hay(&r.base)
        || hay(&r.source)
        || hay(&r.preview)
        || r.model.as_deref().is_some_and(hay)
        || r.backend.as_deref().is_some_and(hay)
}

fn sort_rows(rows: &mut [RecordId], recs: &[RecordSummary], col: SortColumn, desc: bool) {
    let key = |id: &RecordId| &recs[*id as usize];
    rows.sort_by(|a, b| {
        let (ra, rb) = (key(a), key(b));
        let o = match col {
            SortColumn::Start => ra.start.total_cmp(&rb.start),
            SortColumn::Duration => ra.duration.total_cmp(&rb.duration),
            SortColumn::Words => ra.n_words.cmp(&rb.n_words),
            SortColumn::Confidence => ra
                .mean_conf
                .unwrap_or(-1.0)
                .total_cmp(&rb.mean_conf.unwrap_or(-1.0)),
            SortColumn::Source => ra.source.cmp(&rb.source),
            SortColumn::TimeSource => ra.time_source.cmp(&rb.time_source),
            SortColumn::Name => ra.base.to_lowercase().cmp(&rb.base.to_lowercase()),
        }
        .then_with(|| ra.start.total_cmp(&rb.start));
        if desc { o.reverse() } else { o }
    });
}

/// Greedy interval-graph coloring; every member of an overlap cluster gets the
/// cluster's lane count so blocks can split the column width evenly.
fn assign_lanes(recs: &[RecordSummary], by_start: &[RecordId]) -> Vec<(u8, u8)> {
    let mut out = vec![(0u8, 1u8); recs.len()];
    let mut lane_ends: Vec<Ts> = Vec::new();
    let mut members: Vec<RecordId> = Vec::new();
    let mut cluster_end = f64::NEG_INFINITY;
    let flush = |members: &mut Vec<RecordId>, lane_ends: &mut Vec<Ts>, out: &mut Vec<(u8, u8)>| {
        let n = lane_ends.len().max(1) as u8;
        for &m in members.iter() {
            out[m as usize].1 = n;
        }
        members.clear();
        lane_ends.clear();
    };
    for &id in by_start {
        let r = &recs[id as usize];
        let (s, e) = (r.start, r.end().max(r.start + 1.0));
        if s >= cluster_end {
            flush(&mut members, &mut lane_ends, &mut out);
        }
        let lane = match lane_ends.iter().position(|&le| le <= s) {
            Some(l) => l,
            None if lane_ends.len() < MAX_LANES => {
                lane_ends.push(f64::NEG_INFINITY);
                lane_ends.len() - 1
            }
            None => lane_ends
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0),
        };
        lane_ends[lane] = e;
        out[id as usize].0 = lane as u8;
        members.push(id);
        cluster_end = cluster_end.max(e);
    }
    flush(&mut members, &mut lane_ends, &mut out);
    out
}

fn build_tree(recs: &[RecordSummary], by_start: &[RecordId], visible: &[bool]) -> Vec<SourceNode> {
    let mut sources: BTreeMap<&str, BTreeMap<NaiveDate, Vec<RecordId>>> = BTreeMap::new();
    for &id in by_start {
        if !visible[id as usize] {
            continue;
        }
        let r = &recs[id as usize];
        let date = naive_from_ts(r.start).date();
        sources
            .entry(&r.source)
            .or_default()
            .entry(date)
            .or_default()
            .push(id);
    }
    sources
        .into_iter()
        .map(|(name, days)| {
            let days: Vec<DayNode> = days
                .into_iter()
                .rev()
                .map(|(date, ids)| DayNode {
                    date,
                    total_duration: ids.iter().map(|&i| recs[i as usize].duration).sum(),
                    ids,
                })
                .collect();
            SourceNode {
                name: name.to_string(),
                count: days.iter().map(|d| d.ids.len()).sum(),
                days,
            }
        })
        .collect()
}

pub fn source_hue(store: &Store, source: &str) -> f32 {
    store
        .source_hues
        .get(source)
        .copied()
        .unwrap_or_else(|| hue_for(source))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Artifact, ArtifactKind, TimeSource};

    fn rec(base: &str, start: f64, dur: f64, src: &str) -> RecordSummary {
        RecordSummary {
            base: base.into(),
            source: src.into(),
            dir: Default::default(),
            artifacts: vec![Artifact {
                kind: ArtifactKind::WordsJson,
                path: base.into(),
                size: 0,
                mtime: 0,
            }],
            primary: 0,
            start,
            time_source: TimeSource::Filename,
            duration: dur,
            n_segments: 1,
            n_words: 1,
            mean_conf: None,
            preview: format!("preview of {base}"),
            language: None,
            backend: None,
            model: None,
            archived: false,
        }
    }

    fn store() -> Store {
        let mut s = Store {
            records: vec![
                rec("c", 300.0, 50.0, "B"),
                rec("a", 0.0, 1000.0, "A"),
                rec("b", 100.0, 100.0, "A"),
                rec("d", 5000.0, 10.0, "A"),
            ],
            ..Default::default()
        };
        s.derive(&Filter::default(), SortColumn::Start, false);
        s
    }

    #[test]
    fn order_and_lanes() {
        let s = store();
        assert_eq!(s.by_start, vec![1, 2, 0, 3]);
        assert_eq!(s.lanes[1], (0, 2));
        assert_eq!(s.lanes[2], (1, 2));
        assert_eq!(s.lanes[0], (1, 2));
        assert_eq!(s.lanes[3], (0, 1));
        assert_eq!(s.span, Some((0.0, 5010.0)));
    }

    #[test]
    fn interval_query_includes_long_overlaps() {
        let s = store();
        let ids: Vec<_> = s.query(900.0, 950.0).collect();
        assert_eq!(ids, vec![1]);
        let ids: Vec<_> = s.query(150.0, 320.0).collect();
        assert_eq!(ids, vec![1, 2, 0]);
        assert_eq!(s.query(2000.0, 3000.0).count(), 0);
    }

    #[test]
    fn filter_and_tree() {
        let mut s = store();
        s.derive(
            &Filter {
                text: "preview of b".into(),
                only: None,
            },
            SortColumn::Start,
            false,
        );
        assert_eq!(s.table_rows, vec![2]);
        assert_eq!(s.tree.len(), 1);
        assert_eq!(s.tree[0].name, "A");
        s.derive(&Filter::default(), SortColumn::Duration, true);
        assert_eq!(s.table_rows[0], 1);
        assert_eq!(s.tree.iter().map(|t| t.count).sum::<usize>(), 4);
        assert_eq!(s.neighbors(2), (Some(1), Some(0)));
    }
}
