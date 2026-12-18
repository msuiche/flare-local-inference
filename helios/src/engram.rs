/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Host- or graph-produced n-gram requests and asynchronous compact-row delivery.

mod cache;
#[cfg(unix)]
mod prepared;
mod reader;
use crate::{
    Error, Result,
    cuda::{Event, PinnedHost, Stream},
    execution::{ExecutionManifest, GraphKind, Upload},
    os::ThpAdvice,
    startup::Phase,
};
#[cfg(unix)]
pub use prepared::{PlaneSource, PreparedTables, SourceSegment, TableSource};
pub(crate) use reader::{LoaderBudget, MAX_LOAD_READERS, Plane, PlaneSegment, Planes};
pub use reader::default_gather_threads;
#[cfg(feature = "server")]
use std::fmt::Write;
use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::Duration,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GatherOutcome {
    Ram,
    Cache,
    Disk,
    Mixed,
}

#[derive(Default)]
pub(crate) struct Stats {
    gathers_ram: AtomicU64,
    gathers_cache: AtomicU64,
    gathers_disk: AtomicU64,
    gathers_mixed: AtomicU64,
    gather_ram_ns: AtomicU64,
    gather_cache_ns: AtomicU64,
    gather_disk_ns: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    resident_rows: AtomicU64,
    capacity_rows: AtomicU64,
    cache_bytes: AtomicU64,
    resident_scale_bytes: AtomicU64,
    disk_reads: AtomicU64,
    disk_bytes: AtomicU64,
    disk_plan_ns: AtomicU64,
    disk_submit_ns: AtomicU64,
    disk_wait_ns: AtomicU64,
    disk_complete_ns: AtomicU64,
    prefetch_rows_loaded: AtomicU64,
    prefetch_errors: AtomicU64,
}

impl Stats {
    fn record_gather(
        &self,
        count: u64,
        outcome: GatherOutcome,
        ram_ns: u64,
        cache_ns: u64,
        disk_ns: u64,
    ) {
        let outcome_counter = match outcome {
            GatherOutcome::Ram => &self.gathers_ram,
            GatherOutcome::Cache => &self.gathers_cache,
            GatherOutcome::Disk => &self.gathers_disk,
            GatherOutcome::Mixed => &self.gathers_mixed,
        };
        outcome_counter.fetch_add(count, Ordering::Relaxed);
        if ram_ns != 0 {
            self.gather_ram_ns.fetch_add(ram_ns, Ordering::Relaxed);
        }
        if cache_ns != 0 {
            self.gather_cache_ns.fetch_add(cache_ns, Ordering::Relaxed);
        }
        if disk_ns != 0 {
            self.gather_disk_ns.fetch_add(disk_ns, Ordering::Relaxed);
        }
    }

    #[cfg(test)]
    fn total_gathers(&self) -> u64 {
        self.gathers_ram
            .load(Ordering::Relaxed)
            .saturating_add(self.gathers_cache.load(Ordering::Relaxed))
            .saturating_add(self.gathers_disk.load(Ordering::Relaxed))
            .saturating_add(self.gathers_mixed.load(Ordering::Relaxed))
    }

    #[cfg(test)]
    fn total_gather_ns(&self) -> u64 {
        self.gather_ram_ns
            .load(Ordering::Relaxed)
            .saturating_add(self.gather_cache_ns.load(Ordering::Relaxed))
            .saturating_add(self.gather_disk_ns.load(Ordering::Relaxed))
    }

    #[cfg(all(test, feature = "server"))]
    pub(crate) fn record_for_test(
        &self,
        gathers: u64,
        cache_bytes: u64,
        prefetch_rows_loaded: u64,
        prefetch_errors: u64,
    ) {
        self.gathers_ram.store(gathers, Ordering::Relaxed);
        self.gathers_cache.store(0, Ordering::Relaxed);
        self.gathers_disk.store(0, Ordering::Relaxed);
        self.gathers_mixed.store(0, Ordering::Relaxed);
        self.cache_bytes.store(cache_bytes, Ordering::Relaxed);
        self.prefetch_rows_loaded
            .store(prefetch_rows_loaded, Ordering::Relaxed);
        self.prefetch_errors
            .store(prefetch_errors, Ordering::Relaxed);
    }

    #[cfg(all(test, feature = "server"))]
    pub(crate) fn record_gather_breakdown_for_test(
        &self,
        [ram, cache, disk, mixed]: [u64; 4],
        [ram_ns, cache_ns, disk_ns]: [u64; 3],
    ) {
        self.record_gather(ram, GatherOutcome::Ram, ram_ns, 0, 0);
        self.record_gather(cache, GatherOutcome::Cache, 0, cache_ns, 0);
        self.record_gather(disk, GatherOutcome::Disk, 0, 0, disk_ns);
        self.record_gather(mixed, GatherOutcome::Mixed, 0, 0, 0);
    }

    #[cfg(all(test, feature = "server"))]
    pub(crate) fn render(&self, text: &mut String) {
        Self::render_iter(std::iter::once(self), text);
    }

    #[cfg(feature = "server")]
    pub(crate) fn render_all(stores: &[Arc<Self>], text: &mut String) {
        if stores.is_empty() {
            return;
        }
        Self::render_iter(stores.iter().map(Arc::as_ref), text);
    }

    #[cfg(feature = "server")]
    fn render_iter<'a>(stores: impl Iterator<Item = &'a Self> + Clone, text: &mut String) {
        type Field = fn(&Stats) -> &AtomicU64;
        let (mut ram_gathers, mut cache_gathers, mut disk_gathers, mut mixed_gathers) =
            (0u64, 0u64, 0u64, 0u64);
        let (mut ram_ns, mut cache_ns, mut disk_ns) = (0u64, 0u64, 0u64);
        for stats in stores.clone() {
            ram_gathers = ram_gathers.saturating_add(stats.gathers_ram.load(Ordering::Relaxed));
            cache_gathers =
                cache_gathers.saturating_add(stats.gathers_cache.load(Ordering::Relaxed));
            disk_gathers = disk_gathers.saturating_add(stats.gathers_disk.load(Ordering::Relaxed));
            mixed_gathers =
                mixed_gathers.saturating_add(stats.gathers_mixed.load(Ordering::Relaxed));
            ram_ns = ram_ns.saturating_add(stats.gather_ram_ns.load(Ordering::Relaxed));
            cache_ns = cache_ns.saturating_add(stats.gather_cache_ns.load(Ordering::Relaxed));
            disk_ns = disk_ns.saturating_add(stats.gather_disk_ns.load(Ordering::Relaxed));
        }
        let total_gathers = ram_gathers
            .saturating_add(cache_gathers)
            .saturating_add(disk_gathers)
            .saturating_add(mixed_gathers);
        let total_gather_ns = ram_ns.saturating_add(cache_ns).saturating_add(disk_ns);
        let _ = writeln!(
            text,
            "# HELP flare_engram_gathers_total Embedding row gathers, excluding the wait for GPU-produced IDs.
# TYPE flare_engram_gathers_total counter
flare_engram_gathers_total {total_gathers}
# HELP flare_engram_gather_nanoseconds_total Wall time staging embedding row gathers before signaling readiness, excluding deferred row-cache insertion.
# TYPE flare_engram_gather_nanoseconds_total counter
flare_engram_gather_nanoseconds_total {total_gather_ns}"
        );
        for (name, kind, help, field) in [
            (
                "row_cache_hits_total",
                "counter",
                "Cached row hits; duplicate IDs within one gather count once.",
                (|s: &Self| &s.hits) as Field,
            ),
            (
                "row_cache_misses_total",
                "counter",
                "Cached row misses; duplicate IDs within one gather count once.",
                (|s: &Self| &s.misses) as Field,
            ),
            (
                "row_cache_evictions_total",
                "counter",
                "Resident rows replaced by other row IDs.",
                (|s: &Self| &s.evictions) as Field,
            ),
            (
                "row_cache_resident_rows",
                "gauge",
                "Rows held in the embedding row cache.",
                (|s: &Self| &s.resident_rows) as Field,
            ),
            (
                "row_cache_capacity_rows",
                "gauge",
                "Maximum rows held in the embedding row cache.",
                (|s: &Self| &s.capacity_rows) as Field,
            ),
            (
                "row_cache_bytes",
                "gauge",
                "Allocated embedding row payload, usage counters, index and bounded miss workspace bytes.",
                (|s: &Self| &s.cache_bytes) as Field,
            ),
            (
                "resident_scale_bytes",
                "gauge",
                "Resident scale-plane allocation bytes for disk-backed embedding tables, separate from the row cache.",
                (|s: &Self| &s.resident_scale_bytes) as Field,
            ),
            (
                "disk_reads_total",
                "counter",
                "Direct-I/O embedding read requests queued.",
                (|s: &Self| &s.disk_reads) as Field,
            ),
            (
                "disk_bytes_total",
                "counter",
                "Bytes requested by direct-I/O embedding reads.",
                (|s: &Self| &s.disk_bytes) as Field,
            ),
            (
                "disk_plan_nanoseconds_total",
                "counter",
                "Wall time building, sorting and coalescing disk row reads.",
                (|s: &Self| &s.disk_plan_ns) as Field,
            ),
            (
                "disk_submit_nanoseconds_total",
                "counter",
                "Cumulative worker wall time preparing and issuing disk read batches; Linux kernel submission is included in wait time.",
                (|s: &Self| &s.disk_submit_ns) as Field,
            ),
            (
                "disk_wait_nanoseconds_total",
                "counter",
                "Cumulative worker wall time in disk completion waits, including Linux io_uring submission.",
                (|s: &Self| &s.disk_wait_ns) as Field,
            ),
            (
                "disk_complete_nanoseconds_total",
                "counter",
                "Cumulative worker wall time processing disk completions and copying rows, excluding completion waits.",
                (|s: &Self| &s.disk_complete_ns) as Field,
            ),
            (
                "prefetch_rows_loaded_total",
                "counter",
                "Row-cache misses loaded from disk by advisory warming before a real gather requested them.",
                (|s: &Self| &s.prefetch_rows_loaded) as Field,
            ),
            (
                "prefetch_errors_total",
                "counter",
                "Disk errors ignored by advisory warming; real gathers still report storage failures.",
                (|s: &Self| &s.prefetch_errors) as Field,
            ),
        ] {
            let total = stores.clone().fold(0u64, |acc, stats| {
                acc.saturating_add(field(stats).load(Ordering::Relaxed))
            });
            let _ = writeln!(
                text,
                "# HELP flare_engram_{name} {help}\n# TYPE flare_engram_{name} {kind}\nflare_engram_{name} {total}"
            );
        }
        let _ = writeln!(
            text,
            "# HELP flare_engram_gather_source_nanoseconds_total Wall time staging foreground embedding row gathers before signaling readiness by delivery phase: ram (resident tables and uncached padding-only gathers), cache (row-cache lookup and hit staging), and disk (foreground disk fetches and miss staging, including resident scale copies for disk-fetched rows). Excludes advisory warming and deferred row-cache insertion; sums to flare_engram_gather_nanoseconds_total for tables owned by this process.\n# TYPE flare_engram_gather_source_nanoseconds_total counter"
        );
        for (source, total) in [("ram", ram_ns), ("cache", cache_ns), ("disk", disk_ns)] {
            let _ = writeln!(
                text,
                "flare_engram_gather_source_nanoseconds_total{{source=\"{source}\"}} {total}"
            );
        }
        let _ = writeln!(
            text,
            "# HELP flare_engram_gather_outcomes_total Foreground embedding row gathers by delivery outcome: ram (resident tables or uncached padding-only gathers), cache (row-cache hits without disk reads, or cached padding-only gathers), disk (disk reads without row-cache hits), and mixed (row-cache hits and disk reads in the same gather or coalesced multi-lane batch). Sums to flare_engram_gathers_total for tables owned by this process.\n# TYPE flare_engram_gather_outcomes_total counter"
        );
        for (outcome, total) in [
            ("ram", ram_gathers),
            ("cache", cache_gathers),
            ("disk", disk_gathers),
            ("mixed", mixed_gathers),
        ] {
            let _ = writeln!(
                text,
                "flare_engram_gather_outcomes_total{{outcome=\"{outcome}\"}} {total}"
            );
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Storage {
    /// Serve embedding tables from disk, greedily retaining complete logical tables in host RAM
    /// in ascending `(layer, event)` order while they fit inside the embedding cache budget and
    /// using any remaining budget for the disk row cache.
    #[default]
    Disk,
    Ram,
}

/// Format a byte threshold rounded up to display precision so copying the printed size into
/// `--embedding-table-cache-size` is accepted by `parse_size` and guaranteed to meet or exceed
/// `bytes`.
pub fn format_promotion_threshold(bytes: u64) -> String {
    const KIB: u128 = 1 << 10;
    const MIB: u128 = 1 << 20;
    const GIB: u128 = 1 << 30;
    let value = bytes as u128;
    if value >= GIB {
        let hundredths = (value * 100).div_ceil(GIB);
        format!("{}.{:02} GiB", hundredths / 100, hundredths % 100)
    } else if value >= MIB {
        let tenths = (value * 10).div_ceil(MIB);
        if tenths >= 10_240 {
            "1.00 GiB".to_string()
        } else {
            format!("{}.{} MiB", tenths / 10, tenths % 10)
        }
    } else if value >= KIB {
        let kib = value.div_ceil(KIB);
        if kib >= 1024 {
            "1.0 MiB".to_string()
        } else {
            format!("{kib} KiB")
        }
    } else {
        bytes.to_string()
    }
}

/// Summary of whole-table RAM promotion across local auxiliary embedding rank groups.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngramPromotionSummary {
    /// Number of auxiliary embedding tables kept fully in RAM across local rank groups.
    pub resident_tables: usize,
    /// Total auxiliary embedding tables across local rank groups (`0` when the core has none).
    pub total_tables: usize,
    /// Next `--embedding-table-cache-size` budget threshold that promotes strictly more tables
    /// into RAM under the current scale-residency setting, or `None` when all tables are resident.
    pub next_promotion_bytes: Option<u64>,
    /// Minimum `--embedding-table-cache-size` budget needed to promote every local embedding table
    /// into RAM under the current scale-residency setting (`0` when the core has none).
    pub all_tables_ram_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TableStoragePlan {
    pub(crate) resident: bool,
    pub(crate) cache_bytes: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct GroupsStoragePlan {
    pub(crate) group_plans: Vec<Vec<TableStoragePlan>>,
    pub(crate) promotion: EngramPromotionSummary,
    pub(crate) resident_bytes: u64,
    pub(crate) cache_bytes: u64,
}

fn logical_table_promo_bytes(
    groups: &[(Index, Vec<usize>)],
    slots: &[(usize, usize)],
    resident_scales: bool,
) -> Result<u64> {
    let mut slot_promo = 0u64;
    for &(group_idx, table_idx) in slots {
        let table = &groups[group_idx].0.tables[table_idx];
        let weight_bytes = table.planes.weights.resident_bytes()? as u64;
        let scale_bytes = match &table.planes.scales {
            Some(plane) if !resident_scales => plane.resident_bytes()? as u64,
            _ => 0,
        };
        let table_promo = weight_bytes
            .checked_add(scale_bytes)
            .ok_or("resident embedding tables exceed the memory budget")?;
        slot_promo = slot_promo
            .checked_add(table_promo)
            .ok_or("resident embedding tables exceed the memory budget")?;
    }
    Ok(slot_promo)
}

/// Return the smallest atomic logical-table `(layer, event)` promotion cost across `groups`
/// under `resident_scales` (matching [`plan_groups_storage`]).
pub(crate) fn smallest_logical_table_promo_bytes(
    groups: &[(Index, Vec<usize>)],
    resident_scales: bool,
) -> Result<u64> {
    let mut logical_tables: std::collections::BTreeMap<(u32, &str), Vec<(usize, usize)>> =
        std::collections::BTreeMap::new();
    for (group_idx, (index, _)) in groups.iter().enumerate() {
        for (table_idx, table) in index.tables.iter().enumerate() {
            logical_tables
                .entry((table.layer, table.event.as_str()))
                .or_default()
                .push((group_idx, table_idx));
        }
    }
    let mut smallest: Option<u64> = None;
    for slots in logical_tables.values() {
        let promo = logical_table_promo_bytes(groups, slots, resident_scales)?;
        if promo > 0 {
            smallest = Some(smallest.map_or(promo, |cur| cur.min(promo)));
        }
    }
    Ok(smallest.unwrap_or(0))
}

pub(crate) fn plan_groups_storage(
    groups: &[(Index, Vec<usize>)],
    group_tokens: &[usize],
    storage: Storage,
    cache_bytes: u64,
    resident_scales: bool,
    max_disk_row_cache_bytes: Option<u64>,
) -> Result<GroupsStoragePlan> {
    if groups.len() != group_tokens.len() {
        return Err("embedding group token capacity count mismatch".into());
    }
    let total_tables: usize = groups.iter().map(|(index, _)| index.tables.len()).sum();
    if storage == Storage::Ram {
        if cache_bytes != 0 {
            return Err("embedding row cache requires disk table storage".into());
        }
        let mut resident_bytes = 0u64;
        let group_plans = groups
            .iter()
            .map(|(index, _)| {
                for table in &index.tables {
                    resident_bytes = resident_bytes
                        .checked_add(table.planes.weights.resident_bytes()? as u64)
                        .ok_or("resident embedding tables exceed the memory budget")?;
                    if let Some(scale_plane) = &table.planes.scales {
                        resident_bytes = resident_bytes
                            .checked_add(scale_plane.resident_bytes()? as u64)
                            .ok_or("resident embedding tables exceed the memory budget")?;
                    }
                }
                Ok(vec![
                    TableStoragePlan {
                        resident: true,
                        cache_bytes: 0,
                    };
                    index.tables.len()
                ])
            })
            .collect::<Result<Vec<_>>>()?;
        return Ok(GroupsStoragePlan {
            group_plans,
            promotion: EngramPromotionSummary {
                resident_tables: total_tables,
                total_tables,
                next_promotion_bytes: None,
                all_tables_ram_bytes: resident_bytes,
            },
            resident_bytes,
            cache_bytes: 0,
        });
    }

    let mut group_plans: Vec<Vec<TableStoragePlan>> = groups
        .iter()
        .map(|(index, _)| {
            vec![
                TableStoragePlan {
                    resident: false,
                    cache_bytes: 0,
                };
                index.tables.len()
            ]
        })
        .collect();

    // Storage::Disk: greedily promote complete logical tables atomically across all local
    // groups in ascending `(layer, event)` order while they fit inside `cache_bytes`, so
    // partitioned TP ranks stay symmetric and no surplus is stranded across unequal shards.
    let mut logical_tables: std::collections::BTreeMap<(u32, &str), Vec<(usize, usize)>> =
        std::collections::BTreeMap::new();
    for (group_idx, (index, _)) in groups.iter().enumerate() {
        for (table_idx, table) in index.tables.iter().enumerate() {
            logical_tables
                .entry((table.layer, table.event.as_str()))
                .or_default()
                .push((group_idx, table_idx));
        }
    }
    let mut logical_entries: Vec<(Vec<(usize, usize)>, u64)> =
        Vec::with_capacity(logical_tables.len());
    let mut all_tables_ram_bytes = 0u64;
    for slots in logical_tables.into_values() {
        let slot_promo = logical_table_promo_bytes(groups, &slots, resident_scales)?;
        all_tables_ram_bytes = all_tables_ram_bytes
            .checked_add(slot_promo)
            .ok_or("resident embedding tables exceed the memory budget")?;
        logical_entries.push((slots, slot_promo));
    }

    let mut remaining = cache_bytes;
    let mut resident_tables = 0usize;
    let mut promoted_logical = 0usize;
    let mut promoted_promo_bytes = 0u64;
    let mut unpromoted_promos = Vec::new();
    for (slots, slot_promo) in &logical_entries {
        if *slot_promo > 0 && remaining >= *slot_promo {
            for &(group_idx, table_idx) in slots {
                group_plans[group_idx][table_idx].resident = true;
                resident_tables += 1;
            }
            promoted_logical += 1;
            promoted_promo_bytes = promoted_promo_bytes
                .checked_add(*slot_promo)
                .ok_or("resident embedding tables exceed the memory budget")?;
            remaining -= *slot_promo;
        } else if *slot_promo > 0 {
            unpromoted_promos.push(*slot_promo);
        }
    }
    if let Some(cap) = max_disk_row_cache_bytes {
        remaining = remaining.min(cap);
    }

    let next_promotion_bytes = if unpromoted_promos.is_empty() {
        None
    } else {
        unpromoted_promos.sort_unstable();
        unpromoted_promos.dedup();
        let mut found = None;
        for extra in unpromoted_promos {
            let Some(candidate) = promoted_promo_bytes.checked_add(extra) else {
                continue;
            };
            let mut sim_remaining = candidate;
            let mut sim_logical = 0usize;
            let mut sim_shards = 0usize;
            for (slots, slot_promo) in &logical_entries {
                if *slot_promo > 0 && sim_remaining >= *slot_promo {
                    sim_logical += 1;
                    sim_shards += slots.len();
                    sim_remaining -= *slot_promo;
                }
            }
            if sim_logical > promoted_logical && sim_shards > resident_tables {
                found = Some(candidate);
                break;
            }
        }
        found
    };

    // Distribute leftover budget proportionally across unpromoted disk tables. When at least one
    // table was promoted, drop any unpromoted table whose proportional leftover falls below
    // `CachedReader`'s exact minimum (leaving it uncached on disk and redistributing the surplus
    // to remaining tables) so promotion thresholds never create a startup-failure cliff.
    let mut eligible = Vec::new();
    for (group_idx, plans) in group_plans.iter().enumerate() {
        for (table_idx, plan) in plans.iter().enumerate() {
            if !plan.resident {
                eligible.push((group_idx, table_idx));
            }
        }
    }
    if remaining > 0 && !eligible.is_empty() {
        loop {
            let disk_total: u128 = eligible
                .iter()
                .map(|&(g, t)| groups[g].0.tables[t].planes.total_nbytes())
                .sum::<u128>()
                .max(1);
            let mut shares = Vec::with_capacity(eligible.len());
            for &(g, t) in &eligible {
                let bytes = groups[g].0.tables[t].planes.total_nbytes();
                let share = usize::try_from(remaining as u128 * bytes / disk_total)
                    .map_err(|_| "embedding row cache exceeds host address range")?;
                shares.push((g, t, share));
            }
            if resident_tables == 0 {
                for (g, t, share) in shares {
                    group_plans[g][t].cache_bytes = share;
                }
                break;
            }
            let mut next_eligible = Vec::with_capacity(eligible.len());
            let mut dropped_any = false;
            for &(g, t, share) in &shares {
                let table = &groups[g].0.tables[t];
                let max_rows = group_tokens[g]
                    .checked_mul(table.heads)
                    .ok_or("embedding row capacity exceeds host range")?;
                if share > 0 && reader::CachedReader::supports_budget(&table.planes, share, max_rows)
                {
                    next_eligible.push((g, t));
                } else {
                    dropped_any = true;
                }
            }
            if !dropped_any {
                for (g, t, share) in shares {
                    group_plans[g][t].cache_bytes = share;
                }
                break;
            }
            if next_eligible.is_empty() {
                break;
            }
            eligible = next_eligible;
        }
    }

    let mut resident_bytes = 0u64;
    let mut total_cache_bytes = 0u64;
    for ((index, _), plans) in groups.iter().zip(&group_plans) {
        for (table, plan) in index.tables.iter().zip(plans) {
            if plan.resident {
                resident_bytes = resident_bytes
                    .checked_add(table.planes.weights.resident_bytes()? as u64)
                    .ok_or("resident embedding tables exceed the memory budget")?;
                if let Some(scale_plane) = &table.planes.scales {
                    resident_bytes = resident_bytes
                        .checked_add(scale_plane.resident_bytes()? as u64)
                        .ok_or("resident embedding tables exceed the memory budget")?;
                }
            } else {
                if resident_scales
                    && let Some(scale_plane) = &table.planes.scales
                {
                    resident_bytes = resident_bytes
                        .checked_add(scale_plane.resident_bytes()? as u64)
                        .ok_or("resident embedding tables exceed the memory budget")?;
                }
                total_cache_bytes = total_cache_bytes
                    .checked_add(plan.cache_bytes as u64)
                    .ok_or("embedding row cache exceeds the memory budget")?;
            }
        }
    }

    Ok(GroupsStoragePlan {
        group_plans,
        promotion: EngramPromotionSummary {
            resident_tables,
            total_tables,
            next_promotion_bytes,
            all_tables_ram_bytes,
        },
        resident_bytes,
        cache_bytes: total_cache_bytes,
    })
}

#[cfg(test)]
pub(crate) fn plan_table_storage(
    tables: &[Table],
    max_tokens: usize,
    storage: Storage,
    cache_bytes: u64,
    resident_scales: bool,
) -> Result<Vec<TableStoragePlan>> {
    let groups = [(
        Index {
            tables: tables.to_vec(),
        },
        vec![0usize],
    )];
    let mut planned = plan_groups_storage(
        &groups,
        &[max_tokens],
        storage,
        cache_bytes,
        resident_scales,
        None,
    )?;
    Ok(planned.group_plans.pop().unwrap_or_default())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Table {
    pub(crate) layer: u32,
    pub(crate) planes: Planes,
    /// Owning partition rank (`None` for shared tables); keeps partitioned delivery groups distinct.
    pub(crate) partition: Option<usize>,
    pub(crate) heads: usize,
    /// True when each rank stages only its own local head subset (e.g. 8 of 24 heads on TP3),
    /// so every rank publishes distinct row IDs and receives its own staging frames even when
    /// reading from a shared unpartitioned host table.
    pub(crate) per_rank: bool,
    pub(crate) weights: String,
    pub(crate) scales: Option<String>,
    pub(crate) hashes: String,
    pub(crate) event: String,
    pub(crate) request: Option<String>,
    pub(crate) prefetch: Option<(String, usize)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Index {
    pub(crate) tables: Vec<Table>,
}

impl Index {
    /// Two ranks share one delivery group only when every table matches in
    /// planes, bindings, and partition ownership (`Table::partition`).
    pub(crate) fn shares_delivery_with(&self, other: &Self) -> bool {
        self == other
    }
}

impl Table {
    fn staging_payload_bytes(&self, max_tokens: usize) -> Result<usize> {
        self.planes
            .iter()
            .try_fold(0usize, |total, plane| total.checked_add(plane.row_bytes))
            .and_then(|bytes| bytes.checked_mul(self.heads))
            .and_then(|bytes| bytes.checked_mul(max_tokens))
            .ok_or_else(|| "embedding staging exceeds host range".into())
    }
}

pub(crate) fn staging_bytes(index: &Index, max_tokens: usize, ranks: usize) -> Result<u64> {
    index.tables.iter().try_fold(0u64, |total, table| {
        let lanes = if table.per_rank { ranks.max(1) } else { 1 } as u64;
        let payload = table.staging_payload_bytes(max_tokens)? as u64;
        payload
            .checked_add(4)
            .and_then(|bytes| bytes.checked_mul(STAGING_FRAMES as u64))
            .and_then(|bytes| bytes.checked_mul(lanes))
            .and_then(|bytes| total.checked_add(bytes))
            .ok_or_else(|| "embedding staging exceeds the memory budget".into())
    })
}

pub(crate) fn prefetch_queue_bytes(index: &Index, ranks: usize) -> Result<u64> {
    prefetch_queue_bytes_filtered(index, ranks, None)
}

pub(crate) fn prefetch_queue_bytes_filtered(
    index: &Index,
    ranks: usize,
    plans: Option<&[TableStoragePlan]>,
) -> Result<u64> {
    if let Some(plans) = plans
        && plans.len() != index.tables.len()
    {
        return Err("embedding table plan count mismatch".into());
    }
    index
        .tables
        .iter()
        .enumerate()
        .filter(|&(idx, _)| {
            plans.is_none_or(|p| !p[idx].resident && p[idx].cache_bytes > 0)
        })
        .try_fold(0u64, |total, (_, table)| {
            let lanes = if table.per_rank { ranks.max(1) } else { 1 } as u64;
            let queue = table
                .prefetch
                .as_ref()
                .map_or(0u64, |&(_, cap)| cap as u64)
                .checked_mul(lanes)
                .and_then(|rows| rows.checked_mul(std::mem::size_of::<i64>() as u64))
                .ok_or("embedding prefetch queue exceeds the memory budget")?;
            total
                .checked_add(queue)
                .ok_or_else(|| "embedding prefetch queue exceeds the memory budget".into())
        })
}

/// Abstract staging frame interface shared between production pinned-host CUDA staging
/// (`Staging`) and CPU-only worker unit tests (`TestStaging`) so unit tests execute the
/// real production per-rank and multi-lane worker loops directly.
trait StagingSlot: Sync {
    fn data_ptr(&self) -> *mut u8;
    fn data_bytes(&self) -> usize;
    fn signal(&self, generation: u32);
    fn error(&self) -> &Mutex<Option<Error>>;
}

struct Staging {
    data: PinnedHost,
    ready: PinnedHost,
    error: Mutex<Option<Error>>,
}

impl Staging {
    fn signal(&self, generation: u32) {
        unsafe { &*(self.ready.address() as *const AtomicU32) }.store(generation, Ordering::Release);
    }
}

impl StagingSlot for Staging {
    fn data_ptr(&self) -> *mut u8 {
        self.data.address() as *mut u8
    }

    fn data_bytes(&self) -> usize {
        self.data.bytes().len()
    }

    fn signal(&self, generation: u32) {
        Staging::signal(self, generation);
    }

    fn error(&self) -> &Mutex<Option<Error>> {
        &self.error
    }
}

#[cfg(test)]
struct TestStaging {
    data: usize,
    data_bytes: usize,
    ready: AtomicU32,
    error: Mutex<Option<Error>>,
}

#[cfg(test)]
impl TestStaging {
    fn new(buf: &mut [u8]) -> Self {
        Self {
            data: buf.as_mut_ptr() as usize,
            data_bytes: buf.len(),
            ready: AtomicU32::new(0),
            error: Mutex::new(None),
        }
    }
}

#[cfg(test)]
impl StagingSlot for TestStaging {
    fn data_ptr(&self) -> *mut u8 {
        self.data as *mut u8
    }

    fn data_bytes(&self) -> usize {
        self.data_bytes
    }

    fn signal(&self, generation: u32) {
        self.ready.store(generation, Ordering::Release);
    }

    fn error(&self) -> &Mutex<Option<Error>> {
        &self.error
    }
}

#[derive(Clone, Copy)]
struct AdvisoryMailbox {
    address: usize,
    count: usize,
    flag: usize,
    max_rows: usize,
}

impl AdvisoryMailbox {
    /// Snapshot advisory row IDs published for `sequence` into `out`.
    fn append_snapshot(self, sequence: u64, out: &mut Vec<i64>) {
        let ready = unsafe { &*(self.flag as *const AtomicU64) };
        if ready.load(Ordering::Acquire) != sequence {
            return;
        }
        let raw_count = unsafe { std::ptr::read_volatile(self.count as *const i64) };
        if raw_count <= 0 {
            return;
        }
        let count = (raw_count as usize).min(self.max_rows);
        let slice = unsafe { std::slice::from_raw_parts(self.address as *const i64, count) };
        out.extend_from_slice(slice);
    }

    #[cfg(test)]
    fn snapshot(self, sequence: u64, out: &mut Vec<i64>) {
        out.clear();
        self.append_snapshot(sequence, out);
    }
}

enum Requests {
    Host(Vec<i64>),
    Device {
        address: usize,
        flag: usize,
        sequence: u64,
        rows: usize,
        advisory: Option<AdvisoryMailbox>,
    },
}
impl Requests {
    /// Borrow the GPU-published mailbox sequence flag and target sequence when backed by device memory.
    fn device_flag(&self) -> Option<(&AtomicU64, u64)> {
        match self {
            Self::Host(_) => None,
            // SAFETY: `flag` is the 8-byte-aligned mapped host mailbox sequence word retained by
            // `Transfers` until workers drain on close (or a live `AtomicU64` in tests).
            Self::Device { flag, sequence, .. } => {
                Some((unsafe { &*(*flag as *const AtomicU64) }, *sequence))
            }
        }
    }
    /// Whether `read` would return without waiting for the graph to publish its ids.
    fn ready(&self) -> bool {
        match self.device_flag() {
            None => true,
            Some((flag, sequence)) => flag.load(Ordering::Acquire) == sequence,
        }
    }
    fn rows(&self) -> usize {
        match self {
            Self::Host(ids) => ids.len(),
            Self::Device { rows, .. } => *rows,
        }
    }
    fn is_ready(&self, cancelled: &AtomicBool) -> bool {
        if cancelled.load(Ordering::Acquire) {
            return true;
        }
        self.ready()
    }
    #[cfg(test)]
    fn read(self, cancelled: &AtomicBool) -> Result<Vec<i64>> {
        let mut out = Vec::new();
        self.read_into(cancelled, &mut out)?;
        Ok(out)
    }

    fn read_into(self, cancelled: &AtomicBool, out: &mut Vec<i64>) -> Result<()> {
        match self {
            Self::Host(ids) => {
                out.clear();
                out.extend_from_slice(&ids);
                Ok(())
            }
            Self::Device {
                address,
                flag,
                sequence,
                rows,
                ..
            } => {
                // SAFETY: in serving, `flag` is the last 8-byte slot of the table's request mailbox,
                // a mapped pinned host buffer of the bound graph that `Transfers` resolves with
                // `Stream::host_address` and checks against the staged capacity; the graph outlives
                // every queued job. That memory is Normal and CPU-coherent with the GPU. Tests pass
                // a live AtomicU64.
                let ready = unsafe { &*(flag as *const AtomicU64) };
                let mut spins = 0u32;
                loop {
                    let seen = ready.load(Ordering::Acquire);
                    if seen == sequence {
                        break;
                    }
                    if cancelled.load(Ordering::Acquire) {
                        return Err("n-gram request cancelled".into());
                    }
                    wait_published_u64(ready, seen, &mut spins);
                }
                out.clear();
                out.extend_from_slice(unsafe {
                    std::slice::from_raw_parts(address as *const i64, rows)
                });
                Ok(())
            }
        }
    }
}

/// Bounded hardware-wait timer (microseconds) for single-lane mailbox and mapped-host waits.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
const ENGRAM_MWAITX_LIMIT_US: u64 = 100;
/// Short spin rounds before entering hardware `MWAITX`/`UMWAIT` so imminent mailbox publishes
/// return without arming a monitor while still avoiding 4096-round spin heat.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
const ENGRAM_HW_WAIT_SPIN_ROUNDS: u32 = 64;
/// Bounded hardware-wait timer (microseconds) for coalesced multi-lane mailbox waits so sibling
/// lanes and cancellation are observed promptly even if the earliest lane arrives slightly later.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
const MULTI_LANE_MWAITX_LIMIT_US: u64 = 5;

/// Coalesce spin window (microseconds) for multi-lane disk Engram batching.
/// Sibling TP GPUs publish their mailbox flags within ~0.5 us of each other; 5 us captures
/// all sibling ranks cleanly while bounding partial-arrival overhead.
const ENGRAM_DISK_COALESCE_US: u64 = 5;

const STAGING_FRAMES: usize = 2;
const SPIN_ROUNDS: u32 = 1 << 12;

/// Low-latency readiness wait backoff: bounded spin followed by `thread::yield_now()`
/// (no `thread::sleep`, avoiding OS timer-slack wakeup quantization on the per-step path).
#[inline]
fn wait_backoff(spins: &mut u32) {
    if *spins < SPIN_ROUNDS {
        std::hint::spin_loop();
        *spins += 1;
    } else {
        thread::yield_now();
    }
}

/// Timer deadline of one `WFET` park in `wait_published_*`, in microseconds. Each park targets
/// this deadline and may return early; callers recheck readiness, cancellation and retirement on
/// return, subject to scheduling.
#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
const PUBLISHED_WAIT_LIMIT_US: u64 = 100;

/// Counter ticks of one `WFET` park in `wait_published_*`, or 0 when the readers yield instead:
/// parking needs FEAT_WFxT and a generic timer of at least 10 kHz (a `PUBLISHED_WAIT_LIMIT_US`
/// deadline of zero ticks would end every park at once). CNTFRQ is 32 bits wide, so the product
/// cannot overflow.
#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
fn published_park_ticks() -> u64 {
    use crate::execution::host_wait;
    if !host_wait::wfxt_available() {
        return 0;
    }
    host_wait::frequency() * PUBLISHED_WAIT_LIMIT_US / 1_000_000
}

/// Test-only count of the `wait_published_*` steps a thread takes after the spin phase.
#[cfg(test)]
#[derive(Default)]
struct PublishedProbe {
    steps: AtomicU64,
    /// Steps that took a hardware-wait park branch (`WFET` on aarch64, `MWAITX`/`UMWAIT` on x86_64).
    parks: AtomicU64,
}

#[cfg(test)]
thread_local! {
    static PUBLISHED_PROBE: std::cell::RefCell<Option<Arc<PublishedProbe>>> =
        const { std::cell::RefCell::new(None) };
}

/// Applies `count` to the current thread's `PublishedProbe`, if a test installed one.
#[cfg(test)]
fn probe_published(count: impl Fn(&PublishedProbe) -> u64) {
    PUBLISHED_PROBE.with(|probe| {
        if let Some(probe) = probe.borrow().as_deref() {
            count(probe);
        }
    });
}

/// Shared step of `wait_published_u64` and `wait_published_u32`. Spins like `wait_backoff` first.
/// After that, on Linux aarch64 with FEAT_WFxT and a generic timer of at least 10 kHz, it calls
/// `park` with the absolute deadline of one `WFET` park on the caller's word; elsewhere it yields.
#[inline]
fn published_wait_step(spins: &mut u32, park: impl FnOnce(u64)) {
    if *spins < SPIN_ROUNDS {
        std::hint::spin_loop();
        *spins += 1;
        return;
    }
    #[cfg(test)]
    probe_published(|probe| probe.steps.fetch_add(1, Ordering::Relaxed));
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    {
        let ticks = published_park_ticks();
        if ticks != 0 {
            #[cfg(test)]
            probe_published(|probe| probe.parks.fetch_add(1, Ordering::Relaxed));
            park(crate::execution::host_wait::ticks().saturating_add(ticks));
            return;
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
    let _ = park;
    thread::yield_now();
}

/// Shared Linux x86_64 hardware-wait fast path for `wait_published_u64` and `wait_published_u32`.
/// On bare-metal CPUs with AMD `MONITORX`/`MWAITX` or Intel `WAITPKG` (`UMONITOR`/`UMWAIT`),
/// spins briefly and then parks coherently on the mailbox word; returns `false` when hardware
/// wait is unavailable so callers fall back to `published_wait_step`.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[inline]
fn try_wait_published_x86(spins: &mut u32, park: impl FnOnce()) -> bool {
    if !crate::execution::host_wait::has_hw_wait() {
        return false;
    }
    if *spins < ENGRAM_HW_WAIT_SPIN_ROUNDS {
        std::hint::spin_loop();
        *spins += 1;
        return true;
    }
    #[cfg(test)]
    probe_published(|probe| {
        probe.steps.fetch_add(1, Ordering::Relaxed);
        probe.parks.fetch_add(1, Ordering::Relaxed)
    });
    park();
    true
}

/// One wait step for a 64-bit word the graph publishes from the GPU, after the caller saw `seen`.
/// Past the spin phase, where hardware parking is available (`WFET` on Linux aarch64 or
/// `MWAITX`/`UMWAIT` on Linux x86_64), it parks with the monitor armed on `word`; the park returns
/// at once if the whole word already differs from `seen`, and otherwise when a store may have
/// changed it or the bounded timeout passes. Elsewhere it yields. It never decides readiness: the
/// caller reloads the word with Acquire and rechecks cancellation after every step.
#[inline]
fn wait_published_u64(word: &AtomicU64, seen: u64, spins: &mut u32) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    if try_wait_published_x86(spins, || {
        let _ = crate::execution::host_wait::wait_u64_change(word, seen, ENGRAM_MWAITX_LIMIT_US);
    }) {
        return;
    }
    published_wait_step(spins, |deadline| {
        // SAFETY: `word` borrows a live AtomicU64, so it stays allocated for the call and is
        // naturally aligned; the callers document why it is Normal, CPU-coherent memory. The
        // step calls this only when WFxT is available. The park only delays the caller's next
        // Acquire load; the graph's publication protocol still orders the GPU's stores.
        #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
        unsafe {
            crate::execution::host_wait::wait_change_wfet_u64(word.as_ptr(), seen, deadline)
        };
        #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
        let _ = (word, seen, deadline);
    });
}

/// `wait_published_u64` for a 32-bit word.
#[inline]
fn wait_published_u32(word: &AtomicU32, seen: u32, spins: &mut u32) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    if try_wait_published_x86(spins, || {
        let _ = crate::execution::host_wait::wait_u32_change(word, seen, ENGRAM_MWAITX_LIMIT_US);
    }) {
        return;
    }
    published_wait_step(spins, |deadline| {
        // SAFETY: as in `wait_published_u64`, for a live, naturally aligned AtomicU32.
        #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
        unsafe {
            crate::execution::host_wait::wait_change_wfet(word.as_ptr(), seen, deadline)
        };
        #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
        let _ = (word, seen, deadline);
    });
}

/// Rows warmed per advisory disk micro-batch before re-checking for a ready real gather.
const WARM_BATCH_ROWS: usize = 1024;

struct WarmAccumulator {
    lanes: usize,
    all_lanes_mask: u32,
    current_sequence: u64,
    served_mask: u32,
    pending_warm: Vec<i64>,
    warm_cursor: usize,
}

impl WarmAccumulator {
    fn new(lanes: usize, prefetch_cap: usize) -> Self {
        debug_assert!(lanes >= 1 && lanes <= u32::BITS as usize);
        let all_lanes_mask = if lanes == u32::BITS as usize {
            u32::MAX
        } else {
            (1u32 << lanes) - 1
        };
        Self {
            lanes,
            all_lanes_mask,
            current_sequence: 0,
            served_mask: 0,
            pending_warm: Vec::with_capacity(prefetch_cap.saturating_mul(lanes)),
            warm_cursor: 0,
        }
    }

    fn begin_gather(&mut self, sequence: u64) {
        if sequence != self.current_sequence {
            self.current_sequence = sequence;
            self.served_mask = 0;
            self.pending_warm.clear();
            self.warm_cursor = 0;
        }
    }

    fn finish_gather(&mut self, sequence: u64, lane: usize, advisory: Option<(u64, AdvisoryMailbox)>) {
        if sequence != self.current_sequence {
            return;
        }
        debug_assert!(lane < self.lanes);
        self.served_mask |= 1u32 << lane;
        if let Some((adv_seq, mailbox)) = advisory {
            mailbox.append_snapshot(adv_seq, &mut self.pending_warm);
            self.warm_cursor = 0;
        }
    }

    fn clear(&mut self) {
        self.pending_warm.clear();
        self.warm_cursor = 0;
    }

    fn has_warm_work(&self) -> bool {
        self.warm_cursor < self.pending_warm.len()
            && (self.lanes <= 1 || self.served_mask == self.all_lanes_mask)
    }

    /// Abort stale prefill advisory warming when a newer decode-sized (or non-consecutive)
    /// sequence is already queued in `held`, preventing a large prefill warm batch from
    /// head-of-line blocking decode entry while preserving 2-frame pipelined lookahead
    /// warming between consecutive large prefill chunks.
    fn should_abort_for_held(&self, held: &[Job], decode_max_rows: usize) -> bool {
        if !self.has_warm_work() {
            return false;
        }
        held.iter().any(|job| {
            job.sequence > self.current_sequence
                && (job.requests.rows() <= decode_max_rows
                    || job.sequence > self.current_sequence.saturating_add(1))
        })
    }

    fn next_batch(&self, max_rows: usize) -> (&[i64], usize) {
        let batch = WARM_BATCH_ROWS.min(max_rows).max(1);
        let end = (self.warm_cursor + batch).min(self.pending_warm.len());
        (&self.pending_warm[self.warm_cursor..end], end)
    }

    fn advance(&mut self, end: usize) {
        self.warm_cursor = end;
        if self.warm_cursor >= self.pending_warm.len() {
            self.pending_warm.clear();
            self.warm_cursor = 0;
        }
    }
}

fn poison_layer<S: StagingSlot>(
    all_buffers: &[Arc<[S; STAGING_FRAMES]>],
    stop: &AtomicBool,
    error: Error,
) {
    for lane_buffers in all_buffers {
        for frame in lane_buffers.iter() {
            frame
                .error()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .get_or_insert_with(|| error.clone());
        }
    }
    stop.store(true, Ordering::Release);
}

struct Job {
    lane: usize,
    frame: usize,
    generation: u32,
    sequence: u64,
    requests: Requests,
}

fn commit_gathered_misses_to_error(
    reader: &mut reader::Reader,
    error: &Mutex<Option<Error>>,
    stop: &AtomicBool,
    on_panic: impl FnOnce(),
) {
    if stop.load(Ordering::Acquire) {
        reader.clear_pending_commit();
        return;
    }
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        reader.commit_misses();
    }))
    .is_err()
    {
        on_panic();
        error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get_or_insert_with(|| "Engram reader panicked".into());
        stop.store(true, Ordering::Release);
    }
}
#[derive(Clone, Copy, Default)]
struct State {
    sequence: u64,
    generation: u32,
    rows: usize,
    submitted: usize,
    completed: usize,
}
impl State {
    fn prepare(&mut self, rank: usize, sequence: u64, rows: usize, ranks: usize) -> Result<bool> {
        if sequence == 0 || rank >= ranks {
            return Err("invalid Engram submission identity".into());
        }
        let fresh = self.sequence != sequence;
        if fresh {
            if self.sequence > sequence
                || (self.sequence != 0 && self.completed != (1 << ranks) - 1)
            {
                return Err("Engram staging reused before all ranks completed".into());
            }
            *self = Self {
                sequence,
                generation: self.generation.wrapping_add(1),
                rows,
                submitted: 0,
                completed: 0,
            };
        }
        if self.rows != rows {
            return Err("ranks submitted different Engram row counts".into());
        }
        if self.submitted & (1 << rank) != 0 {
            return Err("rank submitted Engram generation twice".into());
        }
        self.submitted |= 1 << rank;
        Ok(fresh)
    }

    fn finish(&mut self, rank: usize, sequence: u64) -> Result<()> {
        if self.sequence != sequence || self.submitted & (1 << rank) == 0 {
            return Err("Engram completion does not match its submission".into());
        }
        if self.completed & (1 << rank) != 0 {
            return Err("rank completed Engram generation twice".into());
        }
        self.completed |= 1 << rank;
        Ok(())
    }
}

/// Host-accessible (`MAPPED_HOST`) destination registered by a rank's `Transfers::new`
/// when `engram_*_weights` and/or `engram_*_scales` live in mapped host memory rather
/// than device memory. Direct CPU delivery skips `cuMemcpyHtoDAsync_v2` onto host
/// destinations, avoiding CUDA's synchronous host-to-host stream drain deadlock.
#[derive(Clone)]
struct HostTarget {
    weights: Option<(usize, usize)>,
    scales: Option<(usize, usize)>,
    free_word: Arc<PinnedHost>,
    retired: Arc<AtomicBool>,
}

#[derive(Clone, Copy)]
struct HostTargetPtrs {
    weights: Option<(usize, usize)>,
    scales: Option<(usize, usize)>,
    free_word_ptr: usize,
}

impl HostTarget {
    fn ptrs(&self) -> HostTargetPtrs {
        HostTargetPtrs {
            weights: self.weights,
            scales: self.scales,
            free_word_ptr: self.free_word.address(),
        }
    }
}

struct DeliveryGuard<'a> {
    targets: &'a HostTargets,
}

impl Drop for DeliveryGuard<'_> {
    fn drop(&mut self) {
        let mut active = self
            .targets
            .active_deliveries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *active = active.saturating_sub(1);
        if *active == 0 {
            self.targets.idle_cv.notify_all();
        }
    }
}

/// Shared registry of per-rank `MAPPED_HOST` destinations for one Engram layer.
pub(super) struct HostTargets {
    per_rank: bool,
    any_registered: AtomicBool,
    ranks: Mutex<Vec<Option<HostTarget>>>,
    active_deliveries: Mutex<usize>,
    idle_cv: Condvar,
}

impl HostTargets {
    fn new(ranks: usize, per_rank: bool) -> Self {
        Self {
            per_rank,
            any_registered: AtomicBool::new(false),
            ranks: Mutex::new(vec![None; ranks]),
            active_deliveries: Mutex::new(0),
            idle_cv: Condvar::new(),
        }
    }

    fn register(&self, rank: usize, target: HostTarget) {
        let mut slots = self
            .ranks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if rank < slots.len() {
            if let Some(prev) = slots[rank].take() {
                prev.retired.store(true, Ordering::Release);
            }
            slots[rank] = Some(target);
            self.any_registered.store(true, Ordering::Release);
        }
    }

    fn unregister_and_drain(&self, rank: usize) {
        let removed = {
            let mut slots = self
                .ranks
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let prev = if rank < slots.len() {
                slots[rank].take()
            } else {
                None
            };
            let any = slots.iter().any(Option::is_some);
            self.any_registered.store(any, Ordering::Release);
            prev
        };
        if let Some(target) = removed {
            target.retired.store(true, Ordering::Release);
        }
        let mut active = self
            .active_deliveries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while *active > 0 {
            active = self
                .idle_cv
                .wait(active)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    fn begin_delivery(&self, lane: usize) -> Option<(Vec<HostTarget>, DeliveryGuard<'_>)> {
        if !self.any_registered.load(Ordering::Acquire) {
            return None;
        }
        {
            let mut active = self
                .active_deliveries
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *active += 1;
        }
        let guard = DeliveryGuard { targets: self };
        let targets: Vec<HostTarget> = {
            let slots = self
                .ranks
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if self.per_rank {
                slots.get(lane).and_then(Clone::clone).into_iter().collect()
            } else {
                slots.iter().filter_map(Clone::clone).collect()
            }
        };
        if targets.is_empty() {
            drop(guard);
            return None;
        }
        Some((targets, guard))
    }

    /// Acquire one `DeliveryGuard` covering multiple coalesced lanes in a single lock acquisition.
    fn begin_delivery_lanes(
        &self,
        lanes: &[usize],
    ) -> Option<(Vec<Vec<HostTarget>>, DeliveryGuard<'_>)> {
        if !self.any_registered.load(Ordering::Acquire) {
            return None;
        }
        {
            let mut active = self
                .active_deliveries
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *active += 1;
        }
        let guard = DeliveryGuard { targets: self };
        let per_lane: Vec<Vec<HostTarget>> = {
            let slots = self
                .ranks
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            lanes
                .iter()
                .map(|&lane| {
                    if self.per_rank {
                        slots.get(lane).and_then(Clone::clone).into_iter().collect()
                    } else {
                        slots.iter().filter_map(Clone::clone).collect()
                    }
                })
                .collect()
        };
        if per_lane.iter().all(Vec::is_empty) {
            drop(guard);
            return None;
        }
        Some((per_lane, guard))
    }
}

fn wait_host_target_free(
    free_word_ptr: usize,
    sequence: u64,
    stop: &AtomicBool,
    retired: Option<&AtomicBool>,
) -> Result<()> {
    let expected = sequence as u32;
    // SAFETY: in serving, `free_word_ptr` is the address of a host target's `free_word`, a mapped
    // `PinnedHost` word kept alive by the `Arc` in the target and in `Transfer::host_free`; that
    // memory is Normal and CPU-coherent with the GPU. Tests pass a live AtomicU32.
    let flag = unsafe { &*(free_word_ptr as *const AtomicU32) };
    let mut spins = 0u32;
    loop {
        let seen = flag.load(Ordering::Acquire);
        if seen != 0 && (seen.wrapping_sub(expected) as i32) >= 0 {
            return Ok(());
        }
        if stop.load(Ordering::Acquire) || retired.is_some_and(|r| r.load(Ordering::Acquire)) {
            return Err("n-gram request cancelled".into());
        }
        wait_published_u32(flag, seen, &mut spins);
    }
}

fn deliver_to_host_targets_ptrs_checked(
    targets: &[HostTargetPtrs],
    retired: &[&AtomicBool],
    sequence: u64,
    weights_bytes: usize,
    scales_bytes: usize,
    staging_output: &[u8],
    stop: &AtomicBool,
) -> Result<()> {
    if targets.is_empty() {
        return Ok(());
    }
    let required = weights_bytes
        .checked_add(scales_bytes)
        .ok_or("Engram host delivery size overflow")?;
    if staging_output.len() < required {
        return Err("Engram staging output smaller than plane delivery extents".into());
    }
    for (idx, target) in targets.iter().enumerate() {
        if let Some((_, cap)) = target.weights
            && weights_bytes > cap
        {
            return Err("Engram mapped-host weights buffer smaller than staged rows".into());
        }
        if let Some((_, cap)) = target.scales
            && scales_bytes > cap
        {
            return Err("Engram mapped-host scales buffer smaller than staged rows".into());
        }
        wait_host_target_free(
            target.free_word_ptr,
            sequence,
            stop,
            retired.get(idx).copied(),
        )?;
        unsafe {
            if let Some((dst, _)) = target.weights
                && weights_bytes > 0
            {
                std::ptr::copy_nonoverlapping(
                    staging_output.as_ptr(),
                    dst as *mut u8,
                    weights_bytes,
                );
            }
            if let Some((dst, _)) = target.scales
                && scales_bytes > 0
            {
                std::ptr::copy_nonoverlapping(
                    staging_output.as_ptr().add(weights_bytes),
                    dst as *mut u8,
                    scales_bytes,
                );
            }
        }
    }
    Ok(())
}

fn ranges_overlap(a_start: usize, a_len: usize, b_start: usize, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let Some(a_end) = a_start.checked_add(a_len) else {
        return true;
    };
    let Some(b_end) = b_start.checked_add(b_len) else {
        return true;
    };
    a_start < b_end && b_start < a_end
}

#[allow(clippy::too_many_arguments)]
fn gather_and_deliver_ptrs_checked(
    reader: &mut reader::Reader,
    planes: &Planes,
    ids: &[i64],
    staging_output: &mut [u8],
    targets: &[HostTargetPtrs],
    retired: &[&AtomicBool],
    sequence: u64,
    stop: &AtomicBool,
    direct_host_used: &mut bool,
) -> Result<bool> {
    let weights_bytes = ids
        .len()
        .checked_mul(planes.weights.row_bytes)
        .ok_or("Engram host delivery size overflow")?;
    let scales_bytes = ids
        .len()
        .checked_mul(planes.scale_row_bytes())
        .ok_or("Engram host delivery size overflow")?;
    // When a single MAPPED_HOST target owns every plane on a RAM-resident table (such as per-rank
    // compact TP3), wait for GPU `free_word` and gather directly into mapped-host buffers with
    // zero intermediate copy through `staging_output`.
    if reader.ram_planes().is_some()
        && let [target] = targets
        && let Some((w_dst, w_cap)) = target.weights
        && (planes.scales.is_none() || target.scales.is_some())
    {
        *direct_host_used = true;
        let required = weights_bytes
            .checked_add(scales_bytes)
            .ok_or("Engram host delivery size overflow")?;
        if staging_output.len() != required {
            return Err("Engram staging size differs from row count".into());
        }
        if weights_bytes > w_cap {
            return Err("Engram mapped-host weights buffer smaller than staged rows".into());
        }
        if let Some((_, s_cap)) = target.scales
            && scales_bytes > s_cap
        {
            return Err("Engram mapped-host scales buffer smaller than staged rows".into());
        }
        reader::validate_row_ids(planes, ids)?;
        let ptrs_valid = (weights_bytes == 0 || w_dst != 0)
            && match target.scales {
                Some((s_dst, _)) => {
                    (scales_bytes == 0 || s_dst != 0)
                        && !ranges_overlap(w_dst, weights_bytes, s_dst, scales_bytes)
                }
                None => true,
            };
        if ptrs_valid {
            if stop.load(Ordering::Acquire)
                || retired.first().is_some_and(|r| r.load(Ordering::Acquire))
            {
                return Err("n-gram request cancelled".into());
            }
            wait_host_target_free(
                target.free_word_ptr,
                sequence,
                stop,
                retired.first().copied(),
            )?;
            let out_weights = if weights_bytes == 0 {
                &mut [][..]
            } else {
                unsafe { std::slice::from_raw_parts_mut(w_dst as *mut u8, weights_bytes) }
            };
            let mut out_scales = if planes.scales.is_some() {
                let (s_dst, _) = target.scales.unwrap();
                Some(if scales_bytes == 0 {
                    &mut [][..]
                } else {
                    unsafe { std::slice::from_raw_parts_mut(s_dst as *mut u8, scales_bytes) }
                })
            } else {
                None
            };
            let gather_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                reader.gather_resident_split_with_sequence(
                    planes,
                    ids,
                    out_weights,
                    out_scales.as_deref_mut(),
                    sequence,
                )
            }))
            .unwrap_or_else(|_| Err("Engram reader panicked".into()));
            return match gather_result {
                Ok(pending) => {
                    std::sync::atomic::fence(Ordering::Release);
                    Ok(pending)
                }
                Err(error) => {
                    out_weights.fill(0);
                    if let Some(scales) = out_scales {
                        scales.fill(0);
                    }
                    std::sync::atomic::fence(Ordering::Release);
                    Err(error)
                }
            };
        }
        *direct_host_used = false;
    }
    let pending = reader.gather_into_output_with_sequence(planes, ids, staging_output, sequence)?;
    deliver_to_host_targets_ptrs_checked(
        targets,
        retired,
        sequence,
        weights_bytes,
        scales_bytes,
        staging_output,
        stop,
    )?;
    Ok(pending)
}

#[allow(clippy::too_many_arguments)]
fn gather_and_deliver(
    reader: &mut reader::Reader,
    planes: &Planes,
    ids: &[i64],
    staging_output: &mut [u8],
    registry: &HostTargets,
    lane: usize,
    sequence: u64,
    stop: &AtomicBool,
    direct_host_used: &mut bool,
) -> Result<bool> {
    let Some((targets, _guard)) = registry.begin_delivery(lane) else {
        return gather_and_deliver_ptrs_checked(
            reader,
            planes,
            ids,
            staging_output,
            &[],
            &[],
            sequence,
            stop,
            direct_host_used,
        );
    };
    match targets.as_slice() {
        [single] => gather_and_deliver_ptrs_checked(
            reader,
            planes,
            ids,
            staging_output,
            &[single.ptrs()],
            &[single.retired.as_ref()],
            sequence,
            stop,
            direct_host_used,
        ),
        many => {
            let ptrs: Vec<HostTargetPtrs> = many.iter().map(HostTarget::ptrs).collect();
            let retired: Vec<&AtomicBool> = many.iter().map(|t| t.retired.as_ref()).collect();
            gather_and_deliver_ptrs_checked(
                reader,
                planes,
                ids,
                staging_output,
                &ptrs,
                &retired,
                sequence,
                stop,
                direct_host_used,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gather_and_deliver_batch_ptrs_checked(
    reader: &mut reader::Reader,
    planes: &Planes,
    lane_ids: &[&[i64]],
    staging_outputs: &mut [&mut [u8]],
    lane_targets: &[&[HostTargetPtrs]],
    lane_retired: &[&[&AtomicBool]],
    sequence: u64,
    stop: &AtomicBool,
    direct_host: bool,
    direct_host_used: &mut [bool],
) -> Result<bool> {
    let count = lane_ids.len();
    if count == 0
        || staging_outputs.len() != count
        || lane_targets.len() != count
        || lane_retired.len() != count
        || direct_host_used.len() != count
    {
        return Err("invalid coalesced Engram batch arguments".into());
    }
    direct_host_used.fill(false);
    let weights_row_bytes = planes.weights.row_bytes;
    let scales_row_bytes = planes.scale_row_bytes();
    let has_scales = planes.scales.is_some();
    for ids in lane_ids {
        reader::validate_row_ids(planes, ids)?;
    }

    let mut direct_spans: Vec<(usize, usize)> = Vec::with_capacity(count * 2);
    let mut direct_ptrs: Vec<Option<(usize, usize, Option<(usize, usize)>)>> = vec![None; count];

    for k in 0..count {
        let rows = lane_ids[k].len();
        let weights_bytes = rows
            .checked_mul(weights_row_bytes)
            .ok_or("Engram host delivery size overflow")?;
        let scales_bytes = rows
            .checked_mul(scales_row_bytes)
            .ok_or("Engram host delivery size overflow")?;
        let required = weights_bytes
            .checked_add(scales_bytes)
            .ok_or("Engram host delivery size overflow")?;
        if staging_outputs[k].len() != required {
            return Err("Engram staging size differs from row count".into());
        }
        if direct_host
            && let [target] = lane_targets[k]
            && let Some((w_dst, w_cap)) = target.weights
            && (!has_scales || target.scales.is_some())
        {
            if weights_bytes > w_cap {
                return Err("Engram mapped-host weights buffer smaller than staged rows".into());
            }
            if let Some((_, s_cap)) = target.scales
                && scales_bytes > s_cap
            {
                return Err("Engram mapped-host scales buffer smaller than staged rows".into());
            }
            let ptrs_valid = (weights_bytes == 0 || w_dst != 0)
                && !direct_spans
                    .iter()
                    .any(|&(base, len)| ranges_overlap(base, len, w_dst, weights_bytes))
                && match (has_scales, target.scales) {
                    (true, Some((s_dst, _))) => {
                        (scales_bytes == 0 || s_dst != 0)
                            && !ranges_overlap(w_dst, weights_bytes, s_dst, scales_bytes)
                            && !direct_spans
                                .iter()
                                .any(|&(base, len)| ranges_overlap(base, len, s_dst, scales_bytes))
                    }
                    (false, _) => true,
                    (true, None) => false,
                };
            if ptrs_valid {
                if stop.load(Ordering::Acquire)
                    || lane_retired[k]
                        .first()
                        .is_some_and(|r| r.load(Ordering::Acquire))
                {
                    return Err("n-gram request cancelled".into());
                }
                wait_host_target_free(
                    target.free_word_ptr,
                    sequence,
                    stop,
                    lane_retired[k].first().copied(),
                )?;
                direct_host_used[k] = true;
                let s_span = if has_scales {
                    let (s_dst, _) = target.scales.unwrap();
                    direct_spans.push((s_dst, scales_bytes));
                    Some((s_dst, scales_bytes))
                } else {
                    None
                };
                direct_ptrs[k] = Some((w_dst, weights_bytes, s_span));
                direct_spans.push((w_dst, weights_bytes));
            }
        }
    }

    let mut lane_outputs: Vec<reader::LaneOutput<'_>> = Vec::with_capacity(count);
    for (k, staging) in staging_outputs.iter_mut().enumerate() {
        let rows = lane_ids[k].len();
        let weights_bytes = rows * weights_row_bytes;
        let scales_bytes = rows * scales_row_bytes;
        if let Some((w_dst, w_len, s_span)) = direct_ptrs[k] {
            let weights = if w_len == 0 {
                &mut [][..]
            } else {
                // SAFETY: `wait_host_target_free` observed the GPU release fence for `sequence`,
                // capacities and pairwise non-overlap across all lanes were validated above, and
                // targets remain live until `DeliveryGuard` drops after signaling.
                unsafe { std::slice::from_raw_parts_mut(w_dst as *mut u8, w_len) }
            };
            let scales = s_span.map(|(s_dst, s_len)| {
                if s_len == 0 {
                    &mut [][..]
                } else {
                    // SAFETY: Same lifetime, ownership, and pairwise non-overlap invariants.
                    unsafe { std::slice::from_raw_parts_mut(s_dst as *mut u8, s_len) }
                }
            });
            lane_outputs.push(reader::LaneOutput { weights, scales });
        } else {
            let (weights, rest) = staging.split_at_mut(weights_bytes);
            let scales = has_scales.then_some(&mut rest[..scales_bytes]);
            lane_outputs.push(reader::LaneOutput { weights, scales });
        }
    }

    let any_direct = direct_host_used.iter().any(|&used| used);
    let gather_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        reader.gather_batch_into_lanes(planes, lane_ids, &mut lane_outputs, sequence)
    }))
    .unwrap_or_else(|_| Err("Engram reader panicked".into()));

    match gather_result {
        Ok(pending) => {
            drop(lane_outputs);
            if any_direct {
                std::sync::atomic::fence(Ordering::Release);
            }
            for k in 0..count {
                if !direct_host_used[k] && !lane_targets[k].is_empty() {
                    let rows = lane_ids[k].len();
                    deliver_to_host_targets_ptrs_checked(
                        lane_targets[k],
                        lane_retired[k],
                        sequence,
                        rows * weights_row_bytes,
                        rows * scales_row_bytes,
                        staging_outputs[k],
                        stop,
                    )?;
                }
            }
            Ok(pending)
        }
        Err(error) => {
            for out in &mut lane_outputs {
                out.weights.fill(0);
                if let Some(scales) = out.scales.as_deref_mut() {
                    scales.fill(0);
                }
            }
            drop(lane_outputs);
            if any_direct {
                std::sync::atomic::fence(Ordering::Release);
            }
            Err(error)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gather_and_deliver_batch(
    reader: &mut reader::Reader,
    planes: &Planes,
    lane_ids: &[&[i64]],
    staging_outputs: &mut [&mut [u8]],
    registry: &HostTargets,
    job_lanes: &[usize],
    sequence: u64,
    stop: &AtomicBool,
    direct_host_used: &mut [bool],
) -> Result<bool> {
    let count = job_lanes.len();
    let Some((per_lane, _guard)) = registry.begin_delivery_lanes(job_lanes) else {
        let empty_targets = vec![&[][..]; count];
        let empty_retired = vec![&[][..]; count];
        return gather_and_deliver_batch_ptrs_checked(
            reader,
            planes,
            lane_ids,
            staging_outputs,
            &empty_targets,
            &empty_retired,
            sequence,
            stop,
            true,
            direct_host_used,
        );
    };
    let ptrs_owned: Vec<Vec<HostTargetPtrs>> = per_lane
        .iter()
        .map(|targets| targets.iter().map(HostTarget::ptrs).collect())
        .collect();
    let retired_owned: Vec<Vec<&AtomicBool>> = per_lane
        .iter()
        .map(|targets| targets.iter().map(|t| t.retired.as_ref()).collect())
        .collect();
    let ptr_slices: Vec<&[HostTargetPtrs]> = ptrs_owned.iter().map(Vec::as_slice).collect();
    let retired_slices: Vec<&[&AtomicBool]> = retired_owned.iter().map(Vec::as_slice).collect();
    gather_and_deliver_batch_ptrs_checked(
        reader,
        planes,
        lane_ids,
        staging_outputs,
        &ptr_slices,
        &retired_slices,
        sequence,
        stop,
        true,
        direct_host_used,
    )
}

struct Layer {
    per_rank: bool,
    staging: Vec<Arc<[Staging; STAGING_FRAMES]>>,
    host_targets: Arc<HostTargets>,
    senders: Vec<Option<mpsc::SyncSender<Job>>>,
    workers: Vec<JoinHandle<()>>,
    states: Vec<Mutex<[State; STAGING_FRAMES]>>,
    cancelled: Arc<AtomicBool>,
}
impl Layer {
    fn lane_routing(&self, rank: usize, ranks: usize) -> (usize, usize, usize) {
        if self.per_rank {
            (rank, 0, 1)
        } else {
            (0, rank, ranks)
        }
    }
}
impl Drop for Layer {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        for sender in &mut self.senders {
            sender.take();
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn serve<S: StagingSlot>(
    reader: &mut reader::Reader,
    planes: &Planes,
    buffers: &[S; STAGING_FRAMES],
    host_targets: &HostTargets,
    row_bytes: usize,
    stop: &AtomicBool,
    ids_buf: &mut Vec<i64>,
    job: Job,
) {
    let buffers = &buffers[job.frame];
    let rows = job.requests.rows();
    let output_bytes = rows * row_bytes;
    debug_assert!(output_bytes <= buffers.data_bytes());
    let output = unsafe { std::slice::from_raw_parts_mut(buffers.data_ptr(), output_bytes) };
    let mut direct_host_used = false;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if stop.load(Ordering::Acquire) {
            return Err("n-gram request cancelled".into());
        }
        job.requests.read_into(stop, ids_buf)?;
        gather_and_deliver(
            reader,
            planes,
            ids_buf,
            output,
            host_targets,
            job.lane,
            job.sequence,
            stop,
            &mut direct_host_used,
        )
    }))
    .unwrap_or_else(|_| Err("Engram reader panicked".into()));
    let has_pending_misses = match result {
        Ok(pending) => pending,
        Err(error) => {
            if !direct_host_used {
                output.fill(0);
            }
            buffers
                .error()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .get_or_insert(error);
            stop.store(true, Ordering::Release);
            false
        }
    };
    buffers.signal(job.generation);
    if has_pending_misses {
        commit_gathered_misses_to_error(reader, buffers.error(), stop, || {});
    }
}

/// Production per-rank RAM worker loop shared with unit tests.
#[allow(clippy::too_many_arguments)]
fn run_per_rank_worker<S: StagingSlot>(
    reader: &mut reader::Reader,
    planes: &Planes,
    buffers: &[S; STAGING_FRAMES],
    targets: &HostTargets,
    row_bytes: usize,
    max_rows: usize,
    stop: &AtomicBool,
    receiver: &mpsc::Receiver<Job>,
) {
    let mut ids_buf: Vec<i64> = Vec::with_capacity(max_rows);
    while let Ok(job) = receiver.recv() {
        serve(
            reader,
            planes,
            buffers,
            targets,
            row_bytes,
            stop,
            &mut ids_buf,
            job,
        );
    }
}

/// Production single-lane and coalesced multi-lane worker loop shared with unit tests.
#[allow(clippy::too_many_arguments)]
fn run_multi_lane_worker<S: StagingSlot>(
    reader: &mut reader::Reader,
    planes: &Planes,
    all_buffers: &[Arc<[S; STAGING_FRAMES]>],
    targets: &HostTargets,
    lanes: usize,
    prefetch_cap: usize,
    max_rows: usize,
    decode_max_rows: usize,
    row_bytes: usize,
    stop: &AtomicBool,
    receiver: &mpsc::Receiver<Job>,
) {
    let mut held: Vec<Job> = Vec::with_capacity(STAGING_FRAMES * lanes);
    let mut warm = WarmAccumulator::new(lanes, prefetch_cap);
    let mut ids_buf: Vec<i64> = Vec::with_capacity(max_rows);
    let mut batch_jobs: Vec<Job> = Vec::with_capacity(lanes);
    let mut batch_ids_buf: Vec<i64> = Vec::with_capacity(decode_max_rows.saturating_mul(lanes));
    let mut batch_id_ranges: Vec<(usize, usize)> = Vec::with_capacity(lanes);
    let mut batch_advisories: Vec<Option<(u64, AdvisoryMailbox)>> = Vec::with_capacity(lanes);
    let mut batch_lanes: Vec<usize> = Vec::with_capacity(lanes);
    let mut batch_direct_used: Vec<bool> = Vec::with_capacity(lanes);
    let disk_batch = lanes > 1 && lanes <= reader::MAX_COALESCED_LANES;
    let mut multi_lane_spins = 0u32;
    let mut channel_closed = false;
    loop {
        if !channel_closed {
            loop {
                match receiver.try_recv() {
                    Ok(job) => held.push(job),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        channel_closed = true;
                        break;
                    }
                }
            }
        }
        // Abort stale prefill advisory warming as soon as a newer decode-sized
        // (or non-consecutive) sequence enters `held`.
        if warm.should_abort_for_held(&held, decode_max_rows) {
            warm.clear();
        }

        let ready_idx = held
            .iter()
            .enumerate()
            .filter(|(_, job)| job.requests.is_ready(stop))
            .min_by_key(|(_, job)| (job.sequence, job.lane))
            .map(|(idx, _)| idx);

        // Coalesce sibling TP ranks of the same sequence into one
        // `DiskReader::gather` (`io_uring` submission), scatter to all ranks,
        // signal all ranks simultaneously, and commit misses post-signal.
        if ready_idx.is_some() && disk_batch && !stop.load(Ordering::Acquire) {
            let target_seq = held
                .iter()
                .filter(|job| job.requests.is_ready(stop))
                .map(|job| job.sequence)
                .min()
                .unwrap();
            if ENGRAM_DISK_COALESCE_US > 0 {
                let ready_count = held
                    .iter()
                    .filter(|job| job.sequence == target_seq && job.requests.is_ready(stop))
                    .count();
                if ready_count < lanes {
                    let deadline =
                        std::time::Instant::now() + Duration::from_micros(ENGRAM_DISK_COALESCE_US);
                    loop {
                        if !channel_closed {
                            loop {
                                match receiver.try_recv() {
                                    Ok(job) => held.push(job),
                                    Err(mpsc::TryRecvError::Empty) => break,
                                    Err(mpsc::TryRecvError::Disconnected) => {
                                        channel_closed = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if stop.load(Ordering::Acquire) {
                            break;
                        }
                        let ready_now = held
                            .iter()
                            .filter(|job| job.sequence == target_seq && job.requests.is_ready(stop))
                            .count();
                        if ready_now >= lanes || std::time::Instant::now() >= deadline {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                }
            }
            batch_jobs.clear();
            let mut i = 0;
            while i < held.len() {
                if held[i].sequence == target_seq && held[i].requests.is_ready(stop) {
                    batch_jobs.push(held.swap_remove(i));
                } else {
                    i += 1;
                }
            }
            batch_jobs.sort_unstable_by_key(|job| job.lane);
            let total_rows: usize = batch_jobs
                .iter()
                .try_fold(0usize, |acc, job| acc.checked_add(job.requests.rows()))
                .unwrap_or(usize::MAX);
            let distinct_lanes = batch_jobs
                .windows(2)
                .all(|pair| pair[0].lane != pair[1].lane);
            if batch_jobs.len() > 1
                && batch_jobs.len() <= reader::MAX_COALESCED_LANES
                && distinct_lanes
                && total_rows <= reader.max_batch_rows()
                && !stop.load(Ordering::Acquire)
            {
                multi_lane_spins = 0;
                warm.begin_gather(target_seq);
                batch_ids_buf.clear();
                batch_id_ranges.clear();
                batch_advisories.clear();
                batch_lanes.clear();
                batch_direct_used.clear();
                batch_direct_used.resize(batch_jobs.len(), false);
                let mut staging_outputs: Vec<&mut [u8]> = Vec::with_capacity(batch_jobs.len());
                let mut job_meta: Vec<(usize, usize, u32)> = Vec::with_capacity(batch_jobs.len());
                let mut read_err: Option<Error> = None;
                for job in batch_jobs.drain(..) {
                    let advisory = match job.requests {
                        Requests::Device {
                            sequence,
                            advisory: Some(mailbox),
                            ..
                        } if prefetch_cap != 0 => Some((sequence, mailbox)),
                        _ => None,
                    };
                    let rows = job.requests.rows();
                    let buffers = &all_buffers[job.lane][job.frame];
                    let output_bytes = rows * row_bytes;
                    debug_assert!(output_bytes <= buffers.data_bytes());
                    // SAFETY: `distinct_lanes` guarantees every job in this
                    // batch owns a disjoint staging buffer.
                    let output =
                        unsafe { std::slice::from_raw_parts_mut(buffers.data_ptr(), output_bytes) };
                    staging_outputs.push(output);
                    batch_advisories.push(advisory);
                    batch_lanes.push(job.lane);
                    job_meta.push((job.lane, job.frame, job.generation));
                    if read_err.is_none() {
                        let start = batch_ids_buf.len();
                        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            if stop.load(Ordering::Acquire) {
                                return Err("n-gram request cancelled".into());
                            }
                            job.requests.read_into(stop, &mut ids_buf)?;
                            batch_ids_buf.extend_from_slice(&ids_buf);
                            Ok(())
                        }))
                        .unwrap_or_else(|_| Err("Engram reader panicked".into()))
                        {
                            Ok(()) => {
                                batch_id_ranges.push((start, batch_ids_buf.len()));
                            }
                            Err(err) => {
                                read_err = Some(err);
                                batch_id_ranges.push((start, start));
                            }
                        }
                    } else {
                        let start = batch_ids_buf.len();
                        batch_id_ranges.push((start, start));
                    }
                }
                let result = if let Some(err) = read_err {
                    Err(err)
                } else {
                    let lane_id_slices: Vec<&[i64]> = batch_id_ranges
                        .iter()
                        .map(|&(s, e)| &batch_ids_buf[s..e])
                        .collect();
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        gather_and_deliver_batch(
                            reader,
                            planes,
                            &lane_id_slices,
                            &mut staging_outputs,
                            targets,
                            &batch_lanes,
                            target_seq,
                            stop,
                            &mut batch_direct_used,
                        )
                    }))
                    .unwrap_or_else(|_| Err("Engram reader panicked".into()))
                };
                let has_pending_misses = match result {
                    Ok(pending) => {
                        // Snapshot every rank's advisory mailbox before
                        // releasing any rank's ready flag.
                        for (&lane, advisory) in
                            batch_lanes.iter().zip(batch_advisories.drain(..))
                        {
                            warm.finish_gather(target_seq, lane, advisory);
                        }
                        pending
                    }
                    Err(error) => {
                        for (k, output) in staging_outputs.iter_mut().enumerate() {
                            if !batch_direct_used[k] {
                                output.fill(0);
                            }
                        }
                        for &(lane, frame, _) in &job_meta {
                            all_buffers[lane][frame]
                                .error()
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner())
                                .get_or_insert_with(|| error.clone());
                        }
                        stop.store(true, Ordering::Release);
                        warm.clear();
                        false
                    }
                };
                // Signal all collected ranks together (zero rank skew).
                for &(lane, frame, generation) in &job_meta {
                    all_buffers[lane][frame].signal(generation);
                }
                // Commit misses to RowCache once after all ranks are released.
                if has_pending_misses {
                    if stop.load(Ordering::Acquire) {
                        reader.clear_pending_commit();
                    } else if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        reader.commit_misses();
                    }))
                    .is_err()
                    {
                        warm.clear();
                        let err: Error = "Engram reader panicked".into();
                        for &(lane, frame, _) in &job_meta {
                            all_buffers[lane][frame]
                                .error()
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner())
                                .get_or_insert_with(|| err.clone());
                        }
                        stop.store(true, Ordering::Release);
                    }
                }
                continue;
            }
            // Fall back to single-job path (e.g. 1 ready lane or giant prefill
            // exceeding reader.max_batch_rows()): restore jobs into `held`.
            held.extend(batch_jobs.drain(..));
        }

        let ready_idx = held
            .iter()
            .enumerate()
            .filter(|(_, job)| job.requests.is_ready(stop))
            .min_by_key(|(_, job)| (job.sequence, job.lane))
            .map(|(idx, _)| idx);

        let action = if let Some(idx) = ready_idx {
            Some(Ok(held.swap_remove(idx)))
        } else if warm.has_warm_work() && !stop.load(Ordering::Acquire) {
            None
        } else if held.is_empty() {
            if channel_closed {
                break;
            }
            match receiver.recv() {
                Ok(job) => {
                    held.push(job);
                    continue;
                }
                Err(_) => break,
            }
        } else if lanes == 1 {
            Some(Ok(held.remove(0)))
        } else {
            Some(Err(()))
        };

        match action {
            Some(Ok(job)) => {
                multi_lane_spins = 0;
                warm.begin_gather(job.sequence);
                let buffers = &all_buffers[job.lane][job.frame];
                let advisory = match job.requests {
                    Requests::Device {
                        sequence,
                        advisory: Some(mailbox),
                        ..
                    } if prefetch_cap != 0 => Some((sequence, mailbox)),
                    _ => None,
                };
                let rows = job.requests.rows();
                let output_bytes = rows * row_bytes;
                debug_assert!(output_bytes <= buffers.data_bytes());
                let output =
                    unsafe { std::slice::from_raw_parts_mut(buffers.data_ptr(), output_bytes) };
                let mut direct_host_used = false;
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if stop.load(Ordering::Acquire) {
                        return Err("n-gram request cancelled".into());
                    }
                    job.requests.read_into(stop, &mut ids_buf)?;
                    gather_and_deliver(
                        reader,
                        planes,
                        &ids_buf,
                        output,
                        targets,
                        job.lane,
                        job.sequence,
                        stop,
                        &mut direct_host_used,
                    )
                }))
                .unwrap_or_else(|_| Err("Engram reader panicked".into()));
                let has_pending_misses = match result {
                    Ok(pending) => {
                        warm.finish_gather(job.sequence, job.lane, advisory);
                        pending
                    }
                    Err(error) => {
                        if !direct_host_used {
                            output.fill(0);
                        }
                        buffers
                            .error()
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .get_or_insert(error);
                        stop.store(true, Ordering::Release);
                        warm.clear();
                        false
                    }
                };
                buffers.signal(job.generation);
                if has_pending_misses {
                    commit_gathered_misses_to_error(reader, buffers.error(), stop, || warm.clear());
                }
            }
            None => {
                multi_lane_spins = 0;
                let (batch, end) = warm.next_batch(reader.max_warm_rows());
                let warm_result =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        reader.warm(planes, batch)
                    }));
                match warm_result {
                    Ok(Ok(_)) => warm.advance(end),
                    Ok(Err(_)) if !reader.is_poisoned() => {
                        warm.advance(end);
                    }
                    Ok(Err(error)) => {
                        eprintln!(
                            "Engram advisory warm poisoned disk reader; failing the table: {error}"
                        );
                        poison_layer(all_buffers, stop, error);
                        warm.clear();
                    }
                    Err(_) => {
                        let error: Error = "Engram advisory warm panicked".into();
                        eprintln!("{error}; failing the table");
                        poison_layer(all_buffers, stop, error);
                        warm.clear();
                    }
                }
            }
            Some(Err(())) => {
                #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
                if crate::execution::host_wait::has_hw_wait() {
                    if multi_lane_spins < ENGRAM_HW_WAIT_SPIN_ROUNDS {
                        std::hint::spin_loop();
                        multi_lane_spins += 1;
                        continue;
                    }
                    if let Some((flag, _)) = held
                        .iter()
                        .min_by_key(|job| (job.sequence, job.lane))
                        .and_then(|job| job.requests.device_flag())
                    {
                        let seen = flag.load(Ordering::Acquire);
                        if !stop.load(Ordering::Acquire)
                            && !held.iter().any(|job| job.requests.is_ready(stop))
                        {
                            let _ = crate::execution::host_wait::wait_u64_change(
                                flag,
                                seen,
                                MULTI_LANE_MWAITX_LIMIT_US,
                            );
                        }
                        continue;
                    }
                }
                wait_backoff(&mut multi_lane_spins);
            }
        }
    }
}

pub(crate) struct Shared {
    pub index: Arc<Index>,
    layers: Vec<Layer>,
    ranks: usize,
    max_tokens: usize,
    stats: Arc<Stats>,
    storage_scope: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeferredRowCache {
    budget_bytes: usize,
    max_rows: usize,
}

/// CPU/NVMe-loaded Engram table readers prior to binding CUDA staging memory and worker threads.
/// Loading readers has zero CUDA driver interaction and can safely overlap with GPU weight loading.
pub(crate) struct PreparedReaders {
    index: Arc<Index>,
    readers: Vec<reader::Reader>,
    stats: Arc<Stats>,
    deferred_caches: Vec<Option<DeferredRowCache>>,
}

/// Run indexed tasks in parallel scoped threads, returning outputs in index order and
/// propagating the first error (cancelling siblings when `cancel` is provided) or panic.
pub(crate) fn run_scoped_indexed<T: Send>(
    prefix: &str,
    label: &str,
    cancel: Option<&AtomicBool>,
    tasks: Vec<(usize, Box<dyn FnOnce() -> Result<T> + Send + '_>)>,
) -> Result<Vec<(usize, T)>> {
    std::thread::scope(|scope| -> Result<Vec<(usize, T)>> {
        let mut handles = Vec::with_capacity(tasks.len());
        for (idx, work) in tasks {
            let handle = std::thread::Builder::new()
                .name(format!("{prefix}-{idx}"))
                .spawn_scoped(scope, work)
                .map_err(|e| format!("start {label}: {e}"))?;
            handles.push((idx, handle));
        }
        let mut out = Vec::with_capacity(handles.len());
        let mut first_err: Option<Error> = None;
        for (idx, handle) in handles {
            match handle.join() {
                Ok(Ok(value)) => out.push((idx, value)),
                Ok(Err(err)) => {
                    if let Some(flag) = cancel {
                        flag.store(true, Ordering::Release);
                    }
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
                Err(_) => {
                    if let Some(flag) = cancel {
                        flag.store(true, Ordering::Release);
                    }
                    if first_err.is_none() {
                        first_err = Some(format!("{label} panicked").into());
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(out)
    })
}

impl PreparedReaders {
    /// True when at least one table still holds a deferred disk row cache awaiting allocation.
    pub(crate) fn has_deferred_caches(&self) -> bool {
        self.deferred_caches.iter().any(Option::is_some)
    }

    /// Allocate and pre-fault any deferred disk row caches. Consumes `self` by value so a
    /// partial allocation failure cannot leave an invalidated instance behind for retry.
    pub(crate) fn materialize_deferred_caches(mut self) -> Result<Self> {
        let deferred_count = self.deferred_caches.iter().filter(|d| d.is_some()).count();
        if deferred_count == 0 {
            return Ok(self);
        }
        let readers = std::mem::take(&mut self.readers);
        let deferred = std::mem::take(&mut self.deferred_caches);
        let index = &self.index;
        let materialized = if deferred_count > 1 {
            let mut slots: Vec<Option<reader::Reader>> =
                (0..readers.len()).map(|_| None).collect();
            let mut tasks: Vec<(usize, Box<dyn FnOnce() -> Result<reader::Reader> + Send + '_>)> =
                Vec::with_capacity(deferred_count);
            for (table_idx, ((table, reader), cache)) in index
                .tables
                .iter()
                .zip(readers)
                .zip(deferred)
                .enumerate()
            {
                if let Some(cache) = cache {
                    tasks.push((
                        table_idx,
                        Box::new(move || {
                            reader.into_cached(&table.planes, cache.budget_bytes, cache.max_rows)
                        }),
                    ));
                } else {
                    slots[table_idx] = Some(reader);
                }
            }
            for (table_idx, reader) in run_scoped_indexed(
                "flare-engram-cache",
                "Engram row-cache allocator",
                None,
                tasks,
            )? {
                slots[table_idx] = Some(reader);
            }
            slots
                .into_iter()
                .map(|slot| slot.expect("every table reader slot populated"))
                .collect()
        } else {
            index
                .tables
                .iter()
                .zip(readers)
                .zip(deferred)
                .map(|((table, reader), cache)| match cache {
                    Some(cache) => {
                        reader.into_cached(&table.planes, cache.budget_bytes, cache.max_rows)
                    }
                    None => Ok(reader),
                })
                .collect::<Result<Vec<_>>>()?
        };
        self.readers = materialized;
        Ok(self)
    }
}

impl Shared {
    #[cfg(test)]
    pub(crate) fn layout_fixture(index: Index, ranks: usize) -> Arc<Self> {
        Arc::new(Self {
            index: Arc::new(index),
            layers: Vec::new(),
            ranks,
            max_tokens: 4096,
            stats: Arc::new(Stats::default()),
            storage_scope: String::new(),
        })
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_readers_with_progress_cancel(
        index: Index,
        files: &[Arc<std::fs::File>],
        max_tokens: usize,
        storage: Storage,
        cache_bytes: u64,
        defer_row_cache: bool,
        workers: usize,
        gather_threads: usize,
        resident_scales: bool,
        thp: ThpAdvice,
        load_readers: usize,
        budget: Option<&reader::LoaderBudget>,
        progress_phase: Option<&Phase>,
        progress_bytes: Option<&AtomicU64>,
        cancel: Option<&AtomicBool>,
    ) -> Result<PreparedReaders> {
        let table_storage =
            plan_table_storage(&index.tables, max_tokens, storage, cache_bytes, resident_scales)?;
        Self::load_readers_with_plans(
            index,
            files,
            max_tokens,
            &table_storage,
            defer_row_cache,
            workers,
            gather_threads,
            resident_scales,
            thp,
            load_readers,
            budget,
            progress_phase,
            progress_bytes,
            cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_readers_with_plans(
        index: Index,
        files: &[Arc<std::fs::File>],
        max_tokens: usize,
        table_storage: &[TableStoragePlan],
        defer_row_cache: bool,
        workers: usize,
        gather_threads: usize,
        resident_scales: bool,
        thp: ThpAdvice,
        load_readers: usize,
        budget: Option<&reader::LoaderBudget>,
        progress_phase: Option<&Phase>,
        progress_bytes: Option<&AtomicU64>,
        cancel: Option<&AtomicBool>,
    ) -> Result<PreparedReaders> {
        if table_storage.len() != index.tables.len() {
            return Err("embedding table plan count mismatch".into());
        }
        let index = Arc::new(index);
        let stats = Arc::new(Stats::default());
        let table_readers = (load_readers / index.tables.len().max(1)).max(1);
        let mut table_plans = Vec::with_capacity(index.tables.len());
        let mut deferred_caches = Vec::with_capacity(index.tables.len());
        for (table, storage_plan) in index.tables.iter().zip(table_storage) {
            let budget_bytes = storage_plan.cache_bytes;
            let rows = max_tokens
                .checked_mul(table.heads)
                .ok_or("embedding row capacity exceeds host range")?;
            let (row_cache, deferred) = if storage_plan.resident || budget_bytes == 0 {
                (reader::RowCacheInit::Disabled, None)
            } else if defer_row_cache {
                (
                    reader::RowCacheInit::Deferred,
                    Some(DeferredRowCache {
                        budget_bytes,
                        max_rows: rows,
                    }),
                )
            } else {
                (reader::RowCacheInit::Immediate(budget_bytes), None)
            };
            table_plans.push((storage_plan.resident, row_cache, rows));
            deferred_caches.push(deferred);
        }
        let readers = if index.tables.len() > 1 {
            let tasks = index
                .tables
                .iter()
                .zip(&table_plans)
                .enumerate()
                .map(|(table_idx, (table, &(table_ram, row_cache, rows)))| {
                    let stats = stats.clone();
                    let work: Box<dyn FnOnce() -> Result<reader::Reader> + Send + '_> =
                        Box::new(move || {
                            reader::Reader::from_files_with_progress_cancel(
                                files,
                                &table.planes,
                                table_ram,
                                row_cache,
                                rows,
                                stats,
                                workers,
                                resident_scales && !table_ram,
                                thp,
                                table_readers,
                                budget,
                                progress_phase,
                                progress_bytes,
                                cancel,
                            )
                            .map(|reader| reader.with_gather_threads(gather_threads))
                        });
                    (table_idx, work)
                })
                .collect();
            run_scoped_indexed("flare-engram-table", "Engram table loader", cancel, tasks)?
                .into_iter()
                .map(|(_, reader)| reader)
                .collect()
        } else {
            index
                .tables
                .iter()
                .zip(&table_plans)
                .map(|(table, &(table_ram, row_cache, rows))| {
                    reader::Reader::from_files_with_progress_cancel(
                        files,
                        &table.planes,
                        table_ram,
                        row_cache,
                        rows,
                        stats.clone(),
                        workers,
                        resident_scales && !table_ram,
                        thp,
                        table_readers,
                        budget,
                        progress_phase,
                        progress_bytes,
                        cancel,
                    )
                    .map(|reader| reader.with_gather_threads(gather_threads))
                })
                .collect::<Result<Vec<_>>>()?
        };
        Ok(PreparedReaders {
            index,
            readers,
            stats,
            deferred_caches,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attach_readers(
        prepared: PreparedReaders,
        ranks: usize,
        max_tokens: usize,
        context: usize,
        device: i32,
        pin_cpu_base: Option<usize>,
        prefetch: bool,
    ) -> Result<Arc<Self>> {
        let prepared = prepared.materialize_deferred_caches()?;
        Self::with_readers(
            prepared.index,
            prepared.readers,
            ranks,
            max_tokens,
            context,
            device,
            prepared.stats,
            pin_cpu_base,
            prefetch,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        index: Index,
        files: &[Arc<std::fs::File>],
        ranks: usize,
        max_tokens: usize,
        context: usize,
        device: i32,
        storage: Storage,
        cache_bytes: u64,
        workers: usize,
        resident_scales: bool,
        prefetch: bool,
        thp: ThpAdvice,
        progress: Option<&Phase>,
    ) -> Result<Arc<Self>> {
        let prepared = Self::load_readers_with_progress_cancel(
            index,
            files,
            max_tokens,
            storage,
            cache_bytes,
            false,
            workers,
            default_gather_threads(),
            resident_scales,
            thp,
            reader::MAX_LOAD_READERS,
            None,
            progress,
            None,
            None,
        )?;
        Self::attach_readers(prepared, ranks, max_tokens, context, device, None, prefetch)
    }

    #[allow(clippy::too_many_arguments)]
    fn with_readers(
        index: Arc<Index>,
        readers: Vec<reader::Reader>,
        ranks: usize,
        max_tokens: usize,
        context: usize,
        device: i32,
        stats: Arc<Stats>,
        pin_cpu_base: Option<usize>,
        prefetch: bool,
    ) -> Result<Arc<Self>> {
        if ranks == 0 || ranks > 16 || max_tokens == 0 || readers.len() != index.tables.len() {
            return Err("invalid embedding delivery geometry".into());
        }
        let storage_scope = storage_scope_for_readers(&index.tables, &readers, prefetch);
        let stream = Stream::open(context, device)?;
        let mut layers = Vec::new();
        let mut next_pin_cpu = pin_cpu_base;
        let min_layer = index.tables.iter().map(|t| t.layer).min().unwrap_or(0);
        for (table, mut reader) in index.tables.iter().zip(readers) {
            let priority_layer = table.layer;
            let preemptible = priority_layer > min_layer;
            reader = reader.with_priority_layer(priority_layer, preemptible);
            let per_rank = table.per_rank && ranks > 1;
            let lanes = if per_rank { ranks } else { 1 };
            let staging_bytes = table.staging_payload_bytes(max_tokens)?;
            let mut staging = Vec::with_capacity(lanes);
            for _ in 0..lanes {
                let mut frames = Vec::with_capacity(STAGING_FRAMES);
                for _ in 0..STAGING_FRAMES {
                    frames.push(Staging {
                        data: stream.mapped_host_buffer(staging_bytes)?,
                        ready: stream.mapped_host_buffer(4)?,
                        error: Mutex::new(None),
                    });
                }
                let frames: Arc<[Staging; STAGING_FRAMES]> = Arc::new(
                    frames
                        .try_into()
                        .map_err(|_| "invalid Engram staging frame count")?,
                );
                staging.push(frames);
            }
            let planes = table.planes.clone();
            let row_bytes = planes.row_bytes();
            let cancelled = Arc::new(AtomicBool::new(false));
            let host_targets = Arc::new(HostTargets::new(ranks, per_rank));
            let mut senders = Vec::with_capacity(lanes);
            let mut workers = Vec::new();
            let prefetch_cap = if prefetch && reader.has_row_cache() {
                table.prefetch.as_ref().map_or(0, |&(_, cap)| cap)
            } else {
                0
            };
            if per_rank && reader.ram_planes().is_some() {
                let (ram_weights, ram_scales) = {
                    let (w, s) = reader.ram_planes().unwrap();
                    (w.clone(), s.cloned())
                };
                let gather_threads = reader.gather_threads();
                drop(reader);
                for (lane, lane_staging) in staging.iter().enumerate() {
                    let (sender, receiver) = mpsc::sync_channel::<Job>(STAGING_FRAMES);
                    let buffers = lane_staging.clone();
                    let targets = host_targets.clone();
                    let stop = cancelled.clone();
                    let lane_planes = planes.clone();
                    let mut lane_reader =
                        reader::Reader::resident(ram_weights.clone(), ram_scales.clone(), stats.clone())
                            .with_gather_threads(gather_threads)
                            .with_priority_layer(priority_layer, preemptible);
                    let pin_cpu = next_pin_cpu.map(|cpu| {
                        next_pin_cpu = Some(cpu + 1);
                        cpu
                    });
                    let max_rows = max_tokens.saturating_mul(table.heads);
                    let worker = thread::Builder::new()
                        .name(format!("flare-{}-r{lane}", table.event))
                        .spawn(move || {
                            if let Some(cpu) = pin_cpu {
                                crate::os::pin_current_thread(cpu);
                            }
                            run_per_rank_worker(
                                &mut lane_reader,
                                &lane_planes,
                                &buffers,
                                &targets,
                                row_bytes,
                                max_rows,
                                &stop,
                                &receiver,
                            );
                        })
                        .map_err(|e| format!("start Engram reader: {e}"))?;
                    senders.push(Some(sender));
                    workers.push(worker);
                }
            } else {
                let (sender, receiver) = mpsc::sync_channel::<Job>(STAGING_FRAMES * lanes);
                let all_buffers = staging.clone();
                let targets = host_targets.clone();
                let stop = cancelled.clone();
                let pin_cpu = next_pin_cpu.map(|cpu| {
                    next_pin_cpu = Some(cpu + 1);
                    cpu
                });
                let max_rows = max_tokens.saturating_mul(table.heads);
                let decode_max_rows = 128usize.saturating_mul(table.heads).max(128);
                let worker = thread::Builder::new()
                    .name(format!("flare-{}", table.event))
                    .spawn(move || {
                        if let Some(cpu) = pin_cpu {
                            crate::os::pin_current_thread(cpu);
                        }
                        run_multi_lane_worker(
                            &mut reader,
                            &planes,
                            &all_buffers,
                            &targets,
                            lanes,
                            prefetch_cap,
                            max_rows,
                            decode_max_rows,
                            row_bytes,
                            &stop,
                            &receiver,
                        );
                    })
                    .map_err(|e| format!("start Engram reader: {e}"))?;
                for _ in 0..lanes {
                    senders.push(Some(sender.clone()));
                }
                workers.push(worker);
            };
            let states = (0..lanes)
                .map(|_| Mutex::new(std::array::from_fn(|_| State::default())))
                .collect();
            layers.push(Layer {
                per_rank,
                staging,
                host_targets,
                cancelled,
                senders,
                workers,
                states,
            });
        }
        Ok(Arc::new(Self {
            index,
            layers,
            ranks,
            max_tokens,
            stats,
            storage_scope,
        }))
    }

    #[cfg(feature = "server")]
    pub(crate) fn stats(&self) -> Arc<Stats> {
        self.stats.clone()
    }

    pub(crate) fn cache_bytes(&self) -> u64 {
        self.stats.cache_bytes.load(Ordering::Relaxed)
    }

    pub(crate) fn worker_count(&self) -> usize {
        self.layers.iter().map(|layer| layer.workers.len()).sum()
    }

    fn validate_start(&self, table: usize, rank: usize, sequence: u64, rows: usize) -> Result<()> {
        if rank >= self.ranks {
            return Err("invalid Engram submission identity".into());
        }
        if rows > self.max_tokens * self.index.tables[table].heads {
            return Err("Engram input exceeds staged capacity".into());
        }
        let layer = &self.layers[table];
        let (lane, state_rank, state_ranks) = layer.lane_routing(rank, self.ranks);
        let states = layer.states[lane]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for staging in layer.staging[lane].iter() {
            if let Some(error) = staging
                .error
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .as_ref()
            {
                return Err(error.clone());
            }
        }
        let mut state = states[sequence as usize % STAGING_FRAMES];
        state.prepare(state_rank, sequence, rows, state_ranks)?;
        Ok(())
    }

    fn start(
        &self,
        table: usize,
        rank: usize,
        sequence: u64,
        requests: Requests,
    ) -> Result<(usize, u32)> {
        if rank >= self.ranks {
            return Err("invalid Engram submission identity".into());
        }
        let rows = requests.rows();
        if rows > self.max_tokens * self.index.tables[table].heads {
            return Err("Engram input exceeds staged capacity".into());
        }
        let layer = &self.layers[table];
        let (lane, state_rank, state_ranks) = layer.lane_routing(rank, self.ranks);
        let mut states = layer.states[lane]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for staging in layer.staging[lane].iter() {
            if let Some(error) = staging
                .error
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .as_ref()
            {
                return Err(error.clone());
            }
        }
        let frame = sequence as usize % STAGING_FRAMES;
        let mut state = states[frame];
        let fresh = state.prepare(state_rank, sequence, rows, state_ranks)?;
        if fresh {
            layer.senders[lane]
                .as_ref()
                .unwrap()
                .send(Job {
                    lane,
                    frame,
                    generation: state.generation,
                    sequence,
                    requests,
                })
                .map_err(|_| "Engram reader disconnected")?;
        }
        states[frame] = state;
        Ok((rows, state.generation))
    }

    fn finish(&self, rank: usize, sequence: u64) -> Result<()> {
        if rank >= self.ranks {
            return Err("invalid Engram submission identity".into());
        }
        let mut error = None;
        for layer in &self.layers {
            let (lane, state_rank, _) = layer.lane_routing(rank, self.ranks);
            let mut states = layer.states[lane]
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let frame = sequence as usize % STAGING_FRAMES;
            states[frame].finish(state_rank, sequence)?;
            error = error.or_else(|| {
                layer.staging[lane][frame]
                    .error
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .clone()
            });
        }
        error.map_or(Ok(()), Err)
    }
}

/// Quantize total materialized row-cache bytes into power-of-two tiers so small
/// free-memory fluctuations under automatic tiering do not invalidate persisted
/// scheduler cost priors across restarts, while ceiling bucketing keeps default
/// power-of-two caps minus workspace inside their own tier.
fn quantize_cache_scope_bytes(bytes: u64) -> u64 {
    const MIN_BUCKET_BYTES: u64 = 64 * 1024 * 1024;
    if bytes == 0 {
        0
    } else {
        bytes
            .max(MIN_BUCKET_BYTES)
            .checked_next_power_of_two()
            .unwrap_or(1u64 << 63)
    }
}

/// Canonical scope string derived from materialized readers after deferred row
/// caches are allocated, reflecting effective residency, quantized cache tier,
/// disk-backed resident scale planes, active prefetch, and disk worker count.
fn storage_scope_for_readers(tables: &[Table], readers: &[reader::Reader], prefetch: bool) -> String {
    let resident_tables = readers
        .iter()
        .filter(|reader| reader.ram_planes().is_some())
        .count();
    let total_cache_bytes: u64 = readers.iter().map(reader::Reader::row_cache_bytes).sum();
    let disk_resident_scales = readers
        .iter()
        .any(reader::Reader::has_resident_disk_scales);
    let prefetch_active = prefetch
        && tables.iter().zip(readers).any(|(table, reader)| {
            reader.has_row_cache() && table.prefetch.as_ref().is_some_and(|&(_, cap)| cap > 0)
        });
    let disk_workers = readers
        .iter()
        .map(reader::Reader::disk_workers)
        .max()
        .unwrap_or(0);
    format!(
        "resident={resident_tables}/{},cache={},scales={},prefetch={},workers={disk_workers}",
        readers.len(),
        quantize_cache_scope_bytes(total_cache_bytes),
        usize::from(disk_resident_scales),
        usize::from(prefetch_active),
    )
}

#[derive(Clone)]
pub struct Binding {
    pub(crate) shared: Arc<Shared>,
    pub(crate) rank: usize,
    pub(crate) events: Vec<usize>,
}
impl Binding {
    #[cfg_attr(
        not(all(feature = "runtime-core", feature = "server", target_os = "linux")),
        allow(dead_code)
    )]
    pub(crate) fn storage_scope(&self) -> &str {
        &self.shared.storage_scope
    }
}
impl std::fmt::Debug for Binding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngramBinding")
            .field("rank", &self.rank)
            .finish()
    }
}
struct Transfer {
    stream: Stream,
    flags: [usize; STAGING_FRAMES],
    mapped_data: [usize; STAGING_FRAMES],
    weights: usize,
    scales: Option<usize>,
    weights_host: bool,
    scales_host: bool,
    host_free: Option<(usize, Arc<PinnedHost>)>,
    event: usize,
    request: Option<(usize, usize)>,
    prefetch: Option<AdvisoryMailbox>,
}
pub(crate) struct Transfers {
    binding: Binding,
    layers: Vec<Transfer>,
}
impl Drop for Transfers {
    fn drop(&mut self) {
        for (i, transfer) in self.layers.iter().enumerate() {
            if transfer.host_free.is_some() {
                let sync_ok = transfer.stream.synchronize().is_ok();
                if let Some(layer) = self.binding.shared.layers.get(i) {
                    if !sync_ok {
                        layer.cancelled.store(true, Ordering::Release);
                    }
                    layer.host_targets.unregister_and_drain(self.binding.rank);
                }
            }
        }
    }
}
impl Transfers {
    pub fn new(binding: Binding, manifest: &ExecutionManifest, map_data: bool) -> Result<Self> {
        if let Some(buffer) = manifest
            .buffers
            .iter()
            .find(|buffer| buffer.name == "readiness_timestamps")
        {
            let grammar_interval = manifest
                .grammar_delivery
                .as_ref()
                .and_then(|binding| binding.controller.descriptor().readiness_interval);
            let expected_intervals = binding.shared.index.tables.len()
                + usize::from(grammar_interval.is_some());
            if buffer.shape[1] / 3 != expected_intervals
                || grammar_interval.is_some_and(|idx| idx != binding.shared.index.tables.len())
            {
                return Err(
                    "readiness interval count differs from the embedding table catalog".into(),
                );
            }
        }
        let mut transfers = Self {
            binding: binding.clone(),
            layers: Vec::with_capacity(binding.shared.index.tables.len()),
        };
        for (i, table) in binding.shared.index.tables.iter().enumerate() {
            let stream = Stream::open(manifest.context, manifest.device)?;
            let lane = if binding.shared.layers[i].per_rank {
                binding.rank
            } else {
                0
            };
            let mut flags = [0; STAGING_FRAMES];
            let mut mapped_data = [0; STAGING_FRAMES];
            for (frame, staging) in binding.shared.layers[i].staging[lane].iter().enumerate() {
                flags[frame] = stream.mapped_address(&staging.ready)?;
                if map_data {
                    mapped_data[frame] = stream.mapped_address(&staging.data)?;
                }
            }
            let resolve_mailbox = |name: &str| -> Result<(usize, usize)> {
                let buffer = manifest.buffer(name)?;
                let address = stream.host_address(buffer.address, buffer.nbytes)?;
                Ok((address, buffer.nbytes))
            };
            let request = table
                .request
                .as_deref()
                .map(|name| {
                    let (address, nbytes) = resolve_mailbox(name)?;
                    let required = binding
                        .shared
                        .max_tokens
                        .checked_mul(table.heads)
                        .and_then(|rows| rows.checked_add(1))
                        .and_then(|slots| slots.checked_mul(std::mem::size_of::<i64>()))
                        .ok_or("n-gram request mailbox exceeds host range")?;
                    if nbytes < required {
                        return Err("n-gram request mailbox is smaller than staged capacity".into());
                    }
                    Ok::<_, Error>((address, address + nbytes - 8))
                })
                .transpose()?;
            let prefetch = table
                .prefetch
                .as_ref()
                .map(|(name, max_rows)| {
                    let (address, nbytes) = resolve_mailbox(name)?;
                    let required = max_rows
                        .checked_add(2)
                        .and_then(|slots| slots.checked_mul(std::mem::size_of::<i64>()))
                        .ok_or("n-gram prefetch mailbox exceeds host range")?;
                    if nbytes < required {
                        return Err(
                            "n-gram prefetch mailbox is smaller than declared capacity".into(),
                        );
                    }
                    Ok::<_, Error>(AdvisoryMailbox {
                        address,
                        count: address + nbytes - 16,
                        flag: address + nbytes - 8,
                        max_rows: *max_rows,
                    })
                })
                .transpose()?;
            let weights_buf = manifest.buffer(&table.weights)?;
            let scales_buf = table
                .scales
                .as_deref()
                .map(|name| manifest.buffer(name))
                .transpose()?;
            let weights_host_addr =
                stream.mapped_host_address(weights_buf.address, weights_buf.nbytes)?;
            let scales_host_addr = scales_buf
                .as_ref()
                .map(|buf| stream.mapped_host_address(buf.address, buf.nbytes))
                .transpose()?
                .flatten();
            let host_free = if weights_host_addr.is_some() || scales_host_addr.is_some() {
                let free_word = Arc::new(stream.mapped_host_buffer(4)?);
                let free_gpu = stream.mapped_address(&free_word)?;
                binding.shared.layers[i].host_targets.register(
                    binding.rank,
                    HostTarget {
                        weights: weights_host_addr.map(|addr| (addr, weights_buf.nbytes)),
                        scales: scales_host_addr
                            .zip(scales_buf.as_ref())
                            .map(|(addr, buf)| (addr, buf.nbytes)),
                        free_word: Arc::clone(&free_word),
                        retired: Arc::new(AtomicBool::new(false)),
                    },
                );
                Some((free_gpu, free_word))
            } else {
                None
            };
            transfers.layers.push(Transfer {
                stream,
                flags,
                mapped_data,
                weights: weights_buf.address,
                scales: scales_buf.map(|buf| buf.address),
                weights_host: weights_host_addr.is_some(),
                scales_host: scales_host_addr.is_some(),
                host_free,
                event: binding.events[i],
                request,
                prefetch,
            });
        }
        Ok(transfers)
    }
    pub fn validate(&self, sequence: u64, tokens: usize, uploads: &[Upload<'_>]) -> Result<()> {
        for (i, (transfer, table)) in self
            .layers
            .iter()
            .zip(&self.binding.shared.index.tables)
            .enumerate()
        {
            let rows = if transfer.request.is_some() {
                tokens
                    .checked_mul(table.heads)
                    .ok_or("Engram row count overflow")?
            } else {
                let upload = uploads
                    .iter()
                    .find(|u| u.buffer == table.hashes)
                    .ok_or("step lacks n-gram hash IDs")?;
                if upload.offset != 0 || upload.bytes.len() % (table.heads * 8) != 0 {
                    return Err("invalid n-gram hash upload".into());
                }
                upload.bytes.len() / 8
            };
            self.binding
                .shared
                .validate_start(i, self.binding.rank, sequence, rows)?;
        }
        Ok(())
    }

    pub fn enqueue(
        &self,
        sequence: u64,
        tokens: usize,
        uploads: &[Upload<'_>],
        inputs_ready: &Event,
        compute: Option<&crate::queued_copy::QueuedCopy>,
    ) -> Result<()> {
        self.validate(sequence, tokens, uploads)?;
        for (i, (transfer, table)) in self
            .layers
            .iter()
            .zip(&self.binding.shared.index.tables)
            .enumerate()
        {
            let heads = table.heads;
            let requests = if let Some((address, flag)) = transfer.request {
                Requests::Device {
                    address,
                    flag,
                    sequence,
                    rows: tokens * heads,
                    advisory: transfer.prefetch,
                }
            } else {
                let upload = uploads
                    .iter()
                    .find(|u| u.buffer == table.hashes)
                    .ok_or("step lacks n-gram hash IDs")?;
                if upload.offset != 0 || upload.bytes.len() % (heads * 8) != 0 {
                    return Err("invalid n-gram hash upload".into());
                }
                Requests::Host(
                    upload
                        .bytes
                        .chunks_exact(8)
                        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                        .collect(),
                )
            };
            let (rows, generation) =
                self.binding
                    .shared
                    .start(i, self.binding.rank, sequence, requests)?;
            let frame = sequence as usize % STAGING_FRAMES;
            let lane = if self.binding.shared.layers[i].per_rank {
                self.binding.rank
            } else {
                0
            };
            let staging = &self.binding.shared.layers[i].staging[lane][frame];
            // The model stream records inputs_ready after the preceding graph, so the upload
            // cannot overwrite tables still consumed by that graph. Each graph waits for
            // its host gather before the following graph can overwrite the mailbox.
            transfer.stream.wait(inputs_ready)?;
            unsafe {
                // The reader publishes each staging generation on both success and failure.
                // A queued stream memory wait can block the expert uploads the previous graph needs.
                match compute {
                    Some(kernel) => {
                        if let Some((free_gpu, _)) = &transfer.host_free {
                            transfer.stream.write_value(*free_gpu, sequence as u32)?;
                        }
                        kernel.wait_for_rows(&transfer.stream, transfer.flags[frame], generation)?;
                    }
                    None => {
                        if let Some((free_gpu, _)) = &transfer.host_free {
                            transfer.stream.write_then_wait_value(
                                *free_gpu,
                                sequence as u32,
                                transfer.flags[frame],
                                generation,
                            )?;
                        } else {
                            transfer
                                .stream
                                .wait_value(transfer.flags[frame], generation)?;
                        }
                    }
                }
                let upload = |dst, offset, bytes| match compute {
                    Some(kernel) => kernel.copy(
                        &transfer.stream,
                        dst,
                        transfer.mapped_data[frame] + offset,
                        bytes,
                    ),
                    None => transfer.stream.upload(dst, &staging.data, offset, bytes),
                };
                if !transfer.weights_host {
                    upload(transfer.weights, 0, rows * table.planes.weights.row_bytes)?;
                }
                if !transfer.scales_host
                    && let (Some(scales_dst), Some(scales_plane)) =
                        (transfer.scales, &table.planes.scales)
                {
                    upload(
                        scales_dst,
                        rows * table.planes.weights.row_bytes,
                        rows * scales_plane.row_bytes,
                    )?;
                }
                transfer.stream.record_borrowed(transfer.event)?;
            }
        }
        Ok(())
    }
    pub fn finish(&self, sequence: u64) -> Result<()> {
        self.binding.shared.finish(self.binding.rank, sequence)
    }
    pub fn cancel(&self) {
        for layer in &self.binding.shared.layers {
            layer.cancelled.store(true, Ordering::Release);
        }
    }
    pub fn drain(&self) -> Result<()> {
        let mut error = None;
        for transfer in &self.layers {
            error = error.or(transfer.stream.synchronize().err());
        }
        error.map_or(Ok(()), Err)
    }
}

pub(crate) fn consumes(kind: GraphKind) -> bool {
    matches!(
        kind,
        GraphKind::Prefill
            | GraphKind::TerminalPrefill
            | GraphKind::ScoredPrefill
            | GraphKind::Decode
            | GraphKind::Speculative
            | GraphKind::Mixed
    )
}

#[cfg(test)]
mod tests {
    struct TempFile(std::path::PathBuf);
    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    use super::*;

    #[test]
    fn staging_budget_covers_two_payloads_and_ready_flags_per_table() {
        let table = Table {
            layer: 1,
            planes: Planes::two(
                Plane::single(0, 0, 1024, 64),
                Plane::single(0, 1024, 128, 8),
            ),
            partition: None,
            heads: 4, per_rank: false, weights: "weights".into(), scales: Some("scales".into()),
            hashes: "hashes".into(), event: "ready".into(), request: None,
            prefetch: None,
        };
        let index = Index { tables: vec![table.clone(), table] };
        assert_eq!(staging_bytes(&index, 128, 3).unwrap(), 2 * 2 * (128 * 4 * (64 + 8) + 4));
        assert!(staging_bytes(&index, usize::MAX, 1).is_err());

        // Per-rank compact staging multiplies staging frames by the rank count in the group.
        let compact = Table {
            layer: 1,
            planes: Planes::two(
                Plane::single(0, 0, 1024, 256),
                Plane::single(0, 1024, 32, 8),
            ),
            partition: None,
            heads: 8, per_rank: true, weights: "weights".into(), scales: Some("scales".into()),
            hashes: "hashes".into(), event: "ready".into(), request: Some("requests".into()),
            prefetch: None,
        };
        let legacy = Table { heads: 24, per_rank: false, ..compact.clone() };
        let compact_bytes = staging_bytes(&Index { tables: vec![compact] }, 16384, 3).unwrap();
        let legacy_bytes = staging_bytes(&Index { tables: vec![legacy] }, 16384, 3).unwrap();
        assert_eq!(compact_bytes - 3 * 2 * 4, legacy_bytes - 2 * 4);
    }

    #[test]
    fn two_frames_require_all_rank_retirement_before_reuse() {
        let mut states: [State; STAGING_FRAMES] = std::array::from_fn(|_| State::default());
        for sequence in 1..=2 {
            let state = &mut states[sequence as usize % STAGING_FRAMES];
            assert!(state.prepare(0, sequence, 24, 2).unwrap());
            assert!(!state.prepare(1, sequence, 24, 2).unwrap());
        }
        let first = &mut states[1];
        first.finish(0, 1).unwrap();
        assert!(first.prepare(0, 3, 48, 2).is_err());
        assert_eq!(first.sequence, 1);
        first.finish(1, 1).unwrap();
        assert!(first.prepare(0, 3, 48, 2).unwrap());
        assert_eq!(first.generation, 2);
        assert_eq!(first.rows, 48);
        assert_eq!(states[0].sequence, 2);
        assert_eq!(states[0].completed, 0);
    }

    #[test]
    fn frame_rejects_stale_duplicate_and_mismatched_rank_work() {
        let mut state = State::default();
        assert!(state.prepare(0, 0, 24, 2).is_err());
        assert!(state.prepare(2, 1, 24, 2).is_err());
        state.prepare(0, 1, 24, 2).unwrap();
        assert!(state.prepare(0, 1, 24, 2).is_err());
        assert!(state.prepare(1, 1, 48, 2).is_err());
        assert!(state.finish(1, 1).is_err());
        assert!(state.finish(0, 3).is_err());
        state.prepare(1, 1, 24, 2).unwrap();
        state.finish(0, 1).unwrap();
        assert!(state.finish(0, 1).is_err());
        state.finish(1, 1).unwrap();
        state.prepare(0, 3, 24, 2).unwrap();
        assert!(state.prepare(1, 1, 24, 2).is_err());
    }

    #[test]
    fn device_request_wait_observes_publication_and_cancellation() {
        let ids = [17i64, 31, 47];
        let flag = AtomicU64::new(0);
        let cancelled = AtomicBool::new(false);
        let request = || Requests::Device {
            address: ids.as_ptr() as usize,
            flag: &flag as *const AtomicU64 as usize,
            sequence: 7,
            rows: ids.len(),
            advisory: None,
        };
        thread::scope(|scope| {
            let worker = scope.spawn(|| request().read(&cancelled));
            flag.store(7, Ordering::Release);
            assert_eq!(worker.join().unwrap().unwrap(), ids);
        });
        flag.store(0, Ordering::Release);
        cancelled.store(true, Ordering::Release);
        assert!(request().read(&cancelled).is_err());
    }

    /// Runs `wait` on its own thread with a `PublishedProbe` installed. Once the waiter has taken
    /// two wait steps after the spin phase, so at least one whole step ran on its still unchanged
    /// word, runs `act` and returns the wait's result with the probe. If the waiter never gets
    /// there or does not return within 10 s of `act`, runs `release` (which cancels and stores the
    /// awaited value) and fails without joining, so a stuck waiter cannot hang the suite.
    fn wait_past_spin_then<T: Send + 'static>(
        wait: impl FnOnce() -> T + Send + 'static,
        act: impl FnOnce(),
        release: impl FnOnce(),
    ) -> (T, Arc<PublishedProbe>) {
        let probe = Arc::new(PublishedProbe::default());
        let installed = Arc::clone(&probe);
        let (sender, receiver) = mpsc::channel();
        thread::spawn(move || {
            PUBLISHED_PROBE.with(|slot| *slot.borrow_mut() = Some(installed));
            let _ = sender.send(wait());
        });
        let start = std::time::Instant::now();
        while probe.steps.load(Ordering::Relaxed) < 2 {
            if start.elapsed() > Duration::from_secs(10) {
                release();
                panic!("the waiter did not reach a post-spin wait step within 10 s");
            }
            thread::yield_now();
        }
        act();
        match receiver.recv_timeout(Duration::from_secs(10)) {
            Ok(result) => (result, probe),
            Err(_) => {
                release();
                panic!("the wait did not return within 10 s");
            }
        }
    }

    #[test]
    fn published_word_waits_park_and_observe_stores_cancellation_and_retirement() {
        // Where the readers park, the step that ran on the unchanged word must have taken a
        // hardware-wait park (`WFET` on Linux aarch64, `MWAITX`/`UMWAIT` on Linux x86_64).
        #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
        let parks_expected = published_park_ticks() != 0;
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        let parks_expected = crate::execution::host_wait::has_hw_wait();
        #[cfg(not(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "x86_64"))))]
        let parks_expected = false;
        let check_parks = |probe: &PublishedProbe| {
            assert!(
                !parks_expected || probe.parks.load(Ordering::Relaxed) > 0,
                "expected hardware-wait park"
            );
        };

        // The waiter threads are not joined when a case fails, so their data must outlive them.
        let ids: &'static [i64; 3] = &[5, 8, 13];
        let flag: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(3)));
        let cancelled: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
        let published = 3u64 | (1u64 << 32);
        let request = move |sequence| Requests::Device {
            address: ids.as_ptr() as usize,
            flag: flag as *const AtomicU64 as usize,
            sequence,
            rows: ids.len(),
            advisory: None,
        };
        let cancel = move || cancelled.store(true, Ordering::Release);
        let release = move |sequence| {
            cancel();
            flag.store(sequence, Ordering::Release);
        };

        // A publication that changes only the upper half of the flag.
        let (read, probe) = wait_past_spin_then(
            move || request(published).read(cancelled),
            || flag.store(published, Ordering::Release),
            || release(published),
        );
        assert_eq!(read.unwrap(), *ids);
        check_parks(&probe);

        // Cancellation while the reader waits; nothing stores to the flag.
        let (read, probe) = wait_past_spin_then(
            move || request(published + 1).read(cancelled),
            cancel,
            || release(published + 1),
        );
        assert!(read.is_err());
        check_parks(&probe);

        let free_word: &'static AtomicU32 = Box::leak(Box::new(AtomicU32::new(1)));
        let stop: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
        let retired: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
        let free_ptr = free_word.as_ptr() as usize;
        let release = move |value| {
            stop.store(true, Ordering::Release);
            free_word.store(value, Ordering::Release);
        };

        // The free word reaches the target.
        let (freed, probe) = wait_past_spin_then(
            move || wait_host_target_free(free_ptr, 2, stop, Some(retired)),
            || free_word.store(2, Ordering::Release),
            || release(2),
        );
        freed.unwrap();
        check_parks(&probe);

        // Retirement while the reader waits; nothing stores to the free word.
        let (freed, probe) = wait_past_spin_then(
            move || wait_host_target_free(free_ptr, 3, stop, Some(retired)),
            || retired.store(true, Ordering::Release),
            || release(3),
        );
        assert!(freed.is_err());
        check_parks(&probe);
    }

    #[test]
    fn advisory_mailbox_snapshot_validates_sequence_and_clamps_row_count() {
        let storage = [11i64, 22, 33, 44, 3, 9];
        let mailbox = AdvisoryMailbox {
            address: storage.as_ptr() as usize,
            count: unsafe { storage.as_ptr().add(4) } as usize,
            flag: unsafe { storage.as_ptr().add(5) } as usize,
            max_rows: 4,
        };
        let mut out = vec![99];
        // Mismatched sequence yields empty snapshot.
        mailbox.snapshot(8, &mut out);
        assert!(out.is_empty());
        // Matching sequence copies exact count.
        mailbox.snapshot(9, &mut out);
        assert_eq!(out, vec![11, 22, 33]);
        // Excessive count is clamped to max_rows.
        unsafe { std::ptr::write_volatile(mailbox.count as *mut i64, 999) };
        mailbox.snapshot(9, &mut out);
        assert_eq!(out, vec![11, 22, 33, 44]);
        // Non-positive count yields empty snapshot.
        unsafe { std::ptr::write_volatile(mailbox.count as *mut i64, 0) };
        mailbox.snapshot(9, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn multi_lane_worker_prefers_ready_or_cancelled_gather_over_advisory_warming() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-priority-{}-{:?}.bin",
            std::process::id(),
            thread::current().id()
        ));
        let rows = 64;
        let bytes: Vec<u8> = (0..rows * 90)
            .map(|i| ((i * 23 + 3) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, 0, rows * 80, 80),
            Plane::single(0, (rows * 80) as u64, rows * 10, 10),
        );
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
        let stats = Arc::new(Stats::default());
        let mut reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            1 << 20,
            8,
            stats.clone(),
            1,
            false,
        )
        .unwrap();

        let mut f0 = vec![0u8; 2 * 90];
        let mut f1 = vec![0u8; 2 * 90];
        let all_buffers = vec![Arc::new([TestStaging::new(&mut f0), TestStaging::new(&mut f1)])];
        let targets = HostTargets::new(1, false);
        let stop = AtomicBool::new(false);
        let (sender, receiver) = mpsc::sync_channel::<Job>(STAGING_FRAMES);

        let ids1 = [1i64, 2];
        let flag1 = AtomicU64::new(1);
        let adv1 = [10i64, 11, 2, 1];
        let ids2 = [10i64, 11];
        let flag2 = AtomicU64::new(0);

        thread::scope(|scope| {
            let stop_ref = &stop;
            let buffers_ref = &all_buffers;
            let targets_ref = &targets;
            let worker_planes = planes.clone();
            let handle = scope.spawn(move || {
                run_multi_lane_worker(
                    &mut reader,
                    &worker_planes,
                    buffers_ref,
                    targets_ref,
                    1,
                    4,
                    8,
                    4,
                    90,
                    stop_ref,
                    &receiver,
                );
            });

            // Step 1 ready + advisory rows [10, 11]; step 2 unpublished -> worker warms [10, 11]
            // while waiting on step 2, then serves step 2 from cache once published.
            sender
                .send(Job {
                    lane: 0,
                    frame: 0,
                    generation: 1,
                    sequence: 1,
                    requests: Requests::Device {
                        address: ids1.as_ptr() as usize,
                        flag: &flag1 as *const AtomicU64 as usize,
                        sequence: 1,
                        rows: 2,
                        advisory: Some(AdvisoryMailbox {
                            address: adv1.as_ptr() as usize,
                            count: unsafe { adv1.as_ptr().add(2) } as usize,
                            flag: unsafe { adv1.as_ptr().add(3) } as usize,
                            max_rows: 2,
                        }),
                    },
                })
                .unwrap();
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while all_buffers[0][0].ready.load(Ordering::Acquire) != 1
                || stats.prefetch_rows_loaded.load(Ordering::Relaxed) != 2
            {
                assert!(std::time::Instant::now() < deadline, "timed out waiting for step 1 warm");
                thread::sleep(Duration::from_millis(1));
            }
            // Send unpublished job, then cancel it -> worker must release its frame with cancelled error.
            sender
                .send(Job {
                    lane: 0,
                    frame: 1,
                    generation: 2,
                    sequence: 2,
                    requests: Requests::Device {
                        address: ids2.as_ptr() as usize,
                        flag: &flag2 as *const AtomicU64 as usize,
                        sequence: 2,
                        rows: 2,
                        advisory: None,
                    },
                })
                .unwrap();
            stop.store(true, Ordering::Release);
            drop(sender);
            handle.join().unwrap();
        });

        assert_eq!(all_buffers[0][1].ready.load(Ordering::Acquire), 2);
        assert!(
            all_buffers[0][1]
                .error
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|e| e.to_string().contains("cancelled"))
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn deferred_commit_populates_output_before_cache_insertion() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-deferred-{}.bin",
            std::process::id()
        ));
        let rows = 64;
        let bytes: Vec<u8> = (0..rows * (80 + 10))
            .map(|i| ((i * 29 + 7) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, 0, rows * 80, 80),
            Plane::single(0, (rows * 80) as u64, rows * 10, 10),
        );
        let stats = Arc::new(Stats::default());
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
        let mut reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            4096,
            16,
            stats.clone(),
            1,
            false,
        )
        .unwrap();
        let mut reference = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            1 << 20,
            16,
            Arc::default(),
            1,
            false,
        )
        .unwrap();
        let ids = [3i64, 17, 3, -1];
        let mut output = vec![0xa5u8; ids.len() * 90];
        let pending = reader
            .gather_into_output(&planes, &ids, &mut output)
            .unwrap();
        assert!(pending);
        assert_eq!(stats.total_gathers(), 1);
        let gather_ns_before_commit = stats.total_gather_ns();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 0);
        let mut ref_output = vec![0x3cu8; ids.len() * 90];
        reference.gather(&planes, &ids, &mut ref_output).unwrap();
        assert_eq!(output, ref_output);
        drop(reference);
        assert_eq!(&output[..80], &bytes[3 * 80..4 * 80]);
        assert_eq!(&output[80..160], &bytes[17 * 80..18 * 80]);
        assert_eq!(&output[160..240], &bytes[3 * 80..4 * 80]);
        assert_eq!(&output[240..320], &[0u8; 80]);
        assert_eq!(&output[320..330], &bytes[rows * 80 + 3 * 10..rows * 80 + 4 * 10]);
        assert_eq!(&output[330..340], &bytes[rows * 80 + 17 * 10..rows * 80 + 18 * 10]);
        assert_eq!(&output[340..350], &bytes[rows * 80 + 3 * 10..rows * 80 + 4 * 10]);
        assert_eq!(&output[350..360], &[0u8; 10]);

        reader.commit_misses();
        assert_eq!(stats.total_gathers(), 1);
        assert_eq!(
            stats.total_gather_ns(),
            gather_ns_before_commit
        );
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 2);
        #[cfg(feature = "server")]
        {
            let mut rendered = String::new();
            stats.render(&mut rendered);
            assert!(rendered.contains(
                "# HELP flare_engram_gather_nanoseconds_total Wall time staging embedding row gathers before signaling readiness, excluding deferred row-cache insertion."
            ));
        }

        let reads_after_first = stats.disk_reads.load(Ordering::Relaxed);
        let mut second = vec![0x5au8; ids.len() * 90];
        assert!(
            !reader
                .gather_into_output(&planes, &ids, &mut second)
                .unwrap()
        );
        assert_eq!(second, output);
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads_after_first);

        // Overflow the bounded 4-way sets across batches to verify batched added/evicted counts.
        let capacity = stats.capacity_rows.load(Ordering::Relaxed) as usize;
        assert!(capacity > 0 && capacity < rows);
        let mut sweep_out = vec![0u8; 16 * 90];
        for chunk in (0..rows as i64).collect::<Vec<_>>().chunks(16) {
            if reader
                .gather_into_output(&planes, chunk, &mut sweep_out[..chunk.len() * 90])
                .unwrap()
            {
                reader.commit_misses();
            }
        }
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), capacity as u64);
        assert!(stats.evictions.load(Ordering::Relaxed) > 0);
        drop(reader);

        let mut uncached = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            0,
            16,
            Arc::default(),
            1,
            false,
        )
        .unwrap();
        let mut padding_only = vec![0xffu8; 90];
        assert!(
            !uncached
                .gather_into_output(&planes, &[-1], &mut padding_only)
                .unwrap()
        );
        assert_eq!(padding_only, vec![0u8; 90]);
        let mut uncached_out = vec![0u8; ids.len() * 90];
        assert!(
            !uncached
                .gather_into_output(&planes, &ids, &mut uncached_out)
                .unwrap()
        );
        assert_eq!(uncached_out, output);

        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn pending_commit_clears_across_validation_errors_disk_errors_and_warming() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-pending-commit-{}.bin",
            std::process::id()
        ));
        let rows = 64;
        let bytes: Vec<u8> = (0..rows * 90)
            .map(|i| ((i * 19 + 11) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, 0, rows * 80, 80),
            Plane::single(0, (rows * 80) as u64, rows * 10, 10),
        );
        let stats = Arc::new(Stats::default());
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
        let mut reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            1 << 20,
            4,
            stats.clone(),
            1,
            false,
        )
        .unwrap();

        // 1. Staging size mismatch in Reader::gather_into_output clears prior pending_commit.
        let mut out = vec![0u8; 2 * 90];
        assert!(reader.gather_into_output(&planes, &[3, 17], &mut out).unwrap());
        assert!(reader.gather_into_output(&planes, &[3], &mut out).is_err());
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 0);

        // 2. Out-of-range row ID in Reader::gather_into_output clears prior pending_commit.
        assert!(reader.gather_into_output(&planes, &[3, 17], &mut out).unwrap());
        let mut one = vec![0u8; 90];
        assert!(
            reader
                .gather_into_output(&planes, &[rows as i64], &mut one)
                .is_err()
        );
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 0);

        // 3. Workspace max_rows overflow in CachedReader::gather_into_output clears prior pending_commit.
        assert!(reader.gather_into_output(&planes, &[3, 17], &mut out).unwrap());
        let mut five = vec![0u8; 5 * 90];
        assert!(
            reader
                .gather_into_output(&planes, &[1, 2, 3, 4, 5], &mut five)
                .is_err()
        );
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 0);

        // 4. Advisory warm (including multi-chunk batches past max_rows) clears prior
        // uncommitted misses and never leaves stale commit state.
        assert!(reader.gather_into_output(&planes, &[3, 17], &mut out).unwrap());
        assert_eq!(reader.warm(&planes, &[42, 43, 44, 45, 46]).unwrap(), 5);
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 5);
        assert_eq!(stats.prefetch_rows_loaded.load(Ordering::Relaxed), 5);
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 5);
        let reads_before_probe = stats.disk_reads.load(Ordering::Relaxed);
        assert!(!reader.gather_into_output(&planes, &[42, 46], &mut out).unwrap());
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads_before_probe);
        assert!(reader.gather_into_output(&planes, &[3], &mut one).unwrap());
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 6);

        // 5. Disk read failures in gather_into_output and warm clear pending state so
        // truncated bytes never enter RowCache.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();
        assert!(reader.gather_into_output(&planes, &[25], &mut one).is_err());
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 6);
        assert!(reader.warm(&planes, &[26]).is_err());
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 6);

        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn worker_catches_commit_panic_and_drains_pipelined_frame_or_skips_on_stop() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-commit-panic-{}.bin",
            std::process::id()
        ));
        let rows = 64;
        let bytes: Vec<u8> = (0..rows * 90)
            .map(|i| ((i * 37 + 5) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, 0, rows * 80, 80),
            Plane::single(0, (rows * 80) as u64, rows * 10, 10),
        );
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());

        // Teardown path: when `stop` is already set after staging, `commit_gathered_misses`
        // skips `commit_misses` (even if `RowCache` payload is truncated) and clears state.
        let teardown_stats = Arc::new(Stats::default());
        let mut teardown_reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            1 << 20,
            8,
            teardown_stats.clone(),
            1,
            false,
        )
        .unwrap();
        let mut staged = vec![0u8; 2 * 90];
        assert!(
            teardown_reader
                .gather_into_output(&planes, &[3, 17], &mut staged)
                .unwrap()
        );
        teardown_reader.truncate_cache_payload_for_test();
        let teardown_error = Mutex::new(None);
        let teardown_stop = AtomicBool::new(true);
        let mut cleared = false;
        commit_gathered_misses_to_error(
            &mut teardown_reader,
            &teardown_error,
            &teardown_stop,
            || cleared = true,
        );
        assert!(!cleared);
        assert!(teardown_error.lock().unwrap().is_none());
        assert_eq!(teardown_stats.resident_rows.load(Ordering::Relaxed), 0);
        teardown_reader.commit_misses();
        assert_eq!(teardown_stats.resident_rows.load(Ordering::Relaxed), 0);
        drop(teardown_reader);

        // Worker panic path (`STAGING_FRAMES = 2`): frame 0 stages misses and signals ready = 1,
        // then panics inside `commit_misses`. The production worker must catch the panic, record
        // the error, set `stop = true`, and release pipelined frame 1 (whose device flag is still
        // 0) instead of unwinding and leaving frame 1 hung.
        let worker_stats = Arc::new(Stats::default());
        let mut worker_reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            1 << 20,
            8,
            worker_stats.clone(),
            1,
            false,
        )
        .unwrap();
        worker_reader.truncate_cache_payload_for_test();

        let mut frame0_bytes = vec![0xa5u8; 2 * 90];
        let mut frame1_bytes = vec![0x5au8; 2 * 90];
        let all_buffers = vec![Arc::new([
            TestStaging::new(&mut frame0_bytes),
            TestStaging::new(&mut frame1_bytes),
        ])];
        let targets = HostTargets::new(1, false);
        let stop = AtomicBool::new(false);

        let frame0_ids = [3i64, 17];
        let frame0_flag = AtomicU64::new(1);
        let advisory_storage = [19i64, 23, 2, 1];
        let advisory = AdvisoryMailbox {
            address: advisory_storage.as_ptr() as usize,
            count: unsafe { advisory_storage.as_ptr().add(2) } as usize,
            flag: unsafe { advisory_storage.as_ptr().add(3) } as usize,
            max_rows: 2,
        };
        let frame1_ids = [7i64, 11];
        let frame1_flag = AtomicU64::new(0);

        let (sender, receiver) = mpsc::sync_channel::<Job>(STAGING_FRAMES);
        sender
            .send(Job {
                lane: 0,
                frame: 0,
                generation: 1,
                sequence: 1,
                requests: Requests::Device {
                    address: frame0_ids.as_ptr() as usize,
                    flag: &frame0_flag as *const AtomicU64 as usize,
                    sequence: 1,
                    rows: frame0_ids.len(),
                    advisory: Some(advisory),
                },
            })
            .unwrap();
        sender
            .send(Job {
                lane: 0,
                frame: 1,
                generation: 2,
                sequence: 2,
                requests: Requests::Device {
                    address: frame1_ids.as_ptr() as usize,
                    flag: &frame1_flag as *const AtomicU64 as usize,
                    sequence: 2,
                    rows: frame1_ids.len(),
                    advisory: None,
                },
            })
            .unwrap();
        drop(sender);

        thread::scope(|scope| {
            let stop_ref = &stop;
            let buffers_ref = &all_buffers;
            let targets_ref = &targets;
            let handle = scope.spawn(move || {
                run_multi_lane_worker(
                    &mut worker_reader,
                    &planes,
                    buffers_ref,
                    targets_ref,
                    1,
                    2,
                    8,
                    4,
                    90,
                    stop_ref,
                    &receiver,
                );
            });
            handle.join().unwrap();
        });

        assert!(stop.load(Ordering::Acquire));
        assert_eq!(all_buffers[0][0].ready.load(Ordering::Acquire), 1);
        assert_eq!(all_buffers[0][1].ready.load(Ordering::Acquire), 2);
        assert_eq!(&frame0_bytes[..80], &bytes[3 * 80..4 * 80]);
        assert_eq!(&frame0_bytes[80..160], &bytes[17 * 80..18 * 80]);
        assert_eq!(frame1_bytes, vec![0u8; 2 * 90]);
        assert!(
            all_buffers[0][0]
                .error
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|e| e.to_string().contains("panicked"))
        );
        assert!(
            all_buffers[0][1]
                .error
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|e| e.to_string().contains("cancelled"))
        );
        assert_eq!(worker_stats.prefetch_rows_loaded.load(Ordering::Relaxed), 0);

        std::fs::remove_file(path).unwrap();
    }

    #[cfg(feature = "server")]
    #[test]
    fn render_all_sums_distinct_stores_and_matches_single_store_render() {
        let mut empty = String::new();
        Stats::render_all(&[], &mut empty);
        assert!(empty.is_empty());

        let stores: Vec<Arc<Stats>> = (1u64..=4)
            .map(|rank| {
                let s = Arc::new(Stats::default());
                s.gathers_ram.store(rank, Ordering::Relaxed);
                s.gathers_cache.store(rank * 2, Ordering::Relaxed);
                s.gathers_disk.store(rank * 3, Ordering::Relaxed);
                s.gathers_mixed.store(rank * 4, Ordering::Relaxed);
                s.gather_ram_ns.store(rank * 10, Ordering::Relaxed);
                s.gather_cache_ns.store(rank * 30, Ordering::Relaxed);
                s.gather_disk_ns.store(rank * 60, Ordering::Relaxed);
                s.hits.store(rank * 3, Ordering::Relaxed);
                s.misses.store(rank * 5, Ordering::Relaxed);
                s.evictions.store(rank * 7, Ordering::Relaxed);
                s.resident_rows.store(rank * 11, Ordering::Relaxed);
                s.capacity_rows.store(rank * 13, Ordering::Relaxed);
                s.cache_bytes.store(rank * 1024, Ordering::Relaxed);
                s.resident_scale_bytes.store(rank * 256, Ordering::Relaxed);
                s.disk_reads.store(rank * 17, Ordering::Relaxed);
                s.disk_bytes.store(rank * 4096, Ordering::Relaxed);
                s.disk_plan_ns.store(rank * 19, Ordering::Relaxed);
                s.disk_submit_ns.store(rank * 23, Ordering::Relaxed);
                s.disk_wait_ns.store(rank * 29, Ordering::Relaxed);
                s.disk_complete_ns.store(rank * 31, Ordering::Relaxed);
                s.prefetch_rows_loaded.store(rank * 37, Ordering::Relaxed);
                s.prefetch_errors.store(rank * 2, Ordering::Relaxed);
                s
            })
            .collect();

        let mut single = String::new();
        stores[0].render(&mut single);
        let mut single_all = String::new();
        Stats::render_all(&stores[..1], &mut single_all);
        assert_eq!(single_all, single);

        let mut aggregated = String::new();
        Stats::render_all(&stores, &mut aggregated);
        let expected_metrics = [
            ("flare_engram_gathers_total", "counter", 100u64),
            ("flare_engram_gather_nanoseconds_total", "counter", 1000),
            ("flare_engram_row_cache_hits_total", "counter", 30),
            ("flare_engram_row_cache_misses_total", "counter", 50),
            ("flare_engram_row_cache_evictions_total", "counter", 70),
            ("flare_engram_row_cache_resident_rows", "gauge", 110),
            ("flare_engram_row_cache_capacity_rows", "gauge", 130),
            ("flare_engram_row_cache_bytes", "gauge", 10240),
            ("flare_engram_resident_scale_bytes", "gauge", 2560),
            ("flare_engram_disk_reads_total", "counter", 170),
            ("flare_engram_disk_bytes_total", "counter", 40960),
            ("flare_engram_disk_plan_nanoseconds_total", "counter", 190),
            ("flare_engram_disk_submit_nanoseconds_total", "counter", 230),
            ("flare_engram_disk_wait_nanoseconds_total", "counter", 290),
            (
                "flare_engram_disk_complete_nanoseconds_total",
                "counter",
                310,
            ),
            ("flare_engram_prefetch_rows_loaded_total", "counter", 370),
            ("flare_engram_prefetch_errors_total", "counter", 20),
        ];
        let expected_source_ns = [("ram", 100u64), ("cache", 300), ("disk", 600)];
        let expected_outcomes = [("ram", 10u64), ("cache", 20), ("disk", 30), ("mixed", 40)];
        assert_eq!(
            aggregated.lines().count(),
            expected_metrics.len() * 3
                + (2 + expected_source_ns.len())
                + (2 + expected_outcomes.len())
        );
        let mut prev_pos = 0usize;
        for (metric, kind, expected) in expected_metrics {
            let type_line = format!("# TYPE {metric} {kind}\n");
            let val_line = format!("{metric} {expected}\n");
            let pos = aggregated[prev_pos..]
                .find(&type_line)
                .unwrap_or_else(|| panic!("missing `{type_line}` in order:\n{aggregated}"));
            prev_pos += pos + type_line.len();
            assert!(
                aggregated[prev_pos..].starts_with(&val_line),
                "expected `{val_line}` after `{type_line}` in:\n{aggregated}"
            );
            prev_pos += val_line.len();
        }
        let source_type = "# TYPE flare_engram_gather_source_nanoseconds_total counter\n";
        let pos = aggregated[prev_pos..]
            .find(source_type)
            .unwrap_or_else(|| panic!("missing `{source_type}` in order:\n{aggregated}"));
        prev_pos += pos + source_type.len();
        for (source, expected) in expected_source_ns {
            let val_line =
                format!("flare_engram_gather_source_nanoseconds_total{{source=\"{source}\"}} {expected}\n");
            assert!(
                aggregated[prev_pos..].starts_with(&val_line),
                "expected `{val_line}` in:\n{aggregated}"
            );
            prev_pos += val_line.len();
        }
        let outcome_type = "# TYPE flare_engram_gather_outcomes_total counter\n";
        let pos = aggregated[prev_pos..]
            .find(outcome_type)
            .unwrap_or_else(|| panic!("missing `{outcome_type}` in order:\n{aggregated}"));
        prev_pos += pos + outcome_type.len();
        for (outcome, expected) in expected_outcomes {
            let val_line =
                format!("flare_engram_gather_outcomes_total{{outcome=\"{outcome}\"}} {expected}\n");
            assert!(
                aggregated[prev_pos..].starts_with(&val_line),
                "expected `{val_line}` in:\n{aggregated}"
            );
            prev_pos += val_line.len();
        }

        // Saturating addition avoids wrapping on extreme counter values.
        let a = Arc::new(Stats::default());
        let b = Arc::new(Stats::default());
        a.disk_bytes.store(u64::MAX - 5, Ordering::Relaxed);
        b.disk_bytes.store(100, Ordering::Relaxed);
        a.gather_disk_ns.store(u64::MAX - 3, Ordering::Relaxed);
        b.gather_disk_ns.store(50, Ordering::Relaxed);
        a.gathers_mixed.store(u64::MAX - 1, Ordering::Relaxed);
        b.gathers_mixed.store(9, Ordering::Relaxed);
        let mut sat = String::new();
        Stats::render_all(&[a, b], &mut sat);
        assert!(sat.contains(&format!("flare_engram_disk_bytes_total {}\n", u64::MAX)));
        assert!(sat.contains(&format!(
            "flare_engram_gather_source_nanoseconds_total{{source=\"disk\"}} {}\n",
            u64::MAX
        )));
        assert!(sat.contains(&format!(
            "flare_engram_gather_outcomes_total{{outcome=\"mixed\"}} {}\n",
            u64::MAX
        )));
    }

    #[test]
    fn four_rank_partitioned_workers_warm_advisory_mailboxes_and_aggregate_metrics() {
        use std::io::Write as _;


        // Ensures worker threads wake and exit cleanly even if an assertion panics inside
        // `thread::scope` before the normal shutdown point.
        struct SenderGuard<'a> {
            senders: Vec<mpsc::SyncSender<Job>>,
            stops: &'a [AtomicBool],
        }
        impl Drop for SenderGuard<'_> {
            fn drop(&mut self) {
                for stop in self.stops {
                    stop.store(true, Ordering::Release);
                }
                self.senders.clear();
            }
        }

        const RANKS: usize = 4;
        const ROWS: usize = 64;
        const W_BYTES: usize = 80;
        const S_BYTES: usize = 10;
        const ROW_BYTES: usize = W_BYTES + S_BYTES;

        static UNIQUE_ID: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let run_id = UNIQUE_ID.fetch_add(1, Ordering::Relaxed);
        // Declared before `rank_readers` so readers close handles before temp files unlink.
        let mut files_guard = Vec::with_capacity(RANKS);
        let mut rank_bytes = Vec::with_capacity(RANKS);
        let mut rank_readers = Vec::with_capacity(RANKS);
        let mut rank_stats = Vec::with_capacity(RANKS);
        let planes = Planes::two(
            Plane::single(0, 0, ROWS * W_BYTES, W_BYTES),
            Plane::single(0, (ROWS * W_BYTES) as u64, ROWS * S_BYTES, S_BYTES),
        );

        for rank in 0..RANKS {
            let mut attempt = 0u64;
            let (path, mut created) = loop {
                let candidate = std::env::temp_dir().join(format!(
                    "helios-engram-4rank-warm-{pid}-{run_id}-{attempt}-r{rank}.bin"
                ));
                match std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&candidate)
                {
                    Ok(file) => break (candidate, file),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => attempt += 1,
                    Err(e) => panic!("create temp file {}: {e}", candidate.display()),
                }
            };
            // Register cleanup guard immediately after exclusive creation, before writing or
            // opening the direct reader, so any later failure still unlinks the file.
            files_guard.push(TempFile(path.clone()));
            let bytes: Vec<u8> = (0..ROWS * ROW_BYTES)
                .map(|i| ((i * 31 + rank * 17 + 5) & 0xff) as u8)
                .collect();
            created.write_all(&bytes).unwrap();
            drop(created);
            let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
            let stats = Arc::new(Stats::default());
            let reader = reader::Reader::from_files_with_depth(
                std::slice::from_ref(&file),
                &planes,
                false,
                1 << 20,
                16,
                stats.clone(),
                1,
                false,
                4,
            )
            .unwrap();
            rank_bytes.push(bytes);
            rank_readers.push(reader);
            rank_stats.push(stats);
        }

        // Run four independent rank worker threads: step 1 gathers rank-local demand rows and
        // publishes rank-local advisory lookahead IDs for step 2; step 2 gathers those warmed
        // rows with zero additional misses across all four ranks; step 3 triggers an advisory
        // disk read failure on rank 2 only and verifies fault isolation.
        let mut rank_frame0 = vec![vec![0xa5u8; 2 * ROW_BYTES]; RANKS];
        let mut rank_frame1 = vec![vec![0x5au8; 2 * ROW_BYTES]; RANKS];
        let rank_buffers: Vec<Vec<Arc<[TestStaging; STAGING_FRAMES]>>> = rank_frame0
            .iter_mut()
            .zip(rank_frame1.iter_mut())
            .map(|(f0, f1)| vec![Arc::new([TestStaging::new(f0), TestStaging::new(f1)])])
            .collect();
        let targets: Vec<HostTargets> = (0..RANKS).map(|_| HostTargets::new(1, false)).collect();
        let stops: [AtomicBool; RANKS] = std::array::from_fn(|_| AtomicBool::new(false));

        let step1_ids: [[i64; 2]; RANKS] = [[1, 2], [5, 6], [9, 10], [13, 14]];
        let step2_ids: [[i64; 2]; RANKS] = [[21, 22], [25, 26], [29, 30], [33, 34]];
        let step3_fault_advisory: [i64; 4] = [49, 50, 2, 3];
        let step1_flags: [AtomicU64; RANKS] = std::array::from_fn(|_| AtomicU64::new(1));
        let step2_flags: [AtomicU64; RANKS] = std::array::from_fn(|_| AtomicU64::new(2));
        let step3_flag_r2 = AtomicU64::new(3);
        let step1_advisory: [[i64; 4]; RANKS] =
            std::array::from_fn(|r| [step2_ids[r][0], step2_ids[r][1], 2, 1]);

        let wait_until = |cond: &dyn Fn() -> bool, label: &str| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !cond() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out waiting for {label}"
                );
                thread::sleep(std::time::Duration::from_millis(1));
            }
        };

        thread::scope(|scope| {
            let mut senders = Vec::with_capacity(RANKS);
            let mut receivers = Vec::with_capacity(RANKS);
            for _ in 0..RANKS {
                let (tx, rx) = mpsc::sync_channel::<Job>(STAGING_FRAMES);
                senders.push(tx);
                receivers.push(rx);
            }
            let mut handles = Vec::with_capacity(RANKS);
            for (rank, (mut reader, rx)) in rank_readers
                .into_iter()
                .zip(receivers.into_iter())
                .enumerate()
            {
                let stop_ref = &stops[rank];
                let buffers_ref = &rank_buffers[rank];
                let targets_ref = &targets[rank];
                let rank_planes = planes.clone();
                handles.push(scope.spawn(move || {
                    run_multi_lane_worker(
                        &mut reader,
                        &rank_planes,
                        buffers_ref,
                        targets_ref,
                        1,
                        4,
                        16,
                        4,
                        ROW_BYTES,
                        stop_ref,
                        &rx,
                    );
                }));
            }
            let sender_guard = SenderGuard {
                senders,
                stops: &stops,
            };

            for (rank, sender) in sender_guard.senders.iter().enumerate() {
                let adv = AdvisoryMailbox {
                    address: step1_advisory[rank].as_ptr() as usize,
                    count: unsafe { step1_advisory[rank].as_ptr().add(2) } as usize,
                    flag: unsafe { step1_advisory[rank].as_ptr().add(3) } as usize,
                    max_rows: 2,
                };
                sender
                    .send(Job {
                        lane: 0,
                        frame: 0,
                        generation: 1,
                        sequence: 1,
                        requests: Requests::Device {
                            address: step1_ids[rank].as_ptr() as usize,
                            flag: &step1_flags[rank] as *const AtomicU64 as usize,
                            sequence: 1,
                            rows: 2,
                            advisory: Some(adv),
                        },
                    })
                    .unwrap();
            }

            for (rank, (buffers, stats)) in rank_buffers.iter().zip(&rank_stats).enumerate() {
                wait_until(
                    &|| {
                        buffers[0][0].ready.load(Ordering::Acquire) == 1
                            && stats.prefetch_rows_loaded.load(Ordering::Relaxed) == 2
                    },
                    &format!("rank {rank} step 1 advisory warm"),
                );
                assert_eq!(stats.misses.load(Ordering::Relaxed), 2);
                assert_eq!(stats.hits.load(Ordering::Relaxed), 0);
            }

            for (rank, sender) in sender_guard.senders.iter().enumerate() {
                sender
                    .send(Job {
                        lane: 0,
                        frame: 1,
                        generation: 2,
                        sequence: 2,
                        requests: Requests::Device {
                            address: step2_ids[rank].as_ptr() as usize,
                            flag: &step2_flags[rank] as *const AtomicU64 as usize,
                            sequence: 2,
                            rows: 2,
                            advisory: None,
                        },
                    })
                    .unwrap();
            }
            for (rank, (buffers, stats)) in rank_buffers.iter().zip(&rank_stats).enumerate() {
                wait_until(
                    &|| buffers[0][1].ready.load(Ordering::Acquire) == 2,
                    &format!("rank {rank} step 2 cached gather"),
                );
                assert_eq!(stats.total_gathers(), 2);
                assert_eq!(stats.misses.load(Ordering::Relaxed), 2);
                assert_eq!(stats.hits.load(Ordering::Relaxed), 2);
                assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 4);
                assert!(buffers[0][0].error.lock().unwrap().is_none());
                assert!(buffers[0][1].error.lock().unwrap().is_none());
            }

            // Fault isolation: truncate rank 2's file after its cached rows are warm, then run
            // a cached gather on rank 2 with uncached advisory rows [49, 50]. Advisory warming
            // must record prefetch_errors == 1 without stopping or poisoning frame 0, while
            // ranks 0, 1, and 3 remain unaffected.
            std::fs::OpenOptions::new()
                .write(true)
                .open(&files_guard[2].0)
                .unwrap()
                .set_len(0)
                .unwrap();
            let fault_adv = AdvisoryMailbox {
                address: step3_fault_advisory.as_ptr() as usize,
                count: unsafe { step3_fault_advisory.as_ptr().add(2) } as usize,
                flag: unsafe { step3_fault_advisory.as_ptr().add(3) } as usize,
                max_rows: 2,
            };
            sender_guard.senders[2]
                .send(Job {
                    lane: 0,
                    frame: 0,
                    generation: 3,
                    sequence: 3,
                    requests: Requests::Device {
                        address: step1_ids[2].as_ptr() as usize,
                        flag: &step3_flag_r2 as *const AtomicU64 as usize,
                        sequence: 3,
                        rows: 2,
                        advisory: Some(fault_adv),
                    },
                })
                .unwrap();
            wait_until(
                &|| {
                    rank_buffers[2][0][0].ready.load(Ordering::Acquire) == 3
                        && rank_stats[2].prefetch_errors.load(Ordering::Relaxed) == 1
                },
                "rank 2 advisory error recording",
            );
            assert!(!stops[2].load(Ordering::Acquire));
            assert!(rank_buffers[2][0][0].error.lock().unwrap().is_none());

            drop(sender_guard);
            for handle in handles {
                handle.join().unwrap();
            }
        });

        for ((bytes, frame1), ids) in rank_bytes.iter().zip(&rank_frame1).zip(&step2_ids) {
            let [r0, r1] = [ids[0] as usize, ids[1] as usize];
            assert_eq!(&frame1[..W_BYTES], &bytes[r0 * W_BYTES..(r0 + 1) * W_BYTES]);
            assert_eq!(
                &frame1[W_BYTES..2 * W_BYTES],
                &bytes[r1 * W_BYTES..(r1 + 1) * W_BYTES]
            );
            assert_eq!(
                &frame1[2 * W_BYTES..2 * W_BYTES + S_BYTES],
                &bytes[ROWS * W_BYTES + r0 * S_BYTES..ROWS * W_BYTES + (r0 + 1) * S_BYTES]
            );
            assert_eq!(
                &frame1[2 * W_BYTES + S_BYTES..2 * ROW_BYTES],
                &bytes[ROWS * W_BYTES + r1 * S_BYTES..ROWS * W_BYTES + (r1 + 1) * S_BYTES]
            );
        }

        #[cfg(feature = "server")]
        {
            assert_eq!(rank_stats[0].prefetch_errors.load(Ordering::Relaxed), 0);
            let mut text = String::new();
            Stats::render_all(&rank_stats, &mut text);
            let expected_cache_bytes: u64 = rank_stats
                .iter()
                .map(|s| s.cache_bytes.load(Ordering::Relaxed))
                .sum();
            let expected_capacity: u64 = rank_stats
                .iter()
                .map(|s| s.capacity_rows.load(Ordering::Relaxed))
                .sum();
            assert!(expected_cache_bytes > 0 && expected_capacity > 0);
            assert!(text.contains("flare_engram_gathers_total 9\n"), "{text}");
            assert!(
                text.contains("flare_engram_row_cache_hits_total 10\n"),
                "{text}"
            );
            assert!(
                text.contains("flare_engram_row_cache_misses_total 8\n"),
                "{text}"
            );
            assert!(
                text.contains("flare_engram_row_cache_resident_rows 16\n"),
                "{text}"
            );
            assert!(
                text.contains(&format!(
                    "flare_engram_row_cache_capacity_rows {expected_capacity}\n"
                )),
                "{text}"
            );
            assert!(
                text.contains(&format!(
                    "flare_engram_row_cache_bytes {expected_cache_bytes}\n"
                )),
                "{text}"
            );
            assert!(
                text.contains("flare_engram_prefetch_rows_loaded_total 8\n"),
                "{text}"
            );
            assert!(
                text.contains("flare_engram_prefetch_errors_total 1\n"),
                "{text}"
            );
        }
    }

    #[test]
    fn warm_accumulator_aborts_for_newer_decode_but_preserves_consecutive_prefill() {
        let mut warm = WarmAccumulator::new(3, 8);
        let mk_mailbox = |buf: &[i64; 4]| AdvisoryMailbox {
            address: buf.as_ptr() as usize,
            count: unsafe { buf.as_ptr().add(2) } as usize,
            flag: unsafe { buf.as_ptr().add(3) } as usize,
            max_rows: 2,
        };
        let b0 = [10i64, 11, 2, 5];
        let b1 = [20i64, 21, 2, 5];
        let b2 = [30i64, 31, 2, 5];
        warm.begin_gather(5);
        warm.finish_gather(5, 0, Some((5, mk_mailbox(&b0))));
        warm.finish_gather(5, 1, Some((5, mk_mailbox(&b1))));
        warm.finish_gather(5, 2, Some((5, mk_mailbox(&b2))));
        assert!(warm.has_warm_work());

        let dummy_flag = AtomicU64::new(0);
        let dummy_ids = [0i64; 4];
        let mk_job = |sequence: u64, rows: usize| Job {
            lane: 0,
            frame: (sequence as usize) % STAGING_FRAMES,
            generation: 1,
            sequence,
            requests: Requests::Device {
                address: dummy_ids.as_ptr() as usize,
                flag: &dummy_flag as *const AtomicU64 as usize,
                sequence,
                rows,
                advisory: None,
            },
        };
        let decode_max_rows = 128 * 8;
        // Consecutive large prefill chunk preserves prefill warming.
        assert!(!warm.should_abort_for_held(&[mk_job(6, 18_432 * 8)], decode_max_rows));
        // Decode-sized job immediately aborts stale prefill warming.
        assert!(warm.should_abort_for_held(&[mk_job(6, 32)], decode_max_rows));
        // Max C=16 verify job also aborts stale prefill warming.
        assert!(warm.should_abort_for_held(&[mk_job(6, 96 * 8)], decode_max_rows));
        // Non-consecutive sequence aborts regardless of row count.
        assert!(warm.should_abort_for_held(&[mk_job(7, 18_432 * 8)], decode_max_rows));
    }

    #[test]
    fn wait_host_target_free_wakes_and_honors_cancel_and_retired() {
        let free_word = AtomicU32::new(0);
        let stop = AtomicBool::new(false);
        let retired = AtomicBool::new(false);
        let free_ptr = &free_word as *const AtomicU32 as usize;

        // Already satisfied returns immediately.
        free_word.store(5, Ordering::Release);
        wait_host_target_free(free_ptr, 5, &stop, Some(&retired)).unwrap();

        // Threaded wake via MWAITX / fallback path.
        let wake_flag = Arc::new(AtomicU32::new(5));
        let writer_flag = Arc::clone(&wake_flag);
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_micros(50));
            writer_flag.store(6, Ordering::Release);
        });
        wait_host_target_free(wake_flag.as_ptr() as usize, 6, &stop, Some(&retired)).unwrap();
        handle.join().unwrap();

        // Retired and stop cancel promptly.
        retired.store(true, Ordering::Release);
        assert!(wait_host_target_free(free_ptr, 99, &stop, Some(&retired)).is_err());
        retired.store(false, Ordering::Release);
        stop.store(true, Ordering::Release);
        assert!(wait_host_target_free(free_ptr, 99, &stop, Some(&retired)).is_err());
    }

    #[test]
    fn coalesced_multi_lane_disk_gather_batches_io_hits_and_direct_host() {
        let rows_in_table = 64usize;
        let w_row = 32usize;
        let s_row = 8usize;
        let row_bytes = w_row + s_row;
        let w_bytes_total = rows_in_table * w_row;
        let s_bytes_total = rows_in_table * s_row;

        let mut file_data = vec![0u8; w_bytes_total + s_bytes_total];
        for r in 0..rows_in_table {
            for b in 0..w_row {
                file_data[r * w_row + b] = ((r * 7 + b) & 0xff) as u8;
            }
            for b in 0..s_row {
                file_data[w_bytes_total + r * s_row + b] = ((r * 13 + b + 3) & 0xff) as u8;
            }
        }
        let path = std::env::temp_dir().join(format!(
            "helios-engram-batch-test-{}-{:?}.bin",
            std::process::id(),
            thread::current().id()
        ));
        std::fs::write(&path, &file_data).unwrap();
        let file = Arc::new(std::fs::File::open(&path).unwrap());
        let planes = Planes::two(
            Plane::single(0, 0, w_bytes_total, w_row),
            Plane::single(0, w_bytes_total as u64, s_bytes_total, s_row),
        );
        let stats = Arc::new(Stats::default());
        let mut reader = reader::Reader::from_files(
            &[file.clone()],
            &planes,
            false,
            1 << 20,
            32,
            stats.clone(),
            1,
            false,
        )
        .unwrap();

        // 3 TP ranks with distinct + overlapping IDs + negative (-1) row.
        let ids0 = [1i64, 5, -1, 10];
        let ids1 = [5i64, 12, 20, 1];
        let ids2 = [30i64, -1, 10, 40];
        let lane_ids: [&[i64]; 3] = [&ids0, &ids1, &ids2];

        let mut stg0 = vec![0xAAu8; ids0.len() * row_bytes];
        let mut stg1 = vec![0xAAu8; ids1.len() * row_bytes];
        let mut stg2 = vec![0xAAu8; ids2.len() * row_bytes];
        let mut w_dst: [Vec<u8>; 3] = std::array::from_fn(|_| vec![0x55u8; 4 * w_row]);
        let mut s_dst: [Vec<u8>; 3] = std::array::from_fn(|_| vec![0x55u8; 4 * s_row]);
        let free_words: [AtomicU32; 3] = std::array::from_fn(|_| AtomicU32::new(1));
        let retired: [AtomicBool; 3] = std::array::from_fn(|_| AtomicBool::new(false));
        let stop = AtomicBool::new(false);

        let t0 = [HostTargetPtrs {
            weights: Some((w_dst[0].as_mut_ptr() as usize, w_dst[0].len())),
            scales: Some((s_dst[0].as_mut_ptr() as usize, s_dst[0].len())),
            free_word_ptr: &free_words[0] as *const AtomicU32 as usize,
        }];
        let t1 = [HostTargetPtrs {
            weights: Some((w_dst[1].as_mut_ptr() as usize, w_dst[1].len())),
            scales: Some((s_dst[1].as_mut_ptr() as usize, s_dst[1].len())),
            free_word_ptr: &free_words[1] as *const AtomicU32 as usize,
        }];
        let t2 = [HostTargetPtrs {
            weights: Some((w_dst[2].as_mut_ptr() as usize, w_dst[2].len())),
            scales: Some((s_dst[2].as_mut_ptr() as usize, s_dst[2].len())),
            free_word_ptr: &free_words[2] as *const AtomicU32 as usize,
        }];
        let r0 = [&retired[0]];
        let r1 = [&retired[1]];
        let r2 = [&retired[2]];
        let mut direct_used = [false; 3];

        // Pass 1: cold misses across all 3 ranks merged into 1 disk gather (7 unique IDs).
        {
            let mut stg: [&mut [u8]; 3] = [&mut stg0, &mut stg1, &mut stg2];
            let pending = gather_and_deliver_batch_ptrs_checked(
                &mut reader,
                &planes,
                &lane_ids,
                &mut stg,
                &[&t0, &t1, &t2],
                &[&r0, &r1, &r2],
                1,
                &stop,
                true,
                &mut direct_used,
            )
            .unwrap();
            assert!(pending);
            assert_eq!(direct_used, [true, true, true]);
        }
        assert_eq!(stats.misses.load(Ordering::Relaxed), 7);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 0);
        assert!(stg0.iter().all(|&b| b == 0xAA));
        for (lane, ids) in lane_ids.iter().enumerate() {
            for (row, &id) in ids.iter().enumerate() {
                let got_w = &w_dst[lane][row * w_row..(row + 1) * w_row];
                let got_s = &s_dst[lane][row * s_row..(row + 1) * s_row];
                if id < 0 {
                    assert!(got_w.iter().all(|&b| b == 0));
                    assert!(got_s.iter().all(|&b| b == 0));
                } else {
                    let r = id as usize;
                    assert_eq!(got_w, &file_data[r * w_row..(r + 1) * w_row]);
                    assert_eq!(
                        got_s,
                        &file_data[w_bytes_total + r * s_row..w_bytes_total + (r + 1) * s_row]
                    );
                }
            }
        }
        // Post-signal commit populates RowCache once for all 7 unique misses.
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 7);

        // Pass 2: 100% cache hits across all 3 ranks -> pending == false, zero new misses.
        for buf in &mut w_dst {
            buf.fill(0x77);
        }
        for buf in &mut s_dst {
            buf.fill(0x77);
        }
        for fw in &free_words {
            fw.store(2, Ordering::Release);
        }
        {
            let mut stg: [&mut [u8]; 3] = [&mut stg0, &mut stg1, &mut stg2];
            let pending = gather_and_deliver_batch_ptrs_checked(
                &mut reader,
                &planes,
                &lane_ids,
                &mut stg,
                &[&t0, &t1, &t2],
                &[&r0, &r1, &r2],
                2,
                &stop,
                true,
                &mut direct_used,
            )
            .unwrap();
            assert!(!pending);
        }
        assert_eq!(stats.misses.load(Ordering::Relaxed), 7);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 7);
        for (lane, ids) in lane_ids.iter().enumerate() {
            for (row, &id) in ids.iter().enumerate() {
                let got_w = &w_dst[lane][row * w_row..(row + 1) * w_row];
                let got_s = &s_dst[lane][row * s_row..(row + 1) * s_row];
                if id < 0 {
                    assert!(got_w.iter().all(|&b| b == 0));
                    assert!(got_s.iter().all(|&b| b == 0));
                } else {
                    let r = id as usize;
                    assert_eq!(got_w, &file_data[r * w_row..(r + 1) * w_row]);
                    assert_eq!(
                        got_s,
                        &file_data[w_bytes_total + r * s_row..w_bytes_total + (r + 1) * s_row]
                    );
                }
            }
        }

        // Verify 4-rank (TP4) weights-only (1-plane, scales == None) coalesced batching too.
        let planes_no_scales = Planes::single(Plane::single(0, 0, w_bytes_total, w_row));
        let stats4 = Arc::new(Stats::default());
        let mut reader4 = reader::Reader::from_files(
            &[file],
            &planes_no_scales,
            false,
            1 << 20,
            32,
            stats4.clone(),
            1,
            false,
        )
        .unwrap();
        let ids3 = [12i64, 40, 2, -1];
        let lane_ids4: [&[i64]; 4] = [&ids0, &ids1, &ids2, &ids3];
        let mut stg4: [Vec<u8>; 4] = std::array::from_fn(|_| vec![0xBBu8; 4 * w_row]);
        let mut w4: [Vec<u8>; 4] = std::array::from_fn(|_| vec![0x66u8; 4 * w_row]);
        let fw4: [AtomicU32; 4] = std::array::from_fn(|_| AtomicU32::new(1));
        let ret4: [AtomicBool; 4] = std::array::from_fn(|_| AtomicBool::new(false));
        let tgts4: [[HostTargetPtrs; 1]; 4] = std::array::from_fn(|k| {
            [HostTargetPtrs {
                weights: Some((w4[k].as_mut_ptr() as usize, w4[k].len())),
                scales: None,
                free_word_ptr: &fw4[k] as *const AtomicU32 as usize,
            }]
        });
        let rets4: [[&AtomicBool; 1]; 4] = std::array::from_fn(|k| [&ret4[k]]);
        let tgt_slices: [&[HostTargetPtrs]; 4] = [&tgts4[0], &tgts4[1], &tgts4[2], &tgts4[3]];
        let ret_slices: [&[&AtomicBool]; 4] = [&rets4[0], &rets4[1], &rets4[2], &rets4[3]];
        let mut direct4 = [false; 4];
        {
            let mut stg_refs: Vec<&mut [u8]> = stg4.iter_mut().map(Vec::as_mut_slice).collect();
            let pending = gather_and_deliver_batch_ptrs_checked(
                &mut reader4,
                &planes_no_scales,
                &lane_ids4,
                &mut stg_refs,
                &tgt_slices,
                &ret_slices,
                1,
                &stop,
                true,
                &mut direct4,
            )
            .unwrap();
            assert!(pending);
            assert_eq!(direct4, [true, true, true, true]);
        }
        assert_eq!(stats4.misses.load(Ordering::Relaxed), 8);
        for (lane, ids) in lane_ids4.iter().enumerate() {
            for (row, &id) in ids.iter().enumerate() {
                let got_w = &w4[lane][row * w_row..(row + 1) * w_row];
                if id < 0 {
                    assert!(got_w.iter().all(|&b| b == 0));
                } else {
                    let r = id as usize;
                    assert_eq!(got_w, &file_data[r * w_row..(r + 1) * w_row]);
                }
            }
        }
        reader4.commit_misses();
        assert_eq!(stats4.resident_rows.load(Ordering::Relaxed), 8);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn production_multi_lane_worker_coalesces_falls_back_aborts_warm_and_handles_disk_scratch() {
        let rows = 64usize;
        let w_row = 32usize;
        let s_row = 8usize;
        let row_bytes = w_row + s_row;
        let w_total = rows * w_row;
        let s_total = rows * s_row;
        let mut data = vec![0u8; w_total + s_total];
        for r in 0..rows {
            for b in 0..w_row {
                data[r * w_row + b] = ((r * 11 + b + 1) & 0xff) as u8;
            }
            for b in 0..s_row {
                data[w_total + r * s_row + b] = ((r * 5 + b + 2) & 0xff) as u8;
            }
        }
        let path = std::env::temp_dir().join(format!(
            "helios-engram-prod-worker-{}-{:?}.bin",
            std::process::id(),
            thread::current().id()
        ));
        std::fs::write(&path, &data).unwrap();
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
        let planes = Planes::two(
            Plane::single(0, 0, w_total, w_row),
            Plane::single(0, w_total as u64, s_total, s_row),
        );

        // 1. Cached 2-lane worker: coalesced batch when total_rows <= max_batch_rows (4),
        //    single-lane fallback when total_rows > max_batch_rows (6 > 4), plus warm abort.
        let stats = Arc::new(Stats::default());
        let mut reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            1 << 20,
            4,
            stats.clone(),
            1,
            false,
        )
        .unwrap();
        assert_eq!(reader.max_batch_rows(), 4);

        let mut l0_f0 = vec![0u8; 3 * row_bytes];
        let mut l0_f1 = vec![0u8; 3 * row_bytes];
        let mut l1_f0 = vec![0u8; 3 * row_bytes];
        let mut l1_f1 = vec![0u8; 3 * row_bytes];
        let all_buffers = vec![
            Arc::new([TestStaging::new(&mut l0_f0), TestStaging::new(&mut l0_f1)]),
            Arc::new([TestStaging::new(&mut l1_f0), TestStaging::new(&mut l1_f1)]),
        ];
        let targets = HostTargets::new(2, true);
        let stop = AtomicBool::new(false);
        let (tx, rx) = mpsc::sync_channel::<Job>(STAGING_FRAMES * 2);

        // Coalesced batch: lane 0 asks [1, 2], lane 1 asks [2, 3] => 4 rows <= max_batch_rows(4),
        // merged into 1 `gather_batch_into_lanes` call (`gathers == 1`, 3 unique misses).
        // Start with flag == 0 so both jobs enqueue before becoming ready simultaneously.
        let ids_l0_s1 = [1i64, 2];
        let ids_l1_s1 = [2i64, 3];
        let flag_s1 = AtomicU64::new(0);
        let adv_l0 = [20i64, 21, 2, 1];
        let adv_l1 = [22i64, 23, 2, 1];
        // Single-lane fallback: lane 0 asks [4, 5, 6], lane 1 asks [7, 8, 9] => 6 > 4,
        // so worker falls back to 2 single-lane gathers (gathers increases by 2 -> total 3).
        let ids_l0_s2 = [4i64, 5, 6];
        let ids_l1_s2 = [7i64, 8, 9];
        let flag_l0_s2 = AtomicU64::new(2);
        let flag_l1_s2 = AtomicU64::new(2);

        thread::scope(|scope| {
            let buffers_ref = &all_buffers;
            let targets_ref = &targets;
            let stop_ref = &stop;
            let worker_planes = planes.clone();
            let handle = scope.spawn(move || {
                run_multi_lane_worker(
                    &mut reader,
                    &worker_planes,
                    buffers_ref,
                    targets_ref,
                    2,
                    4,
                    4,
                    4,
                    row_bytes,
                    stop_ref,
                    &rx,
                );
            });
            tx.send(Job {
                lane: 0,
                frame: 0,
                generation: 1,
                sequence: 1,
                requests: Requests::Device {
                    address: ids_l0_s1.as_ptr() as usize,
                    flag: &flag_s1 as *const AtomicU64 as usize,
                    sequence: 1,
                    rows: 2,
                    advisory: Some(AdvisoryMailbox {
                        address: adv_l0.as_ptr() as usize,
                        count: unsafe { adv_l0.as_ptr().add(2) } as usize,
                        flag: unsafe { adv_l0.as_ptr().add(3) } as usize,
                        max_rows: 2,
                    }),
                },
            })
            .unwrap();
            tx.send(Job {
                lane: 1,
                frame: 0,
                generation: 1,
                sequence: 1,
                requests: Requests::Device {
                    address: ids_l1_s1.as_ptr() as usize,
                    flag: &flag_s1 as *const AtomicU64 as usize,
                    sequence: 1,
                    rows: 2,
                    advisory: Some(AdvisoryMailbox {
                        address: adv_l1.as_ptr() as usize,
                        count: unsafe { adv_l1.as_ptr().add(2) } as usize,
                        flag: unsafe { adv_l1.as_ptr().add(3) } as usize,
                        max_rows: 2,
                    }),
                },
            })
            .unwrap();
            // Give the worker a brief moment to drain both jobs into `held`, then publish
            // sequence 1 simultaneously so both lanes coalesce deterministically.
            thread::sleep(Duration::from_millis(2));
            flag_s1.store(1, Ordering::Release);
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while all_buffers[0][0].ready.load(Ordering::Acquire) != 1
                || all_buffers[1][0].ready.load(Ordering::Acquire) != 1
                || stats.prefetch_rows_loaded.load(Ordering::Relaxed) != 4
            {
                assert!(std::time::Instant::now() < deadline, "timed out on coalesced seq 1");
                thread::sleep(Duration::from_millis(1));
            }
            // Coalesced batch deduplicates shared row `2` across both lanes before commit:
            // hits == 0 (would be 1 if run sequentially), misses == 3, gathers == 2 (1 per lane).
            assert_eq!(stats.total_gathers(), 2);
            assert_eq!(stats.hits.load(Ordering::Relaxed), 0);
            assert_eq!(stats.misses.load(Ordering::Relaxed), 3);

            // Step 2: 3 + 3 = 6 > max_batch_rows(4) -> must fall back cleanly to single-lane gathers.
            tx.send(Job {
                lane: 0,
                frame: 1,
                generation: 2,
                sequence: 2,
                requests: Requests::Device {
                    address: ids_l0_s2.as_ptr() as usize,
                    flag: &flag_l0_s2 as *const AtomicU64 as usize,
                    sequence: 2,
                    rows: 3,
                    advisory: None,
                },
            })
            .unwrap();
            tx.send(Job {
                lane: 1,
                frame: 1,
                generation: 2,
                sequence: 2,
                requests: Requests::Device {
                    address: ids_l1_s2.as_ptr() as usize,
                    flag: &flag_l1_s2 as *const AtomicU64 as usize,
                    sequence: 2,
                    rows: 3,
                    advisory: None,
                },
            })
            .unwrap();
            drop(tx);
            handle.join().unwrap();
        });

        assert!(!stop.load(Ordering::Acquire));
        assert_eq!(all_buffers[0][1].ready.load(Ordering::Acquire), 2);
        assert_eq!(all_buffers[1][1].ready.load(Ordering::Acquire), 2);
        assert_eq!(stats.total_gathers(), 4);
        assert_eq!(&l0_f0[..w_row], &data[w_row..2 * w_row]);
        assert_eq!(&l1_f0[w_row..2 * w_row], &data[3 * w_row..4 * w_row]);
        assert_eq!(&l0_f1[..w_row], &data[4 * w_row..5 * w_row]);
        assert_eq!(&l1_f1[2 * w_row..3 * w_row], &data[9 * w_row..10 * w_row]);

        // 2. Uncached Data::Disk reader caps `max_batch_rows()` and reuses preallocated scratch
        //    across repeated coalesced batches while rejecting oversized direct calls.
        let disk_stats = Arc::new(Stats::default());
        let mut disk_reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            0,
            4,
            disk_stats.clone(),
            1,
            false,
        )
        .unwrap();
        assert_eq!(disk_reader.max_batch_rows(), 4);
        let mut w0 = vec![0u8; 2 * w_row];
        let mut s0 = vec![0u8; 2 * s_row];
        let mut w1 = vec![0u8; 2 * w_row];
        let mut s1 = vec![0u8; 2 * s_row];
        for seq in 1u64..=3 {
            let mut outs = [
                reader::LaneOutput {
                    weights: &mut w0,
                    scales: Some(&mut s0),
                },
                reader::LaneOutput {
                    weights: &mut w1,
                    scales: Some(&mut s1),
                },
            ];
            assert!(
                !disk_reader
                    .gather_batch_into_lanes(&planes, &[&ids_l0_s1, &ids_l1_s1], &mut outs, seq)
                    .unwrap()
            );
            assert_eq!(&w0[..w_row], &data[w_row..2 * w_row]);
            assert_eq!(&w1[w_row..2 * w_row], &data[3 * w_row..4 * w_row]);
        }
        // Oversized batch (6 > max_batch_rows=4) must fail closed on Data::Disk.
        let mut big_w0 = vec![0u8; 3 * w_row];
        let mut big_s0 = vec![0u8; 3 * s_row];
        let mut big_w1 = vec![0u8; 3 * w_row];
        let mut big_s1 = vec![0u8; 3 * s_row];
        let mut big_outs = [
            reader::LaneOutput {
                weights: &mut big_w0,
                scales: Some(&mut big_s0),
            },
            reader::LaneOutput {
                weights: &mut big_w1,
                scales: Some(&mut big_s1),
            },
        ];
        assert!(
            disk_reader
                .gather_batch_into_lanes(&planes, &[&ids_l0_s2, &ids_l1_s2], &mut big_outs, 4)
                .is_err()
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn production_per_rank_worker_serves_ram_and_propagates_errors() {
        let rows = 32usize;
        let w_row = 32usize;
        let data: Vec<u8> = (0..rows * w_row).map(|i| ((i * 17 + 3) & 0xff) as u8).collect();
        let path = std::env::temp_dir().join(format!(
            "helios-engram-per-rank-worker-{}-{:?}.bin",
            std::process::id(),
            thread::current().id()
        ));
        std::fs::write(&path, &data).unwrap();
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
        let planes = Planes::single(Plane::single(0, 0, rows * w_row, w_row));
        let mut reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            true,
            0,
            8,
            Arc::default(),
            1,
            false,
        )
        .unwrap();

        let mut f0 = vec![0xAAu8; 2 * w_row];
        let mut f1 = vec![0xBBu8; 2 * w_row];
        let buffers = [TestStaging::new(&mut f0), TestStaging::new(&mut f1)];
        let targets = HostTargets::new(2, true);
        let stop = AtomicBool::new(false);
        let (tx, rx) = mpsc::sync_channel::<Job>(STAGING_FRAMES);

        tx.send(Job {
            lane: 1,
            frame: 0,
            generation: 1,
            sequence: 1,
            requests: Requests::Host(vec![3, 7]),
        })
        .unwrap();
        // Out-of-bounds row triggers error, zeroes staging, signals frame, and sets stop.
        tx.send(Job {
            lane: 1,
            frame: 1,
            generation: 2,
            sequence: 2,
            requests: Requests::Host(vec![rows as i64, 0]),
        })
        .unwrap();
        drop(tx);

        run_per_rank_worker(
            &mut reader,
            &planes,
            &buffers,
            &targets,
            w_row,
            8,
            &stop,
            &rx,
        );

        assert_eq!(buffers[0].ready.load(Ordering::Acquire), 1);
        assert!(buffers[0].error.lock().unwrap().is_none());
        assert_eq!(&f0[..w_row], &data[3 * w_row..4 * w_row]);
        assert_eq!(&f0[w_row..2 * w_row], &data[7 * w_row..8 * w_row]);

        assert!(stop.load(Ordering::Acquire));
        assert_eq!(buffers[1].ready.load(Ordering::Acquire), 2);
        assert!(buffers[1].error.lock().unwrap().is_some());
        assert_eq!(f1, vec![0u8; 2 * w_row]);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn poison_layer_recovers_from_poisoned_mutex_and_sets_stop() {
        let mut b0 = vec![0u8; 16];
        let mut b1 = vec![0u8; 16];
        let mut b2 = vec![0u8; 16];
        let mut b3 = vec![0u8; 16];
        let all_buffers = vec![
            Arc::new([TestStaging::new(&mut b0), TestStaging::new(&mut b1)]),
            Arc::new([TestStaging::new(&mut b2), TestStaging::new(&mut b3)]),
        ];
        // Intentionally poison lane 0 frame 0's error mutex before invoking `poison_layer`.
        let lane0 = Arc::clone(&all_buffers[0]);
        let _ = thread::spawn(move || {
            let _guard = lane0[0].error.lock().unwrap();
            panic!("intentional mutex poison");
        })
        .join();
        assert!(all_buffers[0][0].error.lock().is_err());

        let stop = AtomicBool::new(false);
        poison_layer(&all_buffers, &stop, "advisory disk reader poisoned".into());
        assert!(stop.load(Ordering::Acquire));
        for lane in &all_buffers {
            for frame in lane.iter() {
                let err = frame.error.lock().unwrap_or_else(|p| p.into_inner());
                assert!(
                    err.as_ref()
                        .is_some_and(|e| e.to_string().contains("advisory disk reader poisoned"))
                );
            }
        }
    }

    #[test]
    fn poison_layer_root_cause_error_is_not_clobbered_by_queued_cancelled_job() {
        let rows = 16usize;
        let w_row = 32usize;
        let data = vec![0x5Au8; rows * w_row];
        let path = std::env::temp_dir().join(format!(
            "helios-engram-poison-preserve-{}-{:?}.bin",
            std::process::id(),
            thread::current().id()
        ));
        std::fs::write(&path, &data).unwrap();
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
        let planes = Planes::single(Plane::single(0, 0, rows * w_row, w_row));
        let mut reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            true,
            0,
            8,
            Arc::default(),
            1,
            false,
        )
        .unwrap();

        let mut b0 = vec![0xAAu8; 2 * w_row];
        let mut b1 = vec![0xBBu8; 2 * w_row];
        let mut b2 = vec![0xCCu8; 2 * w_row];
        let mut b3 = vec![0xDDu8; 2 * w_row];
        let all_buffers = vec![
            Arc::new([TestStaging::new(&mut b0), TestStaging::new(&mut b1)]),
            Arc::new([TestStaging::new(&mut b2), TestStaging::new(&mut b3)]),
        ];
        let targets = HostTargets::new(2, false);
        let stop = AtomicBool::new(false);

        // Simulate `poison_layer` latching a root-cause disk-reader error and setting `stop`.
        poison_layer(&all_buffers, &stop, "disk reader poisoned: EIO".into());

        // Drain queued jobs through `run_multi_lane_worker`: every job hits `stop == true`
        // ("n-gram request cancelled"), must signal completion, and must preserve the root error.
        let (tx, rx) = mpsc::sync_channel::<Job>(4);
        tx.send(Job {
            lane: 0,
            frame: 0,
            generation: 1,
            sequence: 1,
            requests: Requests::Host(vec![1, 2]),
        })
        .unwrap();
        tx.send(Job {
            lane: 1,
            frame: 1,
            generation: 2,
            sequence: 2,
            requests: Requests::Host(vec![3, 4]),
        })
        .unwrap();
        drop(tx);
        run_multi_lane_worker(
            &mut reader,
            &planes,
            &all_buffers,
            &targets,
            2,
            8,
            8,
            0,
            w_row,
            &stop,
            &rx,
        );
        assert_eq!(all_buffers[0][0].ready.load(Ordering::Acquire), 1);
        assert_eq!(all_buffers[1][1].ready.load(Ordering::Acquire), 2);
        for (lane, frame) in [(0, 0), (1, 1)] {
            let err = all_buffers[lane][frame]
                .error
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let msg = err.as_ref().expect("root error must remain set").to_string();
            assert!(
                msg.contains("disk reader poisoned: EIO"),
                "root error was clobbered: {msg}"
            );
        }

        // Same check through `run_per_rank_worker` (`serve`).
        let (tx2, rx2) = mpsc::sync_channel::<Job>(2);
        tx2.send(Job {
            lane: 0,
            frame: 1,
            generation: 3,
            sequence: 3,
            requests: Requests::Host(vec![0, 1]),
        })
        .unwrap();
        drop(tx2);
        run_per_rank_worker(
            &mut reader,
            &planes,
            all_buffers[0].as_ref(),
            &targets,
            w_row,
            8,
            &stop,
            &rx2,
        );
        assert_eq!(all_buffers[0][1].ready.load(Ordering::Acquire), 3);
        let msg = all_buffers[0][1]
            .error
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .expect("root error must remain set")
            .to_string();
        assert!(
            msg.contains("disk reader poisoned: EIO"),
            "root error was clobbered in serve(): {msg}"
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn loader_budget_caps_aggregate_concurrency_across_groups_and_tables() {
        let rows = 64usize;
        let w_row = 32usize;
        let s_row = 8usize;
        let w_total = rows * w_row;
        let s_total = rows * s_row;
        let data = vec![0x42u8; w_total + s_total];
        let path = std::env::temp_dir().join(format!(
            "helios-engram-loader-budget-{}-{:?}.bin",
            std::process::id(),
            thread::current().id()
        ));
        std::fs::write(&path, &data).unwrap();
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
        let planes = Planes::two(
            Plane::single(0, 0, w_total, w_row),
            Plane::single(0, w_total as u64, s_total, s_row),
        );
        let mk_index = || Index {
            tables: (0..2)
                .map(|i| Table {
                    layer: i as u32,
                    planes: planes.clone(),
                    partition: None,
                    heads: 4,
                    per_rank: true,
                    weights: format!("w{i}"),
                    scales: Some(format!("s{i}")),
                    hashes: format!("h{i}"),
                    event: format!("e{i}"),
                    request: None,
                    prefetch: Some((format!("p{i}"), 128)),
                })
                .collect(),
        };
        // Also verify `prefetch_queue_bytes` scales by ranks for `per_rank` tables.
        assert_eq!(prefetch_queue_bytes(&mk_index(), 4).unwrap(), 2 * 128 * 4 * 8);

        let budget = Arc::new(reader::LoaderBudget::new(4));
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..4 {
                let file = Arc::clone(&file);
                let budget = Arc::clone(&budget);
                let idx = mk_index();
                handles.push(scope.spawn(move || {
                    Shared::load_readers_with_progress_cancel(
                        idx,
                        &[file],
                        16,
                        Storage::Ram,
                        0,
                        false,
                        1,
                        2,
                        false,
                        ThpAdvice::Default,
                        2,
                        Some(&budget),
                        None,
                        None,
                        None,
                    )
                    .unwrap()
                }));
            }
            for h in handles {
                let _ = h.join().unwrap();
            }
        });
        assert!(budget.peak_active() >= 1 && budget.peak_active() <= 4);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn gather_source_and_outcome_metrics_separate_ram_cache_disk_mixed_and_exclude_warm() {

        let rows = 64usize;
        let w_bytes = 80usize;
        let s_bytes = 10usize;
        let row_bytes = w_bytes + s_bytes;
        let path = std::env::temp_dir().join(format!(
            "helios-engram-gather-breakdown-{}.bin",
            std::process::id()
        ));
        let _cleanup = TempFile(path.clone());
        let bytes: Vec<u8> = (0..rows * row_bytes)
            .map(|i| ((i * 29 + 7) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, 0, rows * w_bytes, w_bytes),
            Plane::single(0, (rows * w_bytes) as u64, rows * s_bytes, s_bytes),
        );
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());

        let assert_sums = |s: &Stats| {
            let outcome_sum = s.gathers_ram.load(Ordering::Relaxed)
                + s.gathers_cache.load(Ordering::Relaxed)
                + s.gathers_disk.load(Ordering::Relaxed)
                + s.gathers_mixed.load(Ordering::Relaxed);
            assert_eq!(outcome_sum, s.total_gathers());
            let ns_sum = s.gather_ram_ns.load(Ordering::Relaxed)
                + s.gather_cache_ns.load(Ordering::Relaxed)
                + s.gather_disk_ns.load(Ordering::Relaxed);
            assert_eq!(ns_sum, s.total_gather_ns());
        };

        // 1. RAM-resident table: single-lane, direct split mapped-host, and coalesced multi-lane.
        let ram_stats = Arc::new(Stats::default());
        let mut ram_reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            true,
            0,
            16,
            ram_stats.clone(),
            1,
            false,
        )
        .unwrap();
        let mut out = vec![0u8; 2 * row_bytes];
        assert!(!ram_reader.gather_into_output(&planes, &[1, 2], &mut out).unwrap());
        let mut split_w = vec![0u8; 2 * w_bytes];
        let mut split_s = vec![0u8; 2 * s_bytes];
        assert!(
            !ram_reader
                .gather_resident_split_with_sequence(
                    &planes,
                    &[3, 4],
                    &mut split_w,
                    Some(&mut split_s),
                    1,
                )
                .unwrap()
        );
        let mut l0_w = vec![0u8; w_bytes];
        let mut l0_s = vec![0u8; s_bytes];
        let mut l1_w = vec![0u8; w_bytes];
        let mut l1_s = vec![0u8; s_bytes];
        let mut lanes = [
            reader::LaneOutput {
                weights: &mut l0_w,
                scales: Some(&mut l0_s),
            },
            reader::LaneOutput {
                weights: &mut l1_w,
                scales: Some(&mut l1_s),
            },
        ];
        assert!(
            !ram_reader
                .gather_batch_into_lanes(&planes, &[&[5], &[6]], &mut lanes, 2)
                .unwrap()
        );
        assert_sums(&ram_stats);
        assert_eq!(ram_stats.total_gathers(), 4);
        assert_eq!(ram_stats.gathers_ram.load(Ordering::Relaxed), 4);
        assert_eq!(ram_stats.gathers_cache.load(Ordering::Relaxed), 0);
        assert_eq!(ram_stats.gathers_disk.load(Ordering::Relaxed), 0);
        assert_eq!(ram_stats.gathers_mixed.load(Ordering::Relaxed), 0);
        assert_eq!(
            ram_stats.gather_ram_ns.load(Ordering::Relaxed),
            ram_stats.total_gather_ns()
        );
        assert_eq!(ram_stats.gather_cache_ns.load(Ordering::Relaxed), 0);
        assert_eq!(ram_stats.gather_disk_ns.load(Ordering::Relaxed), 0);
        assert_eq!(ram_stats.disk_reads.load(Ordering::Relaxed), 0);
        drop(ram_reader);

        // 2. Disk-backed table with row cache: pure miss, pure hit, mixed, warm exclusion,
        //    and coalesced multi-lane mixed/hit batches.
        let cached_stats = Arc::new(Stats::default());
        let mut cached_reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            1 << 20,
            16,
            cached_stats.clone(),
            1,
            false,
        )
        .unwrap();

        // 2a. Pure miss (zero cache hits, disk fetch).
        assert!(
            cached_reader
                .gather_into_output(&planes, &[1, 2], &mut out)
                .unwrap()
        );
        let gather_ns_pre_commit = cached_stats.total_gather_ns();
        let cache_ns_pre_commit = cached_stats.gather_cache_ns.load(Ordering::Relaxed);
        let disk_ns_pre_commit = cached_stats.gather_disk_ns.load(Ordering::Relaxed);
        cached_reader.commit_misses();
        // Deferred post-signal cache insertion must not add to pre-signal gather timings.
        assert_eq!(cached_stats.total_gather_ns(), gather_ns_pre_commit);
        assert_eq!(
            cached_stats.gather_cache_ns.load(Ordering::Relaxed),
            cache_ns_pre_commit
        );
        assert_eq!(
            cached_stats.gather_disk_ns.load(Ordering::Relaxed),
            disk_ns_pre_commit
        );
        assert_sums(&cached_stats);
        assert_eq!(cached_stats.gathers_disk.load(Ordering::Relaxed), 1);
        assert_eq!(cached_stats.gathers_cache.load(Ordering::Relaxed), 0);
        assert_eq!(cached_stats.gathers_mixed.load(Ordering::Relaxed), 0);
        assert_eq!(cached_stats.gathers_ram.load(Ordering::Relaxed), 0);
        assert!(cached_stats.gather_disk_ns.load(Ordering::Relaxed) > 0);
        assert_eq!(cached_stats.gather_ram_ns.load(Ordering::Relaxed), 0);

        // 2b. Pure row-cache hit (zero disk I/O).
        let disk_ns_after_miss = cached_stats.gather_disk_ns.load(Ordering::Relaxed);
        let reads_after_miss = cached_stats.disk_reads.load(Ordering::Relaxed);
        assert!(
            !cached_reader
                .gather_into_output(&planes, &[1, 2], &mut out)
                .unwrap()
        );
        assert_sums(&cached_stats);
        assert_eq!(cached_stats.gathers_cache.load(Ordering::Relaxed), 1);
        assert_eq!(cached_stats.gathers_disk.load(Ordering::Relaxed), 1);
        assert_eq!(cached_stats.gathers_mixed.load(Ordering::Relaxed), 0);
        assert_eq!(cached_stats.gather_disk_ns.load(Ordering::Relaxed), disk_ns_after_miss);
        assert_eq!(cached_stats.disk_reads.load(Ordering::Relaxed), reads_after_miss);

        // 2c. Mixed gather (row 1 hits cache, row 5 misses to disk).
        assert!(
            cached_reader
                .gather_into_output(&planes, &[1, 5], &mut out)
                .unwrap()
        );
        cached_reader.commit_misses();
        assert_sums(&cached_stats);
        assert_eq!(cached_stats.gathers_mixed.load(Ordering::Relaxed), 1);
        assert_eq!(cached_stats.gathers_cache.load(Ordering::Relaxed), 1);
        assert_eq!(cached_stats.gathers_disk.load(Ordering::Relaxed), 1);
        assert!(cached_stats.gather_disk_ns.load(Ordering::Relaxed) > disk_ns_after_miss);
        assert_eq!(cached_stats.gather_ram_ns.load(Ordering::Relaxed), 0);

        // 2d. Advisory warm performs disk I/O (raising low-level disk_* counters) without
        //     contaminating foreground gather timings or outcome counts.
        let gathers_before_warm = cached_stats.total_gathers();
        let gather_ns_before_warm = cached_stats.total_gather_ns();
        let cache_ns_before_warm = cached_stats.gather_cache_ns.load(Ordering::Relaxed);
        let disk_ns_before_warm = cached_stats.gather_disk_ns.load(Ordering::Relaxed);
        let disk_reads_before_warm = cached_stats.disk_reads.load(Ordering::Relaxed);
        let low_level_disk_ns_before_warm = cached_stats.disk_plan_ns.load(Ordering::Relaxed)
            + cached_stats.disk_submit_ns.load(Ordering::Relaxed)
            + cached_stats.disk_wait_ns.load(Ordering::Relaxed)
            + cached_stats.disk_complete_ns.load(Ordering::Relaxed);
        assert_eq!(cached_reader.warm(&planes, &[9, 10, 11, 12]).unwrap(), 4);
        assert!(cached_stats.disk_reads.load(Ordering::Relaxed) > disk_reads_before_warm);
        let low_level_disk_ns_after_warm = cached_stats.disk_plan_ns.load(Ordering::Relaxed)
            + cached_stats.disk_submit_ns.load(Ordering::Relaxed)
            + cached_stats.disk_wait_ns.load(Ordering::Relaxed)
            + cached_stats.disk_complete_ns.load(Ordering::Relaxed);
        assert!(low_level_disk_ns_after_warm > low_level_disk_ns_before_warm);
        assert_eq!(cached_stats.total_gathers(), gathers_before_warm);
        assert_eq!(cached_stats.total_gather_ns(), gather_ns_before_warm);
        assert_eq!(
            cached_stats.gather_cache_ns.load(Ordering::Relaxed),
            cache_ns_before_warm
        );
        assert_eq!(
            cached_stats.gather_disk_ns.load(Ordering::Relaxed),
            disk_ns_before_warm
        );

        // 2e. Coalesced multi-lane mixed batch (lane 0 hits warmed row 9, lane 1 misses row 15),
        //     followed by coalesced all-hit batch.
        let mut bl0_w = vec![0u8; w_bytes];
        let mut bl0_s = vec![0u8; s_bytes];
        let mut bl1_w = vec![0u8; w_bytes];
        let mut bl1_s = vec![0u8; s_bytes];
        {
            let mut batch_lanes = [
                reader::LaneOutput {
                    weights: &mut bl0_w,
                    scales: Some(&mut bl0_s),
                },
                reader::LaneOutput {
                    weights: &mut bl1_w,
                    scales: Some(&mut bl1_s),
                },
            ];
            assert!(
                cached_reader
                    .gather_batch_into_lanes(&planes, &[&[9], &[15]], &mut batch_lanes, 3)
                    .unwrap()
            );
        }
        cached_reader.commit_misses();
        assert_sums(&cached_stats);
        assert_eq!(cached_stats.total_gathers(), 5);
        assert_eq!(cached_stats.gathers_mixed.load(Ordering::Relaxed), 3);
        let disk_ns_after_batch_mixed = cached_stats.gather_disk_ns.load(Ordering::Relaxed);
        assert!(disk_ns_after_batch_mixed > disk_ns_before_warm);
        {
            let mut batch_lanes = [
                reader::LaneOutput {
                    weights: &mut bl0_w,
                    scales: Some(&mut bl0_s),
                },
                reader::LaneOutput {
                    weights: &mut bl1_w,
                    scales: Some(&mut bl1_s),
                },
            ];
            assert!(
                !cached_reader
                    .gather_batch_into_lanes(&planes, &[&[9], &[15]], &mut batch_lanes, 4)
                    .unwrap()
            );
        }
        assert_sums(&cached_stats);
        assert_eq!(cached_stats.total_gathers(), 7);
        assert_eq!(cached_stats.gathers_cache.load(Ordering::Relaxed), 3);
        assert_eq!(
            cached_stats.gather_disk_ns.load(Ordering::Relaxed),
            disk_ns_after_batch_mixed
        );

        // Pre-lookup validation failures on Data::Cached must not record bogus cache gathers.
        let cache_ns_before_invalid = cached_stats.gather_cache_ns.load(Ordering::Relaxed);
        let mut oversized = vec![0u8; 17 * row_bytes];
        assert!(
            cached_reader
                .gather_into_output(&planes, &[0; 17], &mut oversized)
                .is_err()
        );
        let mut bad_w0 = vec![0u8; 10 * w_bytes];
        let mut bad_s0 = vec![0u8; 10 * s_bytes];
        let mut bad_w1 = vec![0u8; 10 * w_bytes];
        let mut bad_s1 = vec![0u8; 10 * s_bytes];
        {
            let mut bad_lanes = [
                reader::LaneOutput {
                    weights: &mut bad_w0,
                    scales: Some(&mut bad_s0),
                },
                reader::LaneOutput {
                    weights: &mut bad_w1,
                    scales: Some(&mut bad_s1),
                },
            ];
            assert!(
                cached_reader
                    .gather_batch_into_lanes(&planes, &[&[0; 10], &[1; 10]], &mut bad_lanes, 99)
                    .is_err()
            );
        }
        assert_eq!(cached_stats.total_gathers(), 7);
        assert_eq!(cached_stats.gathers_cache.load(Ordering::Relaxed), 3);
        assert_eq!(
            cached_stats.gather_cache_ns.load(Ordering::Relaxed),
            cache_ns_before_invalid
        );

        #[cfg(feature = "server")]
        {
            let mut rendered = String::new();
            cached_stats.render(&mut rendered);
            assert!(rendered.contains(&format!(
                "flare_engram_gather_source_nanoseconds_total{{source=\"ram\"}} {}\n",
                cached_stats.gather_ram_ns.load(Ordering::Relaxed)
            )));
            assert!(rendered.contains(&format!(
                "flare_engram_gather_source_nanoseconds_total{{source=\"cache\"}} {}\n",
                cached_stats.gather_cache_ns.load(Ordering::Relaxed)
            )));
            assert!(rendered.contains(&format!(
                "flare_engram_gather_source_nanoseconds_total{{source=\"disk\"}} {}\n",
                cached_stats.gather_disk_ns.load(Ordering::Relaxed)
            )));
            assert!(rendered.contains("flare_engram_gather_outcomes_total{outcome=\"ram\"} 0\n"));
            assert!(rendered.contains("flare_engram_gather_outcomes_total{outcome=\"cache\"} 3\n"));
            assert!(rendered.contains("flare_engram_gather_outcomes_total{outcome=\"disk\"} 1\n"));
            assert!(rendered.contains("flare_engram_gather_outcomes_total{outcome=\"mixed\"} 3\n"));
        }
        drop(cached_reader);

        // 3. Uncached disk table: padding-only (no disk read), real disk fetch, coalesced
        //    multi-lane disk and padding-only batches, and I/O error accounting.
        let disk_stats = Arc::new(Stats::default());
        let mut disk_reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            0,
            16,
            disk_stats.clone(),
            1,
            false,
        )
        .unwrap();
        let mut pad_out = vec![0xffu8; 2 * row_bytes];
        assert!(
            !disk_reader
                .gather_into_output(&planes, &[-1, -1], &mut pad_out)
                .unwrap()
        );
        assert_sums(&disk_stats);
        assert_eq!(disk_stats.gathers_ram.load(Ordering::Relaxed), 1);
        assert_eq!(disk_stats.gathers_disk.load(Ordering::Relaxed), 0);
        assert_eq!(disk_stats.gather_disk_ns.load(Ordering::Relaxed), 0);
        assert_eq!(disk_stats.disk_reads.load(Ordering::Relaxed), 0);

        assert!(
            !disk_reader
                .gather_into_output(&planes, &[3, 7], &mut out)
                .unwrap()
        );
        assert_sums(&disk_stats);
        assert_eq!(disk_stats.gathers_ram.load(Ordering::Relaxed), 1);
        assert_eq!(disk_stats.gathers_disk.load(Ordering::Relaxed), 1);
        assert!(disk_stats.gather_disk_ns.load(Ordering::Relaxed) > 0);
        assert!(disk_stats.disk_reads.load(Ordering::Relaxed) > 0);

        {
            let mut batch_lanes = [
                reader::LaneOutput {
                    weights: &mut bl0_w,
                    scales: Some(&mut bl0_s),
                },
                reader::LaneOutput {
                    weights: &mut bl1_w,
                    scales: Some(&mut bl1_s),
                },
            ];
            assert!(
                !disk_reader
                    .gather_batch_into_lanes(&planes, &[&[3], &[7]], &mut batch_lanes, 5)
                    .unwrap()
            );
            assert!(
                !disk_reader
                    .gather_batch_into_lanes(&planes, &[&[-1], &[-1]], &mut batch_lanes, 6)
                    .unwrap()
            );
        }
        assert_sums(&disk_stats);
        assert_eq!(disk_stats.gathers_disk.load(Ordering::Relaxed), 3);
        assert_eq!(disk_stats.gathers_ram.load(Ordering::Relaxed), 3);

        // Truncate backing file to trigger a real disk I/O failure; accounting must stay balanced.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();
        assert!(disk_reader.gather_into_output(&planes, &[3, 7], &mut out).is_err());
        assert_sums(&disk_stats);
        assert_eq!(disk_stats.gathers_disk.load(Ordering::Relaxed), 4);
        assert_eq!(disk_stats.gathers_ram.load(Ordering::Relaxed), 3);
        assert_eq!(disk_stats.gathers_cache.load(Ordering::Relaxed), 0);
        assert_eq!(disk_stats.gathers_mixed.load(Ordering::Relaxed), 0);

        // Coalesced multi-lane disk I/O failure must record gather count and disk phase time too.
        let disk_ns_before_batch_err = disk_stats.gather_disk_ns.load(Ordering::Relaxed);
        let mut err_w0 = vec![0u8; w_bytes];
        let mut err_s0 = vec![0u8; s_bytes];
        let mut err_w1 = vec![0u8; w_bytes];
        let mut err_s1 = vec![0u8; s_bytes];
        {
            let mut batch_lanes = [
                reader::LaneOutput {
                    weights: &mut err_w0,
                    scales: Some(&mut err_s0),
                },
                reader::LaneOutput {
                    weights: &mut err_w1,
                    scales: Some(&mut err_s1),
                },
            ];
            assert!(
                disk_reader
                    .gather_batch_into_lanes(&planes, &[&[3], &[7]], &mut batch_lanes, 7)
                    .is_err()
            );
        }
        assert_sums(&disk_stats);
        assert_eq!(disk_stats.gathers_disk.load(Ordering::Relaxed), 6);
        assert_eq!(disk_stats.gathers_ram.load(Ordering::Relaxed), 3);
        assert_eq!(disk_stats.gathers_cache.load(Ordering::Relaxed), 0);
        assert_eq!(disk_stats.gathers_mixed.load(Ordering::Relaxed), 0);
        assert!(disk_stats.gather_disk_ns.load(Ordering::Relaxed) >= disk_ns_before_batch_err);
    }

    #[test]
    fn multi_worker_disk_gather_records_wall_time_independently_of_worker_fanout() {

        // 4 workers => lane_depth = 128 / 4 = 32; 48 block-separated reads force multi-lane fanout.
        const BLOCK_ROWS: usize = 64;
        const ROW_BYTES: usize = 64; // 64 rows * 64 B = 4096 B per block
        const BLOCKS: usize = 96;
        const TOTAL_ROWS: usize = BLOCKS * BLOCK_ROWS;
        let path = std::env::temp_dir().join(format!(
            "helios-engram-fanout-breakdown-{}.bin",
            std::process::id()
        ));
        let _cleanup = TempFile(path.clone());
        let data = vec![0x42u8; TOTAL_ROWS * ROW_BYTES];
        std::fs::write(&path, &data).unwrap();
        let planes = Planes::single(Plane::single(0, 0, TOTAL_ROWS * ROW_BYTES, ROW_BYTES));
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
        let stats = Arc::new(Stats::default());
        let mut reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            0,
            64,
            stats.clone(),
            4,
            false,
        )
        .unwrap();
        // Stride by 2 blocks (8 KiB) so reads cannot coalesce across gaps, yielding 48 distinct reads.
        let ids: Vec<i64> = (0..48).map(|i| (i * 2 * BLOCK_ROWS) as i64).collect();
        let mut out = vec![0u8; ids.len() * ROW_BYTES];
        assert!(!reader.gather_into_output(&planes, &ids, &mut out).unwrap());
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), 48);
        assert_eq!(stats.total_gathers(), 1);
        assert_eq!(stats.gathers_disk.load(Ordering::Relaxed), 1);
        assert_eq!(stats.gathers_ram.load(Ordering::Relaxed), 0);
        assert_eq!(stats.gathers_cache.load(Ordering::Relaxed), 0);
        assert_eq!(stats.gathers_mixed.load(Ordering::Relaxed), 0);
        assert_eq!(
            stats.gather_disk_ns.load(Ordering::Relaxed),
            stats.total_gather_ns()
        );
        assert!(stats.gather_disk_ns.load(Ordering::Relaxed) > 0);
        assert_eq!(stats.gather_ram_ns.load(Ordering::Relaxed), 0);
        assert_eq!(stats.gather_cache_ns.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn deferred_row_cache_loads_scales_before_materialization_and_serves_cached_gathers() {
        // Each table's weight plane (512 KiB) exceeds the 256 KiB cache budget so neither table
        // promotes to RAM and both remain disk-backed with deferred row caches.
        let rows = 8192usize;
        let w_row = 64usize;
        let s_row = 16usize;
        let row_bytes = w_row + s_row;
        let w_total = rows * w_row;
        let s_total = rows * s_row;
        let path = std::env::temp_dir().join(format!(
            "helios-engram-deferred-cache-{}.bin",
            std::process::id()
        ));
        let _cleanup = TempFile(path.clone());
        let mut data = vec![0u8; w_total + s_total];
        for r in 0..rows {
            for b in 0..w_row {
                data[r * w_row + b] = ((r * 31 + b + 3) & 0xff) as u8;
            }
            for b in 0..s_row {
                data[w_total + r * s_row + b] = ((r * 17 + b + 11) & 0xff) as u8;
            }
        }
        std::fs::write(&path, &data).unwrap();
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
        let planes = Planes::two(
            Plane::single(0, 0, w_total, w_row),
            Plane::single(0, w_total as u64, s_total, s_row),
        );
        let mk_index = || Index {
            tables: (0..2)
                .map(|i| Table {
                    layer: i as u32,
                    planes: planes.clone(),
                    partition: None,
                    heads: 2,
                    per_rank: false,
                    weights: format!("w{i}"),
                    scales: Some(format!("s{i}")),
                    hashes: format!("h{i}"),
                    event: format!("e{i}"),
                    request: None,
                    prefetch: None,
                })
                .collect(),
        };
        let cache_budget = 256 * 1024u64;
        let immediate = Shared::load_readers_with_progress_cancel(
            mk_index(),
            std::slice::from_ref(&file),
            8,
            Storage::Disk,
            cache_budget,
            false,
            1,
            2,
            true,
            ThpAdvice::Default,
            2,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let expected_capacity = immediate.stats.capacity_rows.load(Ordering::Relaxed);
        let expected_cache_bytes = immediate.stats.cache_bytes.load(Ordering::Relaxed);
        assert!(expected_capacity > 0);
        assert!(expected_cache_bytes > 0);

        let deferred = Shared::load_readers_with_progress_cancel(
            mk_index(),
            std::slice::from_ref(&file),
            8,
            Storage::Disk,
            cache_budget,
            true,
            1,
            2,
            true,
            ThpAdvice::Default,
            2,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        // Resident scales are loaded before cache sizing, while RowCache allocation is deferred.
        let expected_resident_scales =
            (2 * planes.scales.as_ref().unwrap().resident_bytes().unwrap()) as u64;
        assert_eq!(
            deferred.stats.resident_scale_bytes.load(Ordering::Relaxed),
            expected_resident_scales
        );
        assert_eq!(
            deferred.stats.resident_scale_bytes.load(Ordering::Relaxed),
            immediate.stats.resident_scale_bytes.load(Ordering::Relaxed)
        );
        assert_eq!(deferred.stats.capacity_rows.load(Ordering::Relaxed), 0);
        assert_eq!(deferred.stats.cache_bytes.load(Ordering::Relaxed), 0);

        assert!(deferred.has_deferred_caches());
        let deferred = deferred.materialize_deferred_caches().unwrap();
        assert!(!deferred.has_deferred_caches());
        assert_eq!(
            deferred.stats.capacity_rows.load(Ordering::Relaxed),
            expected_capacity
        );
        assert_eq!(
            deferred.stats.cache_bytes.load(Ordering::Relaxed),
            expected_cache_bytes
        );
        // Repeated materialization is a no-op.
        let mut deferred = deferred.materialize_deferred_caches().unwrap();
        assert_eq!(
            deferred.stats.capacity_rows.load(Ordering::Relaxed),
            expected_capacity
        );
        assert_eq!(
            deferred.stats.cache_bytes.load(Ordering::Relaxed),
            expected_cache_bytes
        );

        // Verify both materialized tables serve misses from disk and subsequent hits from cache.
        let ids = [3i64, 19, 42, 3];
        let mut expected = vec![0u8; ids.len() * row_bytes];
        for (slot, &id) in ids.iter().enumerate() {
            let row = id as usize;
            expected[slot * w_row..(slot + 1) * w_row]
                .copy_from_slice(&data[row * w_row..(row + 1) * w_row]);
            expected[ids.len() * w_row + slot * s_row..ids.len() * w_row + (slot + 1) * s_row]
                .copy_from_slice(&data[w_total + row * s_row..w_total + (row + 1) * s_row]);
        }
        for reader in &mut deferred.readers {
            let mut out = vec![0u8; ids.len() * row_bytes];
            assert!(reader.gather_into_output(&planes, &ids, &mut out).unwrap());
            assert_eq!(out, expected);
            reader.commit_misses();

            out.fill(0);
            assert!(!reader.gather_into_output(&planes, &ids, &mut out).unwrap());
            assert_eq!(out, expected);
        }
        assert_eq!(deferred.stats.gathers_disk.load(Ordering::Relaxed), 2);
        assert_eq!(deferred.stats.gathers_cache.load(Ordering::Relaxed), 2);
        assert_eq!(deferred.stats.misses.load(Ordering::Relaxed), 6);
        assert_eq!(deferred.stats.hits.load(Ordering::Relaxed), 6);
    }

    #[test]
    fn into_cached_rejects_ram_already_cached_and_zero_budget_readers() {
        let rows = 32usize;
        let row_bytes = 64usize;
        let total = rows * row_bytes;
        let path = std::env::temp_dir().join(format!(
            "helios-engram-into-cached-errors-{}.bin",
            std::process::id()
        ));
        let _cleanup = TempFile(path.clone());
        std::fs::write(&path, vec![0x5au8; total]).unwrap();
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
        let planes = Planes::single(Plane::single(0, 0, total, row_bytes));

        let ram_reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            true,
            0,
            8,
            Arc::new(Stats::default()),
            1,
            false,
        )
        .unwrap();
        assert!(ram_reader.into_cached(&planes, 64 * 1024, 8).is_err());

        let cached_reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            64 * 1024,
            8,
            Arc::new(Stats::default()),
            1,
            false,
        )
        .unwrap();
        assert!(cached_reader.into_cached(&planes, 64 * 1024, 8).is_err());

        let disk_reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            0,
            8,
            Arc::new(Stats::default()),
            1,
            false,
        )
        .unwrap();
        assert!(disk_reader.into_cached(&planes, 0, 8).is_err());
    }

    #[test]
    fn disk_storage_promotes_earliest_layers_to_ram_and_caches_remaining_disk_tables() {
        let small_rows = 64usize;
        let large_rows = 4096usize;
        let w_row = 64usize;
        let s_row = 16usize;
        let row_bytes = w_row + s_row;
        let small_w = small_rows * w_row;
        let small_s = small_rows * s_row;
        let large_w = large_rows * w_row;
        let large_s = large_rows * s_row;
        let path = std::env::temp_dir().join(format!(
            "helios-engram-disk-promotion-{}.bin",
            std::process::id()
        ));
        let _cleanup = TempFile(path.clone());
        let mut data = vec![0u8; large_w + large_s];
        for r in 0..large_rows {
            for b in 0..w_row {
                data[r * w_row + b] = ((r * 29 + b + 5) & 0xff) as u8;
            }
            for b in 0..s_row {
                data[large_w + r * s_row + b] = ((r * 13 + b + 7) & 0xff) as u8;
            }
        }
        std::fs::write(&path, &data).unwrap();
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
        let planes_small = Planes::two(
            Plane::single(0, 0, small_w, w_row),
            Plane::single(0, large_w as u64, small_s, s_row),
        );
        let planes_large = Planes::two(
            Plane::single(0, 0, large_w, w_row),
            Plane::single(0, large_w as u64, large_s, s_row),
        );
        // Deliberately list layer 14 before layer 1 so ascending-layer promotion is exercised.
        let index = Index {
            tables: vec![
                Table {
                    layer: 14,
                    planes: planes_large.clone(),
                    partition: None,
                    heads: 2,
                    per_rank: false,
                    weights: "w0".into(),
                    scales: Some("s0".into()),
                    hashes: "h0".into(),
                    event: "e0".into(),
                    request: None,
                    prefetch: None,
                },
                Table {
                    layer: 1,
                    planes: planes_small.clone(),
                    partition: None,
                    heads: 2,
                    per_rank: false,
                    weights: "w1".into(),
                    scales: Some("s1".into()),
                    hashes: "h1".into(),
                    event: "e1".into(),
                    request: None,
                    prefetch: None,
                },
            ],
        };
        let small_res = planes_small.weights.resident_bytes().unwrap() as u64;
        // Budget fits layer 1 weights plus 128 KiB leftover row cache (smaller than layer 14's 256 KiB).
        let budget = small_res + 128 * 1024;
        let plans = plan_table_storage(&index.tables, 8, Storage::Disk, budget, true).unwrap();
        assert!(!plans[0].resident, "later layer 14 should remain on disk");
        assert!(plans[1].resident, "earlier layer 1 should promote to RAM");
        assert_eq!(plans[0].cache_bytes, 128 * 1024);
        assert_eq!(plans[1].cache_bytes, 0);

        // Regression test: a nonzero post-promotion leftover smaller than CachedReader's minimum
        // workspace + 1 four-row set must clamp to uncached disk (`cache_bytes == 0`) rather than
        // failing startup inside `CachedReader::new` / `materialize_deferred_caches`.
        let tiny_leftover = small_res + 1024;
        let clamped_plans =
            plan_table_storage(&index.tables, 8, Storage::Disk, tiny_leftover, true).unwrap();
        assert!(clamped_plans[1].resident);
        assert!(!clamped_plans[0].resident);
        assert_eq!(clamped_plans[0].cache_bytes, 0);
        let prepared_clamped = Shared::load_readers_with_progress_cancel(
            index.clone(),
            std::slice::from_ref(&file),
            8,
            Storage::Disk,
            tiny_leftover,
            true,
            1,
            2,
            true,
            ThpAdvice::Default,
            2,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(!prepared_clamped.has_deferred_caches());
        let prepared_clamped = prepared_clamped.materialize_deferred_caches().unwrap();
        assert!(!prepared_clamped.readers[0].has_row_cache());
        assert!(!prepared_clamped.readers[1].has_row_cache());

        // When no table promotes (`budget < small_res`), an intentionally tiny budget still fails
        // explicitly rather than silently dropping the cache.
        let tiny_unpromoted = Shared::load_readers_with_progress_cancel(
            index.clone(),
            std::slice::from_ref(&file),
            8,
            Storage::Disk,
            1024,
            false,
            1,
            2,
            true,
            ThpAdvice::Default,
            2,
            None,
            None,
            None,
            None,
        );
        assert!(tiny_unpromoted.is_err());

        let prepared = Shared::load_readers_with_progress_cancel(
            index,
            std::slice::from_ref(&file),
            8,
            Storage::Disk,
            budget,
            true,
            1,
            2,
            true,
            ThpAdvice::Default,
            2,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(prepared.has_deferred_caches());
        let mut prepared = prepared.materialize_deferred_caches().unwrap();
        assert!(!prepared.has_deferred_caches());
        // Promoted RAM table skips advisory prefetch; cached disk table retains row cache.
        assert!(!prepared.readers[1].has_row_cache());
        assert!(prepared.readers[0].has_row_cache());
        let mut index_with_prefetch = (*prepared.index).clone();
        index_with_prefetch.tables[0].prefetch = Some(("p0".into(), 64));
        index_with_prefetch.tables[1].prefetch = Some(("p1".into(), 64));
        assert_eq!(
            prefetch_queue_bytes_filtered(&index_with_prefetch, 2, Some(&plans)).unwrap(),
            64 * std::mem::size_of::<i64>() as u64,
            "prefetch queue budget must exclude RAM-promoted tables"
        );

        let ids = [2i64, 17, 41, 2];
        let mut expected = vec![0u8; ids.len() * row_bytes];
        for (slot, &id) in ids.iter().enumerate() {
            let row = id as usize;
            expected[slot * w_row..(slot + 1) * w_row]
                .copy_from_slice(&data[row * w_row..(row + 1) * w_row]);
            expected[ids.len() * w_row + slot * s_row..ids.len() * w_row + (slot + 1) * s_row]
                .copy_from_slice(&data[large_w + row * s_row..large_w + (row + 1) * s_row]);
        }

        // Layer 1 (index 1) is RAM-resident: zero misses, served from RAM.
        let mut out_ram = vec![0u8; ids.len() * row_bytes];
        assert!(
            !prepared.readers[1]
                .gather_into_output(&planes_small, &ids, &mut out_ram)
                .unwrap()
        );
        assert_eq!(out_ram, expected);
        assert_eq!(prepared.stats.gathers_ram.load(Ordering::Relaxed), 1);
        assert_eq!(prepared.stats.gathers_disk.load(Ordering::Relaxed), 0);

        // Layer 14 (index 0) is disk-backed with row cache: misses first, hits second.
        let mut out_disk = vec![0u8; ids.len() * row_bytes];
        assert!(
            prepared.readers[0]
                .gather_into_output(&planes_large, &ids, &mut out_disk)
                .unwrap()
        );
        assert_eq!(out_disk, expected);
        prepared.readers[0].commit_misses();
        out_disk.fill(0);
        assert!(
            !prepared.readers[0]
                .gather_into_output(&planes_large, &ids, &mut out_disk)
                .unwrap()
        );
        assert_eq!(out_disk, expected);
        assert_eq!(prepared.stats.gathers_disk.load(Ordering::Relaxed), 1);
        assert_eq!(prepared.stats.gathers_cache.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn plan_groups_storage_reports_exact_promotion_thresholds() {
        let make_table = |layer: u32, w_bytes: usize, s_bytes: usize| Table {
            layer,
            planes: Planes::two(Plane::single(0, 0, w_bytes, 64), Plane::single(0, 0, s_bytes, 8)),
            partition: None,
            heads: 1,
            per_rank: false,
            weights: format!("w{layer}"),
            scales: Some(format!("s{layer}")),
            hashes: format!("h{layer}"),
            event: format!("e{layer}"),
            request: None,
            prefetch: None,
        };
        let group = (
            Index {
                tables: vec![
                    make_table(1, 100 << 20, 5 << 20),
                    make_table(15, 200 << 20, 10 << 20),
                ],
            },
            vec![0usize],
        );

        // 0/2 promoted with resident_scales=true (including zero budget).
        for budget in [0u64, 50 << 20] {
            let plan = plan_groups_storage(
                std::slice::from_ref(&group),
                &[64],
                Storage::Disk,
                budget,
                true,
                None,
            )
            .unwrap();
            assert_eq!(
                (plan.promotion.resident_tables, plan.promotion.total_tables),
                (0, 2)
            );
            assert_eq!(plan.promotion.next_promotion_bytes, Some(100 << 20));
            assert_eq!(plan.promotion.all_tables_ram_bytes, 300 << 20);
        }

        // 0/2 promoted with resident_scales=false: weights + scales both count toward promotion.
        let plan_no_rs = plan_groups_storage(
            std::slice::from_ref(&group),
            &[64],
            Storage::Disk,
            100 << 20,
            false,
            None,
        )
        .unwrap();
        assert_eq!(
            (
                plan_no_rs.promotion.resident_tables,
                plan_no_rs.promotion.total_tables
            ),
            (0, 2)
        );
        assert_eq!(plan_no_rs.promotion.next_promotion_bytes, Some(105 << 20));
        assert_eq!(plan_no_rs.promotion.all_tables_ram_bytes, 315 << 20);

        // 1/2 promoted -> next promotion brings all 2/2 into RAM.
        let plan_one = plan_groups_storage(
            std::slice::from_ref(&group),
            &[64],
            Storage::Disk,
            150 << 20,
            true,
            None,
        )
        .unwrap();
        assert_eq!(
            (
                plan_one.promotion.resident_tables,
                plan_one.promotion.total_tables
            ),
            (1, 2)
        );
        assert_eq!(plan_one.promotion.next_promotion_bytes, Some(300 << 20));
        assert_eq!(plan_one.promotion.all_tables_ram_bytes, 300 << 20);

        // 2/2 promoted -> next_promotion_bytes is None.
        let plan_all = plan_groups_storage(
            std::slice::from_ref(&group),
            &[64],
            Storage::Disk,
            300 << 20,
            true,
            None,
        )
        .unwrap();
        assert_eq!(
            (
                plan_all.promotion.resident_tables,
                plan_all.promotion.total_tables
            ),
            (2, 2)
        );
        assert_eq!(plan_all.promotion.next_promotion_bytes, None);
        assert_eq!(plan_all.promotion.all_tables_ram_bytes, 300 << 20);

        // Storage::Ram has all tables resident and no next promotion threshold.
        let plan_ram = plan_groups_storage(
            std::slice::from_ref(&group),
            &[64],
            Storage::Ram,
            0,
            false,
            None,
        )
        .unwrap();
        assert_eq!(
            (
                plan_ram.promotion.resident_tables,
                plan_ram.promotion.total_tables
            ),
            (2, 2)
        );
        assert_eq!(plan_ram.promotion.next_promotion_bytes, None);
        assert_eq!(plan_ram.promotion.all_tables_ram_bytes, 315 << 20);

        // Multi-group local TP atomicity: promoting L1 requires both ranks' L1 shards (200 MiB);
        // promoting L15 as well requires all 4 shards (600 MiB).
        let groups = vec![group.clone(), group];
        let tp_zero =
            plan_groups_storage(&groups, &[64, 64], Storage::Disk, 150 << 20, true, None).unwrap();
        assert_eq!(
            (
                tp_zero.promotion.resident_tables,
                tp_zero.promotion.total_tables
            ),
            (0, 4)
        );
        assert_eq!(tp_zero.promotion.next_promotion_bytes, Some(200 << 20));
        assert_eq!(tp_zero.promotion.all_tables_ram_bytes, 600 << 20);

        let tp_one =
            plan_groups_storage(&groups, &[64, 64], Storage::Disk, 250 << 20, true, None).unwrap();
        assert_eq!(
            (
                tp_one.promotion.resident_tables,
                tp_one.promotion.total_tables
            ),
            (2, 4)
        );
        assert_eq!(tp_one.promotion.next_promotion_bytes, Some(600 << 20));
        assert_eq!(tp_one.promotion.all_tables_ram_bytes, 600 << 20);

        let tp_all =
            plan_groups_storage(&groups, &[64, 64], Storage::Disk, 600 << 20, true, None).unwrap();
        assert_eq!(
            (
                tp_all.promotion.resident_tables,
                tp_all.promotion.total_tables
            ),
            (4, 4)
        );
        assert_eq!(tp_all.promotion.next_promotion_bytes, None);
        assert_eq!(tp_all.promotion.all_tables_ram_bytes, 600 << 20);

        // Decreasing table sizes [300, 200, 100] at 150 MiB promote L3 (100 MiB). A naive
        // `100 + 200 = 300 MiB` threshold would only promote L1 (still 1/3); the reported threshold
        // must actually increase promoted table count when fed back into `plan_groups_storage`.
        let dec_group = (
            Index {
                tables: vec![
                    make_table(1, 300 << 20, 1 << 20),
                    make_table(2, 200 << 20, 1 << 20),
                    make_table(3, 100 << 20, 1 << 20),
                ],
            },
            vec![0usize],
        );
        let dec = plan_groups_storage(
            std::slice::from_ref(&dec_group),
            &[64],
            Storage::Disk,
            150 << 20,
            true,
            None,
        )
        .unwrap();
        assert_eq!(
            (dec.promotion.resident_tables, dec.promotion.total_tables),
            (1, 3)
        );
        let next = dec.promotion.next_promotion_bytes.unwrap();
        assert_eq!(next, 400 << 20);
        let dec_next = plan_groups_storage(
            std::slice::from_ref(&dec_group),
            &[64],
            Storage::Disk,
            next,
            true,
            None,
        )
        .unwrap();
        assert!(dec_next.promotion.resident_tables > dec.promotion.resident_tables);

        // Threshold formatter rounds up to display precision across unit boundaries and every
        // formatted value round-trips through `parse_size` with parsed bytes >= exact input.
        assert_eq!(format_promotion_threshold(0), "0");
        assert_eq!(format_promotion_threshold(512), "512");
        assert_eq!(format_promotion_threshold(1024), "1 KiB");
        assert_eq!(format_promotion_threshold(1025), "2 KiB");
        assert_eq!(format_promotion_threshold((1 << 20) - 1), "1.0 MiB");
        assert_eq!(format_promotion_threshold(100 << 20), "100.0 MiB");
        assert_eq!(format_promotion_threshold((100 << 20) + 1), "100.1 MiB");
        assert_eq!(format_promotion_threshold((1 << 30) - 1), "1.00 GiB");
        assert_eq!(format_promotion_threshold(22 << 30), "22.00 GiB");
        assert_eq!(format_promotion_threshold((22 << 30) + 1), "22.01 GiB");
        for sample in [
            0u64,
            1,
            512,
            1023,
            1024,
            1025,
            (1 << 20) - 1,
            1 << 20,
            100 << 20,
            (100 << 20) + 1,
            (1 << 30) - 1,
            1 << 30,
            22 << 30,
            (22 << 30) + 1,
            (22 << 30) + (920 << 20),
            (22 << 30) + (1 << 28) + 1,
        ] {
            let formatted = format_promotion_threshold(sample);
            let parsed = crate::offload::parse_size(&formatted)
                .unwrap_or_else(|e| panic!("parse_size rejected {formatted:?} for {sample}: {e}"));
            assert!(
                parsed >= sample,
                "formatted {formatted:?} parsed as {parsed} < {sample}"
            );
        }
    }

    #[test]
    fn storage_scope_quantizes_cache_bytes_to_power_of_two_tiers() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        assert_eq!(quantize_cache_scope_bytes(0), 0);
        assert_eq!(quantize_cache_scope_bytes(1), 64 * MIB);
        assert_eq!(quantize_cache_scope_bytes(64 * 1024), 64 * MIB);
        assert_eq!(quantize_cache_scope_bytes(64 * MIB), 64 * MIB);
        assert_eq!(quantize_cache_scope_bytes(64 * MIB + 1), 128 * MIB);
        // Free-memory drift of a few MiB stays inside the same 1 GiB tier.
        assert_eq!(quantize_cache_scope_bytes(700 * MIB), GIB);
        assert_eq!(quantize_cache_scope_bytes(705 * MIB), GIB);
        // Default 1 GiB and 4 GiB caps minus workspace stay in their own tiers.
        assert_eq!(quantize_cache_scope_bytes(GIB - 4 * MIB), GIB);
        assert_eq!(quantize_cache_scope_bytes(4 * GIB - 16 * MIB), 4 * GIB);
        assert_eq!(quantize_cache_scope_bytes(u64::MAX), 1u64 << 63);
    }

    #[test]
    fn storage_scope_reflects_materialized_readers_prefetch_workers_and_scales() {
        let rows = 64usize;
        let w_row = 64usize;
        let s_row = 16usize;
        let w_bytes = rows * w_row;
        let s_bytes = rows * s_row;
        let path = std::env::temp_dir().join(format!(
            "helios-engram-storage-scope-{}.bin",
            std::process::id()
        ));
        let _cleanup = TempFile(path.clone());
        std::fs::write(&path, vec![0x3cu8; w_bytes + s_bytes]).unwrap();
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
        let with_scales = Planes::two(
            Plane::single(0, 0, w_bytes, w_row),
            Plane::single(0, w_bytes as u64, s_bytes, s_row),
        );
        let without_scales = Planes::single(Plane::single(0, 0, w_bytes, w_row));
        let make_table = |planes: Planes, has_scales: bool, prefetch: Option<(&str, usize)>| Table {
            layer: 0,
            planes,
            partition: None,
            heads: 1,
            per_rank: false,
            weights: "w".into(),
            scales: has_scales.then(|| "s".into()),
            hashes: "h".into(),
            event: "e".into(),
            request: None,
            prefetch: prefetch.map(|(name, cap)| (name.into(), cap)),
        };

        // All-RAM (whether loaded as RAM or promoted from hybrid with resident_scales=true)
        // and different worker/prefetch flags collapse to the same scope descriptor.
        let table_scales = make_table(with_scales.clone(), true, Some(("p", 8)));
        let ram_reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &with_scales,
            true,
            0,
            8,
            Arc::new(Stats::default()),
            1,
            false,
        )
        .unwrap();
        let promoted = Shared::load_readers_with_plans(
            Index {
                tables: vec![table_scales.clone()],
            },
            std::slice::from_ref(&file),
            8,
            &[TableStoragePlan {
                resident: true,
                cache_bytes: 0,
            }],
            false,
            4,
            1,
            true,
            ThpAdvice::Default,
            1,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let expected_ram = "resident=1/1,cache=0,scales=0,prefetch=0,workers=0";
        assert_eq!(
            storage_scope_for_readers(
                std::slice::from_ref(&table_scales),
                std::slice::from_ref(&ram_reader),
                false,
            ),
            expected_ram,
        );
        assert_eq!(
            storage_scope_for_readers(&promoted.index.tables, &promoted.readers, true),
            expected_ram,
        );

        // Disk-backed readers expose worker count and effective resident disk scales
        // (false when the table has no scale plane), and keep prefetch=0 without a row cache.
        let disk_w1 = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &with_scales,
            false,
            0,
            8,
            Arc::new(Stats::default()),
            1,
            false,
        )
        .unwrap();
        let disk_w4_scales = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &with_scales,
            false,
            0,
            8,
            Arc::new(Stats::default()),
            4,
            true,
        )
        .unwrap();
        let disk_no_scale_plane = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &without_scales,
            false,
            0,
            8,
            Arc::new(Stats::default()),
            2,
            true,
        )
        .unwrap();
        assert_eq!(
            storage_scope_for_readers(
                std::slice::from_ref(&table_scales),
                std::slice::from_ref(&disk_w1),
                true,
            ),
            "resident=0/1,cache=0,scales=0,prefetch=0,workers=1",
        );
        assert_eq!(
            storage_scope_for_readers(
                std::slice::from_ref(&table_scales),
                std::slice::from_ref(&disk_w4_scales),
                true,
            ),
            "resident=0/1,cache=0,scales=1,prefetch=0,workers=4",
        );
        let table_no_scales = make_table(without_scales, false, None);
        assert_eq!(
            storage_scope_for_readers(
                std::slice::from_ref(&table_no_scales),
                std::slice::from_ref(&disk_no_scale_plane),
                false,
            ),
            "resident=0/1,cache=0,scales=0,prefetch=0,workers=2",
        );

        // Deferred row cache materialization reflects quantized cache tier and active prefetch
        // only when both prefetch=true and a nonzero prefetch mailbox cap exist.
        let deferred = Shared::load_readers_with_plans(
            Index {
                tables: vec![table_scales],
            },
            std::slice::from_ref(&file),
            8,
            &[TableStoragePlan {
                resident: false,
                cache_bytes: 64 * 1024,
            }],
            true,
            2,
            1,
            false,
            ThpAdvice::Default,
            1,
            None,
            None,
            None,
            None,
        )
        .unwrap()
        .materialize_deferred_caches()
        .unwrap();
        assert_eq!(
            storage_scope_for_readers(&deferred.index.tables, &deferred.readers, true),
            "resident=0/1,cache=67108864,scales=0,prefetch=1,workers=2",
        );
        assert_eq!(
            storage_scope_for_readers(&deferred.index.tables, &deferred.readers, false),
            "resident=0/1,cache=67108864,scales=0,prefetch=0,workers=2",
        );
        let table_no_mailbox = make_table(with_scales.clone(), true, None);
        assert_eq!(
            storage_scope_for_readers(
                std::slice::from_ref(&table_no_mailbox),
                &deferred.readers,
                true,
            ),
            "resident=0/1,cache=67108864,scales=0,prefetch=0,workers=2",
        );
        let table_zero_cap = make_table(with_scales, true, Some(("p", 0)));
        assert_eq!(
            storage_scope_for_readers(
                std::slice::from_ref(&table_zero_cap),
                &deferred.readers,
                true,
            ),
            "resident=0/1,cache=67108864,scales=0,prefetch=0,workers=2",
        );
    }
}
