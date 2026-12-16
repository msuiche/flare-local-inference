/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! What a host tier is asked to do and what it reports back.

use crate::shared::Tier;

use crate::{
    CheckpointId, History, PageId, PrefixKey, Result, StateSlotId, index,
    pool::{Announcer, HostPin, LookupTicket, Tier as PoolTier},
};

/// Identifies one transfer or disk job issued by a store. Memory and disk
/// stores own separate transfer queues, so their counters do not intersect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct JobId(pub u64);

/// Upper bounds in milliseconds for completed DRAM retirement paths.
pub const RETIREMENT_LATENCY_MS: [u64; 8] = [10, 50, 100, 500, 1000, 5000, 15000, 30000];

/// Upper bound per blocking wait inside shutdown drain and close loops so
/// `Duration::MAX` timeouts never overflow platform timers and periodic
/// progress updates stay timely.
pub(crate) const DRAIN_WAIT_CAP: std::time::Duration = std::time::Duration::from_millis(250);

/// Interval between periodic progress lines during multi-second shutdown drains.
pub(crate) const DRAIN_PROGRESS_INTERVAL: std::time::Duration = std::time::Duration::from_secs(2);

/// A GPU checkpoint the scheduler published, as the worker reports it to the store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublishedCheckpoint {
    pub capture_role: crate::CaptureRole,
    pub id: CheckpointId,
    pub key: PrefixKey,
    /// Every offered GPU ancestor on the checkpoint's parent chain, nearest first
    /// with strictly decreasing consumed tokens, at most [`MAX_PUBLISHED_ANCESTORS`].
    /// A tier links the record under the first ancestor it holds, so a skipped
    /// same-page Endpoint does not force a copy of the whole chain.
    pub ancestors: Vec<PrefixKey>,
    /// Digest of the aligned hash-block boundary at or below the endpoint.
    pub bucket: [u8; 16],
    /// Every page of the checkpoint's chain from the root in ascending order.
    /// The last `tail_pages` entries belong to the checkpoint itself.
    pub chain_pages: Vec<PageId>,
    pub tail_pages: usize,
    /// State slot holding the checkpoint's row.
    pub slot: StateSlotId,
    /// Estimated GPU prefill time saved by restoring this checkpoint from zero
    /// resident tokens, in nanoseconds. `0` disables the write-side spill
    /// profitability gate (unpriced).
    pub prefill_saved_ns: u64,
}

/// Limits the length and memory of each publication's ancestor list.
/// 256 leaves ample room for offered conversation boundaries and is well
/// below the manager's limit of 4096 candidates per put.
pub const MAX_PUBLISHED_ANCESTORS: usize = 256;

/// Why a tier stored a root record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootReason {
    /// The checkpoint offered no ancestor.
    First = 0,
    /// The tier stored a root despite receiving candidate ancestors.
    NoHeldAncestor = 1,
}

impl RootReason {
    pub const COUNT: usize = 2;

    pub(crate) fn from_nearest(nearest: Option<PrefixKey>) -> Self {
        if nearest.is_some() {
            Self::NoHeldAncestor
        } else {
            Self::First
        }
    }
}

impl PublishedCheckpoint {
    /// Key of the nearest offered GPU ancestor, if any.
    pub fn parent(&self) -> Option<PrefixKey> {
        self.ancestors.first().copied()
    }

    /// Offered GPU ancestors, nearest first.
    pub fn offered(&self) -> impl Iterator<Item = PrefixKey> + '_ {
        self.ancestors.iter().copied()
    }

    /// The pages after `ancestor`'s own: what a record linked under it copies.
    /// `None` when `ancestor` is not below the checkpoint's chain.
    pub fn tail_below(&self, ancestor: &PrefixKey, page_tokens: u64) -> Option<&[PageId]> {
        let first = usize::try_from(ancestor.consumed_tokens / page_tokens).ok()?;
        self.chain_pages.get(first..)
    }
}

/// A host record chain that extends a GPU checkpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct HostHit {
    pub key: PrefixKey,
    pub consumed_tokens: u64,
    /// Consumed count of the GPU checkpoint the chain extends.
    pub resident_tokens: u64,
    /// Pages the restore writes: complete pages at the endpoint minus complete
    /// pages at the resident checkpoint.
    pub pages: usize,
    pub bytes: u64,
    pub tier: Tier,
    /// True when the restore will be served from a remote/shared pool candidate
    /// rather than this instance's local host store.
    pub pooled: bool,
    /// Estimated active transfer duration in seconds (bytes divided by the
    /// tier's active inbound rate, excluding copier queue, execution-gate, and
    /// host poll wait so admission compares uncontended restore service time
    /// against uncontended GPU prefill time).
    pub estimated_seconds: f64,
    pub chain: index::Match,
}

/// Destination ids the scheduler reserved for one inbound transfer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InboundTicket {
    pub key: PrefixKey,
    pub pages: Vec<PageId>,
    pub slot: StateSlotId,
}

/// Names one export a manager asked this instance to serve. Assigned by the
/// manager; unique within one manager incarnation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExportId(pub u64);

/// Why the worker did not pin a GPU checkpoint for an export. Nothing is
/// pinned after any of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportRefusal {
    /// The checkpoint is gone or was never ready.
    NotFound,
    /// The chain is not contiguous from the physical start, or lacks the wanted row.
    ChainGap,
    /// Pinning would leave too little room for running or queued requests.
    NoHeadroom,
    /// The chain is larger than the staging the manager reserved for it.
    NoWindows,
    /// This instance already serves as many exports as it may.
    Busy,
}

/// One record of an exported chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportNode {
    pub key: PrefixKey,
    /// The record's own pages in ascending order.
    pub pages: Vec<PageId>,
}

/// The pinned GPU chain an export reads, root first and trimmed to the
/// physical start: the first record carries all its pages and `skip_pages`
/// of them precede what the export takes. The last node is the endpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportChain {
    pub nodes: Vec<ExportNode>,
    /// Pages of the first node the requester already holds.
    pub skip_pages: u32,
    /// The endpoint's state slot when the export carries its row.
    pub row: Option<StateSlotId>,
}

/// Completion of work a store accepted earlier.
#[derive(Debug)]
pub enum StoreEvent {
    /// The copy-out of a published checkpoint finished; the worker may unpin it.
    Stored {
        checkpoint: CheckpointId,
        key: PrefixKey,
        result: Result<u64>,
    },
    /// No copy still reads the GPU checkpoint; retry its publication after progress.
    Deferred {
        checkpoint: CheckpointId,
        reason: StoreReason,
    },
    /// The copy-in for an inbound ticket finished; the worker reports it to the scheduler.
    Fetched { key: PrefixKey, result: Result<u64> },
    /// A manager asked this instance to export a GPU checkpoint. The worker
    /// answers with `export_pinned` or `export_refused` in the same iteration.
    ExportRequested {
        export: ExportId,
        key: PrefixKey,
        begin_tokens: u64,
        want_row: bool,
        /// Bytes of staging the manager reserved for the whole export.
        reserved_bytes: u64,
    },
    /// The export finished or was cancelled and no copy still reads its pages:
    /// release its pin, once.
    ExportEnded { export: ExportId },
}

/// Counters every store maintains; rates are bytes per second of completed transfers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StoreStats {
    pub decode: crate::codec_copy::DecodeStats,
    pub retirement_paths: u64,
    pub retirement_max_depth: u64,
    pub retirement_ns: u64,
    pub retirement_max_ns: u64,
    pub retirement_latency_buckets: [u64; 8],
    pub retirement_pinned_bytes: u64,
    /// Completed restores by GPU, DRAM and NVMe source tier.
    pub restores_by_tier: [u64; 3],
    pub lookups: u64,
    pub hits: u64,
    pub reused_tokens: u64,
    pub stored: u64,
    pub row_refills: u64,
    /// Completion and capacity-release events, including host pins and shared disk budget.
    pub progress: u64,
    /// Disk space or quota ran out. Budget and Queue retries wait for the expiry progress edge.
    pub disk_write_backoff: bool,
    pub store_skipped: u64,
    pub store_failed: u64,
    /// DRAM, NVMe holding events.
    pub held: [u64; 2],
    /// Each tier's end_of_chain/oversize/io_error, then DRAM/NVMe pool_refused.
    pub dropped: [u64; 8],
    /// Discarded leaves and exhausted ancestor retries, by refusal reason:
    /// invalid, unlinked, oversize, budget, inflight.
    pub refusal_drops: [u64; 5],
    pub expired: [u64; 2],
    /// Rows eagerly dropped in DRAM and NVMe, excluding pressure compaction.
    pub rows_thinned: [u64; 2],
    /// Successfully stored records using at least one packed share, by DRAM/NVMe tier.
    pub packed_records: [u64; 2],
    pub per_rank_records: [u64; 2],
    /// Disk-only stores abandoned when later pages disagree with the initial packed decision.
    pub abandoned_stores: u64,
    /// Root records by tier (GPU-to-DRAM copy or stored pool put) and [`RootReason`].
    pub root_records: [[u64; RootReason::COUNT]; 2],
    /// Pages those copies carried, by the same indexes.
    pub root_pages: [[u64; RootReason::COUNT]; 2],
    /// Records linked under a later offered ancestor and their tail pages, by tier.
    pub deeper_link_records: [u64; 2],
    pub deeper_link_pages: [u64; 2],
    pub fetched: u64,
    pub fetch_failed: u64,
    pub bytes_out: u64,
    pub bytes_in: u64,
    pub outbound_in_flight: usize,
    /// Records held in memory for a later write to disk: complete, no copy running.
    pub parked_records: usize,
    pub inbound_in_flight: usize,
    pub memory_records: usize,
    pub slots_used: usize,
    pub slots_total: usize,
    pub intake_slots: usize,
    pub memory_bytes: u64,
    /// Ready indexed checkpoint records on disk.
    pub disk_records: usize,
    /// Logical length in bytes of ready indexed checkpoint records on disk.
    pub disk_bytes: u64,
    /// Uncommitted checkpoint records reserved against the disk cache budget.
    pub disk_reserved_records: usize,
    /// Disk cache budget bytes reserved for uncommitted checkpoint records.
    pub disk_reserved_bytes: u64,
    pub outbound_rate: f64,
    /// Wall-clock end-to-end restore rate in bytes per second (includes copier
    /// queue wait, execution-gate wait, and host poll delay; exposed to metrics).
    pub inbound_rate: f64,
    /// Active restore transfer rate in bytes per second (excludes copier queue
    /// wait, execution-gate wait, and host poll delay; matches the service-time
    /// basis of [`HostHit::estimated_seconds`]).
    pub active_inbound_rate: f64,
    /// Wall-clock end-to-end pool restore rate estimates in bytes per second by
    /// source level: `[NeighbourGpu, HostDram, HostNvme, RemoteNvme]` (exposed
    /// to metrics; pool-vs-local degradation ranking uses active transfer rates).
    /// `None` for non-pooled stores.
    pub pool_inbound_rates: Option<[f64; 4]>,
    /// Spill writes skipped because standalone restore latency exceeds the profitability
    /// threshold, by destination tier `[local_nvme, pool]`.
    pub spill_skipped_unprofitable: [u64; 2],
    /// Bytes of skipped unprofitable spills, by destination tier `[local_nvme, pool]`.
    pub spill_skipped_unprofitable_bytes: [u64; 2],
}

/// Immediate disposition of a publication; only Queued transfers keep a GPU pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreOutcome {
    Queued,
    Present,
    Retry(StoreReason),
    Oversize,
    Unprofitable,
}

/// Pool spill destination level and measured restore rate, supplied by [`crate::pool::PooledStore`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoolSpillPolicy {
    pub level: crate::levels::Level,
    pub rate_bytes_per_sec: f64,
}

impl PoolSpillPolicy {
    /// Whether `self` differs meaningfully from `other` (level change or >= 5% rate change),
    /// avoiding clean-slot rescans on small floating-point rate-recovery ticks.
    pub(crate) fn materially_differs_from(&self, other: &Self) -> bool {
        self.level != other.level
            || (self.rate_bytes_per_sec - other.rate_bytes_per_sec).abs()
                >= 0.05 * other.rate_bytes_per_sec.max(1.0)
    }

    /// Whether a standalone restore of `bytes` from this pool tier beats half of
    /// `prefill_saved_ns` (failing open when `prefill_saved_ns == 0`).
    pub(crate) fn standalone_profitable(&self, bytes: u64, prefill_saved_ns: u64) -> bool {
        let transfer_seconds = bytes as f64 / self.rate_bytes_per_sec.max(1.0);
        standalone_spill_profitable(transfer_seconds, prefill_saved_ns)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreReason {
    Inflight,
    Slabs,
    Queue,
    Budget,
}

/// A record a host tier would drop under pressure. The tier keeps it, and the
/// chain it needs, until [`TierStore::retired`] says what became of its move.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Retiring {
    pub descendant_row: bool,
    pub capture_role: crate::CaptureRole,
    pub child_paths: u32,
    pub tier: PoolTier,
    pub key: PrefixKey,
    pub parent: Option<PrefixKey>,
    pub ancestor_keys: Vec<PrefixKey>,
    pub bucket: [u8; 16],
    /// Pages the record owns, counted from its parent.
    pub tail_pages: usize,
    pub row: bool,
}

/// How the move of a retiring record ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Retirement {
    /// The next tier holds a committed copy. A pass-through tier drops its own
    /// copy immediately; warm L1 retains an acknowledged copy until local
    /// eviction or removal, so acknowledgment alone does not release its slots.
    Moved,
    /// The leaf moved after an ancestor was refused. Its ancestors stay local.
    MovedLeaf,
    /// The move cannot be completed; discard the source.
    Dropped,
    /// Keep the source and retry after progress.
    Failed,
}

pub(crate) fn headroom(capacity: u64, largest: u64) -> u64 {
    (capacity / 20)
        .max(largest.saturating_mul(2))
        .min(capacity.div_ceil(10))
}

pub(crate) fn retry_once(failures: &mut u8) -> Retirement {
    *failures += 1;
    if *failures == 1 {
        Retirement::Failed
    } else {
        Retirement::Dropped
    }
}

/// A host tier the model worker drives without waiting on it.
///
/// `store` and `fetch` enqueue work and return. `poll` reports completions.
/// The worker pins queued copy-outs until Stored or Deferred.
/// Ticket IDs belong to the scheduler until Fetched.
///
/// A store whose transfers can no longer be trusted reports the failure from
/// `poll` and stops producing events. The worker then stops, so ids and pins
/// held by transfers it cannot account for are never reused or released.
pub trait HostStore {
    /// Deepest record chain extending `resident` and strictly below `before`.
    fn lookup(&mut self, history: &dyn History, resident: u64, before: u64) -> Option<HostHit>;
    /// Copy a published checkpoint. Only Queued promises an event and retains
    /// its GPU copy-out pin until Stored or Deferred.
    fn store(&mut self, checkpoint: &PublishedCheckpoint) -> Result<StoreOutcome>;
    /// Whether retrying a publication deferred for [`StoreReason::Slabs`] can
    /// make progress now. Returns `false` only when `store(checkpoint)` would
    /// return `Retry(StoreReason::Slabs)` again without starting new spill work.
    fn can_retry_slabs(&self, _checkpoint: &PublishedCheckpoint) -> bool {
        true
    }
    /// Whether the store currently has an in-flight restore slot available to
    /// accept `hit` without exceeding its inbound concurrency limit.
    fn can_fetch(&self, _hit: &HostHit) -> bool {
        true
    }
    /// Number of inbound restore transfers currently in flight.
    ///
    /// Lock-free alternative to [`Self::stats`] for admission gating.
    fn inbound_in_flight(&self) -> usize {
        0
    }
    /// Refresh the indexed host record for a GPU checkpoint used at admission
    /// or refreshed on request completion. An absent key needs no copy-out.
    fn reused(&mut self, _key: PrefixKey) {}
    /// Copy a looked-up chain into the ticket's ids. An error means no event follows.
    fn fetch(&mut self, hit: HostHit, ticket: InboundTicket) -> Result<()>;
    /// Report completed work. `Err` means the store can no longer report
    /// completions: transfers may still be running, and the worker must stop
    /// rather than free the ids and pins they hold.
    fn poll(&mut self, events: &mut Vec<StoreEvent>) -> Result<()>;
    fn stats(&self) -> StoreStats;
    /// Drain transfers, join threads, and finish pending disk writes.
    /// On failure the caller must retain the store: transfer jobs may still
    /// reference its registered host buffers and GPU destinations.
    fn close(&mut self) -> Result<()>;

    /// Whether pool lookups start while queued and replace a ticket that will
    /// never be answered when the request is next selected for admission.
    fn pooled(&self) -> bool {
        false
    }
    /// The worker pinned the checkpoint for `export` and describes its chain.
    /// An error means the store cannot serve the export; the worker unpins.
    fn export_pinned(&mut self, _export: ExportId, _chain: ExportChain) -> Result<()> {
        Ok(())
    }
    /// The worker did not pin the checkpoint for `export`.
    fn export_refused(&mut self, _export: ExportId, _reason: ExportRefusal) {}
    /// A published GPU checkpoint left the cache, including when compaction
    /// removed it as an endpoint; `heir` is the single child that took over its
    /// pages, with its updated publication.
    fn evicted(&mut self, _key: PrefixKey, _heir: Option<&PublishedCheckpoint>) {}
    /// Records GPU compaction lineage when `evicted` was compacted into a
    /// surviving descendant `heir` that was not announced as a pool heir
    /// because it was unready or deferred.
    fn compacted(&mut self, _evicted: PrefixKey, _heir: PrefixKey) {}
    /// Some eviction notices were dropped because they queued faster than the
    /// worker delivered them, so the announced holdings may be stale and must be
    /// announced again in full.
    fn evictions_lost(&mut self) {}
    /// Start looking for pool candidates above `resident` when a request
    /// queues, or replace a ticket that will never be answered when the
    /// request is next selected for admission. `None` when no lookup is wanted
    /// or possible.
    fn begin_lookup(&mut self, _history: &dyn History, _resident: u64) -> Option<LookupTicket> {
        None
    }
    /// [`HostStore::lookup`] for a request that holds `ticket`. Without a ticket,
    /// or while its lookup has no answer, this is the local lookup.
    fn lookup_for(
        &mut self,
        _ticket: Option<&LookupTicket>,
        history: &dyn History,
        resident: u64,
        before: u64,
    ) -> Option<HostHit> {
        self.lookup(history, resident, before)
    }
}

/// Internal cooperation between local tiers and the pool.
pub trait TierStore: HostStore {
    /// Persist optional host records before pool teardown, retaining transfer owners.
    fn drain_on_shutdown(&mut self) {}
    /// Switch direct DRAM retention to drain mode and count unpersisted resident and deferred captures.
    fn begin_pool_drain(&mut self) -> Option<(usize, u64)> {
        None
    }
    /// Local DRAM records that still need pool handover before shutdown drain can finish.
    fn pending_pool_drain(&self) -> usize {
        self.stats().memory_records
    }
    /// Announce what this store's tiers hold, now and as they change, through
    /// `announcer`, and serve them as exports. Nothing is recorded before this.
    fn announce_to(&mut self, _announcer: Announcer) {}
    /// Pin the chain a manager asked for from the DRAM or NVMe tier. The pin
    /// holds the records in place until it is dropped; the store releases them
    /// on its own thread. Refused when this store does not hold the chain.
    fn pin_export(
        &mut self,
        _tier: PoolTier,
        _key: PrefixKey,
        _begin_tokens: u64,
        _want_row: bool,
    ) -> std::result::Result<Box<dyn HostPin>, ExportRefusal> {
        Err(ExportRefusal::NotFound)
    }
    /// Whether the last tier may hand its records on to the pool's manager
    /// instead of dropping them. Set whenever the manager's availability changes.
    fn set_spill(&mut self, _enabled: bool) {}
    /// Update the pool spill destination level and measured restore rate.
    fn set_pool_spill_policy(&mut self, _policy: Option<PoolSpillPolicy>) {}
    /// Whether a local record is eligible to spill to the pool under the active policy.
    fn spill_eligible_pool(&self, _key: PrefixKey) -> bool {
        true
    }
    /// Whether a local record is already acknowledged as persisted in the pool.
    fn persisted_in_pool(&self, _key: PrefixKey) -> bool {
        false
    }
    /// Whether a local record is stored in packed (compressed) representation.
    fn record_is_packed(&self, _key: PrefixKey) -> bool {
        false
    }
    /// Records the last local tier wants to move to the manager, coldest first.
    /// Each stays in place until [`TierStore::retired`] reports its move.
    fn take_retiring(&mut self) -> Vec<Retiring> {
        Vec::new()
    }
    /// Retained DRAM record on the selected path, with pool candidates when preparing its put.
    fn retirement_predecessor(&self, _key: PrefixKey, _candidates: bool) -> Option<Retiring> {
        None
    }
    /// The move of a retiring record ended after offering `offered` to the manager.
    fn retired(
        &mut self,
        _key: PrefixKey,
        _tier: PoolTier,
        _how: Retirement,
        _offered: &[Retiring],
    ) {
    }
}

/// Bytes per second assumed for a tier before its first transfers are measured.
pub const INITIAL_MEMORY_RATE: f64 = 20e9;
pub const INITIAL_STAGED_DISK_RATE: f64 = 3e9;
/// Prefill tokens per second assumed before the worker supplies a measurement.
pub const INITIAL_PREFILL_RATE: f64 = 8000.0;

/// A restore is worthwhile when its transfer (plus any accumulated wait)
/// takes less than half the GPU prefill time it replaces.
pub fn worth_restore(transfer_seconds: f64, prefill_saved_seconds: f64) -> bool {
    transfer_seconds.is_finite()
        && prefill_saved_seconds.is_finite()
        && transfer_seconds < 0.5 * prefill_saved_seconds
}

/// A fetch is worthwhile when the transfer takes less than half the prefill it replaces.
pub fn worth_fetching(hit: &HostHit, prefill_tokens_per_second: f64) -> bool {
    worth_transfer(
        hit.consumed_tokens - hit.resident_tokens,
        hit.estimated_seconds,
        prefill_tokens_per_second,
    )
}

/// The same rule for `gained_tokens` of prefill replaced by a transfer of `estimated_seconds`.
pub fn worth_transfer(
    gained_tokens: u64,
    estimated_seconds: f64,
    prefill_tokens_per_second: f64,
) -> bool {
    if !prefill_tokens_per_second.is_finite() {
        return false;
    }
    worth_restore(
        estimated_seconds,
        gained_tokens as f64 / prefill_tokens_per_second.max(1.0),
    )
}

/// Whether persisting a checkpoint whose standalone restore takes `transfer_seconds`
/// beats half of its saved GPU prefill time (`prefill_saved_ns`).
/// `prefill_saved_ns == 0` disables the gate (unpriced).
pub fn standalone_spill_profitable(transfer_seconds: f64, prefill_saved_ns: u64) -> bool {
    if prefill_saved_ns == 0 {
        return true;
    }
    worth_restore(transfer_seconds, prefill_saved_ns as f64 * 1e-9)
}

/// Whether persisting a shared fork prefix once as a parent saves net write bytes
/// compared with duplicating its `pages` across `child_paths` independent roots.
pub fn fork_dedup_profitable(
    pages: u64,
    child_paths: u32,
    page_record_bytes: u64,
    row_record_bytes: u64,
) -> bool {
    pages > 0
        && child_paths >= 2
        && (u64::from(child_paths) - 1)
            .saturating_mul(pages)
            .saturating_mul(page_record_bytes)
            > row_record_bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fetch_policy_compares_transfer_time_with_half_the_prefill_time() {
        let key = PrefixKey {
            consumed_tokens: 8000,
            digest: [0; 16],
        };
        let hit = HostHit {
            key,
            consumed_tokens: 8000,
            resident_tokens: 0,
            pages: 125,
            bytes: 1 << 30,
            tier: Tier::Dram,
            pooled: false,
            estimated_seconds: 0.4,
            chain: index::Match {
                key,
                consumed_tokens: 8000,
                resident_tokens: 0,
                nodes: Vec::new(),
                skip_pages: 0,
                pages: 125,
            },
        };
        assert!(worth_fetching(&hit, 8000.0));
        assert!(!worth_fetching(&hit, 16000.0));
        let mut slow = hit.clone();
        slow.estimated_seconds = 0.6;
        assert!(!worth_fetching(&slow, 8000.0));
        assert!(!worth_transfer(8000, 0.1, f64::NAN));
        assert!(!worth_transfer(8000, f64::NAN, 8000.0));
        assert!(worth_restore(0.49, 1.0));
        assert!(!worth_restore(0.50, 1.0));
        assert!(!worth_restore(0.1, f64::INFINITY));
        assert!(!worth_restore(f64::NAN, 1.0));
    }

    #[test]
    fn spill_profitability_predicates_and_policy_hysteresis() {
        // `prefill_saved_ns == 0` disables the gate (unpriced).
        assert!(standalone_spill_profitable(10.0, 0));
        assert!(standalone_spill_profitable(f64::NAN, 0));
        // With positive `prefill_saved_ns`, transfer must beat half the saved prefill time.
        assert!(standalone_spill_profitable(0.049, 100_000_000));
        assert!(!standalone_spill_profitable(0.050, 100_000_000));
        assert!(!standalone_spill_profitable(0.080, 100_000_000));
        assert!(!standalone_spill_profitable(f64::NAN, 100_000_000));
        assert!(!standalone_spill_profitable(f64::INFINITY, 100_000_000));

        // Fork dedup requires pages > 0, child_paths >= 2, and strict net write savings.
        assert!(!fork_dedup_profitable(0, 100, 16384, 4096));
        assert!(!fork_dedup_profitable(8, 1, 905_216, 122_014_720));
        // qwen38-tp1 geometry: 8 pages * 905,216 B vs 122,014,720 B row -> breaks even at 18 children.
        assert!(!fork_dedup_profitable(8, 17, 905_216, 122_014_720));
        assert!(fork_dedup_profitable(8, 18, 905_216, 122_014_720));
        // deepseek41 geometry: 8 pages * 135,168 B vs 3,043,840 B row -> breaks even at 4 children.
        assert!(!fork_dedup_profitable(8, 3, 135_168, 3_043_840));
        assert!(fork_dedup_profitable(8, 4, 135_168, 3_043_840));
        // Exact equality does not promote.
        assert!(!fork_dedup_profitable(1, 4, 16_384, 49_152));
        assert!(fork_dedup_profitable(1, 5, 16_384, 49_152));

        // PoolSpillPolicy hysteresis ignores <5% rate jitter and triggers on >=5% or level change.
        let base = PoolSpillPolicy {
            level: crate::levels::Level::RemoteNvme,
            rate_bytes_per_sec: 1_000_000_000.0,
        };
        assert!(!PoolSpillPolicy {
            rate_bytes_per_sec: 1_049_000_000.0,
            ..base
        }
        .materially_differs_from(&base));
        assert!(PoolSpillPolicy {
            rate_bytes_per_sec: 1_050_000_000.0,
            ..base
        }
        .materially_differs_from(&base));
        assert!(PoolSpillPolicy {
            level: crate::levels::Level::HostNvme,
            ..base
        }
        .materially_differs_from(&base));
    }
}
