/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Memory copies spill to disk below the clean-slot floor.
//! A full disk keeps restorable DRAM copies and parent pins until reservation.
//! The disk index also holds uncharged parked metadata; DRAM links are flat.
//! Only committed files make DRAM copies evictable; disk LRU removes both.
//!
//! Restores pin slots and files and use bounded staging for larger chains.
//! Filesystem pressure retries with backoff. Other I/O errors may discard a
//! record after one retry. Storage outlives every transfer.

#[cfg(test)]
use crate::store::TierStore;

use std::{
    collections::{BinaryHeap, HashMap, HashSet, VecDeque},
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use crate::levels::Rate;
use crate::{
    CheckpointId, Error, ExportRefusal, History, PrefixKey, Result,
    pool::{Announcer, HostPin, Tier as PoolTier},
};

use super::{
    HostHit, HostStore, INITIAL_STAGED_DISK_RATE, InboundTicket, JobId, PublishedCheckpoint,
    Retirement, Retiring, StoreEvent, StoreOutcome, StoreReason, StoreStats, Tier,
    copier::CLOSE_TIMEOUT,
    disk_store::{DiskStore, Staged, TransportEvent},
    geometry::invalid,
    index::Match,
    memory::MemoryStore,
    record::Header,
};

/// A published checkpoint from its memory copy-out to the end of its disk write.
struct Outbound {
    /// The disk parent, pinned in the disk index until the record is reserved under it.
    parent: Option<PrefixKey>,
    memory_parent: Option<PrefixKey>,
    bucket: [u8; 16],
    tail_pages: usize,
    /// Estimated GPU prefill time saved by restoring from zero resident tokens, in ns.
    prefill_saved_ns: u64,
    /// The parent's disk write failed while this record's memory copy was in flight.
    parent_failed: bool,
    /// The disk write in progress once the memory copy has landed.
    write: Option<(JobId, Instant)>,
}

enum NodeState {
    /// Pinned in the memory index; its slots supply the upload.
    Resident,
    /// Allocated in the memory index and being filled from its file.
    Reading,
    /// Another fetch is filling its memory copy; this fetch attaches once the copy is complete.
    Waiting,
}

struct FetchNode {
    key: PrefixKey,
    tail_pages: usize,
    bucket: [u8; 16],
    /// The node is the chain's endpoint, whose row the ticket receives.
    row: bool,
    state: NodeState,
}

struct Inbound {
    ticket: InboundTicket,
    chain: Match,
    /// Tokens the restore saves over prefill.
    tokens: u64,
    nodes: Vec<FetchNode>,
    /// Chain nodes pinned in the disk index while their files may be read.
    disk_pinned: Vec<PrefixKey>,
    /// Read jobs whose replies are awaited.
    reads: usize,
    disk_started: Option<Instant>,
    used_disk: bool,
    disk_bytes: u64,
    disk_pages: usize,
    error: Option<Error>,
    /// The upload from memory slots has been handed to the memory store.
    uploading: bool,
}

/// Disk writes started for parked records at once.
const MAX_SPILLS: usize = 8;
/// Bounded GPU compaction lineage (`heir -> evicted`) retained while DRAM-only records exist.
const MAX_COMPACTED_PARENTS: usize = 4096;

enum SpillAttempt {
    Started(PrefixKey),
    ReserveBlocked,
    Skipped,
    SubmitFailed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StartableSpillState {
    startable: usize,
    unreserved_rows: usize,
    spillable_slots: usize,
    writing: usize,
    writing_slots: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SpillStallKey {
    disk_progress: u64,
    parked_len: usize,
    startable: usize,
    unreserved_rows: usize,
    dram_only_len: usize,
    dram_only_unpin_epoch: u64,
    preserve_committed: bool,
    disk_held_spills: bool,
}

/// A complete DRAM copy awaiting its disk write.
struct Parked {
    failures: u8,
    writing: bool,
    reserved: bool,
}

/// The composite's jobs on the staged transport, by the ids it issued.
#[derive(Clone, Copy)]
enum DiskJob {
    Write(PrefixKey),
    Read { fetch: PrefixKey, node: PrefixKey },
}

pub struct CompositeStore {
    /// Declared before `memory` so Drop joins `DiskThread` before unmapping DRAM slabs.
    disk: DiskStore,
    memory: MemoryStore,
    stats: StoreStats,
    outbound: HashMap<PrefixKey, Outbound>,
    inbound: HashMap<PrefixKey, Inbound>,
    jobs: HashMap<JobId, DiskJob>,
    /// Memory copies of records that left the disk index while a job still
    /// pinned them; removed once their pins are released.
    stale: HashSet<PrefixKey>,
    disk_outbound_rate: Rate,
    disk_inbound_rate: Rate,
    pub drain_on_shutdown: Duration,
    /// Records whose memory copy landed, by key.
    parked: HashMap<PrefixKey, Parked>,
    /// Scratch reused across polls.
    memory_events: Vec<StoreEvent>,
    transport_events: Vec<TransportEvent>,
    maintenance_progress: u64,
    /// DRAM parents waiting for readers or a spill to release their rows.
    thinning: HashSet<PrefixKey>,
    /// Keys kept in L1 DRAM only because standalone NVMe restore is unprofitable
    /// and fork deduplication has not yet triggered.
    dram_only: HashSet<PrefixKey>,
    /// Distinct branch descendants duplicating each `dram_only` ancestor's pages.
    dram_only_descendants: HashMap<PrefixKey, HashSet<PrefixKey>>,
    /// GPU compaction lineage (`heir -> evicted`) recorded from `HostStore::evicted`
    /// and `HostStore::compacted` so compacted linear chains do not record a second
    /// fork vote when the heir publishes.
    compacted_parent: HashMap<PrefixKey, PrefixKey>,
    /// FIFO insertion order bounding `compacted_parent`.
    compacted_order: VecDeque<PrefixKey>,
    /// In-flight captures started before a lineage reset (`evictions_lost` or
    /// `compacted_parent` trim) whose fork votes are suppressed upon completion.
    suppressed_fork_votes: HashSet<PrefixKey>,
    /// Recorded when `spill_parked()` hit `ReserveBlocked` with zero started
    /// writes and zero submit errors. Tracks all `reserve_disk_capture()` inputs
    /// (disk progress, parked/startable/unreserved-row counts, `dram_only` count,
    /// `memory.unpin_epoch()` while `dram_only` is non-empty,
    /// `preserve_committed`, and `disk.has_held_spills()`), and is cleared
    /// explicitly on started writes, new parked records, unreserved row
    /// thinning, retried writes returning to idle, and `retry_after` expiry.
    spill_stalled_at: Option<SpillStallKey>,
    /// Per-target stall latch for idle outbound `!covered` row recaptures whose
    /// direct `try_spill` hit `ReserveBlocked` without setting the global latch.
    recapture_spill_stalled: Option<(SpillStallKey, HashSet<PrefixKey>)>,
    /// Monotonic counter incremented whenever `parked` or `outbound` changes.
    parked_outbound_epoch: u64,
    /// Cached `StartableSpillState` keyed by `(parked_outbound_epoch,
    /// disk.reclaim_epoch(), memory.record_epoch())` so repeated
    /// `can_retry_slabs` probes on an unchanged parked set run in O(1).
    cached_startable: std::cell::Cell<Option<(SpillSummaryKey, StartableSpillState)>>,
    #[cfg(test)]
    startable_scan_count: std::cell::Cell<usize>,
    #[cfg(test)]
    before_spill_latch: Option<Box<dyn FnOnce()>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SpillSummaryKey {
    parked_outbound_epoch: u64,
    disk_reclaim_epoch: u64,
    memory_record_epoch: u64,
}

/// The memory store holds the record's whole tail and, when `row`, its row,
/// and no removal is pending for it.
fn resident_copy(
    memory: &MemoryStore,
    stale: &HashSet<PrefixKey>,
    key: &PrefixKey,
    tail_pages: usize,
    row: bool,
) -> bool {
    !stale.contains(key)
        && memory.record(key).is_some_and(|record| {
            record.page_count() == tail_pages && (!row || record.row.is_some())
        })
}

impl CompositeStore {
    /// Compose a flat memory store with a staged disk store. Each tier owns
    /// its transfer queues; disk staging serves records that cannot stay in RAM.
    pub fn new(memory: MemoryStore, mut disk: DiskStore) -> Result<Self> {
        if memory.identity() != disk.identity() {
            return Err(invalid("composite store tiers belong to different models"));
        }
        if memory.layout() != disk.layout() {
            return Err(invalid(
                "composite store tiers describe different record layouts",
            ));
        }
        if !memory.flat() {
            return Err(invalid(
                "the memory store inside a composite must use flat parent links",
            ));
        }
        match disk.transport_mut().staged_mut() {
            None => {
                return Err(invalid(
                    "the composite store requires the staged disk transport",
                ));
            }
            Some(staged)
                if !staged
                    .pool()
                    .is_some_and(|pool| Arc::ptr_eq(&pool.memory, &memory.pool().memory)) =>
            {
                return Err(invalid("composite tiers must share one memory pool"));
            }
            Some(staged) if staged.shares_transfers(memory.transfers()) => {
                return Err(invalid("composite tiers require separate transfer queues"));
            }
            Some(_) => {}
        }
        let memory_stats = memory.stats();
        Ok(Self {
            memory,
            disk,
            stats: StoreStats {
                outbound_rate: memory_stats.outbound_rate,
                inbound_rate: memory_stats.inbound_rate,
                active_inbound_rate: memory_stats.active_inbound_rate,
                ..StoreStats::default()
            },
            outbound: HashMap::new(),
            inbound: HashMap::new(),
            jobs: HashMap::new(),
            stale: HashSet::new(),
            disk_outbound_rate: Rate::new(INITIAL_STAGED_DISK_RATE),
            disk_inbound_rate: Rate::new(INITIAL_STAGED_DISK_RATE),
            drain_on_shutdown: Duration::ZERO,
            parked: HashMap::new(),
            memory_events: Vec::new(),
            transport_events: Vec::new(),
            maintenance_progress: 0,
            thinning: HashSet::new(),
            dram_only: HashSet::new(),
            dram_only_descendants: HashMap::new(),
            compacted_parent: HashMap::new(),
            compacted_order: VecDeque::new(),
            suppressed_fork_votes: HashSet::new(),
            spill_stalled_at: None,
            recapture_spill_stalled: None,
            parked_outbound_epoch: 0,
            cached_startable: std::cell::Cell::new(None),
            #[cfg(test)]
            startable_scan_count: std::cell::Cell::new(0),
            #[cfg(test)]
            before_spill_latch: None,
        })
    }

    pub fn memory(&self) -> &MemoryStore {
        &self.memory
    }

    pub fn disk(&self) -> &DiskStore {
        &self.disk
    }

    fn validate_tail(checkpoint: &PublishedCheckpoint) -> Result<()> {
        if checkpoint.tail_pages > checkpoint.chain_pages.len() {
            return Err(invalid(format!(
                "published checkpoint claims {} tail pages of a {}-page chain",
                checkpoint.tail_pages,
                checkpoint.chain_pages.len()
            )));
        }
        Ok(())
    }

    fn covered_endpoint(&self, checkpoint: &PublishedCheckpoint) -> bool {
        !self.disk.is_failed(&checkpoint.key)
            && self
                .disk
                .covered_endpoint_excluding(checkpoint, Some(&self.dram_only), |n| {
                    n.ready || self.resident(&n.key, n.tail_pages, true)
                })
    }

    #[cfg(test)]
    fn poll_at(&mut self, events: &mut Vec<StoreEvent>, now: Instant) -> Result<()> {
        self.disk.test_now = Some(now);
        self.poll(events)
    }

    /// Records whose copy-out to disk or memory has not completed.
    pub fn outbound_records(&self) -> usize {
        self.outbound.len()
    }

    /// Whether the record's copy-out to disk or memory is still pending.
    pub fn copying_out(&self, key: &PrefixKey) -> bool {
        self.outbound.contains_key(key)
    }

    /// Records whose restore has not completed.
    pub fn inbound_records(&self) -> usize {
        self.inbound.len()
    }

    /// Disk jobs the composite has issued and not seen complete.
    pub fn disk_jobs(&self) -> usize {
        self.jobs.len()
    }

    fn resident(&self, key: &PrefixKey, tail_pages: usize, row: bool) -> bool {
        resident_copy(&self.memory, &self.stale, key, tail_pages, row)
    }

    fn staged(&mut self) -> Result<&mut Staged> {
        self.disk
            .transport_mut()
            .staged_mut()
            .ok_or_else(|| invalid("the composite store requires the staged disk transport"))
    }

    /// Host addresses of a ready memory record's page slots and row pieces.
    fn slot_addresses(&self, key: &PrefixKey) -> Result<(Vec<usize>, Option<Vec<usize>>)> {
        let record = self
            .memory
            .record(key)
            .ok_or_else(|| invalid("the record has no complete memory copy"))?;
        let pool = self.memory.pool();
        Ok((
            record.page_addresses(pool, self.memory.layout(), 0),
            record.row.as_ref().map(|slots| pool.addresses(slots)),
        ))
    }

    pub fn retains_chain(&self, chain: &Match) -> bool {
        let layout = self.memory.layout();
        let mut slots = self.memory.held_slots();
        for (position, key) in chain.nodes.iter().enumerate() {
            let Some(node) = self.disk.index().node(key) else {
                return false;
            };
            let row = position + 1 == chain.nodes.len();
            if let Some(memory) = self.memory.index().node(key) {
                if memory.pinned()
                    && (memory.location.page_count() != node.tail_pages
                        || (row && memory.location.row.is_none())
                        || self.stale.contains(key))
                {
                    return false;
                }
                let resident = !self.stale.contains(key)
                    && memory.ready
                    && memory.location.page_count() == node.tail_pages
                    && (!row || memory.location.row.is_some());
                let need = if resident {
                    // Ready resident records (including compacted packed records) stay in their
                    // existing physical slabs instead of re-allocating uncompressed tail slots.
                    memory.location.slots()
                } else {
                    node.tail_pages
                        + if row {
                            layout.row_slots()
                        } else {
                            memory.location.row.as_ref().map_or(0, Vec::len)
                        }
                };
                slots += need;
                if memory.pinned() || !memory.ready || !memory.location.durable {
                    slots -= memory.location.slots();
                }
            } else {
                slots += node.tail_pages + if row { layout.row_slots() } else { 0 };
            }
        }
        self.memory.fits(slots)
    }

    fn fail_children(&mut self, key: PrefixKey) {
        for waiting in self.outbound.values_mut() {
            if waiting.parent == Some(key) {
                waiting.parent = None;
                waiting.parent_failed = true;
                let _ = self.disk.unpin_record(&key);
                if waiting.memory_parent.take().is_some() {
                    let _ = self.memory.unpin_record(&key);
                }
            }
        }
    }

    fn streamed_event(&mut self, event: TransportEvent, events: &mut Vec<StoreEvent>) {
        let stored_key = match &event {
            TransportEvent::Stored {
                id,
                result: Ok(_),
                ..
            } => self.disk.pending_store_key(*id),
            _ => None,
        };
        if let TransportEvent::Stored {
            id, result: Err(_), ..
        }
        | TransportEvent::StoreInvalidated { id, .. } = &event
        {
            if let Some(key) = self.disk.pending_store_key(*id) {
                self.suppressed_fork_votes.remove(&key);
                self.fail_children(key);
            }
        }
        let before = self.disk.stats();
        self.disk.apply(event, events);
        let after = self.disk.stats();
        self.stats.stored += after.stored - before.stored;
        self.stats.store_failed += after.store_failed - before.store_failed;
        self.stats.fetched += after.fetched - before.fetched;
        self.stats.restores_by_tier[crate::Tier::Nvme as usize] += after.fetched - before.fetched;
        self.stats.fetch_failed += after.fetch_failed - before.fetch_failed;
        self.stats.reused_tokens += after.reused_tokens - before.reused_tokens;
        self.stats.bytes_out += after.bytes_out - before.bytes_out;
        self.stats.bytes_in += after.bytes_in - before.bytes_in;
        let vote_allowed = stored_key.is_some_and(|key| !self.suppressed_fork_votes.remove(&key));
        if after.stored > before.stored {
            self.stats.outbound_rate = after.outbound_rate;
            if vote_allowed
                && let Some(key) = stored_key
                && let Some((parent, ancestors)) = self
                    .disk
                    .index()
                    .node(&key)
                    .map(|node| (node.parent, node.published_ancestors.clone()))
            {
                self.record_dram_only_descendant(key, parent, &ancestors);
            }
        }
        if after.fetched > before.fetched {
            self.stats.inbound_rate = after.inbound_rate;
            self.stats.active_inbound_rate = after.active_inbound_rate;
        }
    }

    /// A hit for `chain` priced at the disk rate for the records read from
    /// their files and the active memory rate for the whole upload.
    fn hit(&self, chain: Match) -> HostHit {
        let layout = self.disk.layout();
        let last = chain.nodes.len().saturating_sub(1);
        let mut disk_bytes = 0u64;
        for (position, key) in chain.nodes.iter().enumerate() {
            let Some(node) = self.disk.index().node(key) else {
                continue;
            };
            let row = position == last;
            if !self.resident(key, node.tail_pages, row) {
                disk_bytes += node.tail_pages as u64 * layout.page_record_bytes
                    + if row { layout.row_record_bytes } else { 0 };
            }
        }
        let bytes = layout.record_bytes(chain.pages as u64);
        let (disk_rate, memory_rate) = self.composite_spill_rates();
        HostHit {
            key: chain.key,
            consumed_tokens: chain.consumed_tokens,
            resident_tokens: chain.resident_tokens,
            pages: chain.pages,
            bytes,
            tier: if disk_bytes == 0 {
                Tier::Dram
            } else {
                Tier::Nvme
            },
            pooled: false,
            estimated_seconds: disk_bytes as f64 / disk_rate + bytes as f64 / memory_rate,
            chain,
        }
    }

    /// Remove a record's memory copy, or schedule the removal when a job still pins it.
    fn remove_copy(&mut self, key: PrefixKey) {
        self.thinning.remove(&key);
        if self.memory.remove_record(&key).is_err() && self.memory.index().contains(&key) {
            self.stale.insert(key);
        }
    }

    /// Remove a batch of records' memory copies in one index pass, scheduling
    /// any still-pinned keys for deferred removal.
    fn remove_copies(&mut self, keys: &[PrefixKey]) {
        if keys.is_empty() {
            return;
        }
        for key in keys {
            self.thinning.remove(key);
        }
        self.stale.extend(self.memory.remove_copies(keys));
    }

    /// Remove uncharged disk-index nodes for DRAM-only records evicted by `self.memory`.
    fn reap_evicted_dram_only(&mut self) {
        let evicted: Vec<PrefixKey> = self
            .memory
            .take_evicted()
            .into_iter()
            .filter(|key| self.dram_only.contains(key))
            .collect();
        if !evicted.is_empty() {
            let removed = self
                .disk
                .remove_uncharged_batch(&evicted)
                .unwrap_or_default();
            for key in removed {
                self.dram_only.remove(&key);
                self.dram_only_descendants.remove(&key);
                self.thinning.remove(&key);
            }
        }
        if self.dram_only.is_empty() && self.outbound.is_empty() {
            self.compacted_parent.clear();
            self.compacted_order.clear();
        }
    }

    /// Evict all unpinned `dram_only` shadows blocking the oldest reclaimable
    /// durable disk ancestor so disk pressure can reclaim that NVMe record in one pass.
    fn evict_blocking_dram_only_for_disk(&mut self, protected: Option<PrefixKey>) -> bool {
        let keys = self.disk.reclaimable_uncharged_subtree(protected, |k| {
            self.dram_only.contains(k)
                && self
                    .memory
                    .index()
                    .node(k)
                    .is_none_or(|node| !node.pinned())
        });
        if keys.is_empty() {
            return false;
        }
        let removed_keys = self.disk.remove_uncharged_batch(&keys).unwrap_or_default();
        for key in &removed_keys {
            self.dram_only.remove(key);
            self.dram_only_descendants.remove(key);
        }
        self.remove_copies(&removed_keys);
        !removed_keys.is_empty()
    }

    /// Reserve disk space for a capture, dropping blocking `dram_only` shadows under
    /// durable NVMe roots if disk pressure cannot otherwise reclaim room.
    #[allow(clippy::too_many_arguments)]
    fn reserve_disk_capture(
        &mut self,
        key: PrefixKey,
        parent: Option<PrefixKey>,
        bucket: [u8; 16],
        tail_pages: usize,
        row: bool,
        role: crate::CaptureRole,
    ) -> Result<Option<(Header, PathBuf, PathBuf)>> {
        loop {
            let reserved = self
                .disk
                .reserve_capture(key, parent, bucket, tail_pages, row, true, role)?;
            self.drop_evicted_copies();
            if reserved.is_some() {
                return Ok(reserved);
            }
            if self.disk.preserves_all_committed()
                || (self.disk.drain_eviction.is_some() && self.disk.pending_bytes() > 0)
                || self.disk.has_pending_reclaim(key)
                || self.disk.has_held_spills()
                || self
                    .disk
                    .layout()
                    .record_bytes_for(tail_pages as u64, row)
                    > self.disk.limit()
                || self.disk.is_failed(&key)
                || self
                    .disk
                    .index()
                    .node(&key)
                    .is_some_and(|n| n.location.bytes != 0)
                || !self.evict_blocking_dram_only_for_disk(parent)
            {
                return Ok(None);
            }
        }
    }

    fn store_excluding_reclaiming_dram_only(
        &mut self,
        checkpoint: &PublishedCheckpoint,
        protected: Option<PrefixKey>,
    ) -> Result<StoreOutcome> {
        let layout = self.memory.layout();
        let total_pages = (checkpoint.key.consumed_tokens / layout.page_tokens) as usize;
        let row = self
            .disk
            .needs_row_excluding(checkpoint, Some(&self.dram_only));
        let chain_slots = layout.record_slots(total_pages, row);
        let composite_rates = self
            .memory
            .fits(chain_slots)
            .then(|| self.composite_spill_rates());
        loop {
            let outcome = self.disk.store_excluding(
                checkpoint,
                Some(&self.dram_only),
                composite_rates,
            )?;
            self.drop_evicted_copies();
            if outcome != StoreOutcome::Retry(StoreReason::Budget)
                || self.disk.preserve_committed
                || self.disk.has_held_spills()
                || self.disk.retry_after.is_some()
                || !self.evict_blocking_dram_only_for_disk(protected)
            {
                return Ok(outcome);
            }
        }
    }

    /// Standalone NVMe restore bytes for `key`.
    /// Matches [`CompositeStore::hit`] cold-restore pricing: both disk read and
    /// GPU upload charge uncompressed logical bytes (`layout.record_bytes_for`).
    fn standalone_nvme_bytes(&self, key: &PrefixKey, row: bool) -> u64 {
        let layout = self.disk.layout();
        let total_pages = key.consumed_tokens / layout.page_tokens;
        layout.record_bytes_for(total_pages, row)
    }

    /// Write-side composite spill rates `(disk_inbound_rate, active_dram_inbound_rate)`,
    /// each clamped to at least 1 B/s.
    fn composite_spill_rates(&self) -> (f64, f64) {
        (
            self.disk_inbound_rate.get().max(1.0),
            self.memory.active_inbound_rate().max(1.0),
        )
    }

    /// Whether `key` is eligible to park and spill to local NVMe.
    fn spill_eligible_nvme(
        &self,
        key: &PrefixKey,
        parent: Option<PrefixKey>,
        row: bool,
        prefill_saved_ns: u64,
    ) -> (bool, u64) {
        let raw_bytes = self.standalone_nvme_bytes(key, row);
        let (disk_rate, dram_rate) = self.composite_spill_rates();
        let transfer_seconds = raw_bytes as f64 / disk_rate + raw_bytes as f64 / dram_rate;
        if crate::store::standalone_spill_profitable(transfer_seconds, prefill_saved_ns) {
            return (true, raw_bytes);
        }
        let parent_tokens = parent.map_or(0, |p| p.consumed_tokens);
        let page_tokens = self.disk.layout().page_tokens;
        let marginal_pages =
            (key.consumed_tokens / page_tokens).saturating_sub(parent_tokens / page_tokens);
        let child_paths = self
            .dram_only_descendants
            .get(key)
            .map_or(0, |descendants| descendants.len() as u32);
        let fork = crate::store::fork_dedup_profitable(
            marginal_pages,
            child_paths,
            self.disk.layout().page_record_bytes,
            self.disk.layout().row_record_bytes,
        );
        (fork, raw_bytes)
    }

    /// Promote a resident DRAM-only fork prefix into `parked` / `outbound` once
    /// page-deduplication across distinct child branches saves net NVMe write bytes.
    fn promote_dram_only(&mut self, key: PrefixKey) {
        if !self.dram_only.contains(&key) {
            return;
        }
        let Some((parent, bucket, tail_pages, row, prefill_saved_ns)) = self
            .disk
            .index()
            .node(&key)
            .map(|n| (n.parent, n.bucket, n.tail_pages, n.row, n.prefill_saved_ns))
        else {
            self.dram_only.remove(&key);
            self.dram_only_descendants.remove(&key);
            return;
        };
        if !self.resident(&key, tail_pages, row) {
            return;
        }
        self.dram_only.remove(&key);
        self.dram_only_descendants.remove(&key);
        self.memory.mark_volatile(&key);
        let pinned_parent = parent.filter(|p| self.disk.index_mut().pin(p).is_ok());
        let memory_parent = pinned_parent.filter(|p| self.memory.pin_record(p).is_ok());
        self.parked.insert(
            key,
            Parked {
                failures: 0,
                writing: false,
                reserved: false,
            },
        );
        self.clear_spill_stalls();
        self.parked_outbound_epoch = self.parked_outbound_epoch.wrapping_add(1);
        self.suppressed_fork_votes.remove(&key);
        self.outbound.insert(
            key,
            Outbound {
                parent: pinned_parent,
                memory_parent,
                bucket,
                tail_pages,
                prefill_saved_ns,
                parent_failed: false,
                write: None,
            },
        );
    }

    fn invalidate_fork_votes(&mut self) {
        self.dram_only_descendants.clear();
        for &key in self.outbound.keys() {
            if !self.parked.contains_key(&key) {
                self.suppressed_fork_votes.insert(key);
            }
        }
        for key in self.disk.outbound_keys() {
            if !self.dram_only.contains(&key) && !self.parked.contains_key(&key) {
                self.suppressed_fork_votes.insert(key);
            }
        }
    }

    fn trim_compacted_parents(&mut self) {
        let mut trimmed = false;
        while self.compacted_order.len() > MAX_COMPACTED_PARENTS {
            if let Some(oldest) = self.compacted_order.pop_front() {
                self.compacted_parent.remove(&oldest);
                trimmed = true;
            }
        }
        if trimmed {
            self.invalidate_fork_votes();
        }
    }

    fn compacted_lineage_root(&self, mut curr: PrefixKey, above: PrefixKey) -> PrefixKey {
        while let Some(&anc) = self.compacted_parent.get(&curr) {
            if anc.consumed_tokens <= above.consumed_tokens
                || anc.consumed_tokens >= curr.consumed_tokens
            {
                break;
            }
            curr = anc;
        }
        curr
    }

    fn canonicalize_voters(
        &self,
        ancestor: PrefixKey,
        voters: &HashSet<PrefixKey>,
    ) -> HashSet<PrefixKey> {
        voters
            .iter()
            .map(|&voter| {
                self.branch_representative(voter, ancestor, None)
                    .unwrap_or_else(|| self.compacted_lineage_root(voter, ancestor))
            })
            .collect()
    }

    fn recanonicalize_dram_only_descendants(&mut self) {
        if self.dram_only_descendants.is_empty() {
            return;
        }
        let updated: Vec<(PrefixKey, HashSet<PrefixKey>)> = self
            .dram_only_descendants
            .iter()
            .map(|(&ancestor, voters)| (ancestor, self.canonicalize_voters(ancestor, voters)))
            .collect();
        for (ancestor, voters) in updated {
            self.dram_only_descendants.insert(ancestor, voters);
        }
    }

    fn record_compacted_parent(&mut self, heir: PrefixKey, evicted: PrefixKey) {
        if evicted.consumed_tokens >= heir.consumed_tokens {
            return;
        }
        if self.dram_only.is_empty() && self.outbound.is_empty() {
            self.compacted_parent.clear();
            self.compacted_order.clear();
            return;
        }
        let mut target = heir;
        while let Some(&existing) = self.compacted_parent.get(&target) {
            if existing == evicted {
                return;
            }
            if existing.consumed_tokens > evicted.consumed_tokens {
                target = existing;
            } else {
                self.compacted_parent.insert(target, evicted);
                if self.compacted_parent.insert(evicted, existing).is_none() {
                    self.compacted_order.push_back(evicted);
                }
                self.trim_compacted_parents();
                self.recanonicalize_dram_only_descendants();
                return;
            }
        }
        if self.compacted_parent.insert(target, evicted).is_none() {
            self.compacted_order.push_back(target);
            self.trim_compacted_parents();
        }
        self.recanonicalize_dram_only_descendants();
    }

    /// Resolve `child` to its earliest known ancestor strictly above `above` across
    /// GPU compaction lineage, disk index, and memory index. Returns `None` when
    /// resolution stalls at a missing intermediate record that is absent from host
    /// indexes and compaction lineage or does not connect back to `above`, preventing
    /// an unindexed gap or GPU compaction from turning one linear history into two
    /// distinct fork votes.
    fn branch_representative(
        &self,
        child: PrefixKey,
        above: PrefixKey,
        current: Option<PrefixKey>,
    ) -> Option<PrefixKey> {
        let mut curr = child;
        let mut stepped = false;
        loop {
            let compacted = self.compacted_parent.get(&curr).copied();
            let disk_node = self.disk.index().node(&curr);
            let mem_node = self.memory.index().node(&curr);
            if current == Some(curr) && !stepped && compacted.is_none() {
                return Some(curr);
            }
            if disk_node.is_none() && mem_node.is_none() && compacted.is_none() {
                return None;
            }
            let mut next: Option<PrefixKey> = None;
            let mut reaches_above = false;
            let disk_ancs = disk_node
                .into_iter()
                .flat_map(|node| node.published_ancestors.iter().chain(&node.parent));
            let mem_ancs = mem_node
                .into_iter()
                .flat_map(|node| node.published_ancestors.iter().chain(&node.parent));
            for anc in disk_ancs.chain(mem_ancs).copied().chain(compacted) {
                if anc == above {
                    reaches_above = true;
                } else if anc.consumed_tokens > above.consumed_tokens
                    && anc.consumed_tokens < curr.consumed_tokens
                    && next.is_none_or(|best| anc.consumed_tokens < best.consumed_tokens)
                {
                    next = Some(anc);
                }
            }
            match next {
                Some(anc) => {
                    curr = anc;
                    stepped = true;
                }
                None => return reaches_above.then_some(curr),
            }
        }
    }

    fn backfill_prefill_saved_ns(&mut self, key: &PrefixKey, prefill_saved_ns: u64) {
        if prefill_saved_ns == 0 {
            return;
        }
        if self.disk.index().contains(key) && self.disk.index().prefill_saved_ns(key) == 0 {
            self.disk
                .index_mut()
                .set_prefill_saved_ns(key, prefill_saved_ns);
        }
        if let Some(outbound) = self.outbound.get_mut(key)
            && outbound.prefill_saved_ns == 0
        {
            outbound.prefill_saved_ns = prefill_saved_ns;
        }
        self.memory.backfill_prefill_saved_ns(key, prefill_saved_ns);
    }

    /// Consumed tokens of the nearest durable (non-`dram_only`) disk ancestor of `key`,
    /// or `0` if none is indexed.
    fn durable_disk_ancestor_tokens(&self, key: PrefixKey) -> u64 {
        let mut best = 0u64;
        let mut cursor = Some(key);
        while let Some(curr) = cursor {
            let Some(node) = self.disk.index().node(&curr) else {
                break;
            };
            for &anc in node.published_ancestors.iter().chain(&node.parent) {
                if anc.consumed_tokens < key.consumed_tokens
                    && anc.consumed_tokens > best
                    && !self.dram_only.contains(&anc)
                    && self.disk.index().contains(&anc)
                    && !self.disk.is_failed(&anc)
                {
                    best = anc.consumed_tokens;
                }
            }
            cursor = node.parent;
        }
        best
    }

    /// Track a newly stored branch that duplicates a `dram_only` ancestor's pages
    /// by recording its direct branch child under each skipped `dram_only` ancestor,
    /// and promote the ancestor once fork deduplication becomes profitable.
    fn record_dram_only_descendant(
        &mut self,
        descendant: PrefixKey,
        parent: Option<PrefixKey>,
        offered: &[PrefixKey],
    ) {
        let parent_tokens = parent.map_or(0, |p| p.consumed_tokens);
        let layout = self.disk.layout();
        let page_tokens = layout.page_tokens;
        let page_bytes = layout.page_record_bytes;
        let row_bytes = layout.row_record_bytes;
        let mut to_promote = Vec::new();
        let mut direct_child = descendant;
        let mut below = descendant.consumed_tokens;
        for &ancestor in offered {
            if ancestor.consumed_tokens <= parent_tokens {
                break;
            }
            if ancestor.consumed_tokens >= below {
                continue;
            }
            if self.dram_only.contains(&ancestor) {
                let durable_parent_tokens = self.durable_disk_ancestor_tokens(ancestor);
                let marginal_pages = (ancestor.consumed_tokens / page_tokens)
                    .saturating_sub(durable_parent_tokens / page_tokens);
                if marginal_pages > 0
                    && let Some(rep) =
                        self.branch_representative(direct_child, ancestor, Some(descendant))
                {
                    let mut voters = self
                        .dram_only_descendants
                        .get(&ancestor)
                        .map(|existing| self.canonicalize_voters(ancestor, existing))
                        .unwrap_or_default();
                    voters.insert(rep);
                    let child_paths = voters.len() as u32;
                    self.dram_only_descendants.insert(ancestor, voters);
                    if crate::store::fork_dedup_profitable(
                        marginal_pages,
                        child_paths,
                        page_bytes,
                        row_bytes,
                    ) {
                        to_promote.push(ancestor);
                    }
                }
            }
            direct_child = ancestor;
            below = ancestor.consumed_tokens;
        }
        for ancestor in to_promote {
            self.promote_dram_only(ancestor);
        }
    }

    /// Records unlinked from disk lose their memory copies.
    fn drop_evicted_copies(&mut self) {
        let evicted = self.disk.take_evicted();
        self.remove_copies(&evicted);
    }

    fn retry_stale(&mut self) {
        if self.stale.is_empty() {
            return;
        }
        let keys: Vec<PrefixKey> = self.stale.drain().collect();
        self.stale.extend(self.memory.remove_copies(&keys));
    }

    fn release_parent(&mut self, outbound: &mut Outbound) {
        if let Some(parent) = outbound.parent.take() {
            let _ = self.disk.unpin_record(&parent);
        }
        if let Some(parent) = outbound.memory_parent.take() {
            let _ = self.memory.unpin_record(&parent);
        }
    }

    /// The memory copy of a published checkpoint has landed or failed.
    fn memory_stored(
        &mut self,
        checkpoint: CheckpointId,
        key: PrefixKey,
        result: Result<u64>,
        events: &mut Vec<StoreEvent>,
    ) {
        let Some(mut outbound) = self.outbound.remove(&key) else {
            return;
        };
        self.parked_outbound_epoch = self.parked_outbound_epoch.wrapping_add(1);
        let vote_allowed = !self.suppressed_fork_votes.remove(&key);
        let parent = outbound.parent;
        let bytes = match result {
            Ok(bytes) => bytes,
            Err(error) => {
                self.release_parent(&mut outbound);
                // The memory store removed its record.
                self.stats.store_failed += 1;
                events.push(StoreEvent::Stored {
                    checkpoint,
                    key,
                    result: Err(error),
                });
                return;
            }
        };
        self.stats.bytes_out += bytes;
        self.stats.outbound_rate = self.memory.stats().outbound_rate;
        if outbound.parent_failed {
            self.stats.dropped[2] += 1;
            self.remove_copy(key);
            self.stats.store_failed += 1;
            events.push(StoreEvent::Stored {
                checkpoint,
                key,
                result: Err(invalid(
                    "the record's parent did not reach disk, and its tail pages alone cannot be restored",
                )),
            });
            return;
        }
        let record = &self.memory.index().node(&key).unwrap().location;
        let role = record.capture_role;
        let row = record.row.is_some();
        let packed_write_bytes = record.packed.as_ref().map(|packed| packed.stored_bytes(row));
        let kept = self
            .memory
            .index()
            .node(&key)
            .map(|node| node.published_ancestors.clone())
            .unwrap_or_default();
        let (eligible, _) =
            self.spill_eligible_nvme(&key, parent, row, outbound.prefill_saved_ns);
        if !eligible {
            let indexed = match self.disk.reserve_capture(
                key,
                parent,
                outbound.bucket,
                outbound.tail_pages,
                row,
                false,
                role,
            ) {
                Ok(Some(_)) => Ok(()),
                Ok(None) => Err(invalid(
                    "host record cannot be indexed while reclamation or another write is pending",
                )),
                Err(error) => Err(error),
            };
            if let Err(error) = indexed {
                self.release_parent(&mut outbound);
                self.remove_copy(key);
                self.stats.store_failed += 1;
                events.push(StoreEvent::Stored {
                    checkpoint,
                    key,
                    result: Err(error),
                });
                return;
            }
            if let Some(node) = self.disk.index_mut().node_mut(&key) {
                node.published_ancestors = kept.clone();
                node.prefill_saved_ns = outbound.prefill_saved_ns;
            }
            self.release_parent(&mut outbound);
            self.dram_only.insert(key);
            let _ = self.memory.mark_durable(&key);
            if vote_allowed {
                self.record_dram_only_descendant(key, parent, &kept);
            }
            let skipped_write_bytes = packed_write_bytes.unwrap_or_else(|| {
                self.disk
                    .layout()
                    .record_bytes_for(outbound.tail_pages as u64, row)
            });
            self.stats.spill_skipped_unprofitable[0] += 1;
            self.stats.spill_skipped_unprofitable_bytes[0] += skipped_write_bytes;
            events.push(StoreEvent::Stored {
                checkpoint,
                key,
                result: Ok(bytes),
            });
            return;
        }
        let reserved = self.reserve_disk_capture(
            key,
            parent,
            outbound.bucket,
            outbound.tail_pages,
            row,
            role,
        );
        let reserved_file = matches!(&reserved, Ok(Some(_)));
        let reserved = match reserved {
            Ok(None) => match self.disk.reserve_capture(
                key,
                parent,
                outbound.bucket,
                outbound.tail_pages,
                row,
                false,
                role,
            ) {
                Ok(Some(_)) => Ok(()),
                Ok(None) => Err(invalid(
                    "host record cannot be indexed while reclamation or another write is pending",
                )),
                Err(error) => Err(error),
            },
            Ok(Some(_)) => Ok(()),
            Err(error) => Err(error),
        };
        if let Err(error) = reserved {
            self.release_parent(&mut outbound);
            self.remove_copy(key);
            self.stats.store_failed += 1;
            events.push(StoreEvent::Stored {
                checkpoint,
                key,
                result: Err(error),
            });
            return;
        }
        self.stats.held[0] += u64::from(!reserved_file);
        if let Some(node) = self.disk.index_mut().node_mut(&key) {
            node.published_ancestors = kept.clone();
            node.prefill_saved_ns = outbound.prefill_saved_ns;
        }
        if vote_allowed {
            self.record_dram_only_descendant(key, parent, &kept);
        }
        if let Some(parent) = parent
            && self
                .memory
                .index()
                .node(&parent)
                .is_some_and(|node| node.row)
        {
            self.thinning.insert(parent);
        }
        self.thin_rows();
        if reserved_file {
            self.release_parent(&mut outbound);
        } else {
            outbound.memory_parent = parent.filter(|p| self.memory.pin_record(p).is_ok());
        }
        self.parked.insert(
            key,
            Parked {
                failures: 0,
                writing: false,
                reserved: reserved_file,
            },
        );
        self.clear_spill_stalls();
        self.parked_outbound_epoch = self.parked_outbound_epoch.wrapping_add(1);
        self.outbound.insert(key, outbound);
        events.push(StoreEvent::Stored {
            checkpoint,
            key,
            result: Ok(bytes),
        });
    }

    /// Write the memory record's slots through to its reserved file.
    fn start_write(
        &mut self,
        key: PrefixKey,
        mut header: Header,
        temporary: PathBuf,
        path: PathBuf,
    ) -> Result<JobId> {
        let record = self
            .memory
            .record(&key)
            .ok_or_else(|| invalid("the record has no complete memory copy"))?;
        if let Some(packed) = record.packed.clone() {
            let pool = self.memory.pool();
            let slab_bytes = pool.page_bytes();
            let page_addrs = pool.addresses(&record.pages);
            let row_addrs = record.row.as_ref().map(|slots| pool.addresses(slots));
            let has_row = row_addrs.is_some() && packed.row.is_some();
            let mut units = Vec::with_capacity(
                packed.pages.len() + packed.row.as_ref().map_or(0, Vec::len),
            );
            let mut spans = Vec::with_capacity(units.capacity());
            for (unit, offset) in &packed.pages {
                units.push(unit.clone());
                spans.extend(crate::memory::slab_spans(
                    &page_addrs,
                    slab_bytes,
                    *offset,
                    unit.stored_length as usize,
                ));
            }
            if let (Some(row_addrs), Some(row_units)) = (&row_addrs, &packed.row) {
                for (unit, offset) in row_units {
                    units.push(unit.clone());
                    spans.extend(crate::memory::slab_spans(
                        row_addrs,
                        slab_bytes,
                        *offset,
                        unit.stored_length as usize,
                    ));
                }
            }
            let id = self.disk.next_job();
            self.staged()?
                .write_packed(id, header, temporary, path, units, spans, has_row)?;
            self.jobs.insert(id, DiskJob::Write(key));
            return Ok(id);
        }
        let (pages, row) = self.slot_addresses(&key)?;
        header.set_replication(self.memory.record(&key).unwrap().replication)?;
        let sums = self.memory.announced_sums(&key).map(|s| (*s).clone());
        let id = self.disk.next_job();
        self.staged()?
            .write_from(id, header, temporary, path, pages, row, sums)?;
        self.jobs.insert(id, DiskJob::Write(key));
        Ok(id)
    }

    fn thin_rows(&mut self) {
        self.thin_rows_for(self.memory.layout().row_slots().saturating_mul(2));
    }

    fn thin_rows_for(&mut self, headroom: usize) {
        if self.memory.free_retention_slots() > headroom {
            return;
        }
        let mut queued = self.disk.index().thinning_order(&mut self.thinning);
        for key in queued.by_ref() {
            if self.disk.index()[&key].location.header.capture_role()
                != crate::CaptureRole::Endpoint
                || !self.disk.index().row_redundant(&key, false)
            {
                continue;
            }
            if !self.disk.index().has_row_below(&key, |n| {
                n.row && (n.ready || self.resident(&n.key, n.tail_pages, true))
            }) {
                self.thinning.insert(key);
                continue;
            }
            if self.parked.get(&key).is_some_and(|p| p.writing) || !self.memory.drop_row(&key) {
                self.thinning.insert(key);
            } else if self.parked.get(&key).is_some_and(|p| !p.reserved) {
                // Dropping an unreserved parked record's row shrinks its disk reservation size.
                self.clear_spill_stalls();
            }
            if self.memory.free_retention_slots() > headroom {
                break;
            }
        }
        self.thinning.extend(queued);
    }

    /// Slots removed from `memory.shortfall()` if `thin_rows_for` drops `key`'s
    /// row now. Clean durable rows are already counted in
    /// `reclaimable_clean_slots()`, so dropping them moves slots from clean to
    /// free without changing `shortfall`.
    fn thinnable_non_durable_row_slots(&self, key: &PrefixKey) -> usize {
        if self.parked.get(key).is_some_and(|p| p.writing) {
            return 0;
        }
        let Some(memory) = self.memory.index().node(key) else {
            return 0;
        };
        if !memory.ready || !memory.row || memory.pinned() || memory.location.durable {
            return 0;
        }
        let Some(disk) = self.disk.index().node(key) else {
            return 0;
        };
        if disk.location.header.capture_role() != crate::CaptureRole::Endpoint
            || !self.disk.index().row_redundant(key, false)
            || !self.disk.index().has_row_below(key, |n| {
                n.row && (n.ready || self.resident(&n.key, n.tail_pages, true))
            })
        {
            return 0;
        }
        memory.location.row.as_ref().map_or(0, Vec::len)
    }

    /// The disk write of a record whose memory copy is resident has finished.
    /// Returns whether waiters should reconsider: `false` only when the job id
    /// does not match an active write or filesystem pressure (`ENOSPC`)
    /// deferred the write without freeing or committing any record.
    fn disk_stored(&mut self, id: JobId, result: Result<u64>, header: Option<Box<Header>>) -> bool {
        let shard_packed = self.disk.take_shard_packed(id);
        let Some(DiskJob::Write(key)) = self.jobs.get(&id).copied() else {
            return false;
        };
        self.jobs.remove(&id);
        let Some(outbound) = self.outbound.remove(&key) else {
            self.parked.remove(&key);
            self.parked_outbound_epoch = self.parked_outbound_epoch.wrapping_add(1);
            self.suppressed_fork_votes.remove(&key);
            return true;
        };
        self.parked_outbound_epoch = self.parked_outbound_epoch.wrapping_add(1);
        let pressure = result.as_ref().err().is_some_and(Error::no_space);
        if pressure {
            self.stats.held[0] += 1;
            self.disk.back_off_writes();
        }
        let retry = pressure
            || result.is_err()
                && self.parked.get_mut(&key).is_some_and(|parked| {
                    crate::store::retry_once(&mut parked.failures) == crate::Retirement::Failed
                });
        if retry {
            self.parked
                .get_mut(&key)
                .expect("retrying parked write")
                .writing = false;
            self.parked_outbound_epoch = self.parked_outbound_epoch.wrapping_add(1);
            self.clear_spill_stalls();
            self.outbound.insert(
                key,
                Outbound {
                    write: None,
                    ..outbound
                },
            );
            return !pressure;
        }
        self.parked.remove(&key);
        self.parked_outbound_epoch = self.parked_outbound_epoch.wrapping_add(1);
        self.suppressed_fork_votes.remove(&key);
        match result {
            Ok(bytes) => {
                if let Some((_, started)) = outbound.write {
                    self.disk_outbound_rate.observe(bytes, started.elapsed());
                }
                match self.disk.commit_record_with_packed(
                    key,
                    Ok(bytes),
                    header.map(|h| *h),
                    shard_packed,
                ) {
                    Ok(()) => {
                        let _ = self.memory.mark_durable(&key);
                        self.stats.stored += 1;
                    }
                    Err(_) => {
                        self.drop_parked_children(key);
                        self.remove_copy(key);
                        self.stats.store_failed += 1;
                    }
                }
            }
            Err(error) => {
                // Children whose memory copies are still in flight hold only
                // their tail pages, so they cannot be written without this
                // record; their pins are released so it can leave the index.
                self.stats.dropped[2] += 1;
                self.drop_parked_children(key);
                self.fail_children(key);
                let _ = self.disk.commit_record(key, Err(error), None);
                self.remove_copy(key);
                self.stats.store_failed += 1;
            }
        }
        true
    }

    /// Drop the parked records under `key`, whose file will never exist: a
    /// record must not be written under a parent that is not on disk.
    fn drop_parked_children(&mut self, key: PrefixKey) {
        let index = self.disk.index();
        let dram_children: Vec<_> = self
            .dram_only
            .iter()
            .filter(|child| index.node(child).and_then(|node| node.parent) == Some(key))
            .copied()
            .collect();
        for child in dram_children {
            self.dram_only.remove(&child);
            self.dram_only_descendants.remove(&child);
            let _ = self.disk.remove_uncharged(&child);
            self.remove_copy(child);
        }
        let index = self.disk.index();
        let children: Vec<_> = self
            .parked
            .keys()
            .filter(|child| index.node(child).and_then(|node| node.parent) == Some(key))
            .copied()
            .collect();
        for child in children {
            // A child is written only after its parent commits, so none is writing.
            debug_assert!(!self.parked[&child].writing);
            self.drop_parked_children(child);
            self.parked.remove(&child);
            self.parked_outbound_epoch = self.parked_outbound_epoch.wrapping_add(1);
            self.suppressed_fork_votes.remove(&child);
            if let Some(mut outbound) = self.outbound.remove(&child) {
                self.release_parent(&mut outbound);
            }
            let _ = self.disk.commit_record(
                child,
                Err(invalid("the record's parent did not reach disk")),
                None,
            );
            self.remove_copy(child);
            self.stats.dropped[2] += 1;
            self.stats.store_failed += 1;
        }
    }

    /// Number of parked disk writes in flight and the DRAM slots they cover.
    fn writing_spills(&self) -> (usize, usize) {
        let state = self.startable_spill_state();
        (state.writing, state.writing_slots)
    }

    /// Whether parked and writing records hold at least `need` DRAM slots.
    fn has_spillable_slots(&self, need: usize) -> bool {
        debug_assert!(need > 0);
        self.startable_spill_state().spillable_slots >= need
    }

    /// Memory slots the parked and writing records give back once their files
    /// commit.
    #[cfg(test)]
    fn spillable_slots(&self) -> usize {
        self.parked
            .keys()
            .filter_map(|key| self.memory.record(key))
            .map(|record| record.slots())
            .sum()
    }

    /// The root-most ancestor in the record's unbroken run of uncommitted parents.
    fn unwritten_ancestor(&self, key: &PrefixKey) -> Option<PrefixKey> {
        let index = self.disk.index();
        let mut found = None;
        let mut next = index.node(key).and_then(|node| node.parent);
        while let Some(parent) = next.filter(|parent| self.outbound.contains_key(parent)) {
            found = Some(parent);
            next = index.node(&parent).and_then(|node| node.parent);
        }
        found
    }

    /// Start the file write of a parked record. A record is written only after
    /// its ancestors are on disk, so it never becomes ready under an unwritten
    /// parent: the root-most unwritten ancestor goes first and the record waits.
    /// Returns the key whose write started, which may be that ancestor.
    fn spill(&mut self, key: PrefixKey) -> Option<PrefixKey> {
        match self.try_spill(key) {
            SpillAttempt::Started(started) => Some(started),
            SpillAttempt::ReserveBlocked | SpillAttempt::Skipped | SpillAttempt::SubmitFailed => {
                None
            }
        }
    }

    fn try_spill(&mut self, key: PrefixKey) -> SpillAttempt {
        self.thin_rows();
        if let Some(ancestor) = self.unwritten_ancestor(&key) {
            let idle = self
                .parked
                .get(&ancestor)
                .is_some_and(|parked| !parked.writing);
            return if idle {
                self.try_spill(ancestor)
            } else {
                SpillAttempt::Skipped
            };
        }
        if self.disk.retry_after.is_some() || self.disk.has_pending_reclaim(key) {
            return SpillAttempt::Skipped;
        }
        let Some(parked) = self.parked.get(&key) else {
            return SpillAttempt::Skipped;
        };
        if parked.writing {
            return SpillAttempt::Skipped;
        }
        if !parked.reserved {
            let (parent, bucket, tail_pages) = {
                let outbound = &self.outbound[&key];
                (outbound.parent, outbound.bucket, outbound.tail_pages)
            };
            let Some((row, role)) = self
                .memory
                .record(&key)
                .map(|record| (record.row.is_some(), record.capture_role))
            else {
                return SpillAttempt::Skipped;
            };
            match self.reserve_disk_capture(key, parent, bucket, tail_pages, row, role) {
                Ok(Some(_)) => {}
                Ok(None) => return SpillAttempt::ReserveBlocked,
                Err(_) => return SpillAttempt::SubmitFailed,
            }
            self.parked.get_mut(&key).unwrap().reserved = true;
            self.parked_outbound_epoch = self.parked_outbound_epoch.wrapping_add(1);
            if let Some(mut outbound) = self.outbound.remove(&key) {
                self.release_parent(&mut outbound);
                self.outbound.insert(key, outbound);
            }
        }
        let record = self.disk.record(&key).expect("parked chain metadata");
        let header = record.header.clone();
        let path = record.path.clone();
        let temporary = self
            .disk
            .directory()
            .join(super::record::temporary_name(&key));
        match self.start_write(key, header, temporary, path) {
            Ok(job) => {
                if let Some(outbound) = self.outbound.get_mut(&key) {
                    outbound.write = Some((job, Instant::now()));
                }
                if let Some(parked) = self.parked.get_mut(&key) {
                    parked.writing = true;
                }
                self.parked_outbound_epoch = self.parked_outbound_epoch.wrapping_add(1);
                self.clear_spill_stalls();
                SpillAttempt::Started(key)
            }
            Err(_) => {
                self.stats.held[0] += 1;
                SpillAttempt::SubmitFailed
            }
        }
    }

    fn spill_for_drain(&mut self, key: PrefixKey, cutoff_accessed: u64) -> Option<PrefixKey> {
        if let Some(drain) = self.disk.drain_eviction.as_mut() {
            drain.cutoff_accessed = cutoff_accessed;
        }
        let started = self.spill(key);
        if let Some(drain) = self.disk.drain_eviction.as_mut() {
            drain.cutoff_accessed = 0;
            if let Some(written) = started {
                drain.protected.insert(written);
            }
        }
        started
    }

    fn waiting_spills(&self) -> Vec<PrefixKey> {
        let mut waiting: Vec<(u64, PrefixKey)> = self
            .parked
            .iter()
            .filter_map(|(key, parked)| {
                (!parked.writing)
                    .then(|| self.memory.index().node(key).map(|node| (node.accessed(), *key)))
                    .flatten()
            })
            .collect();
        waiting.sort_unstable_by_key(|&(accessed, _)| accessed);
        waiting.into_iter().map(|(_, key)| key).collect()
    }

    fn compute_startable_spill_state(&self) -> StartableSpillState {
        let disk_index = self.disk.index();
        let mut startable = 0usize;
        let mut unreserved_rows = 0usize;
        let mut spillable_slots = 0usize;
        let mut writing = 0usize;
        let mut writing_slots = 0usize;
        for (key, parked) in &self.parked {
            let record = self.memory.record(key);
            let slots = record.map_or(0, |r| r.slots());
            spillable_slots += slots;
            if parked.writing {
                writing += 1;
                writing_slots += slots;
                continue;
            }
            // `unwritten_ancestor(key).is_none()` iff the immediate parent is not in `outbound`.
            if disk_index
                .node(key)
                .and_then(|node| node.parent)
                .is_some_and(|parent| self.outbound.contains_key(&parent))
                || self.disk.has_pending_reclaim(*key)
            {
                continue;
            }
            if parked.reserved {
                startable += 1;
            } else if let Some(record) = record {
                startable += 1;
                if record.row.is_some() {
                    unreserved_rows += 1;
                }
            }
        }
        StartableSpillState {
            startable,
            unreserved_rows,
            spillable_slots,
            writing,
            writing_slots,
        }
    }

    /// Count idle parked records that can start spilling right now (not waiting
    /// behind an uncommitted immediate parent, not blocked by a pending disk
    /// reclaim on the same key, and backed by either a disk reservation or a
    /// ready memory record). Reuses the cached summary in O(1) across probes
    /// until a relevant parked/outbound, disk-reclaim, or memory-record change.
    fn startable_spill_state(&self) -> StartableSpillState {
        let key = SpillSummaryKey {
            parked_outbound_epoch: self.parked_outbound_epoch,
            disk_reclaim_epoch: self.disk.reclaim_epoch(),
            memory_record_epoch: self.memory.record_epoch(),
        };
        if let Some((cached_key, cached_state)) = self.cached_startable.get()
            && cached_key == key
        {
            return cached_state;
        }
        #[cfg(test)]
        self.startable_scan_count
            .set(self.startable_scan_count.get() + 1);
        let state = self.compute_startable_spill_state();
        self.cached_startable.set(Some((key, state)));
        state
    }

    #[cfg(any(debug_assertions, test))]
    fn assert_cached_startable_coherent(&self) {
        let key = SpillSummaryKey {
            parked_outbound_epoch: self.parked_outbound_epoch,
            disk_reclaim_epoch: self.disk.reclaim_epoch(),
            memory_record_epoch: self.memory.record_epoch(),
        };
        if let Some((cached_key, cached_state)) = self.cached_startable.get()
            && cached_key == key
        {
            assert_eq!(
                cached_state,
                self.compute_startable_spill_state(),
                "cached StartableSpillState drifted from parked scan"
            );
        }
    }

    /// Cross-check the two records of an in-flight parked spill against each
    /// other: every `DiskJob::Write` belongs to a parked record flagged
    /// `writing`, and every writing parked record has exactly one write job.
    #[cfg(any(debug_assertions, test))]
    fn assert_write_jobs_match_parked(&self) {
        let mut write_keys = HashSet::new();
        for job in self.jobs.values() {
            if let DiskJob::Write(key) = job {
                assert!(
                    self.parked.get(key).is_some_and(|parked| parked.writing),
                    "DiskJob::Write must correspond to a writing parked record"
                );
                assert!(
                    write_keys.insert(*key),
                    "duplicate DiskJob::Write jobs for one parked record"
                );
            }
        }
        assert_eq!(
            write_keys.len(),
            self.parked.values().filter(|parked| parked.writing).count(),
            "DiskJob::Write count must match parked.writing count"
        );
    }

    fn clear_spill_stalls(&mut self) {
        self.spill_stalled_at = None;
        self.recapture_spill_stalled = None;
    }

    fn spill_stall_key(&self, state: StartableSpillState) -> SpillStallKey {
        SpillStallKey {
            disk_progress: self.disk.progress(),
            parked_len: self.parked.len(),
            startable: state.startable,
            unreserved_rows: state.unreserved_rows,
            dram_only_len: self.dram_only.len(),
            dram_only_unpin_epoch: if self.dram_only.is_empty() {
                0
            } else {
                self.memory.unpin_epoch()
            },
            preserve_committed: self.disk.preserve_committed,
            disk_held_spills: self.disk.has_held_spills(),
        }
    }

    /// Whether at least one idle parked record can start spilling right now
    /// (not under ENOSPC backoff, not latched as disk-reservation-stalled, not
    /// waiting behind an uncommitted immediate parent, and not blocked by a
    /// pending disk reclaim on the same key). Runs in O(1) on cache hit.
    fn has_startable_spill(&self) -> bool {
        if self.disk.retry_after.is_some() {
            return false;
        }
        let state = self.startable_spill_state();
        if state.startable == 0 {
            return false;
        }
        let Some(stalled) = self.spill_stalled_at else {
            return true;
        };
        stalled != self.spill_stall_key(state)
    }

    /// Whether `try_spill(target)` for a specific key (the root-most unwritten
    /// ancestor or the reoffered key itself) can actually start a write now.
    fn can_start_spill_key(&self, target: PrefixKey) -> bool {
        if self.disk.retry_after.is_some() || self.disk.has_pending_reclaim(target) {
            return false;
        }
        let Some(parked) = self.parked.get(&target) else {
            return false;
        };
        if parked.writing {
            return false;
        }
        if parked.reserved {
            return true;
        }
        let Some(record) = self.memory.record(&target) else {
            return false;
        };
        let Some(outbound) = self.outbound.get(&target) else {
            return false;
        };
        if self
            .disk
            .layout()
            .record_bytes_for(outbound.tail_pages as u64, record.row.is_some())
            > self.disk.limit()
        {
            return false;
        }
        let stall_key = self.spill_stall_key(self.startable_spill_state());
        if self
            .spill_stalled_at
            .is_some_and(|stalled| stalled == stall_key)
        {
            return false;
        }
        if self
            .recapture_spill_stalled
            .as_ref()
            .is_some_and(|(stalled, keys)| *stalled == stall_key && keys.contains(&target))
        {
            return false;
        }
        true
    }

    /// Write cold parked records until their slots can cover the demand.
    fn spill_parked(&mut self, need_slots: usize) {
        if need_slots == 0 || self.parked.is_empty() {
            return;
        }
        let (mut writing, mut covered) = self.writing_spills();
        if covered >= need_slots {
            return;
        }
        if writing < MAX_SPILLS && self.has_startable_spill() {
            let progress_before = self.disk.progress();
            let mut started_any = false;
            let mut saw_reserve_blocked = false;
            let mut saw_submit_error = false;
            for key in self.waiting_spills() {
                if covered >= need_slots || writing >= MAX_SPILLS {
                    break;
                }
                match self.try_spill(key) {
                    SpillAttempt::Started(started) => {
                        started_any = true;
                        writing += 1;
                        covered += self
                            .memory
                            .record(&started)
                            .map_or(0, |record| record.slots());
                    }
                    SpillAttempt::ReserveBlocked => saw_reserve_blocked = true,
                    SpillAttempt::Skipped => {}
                    SpillAttempt::SubmitFailed => saw_submit_error = true,
                }
            }
            #[cfg(test)]
            if let Some(hook) = self.before_spill_latch.take() {
                hook();
            }
            if saw_submit_error {
                self.clear_spill_stalls();
            } else if !started_any && saw_reserve_blocked {
                // Only latch a reservation failure for the disk/budget generation in
                // which it was observed; a concurrent input-worker budget release
                // advances `self.disk.progress()` past `progress_before` and must
                // leave the retry path open.
                if self.disk.progress() == progress_before {
                    let state = self.startable_spill_state();
                    let mut key = self.spill_stall_key(state);
                    key.disk_progress = progress_before;
                    self.spill_stalled_at = Some(key);
                } else {
                    self.clear_spill_stalls();
                }
            }
        }
        if writing == MAX_SPILLS && covered < need_slots {
            self.stats.held[0] += self.parked.len().saturating_sub(writing) as u64;
        }
    }

    /// Read a chain node's file into freshly allocated memory slots.
    fn start_read(
        &mut self,
        fetch: PrefixKey,
        key: PrefixKey,
        tail_pages: usize,
        bucket: [u8; 16],
        row: bool,
    ) -> Result<()> {
        let needed = self.memory.layout().record_slots(tail_pages, row);
        if self.memory.fits(needed) && self.memory.free_retention_slots() < needed {
            self.thin_rows_for(needed);
        }
        let source = self
            .disk
            .record(&key)
            .ok_or_else(|| invalid("host chain names a record that is not indexed on disk"))?;
        let path = source.path.clone();
        let header = source.header.clone();
        if needed > 0 {
            if !self.memory.fits(needed) {
                return Err(invalid("no host memory slots could be freed for the record"));
            }
            let short = self.memory.shortfall(needed);
            if short > 0 {
                self.spill_parked(short);
                return Err(invalid("no host memory slots could be freed for the record"));
            }
        }
        let record = self
            .memory
            .allocate_record(key, bucket, tail_pages, row)?
            .ok_or_else(|| invalid("no host memory slots could be freed for the record"))?;
        let pool = self.memory.pool();
        let pages = pool.addresses(&record.pages);
        let row = record.row.as_ref().map(|slots| pool.addresses(slots));
        let id = self.disk.next_job();
        let submitted = if header.packed.is_some() {
            self.staged()
                .and_then(|staged| staged.read_into_packed(id, path, header, row.is_some()))
        } else {
            self.staged()
                .and_then(|staged| staged.read_into(id, path, header, 0, pages, row))
        };
        if let Err(error) = submitted {
            let _ = self.memory.complete_record(&key, false);
            return Err(error);
        }
        self.jobs.insert(id, DiskJob::Read { fetch, node: key });
        Ok(())
    }

    /// Attach waiting nodes to memory copies that became complete and start
    /// reads for those no job owns. A node whose read cannot start fails the fetch.
    fn advance(&mut self, inbound: &mut Inbound) {
        let fetch = inbound.ticket.key;
        for index in 0..inbound.nodes.len() {
            if !matches!(inbound.nodes[index].state, NodeState::Waiting) {
                continue;
            }
            let (key, tail_pages, bucket, row) = {
                let node = &inbound.nodes[index];
                (node.key, node.tail_pages, node.bucket, node.row)
            };
            if self.resident(&key, tail_pages, row) {
                match self.memory.pin_record(&key) {
                    Ok(()) => inbound.nodes[index].state = NodeState::Resident,
                    Err(error) => {
                        inbound.error.get_or_insert(error);
                    }
                }
                continue;
            }
            if let Some(node) = self.memory.index().node(&key) {
                if !node.ready || node.pinned() {
                    // Another job fills or reads this copy; attach once it is released.
                    continue;
                }
                // An incomplete copy nothing references, such as a row-less
                // record restored earlier as an ancestor, gives way to a fresh read.
                if let Err(error) = self.memory.remove_record(&key) {
                    inbound.error.get_or_insert(error);
                    continue;
                }
                self.thinning.remove(&key);
            }
            if tail_pages == 0 && !row {
                // An ancestor whose endpoint shares its parent's last page
                // contributes no bytes; an empty resident copy stands in for it.
                let placed = self
                    .memory
                    .allocate_record(key, bucket, 0, false)
                    .and_then(|record| {
                        record.ok_or_else(|| invalid("no host memory record could be indexed"))
                    })
                    .and_then(|_| self.memory.complete_record(&key, true))
                    .and_then(|()| self.memory.pin_record(&key));
                match placed {
                    Ok(()) => inbound.nodes[index].state = NodeState::Resident,
                    Err(error) => {
                        inbound.error.get_or_insert(error);
                    }
                }
                continue;
            }
            match self.start_read(fetch, key, tail_pages, bucket, row) {
                Ok(()) => {
                    inbound.disk_started.get_or_insert_with(Instant::now);
                    inbound.used_disk = true;
                    inbound.disk_pages += tail_pages;
                    inbound.nodes[index].state = NodeState::Reading;
                    inbound.reads += 1;
                    if inbound.chain.pages > 0 && tail_pages > 0 {
                        self.disk_inbound_rate.started();
                    }
                }
                Err(error) => {
                    inbound.error.get_or_insert(error);
                }
            }
        }
    }

    /// Release every pin and incomplete copy the fetch holds. Copies that
    /// were read completely stay resident.
    fn release(&mut self, inbound: &mut Inbound) {
        for node in inbound.nodes.drain(..) {
            match node.state {
                NodeState::Resident => {
                    let _ = self.memory.unpin_record(&node.key);
                }
                NodeState::Reading => {
                    let _ = self.memory.complete_record(&node.key, false);
                }
                NodeState::Waiting => {}
            }
        }
        for key in inbound.disk_pinned.drain(..) {
            let _ = self.disk.unpin_record(&key);
        }
    }

    fn fail_inbound(&mut self, mut inbound: Inbound, events: &mut Vec<StoreEvent>) {
        let error = inbound
            .error
            .take()
            .unwrap_or_else(|| invalid("host restore failed"));
        self.release(&mut inbound);
        self.stats.fetch_failed += 1;
        events.push(StoreEvent::Fetched {
            key: inbound.ticket.key,
            result: Err(error),
        });
    }

    /// Advance a fetch: start reads, report a failure once every read has
    /// replied, and hand the chain to the memory store once every node is resident.
    fn settle(&mut self, fetch: PrefixKey, events: &mut Vec<StoreEvent>) {
        let Some(mut inbound) = self.inbound.remove(&fetch) else {
            return;
        };
        if inbound.uploading {
            self.inbound.insert(fetch, inbound);
            return;
        }
        if inbound.error.is_none() {
            self.advance(&mut inbound);
        }
        if inbound.error.is_some() {
            if inbound.reads == 0 {
                self.fail_inbound(inbound, events);
            } else {
                self.inbound.insert(fetch, inbound);
            }
            return;
        }
        if inbound
            .nodes
            .iter()
            .all(|node| matches!(node.state, NodeState::Resident))
        {
            match self
                .memory
                .fetch_chain(&inbound.chain, inbound.ticket.clone())
            {
                Ok(()) => inbound.uploading = true,
                Err(error) => {
                    inbound.error = Some(error);
                    self.fail_inbound(inbound, events);
                    return;
                }
            }
        }
        self.inbound.insert(fetch, inbound);
    }

    /// A read of one chain node's file into memory slots has finished.
    fn disk_read(&mut self, id: JobId, result: Result<u64>, events: &mut Vec<StoreEvent>) {
        let Some(DiskJob::Read { fetch, node }) = self.jobs.get(&id).copied() else {
            return;
        };
        self.jobs.remove(&id);
        let Some(mut inbound) = self.inbound.remove(&fetch) else {
            // The fetch is gone: the slots allocated for the read are released.
            let _ = self.memory.complete_record(&node, false);
            return;
        };
        inbound.reads = inbound.reads.saturating_sub(1);
        let position = inbound.nodes.iter().position(|entry| {
            entry.key == node && matches!(entry.state, NodeState::Reading)
        });
        let packed_read = self
            .staged()
            .ok()
            .and_then(|staged| staged.take_packed_read(id));
        match (result, position) {
            (Ok(bytes), Some(index)) => {
                inbound.disk_bytes += bytes;
                if inbound.reads == 0
                    && let Some(started) = inbound.disk_started
                {
                    if inbound.chain.pages > 0 && inbound.disk_pages > 0 {
                        self.disk_inbound_rate
                            .observe(inbound.disk_bytes, started.elapsed());
                    }
                    inbound.disk_started = None;
                    inbound.disk_bytes = 0;
                    inbound.disk_pages = 0;
                }
                // The copy is complete: a durable resident, pinned for the upload.
                let completed = if let Some((header, payload)) = packed_read {
                    let layout = header
                        .packed
                        .as_ref()
                        .ok_or_else(|| invalid("packed read missing v4 layout"));
                    layout.and_then(|layout| {
                        self.memory.complete_packed_record(
                            &node,
                            layout,
                            &payload,
                            inbound.nodes[index].row,
                        )
                    })
                } else {
                    self.memory.complete_record(&node, true)
                };
                let pinned = match completed {
                    Ok(()) => self.memory.pin_record(&node),
                    Err(error) => {
                        let _ = self.memory.complete_record(&node, false);
                        if error.carried().is_some_and(|cause| {
                            cause
                                .downcast_ref::<crate::shared::packed::Checksum>()
                                .is_some()
                        }) {
                            if error.is_record_read() {
                                // Page unit checksum failed: quarantine damaged disk pages so
                                // healthy children cannot re-select this corrupt ancestor, while
                                // marking the node failed so recapture can replace it cleanly.
                                self.disk.quarantine_corrupt(&node);
                            } else {
                                self.disk.index_mut().drop_row(&node);
                            }
                        }
                        Err(error)
                    }
                };
                match pinned {
                    Ok(()) => {
                        inbound.nodes[index].state = NodeState::Resident;
                        if inbound.nodes[index].row {
                            self.thinning.insert(node);
                        }
                    }
                    Err(error) => {
                        inbound.nodes[index].state = NodeState::Waiting;
                        inbound.error.get_or_insert(error);
                    }
                }
            }
            (Ok(_), None) => {
                // No node of the fetch owns the copy: release it rather than
                // leave it pinned and incomplete.
                let _ = self.memory.complete_record(&node, false);
            }
            (Err(error), position) => {
                let _ = self.memory.complete_record(&node, false);
                if let Some(index) = position {
                    inbound.nodes[index].state = NodeState::Waiting;
                }
                if error.is_record_read() {
                    self.disk.quarantine_corrupt(&node);
                }
                inbound.error.get_or_insert(error);
            }
        }
        self.inbound.insert(fetch, inbound);
        self.settle(fetch, events);
    }

    /// The memory store finished uploading a chain.
    fn memory_fetched(
        &mut self,
        key: PrefixKey,
        result: Result<u64>,
        events: &mut Vec<StoreEvent>,
    ) {
        let Some(mut inbound) = self.inbound.remove(&key) else {
            events.push(StoreEvent::Fetched { key, result });
            return;
        };
        self.release(&mut inbound);
        match &result {
            Ok(bytes) => {
                for node in inbound.chain.nodes.iter().rev().skip(1).rev() {
                    self.disk.index_mut().access(node);
                }
                self.disk.reused(key);
                self.stats.fetched += 1;
                let tier = if inbound.used_disk {
                    crate::Tier::Nvme
                } else {
                    crate::Tier::Dram
                };
                self.stats.restores_by_tier[tier as usize] += 1;
                self.stats.bytes_in += bytes;
                self.stats.reused_tokens += inbound.tokens;
                self.stats.inbound_rate = self.memory.stats().inbound_rate;
                self.stats.active_inbound_rate = self.memory.active_inbound_rate();
            }
            Err(_) => {
                self.stats.fetch_failed += 1;
            }
        }
        events.push(StoreEvent::Fetched { key, result });
    }
}

impl HostStore for CompositeStore {
    fn reused(&mut self, key: PrefixKey) {
        self.memory.reused(key);
        self.disk.reused(key);
    }

    fn lookup(&mut self, history: &dyn History, resident: u64, before: u64) -> Option<HostHit> {
        self.stats.lookups += 1;
        let (memory, stale) = (&self.memory, &self.stale);
        let chain =
            self.disk
                .index_mut()
                .lookup_below_with(history, resident, before, |node, row| {
                    node.ready || resident_copy(memory, stale, &node.key, node.tail_pages, row)
                })?;
        let hit = if self.retains_chain(&chain) {
            self.hit(chain)
        } else {
            let chain = self
                .disk
                .index_mut()
                .lookup_below(history, resident, before, |node| node.ready)?;
            self.disk.hit(chain)
        };
        self.stats.hits += 1;
        Some(hit)
    }

    fn store(&mut self, checkpoint: &PublishedCheckpoint) -> Result<StoreOutcome> {
        self.reap_evicted_dram_only();
        if let Err(error) = Self::validate_tail(checkpoint) {
            self.stats.store_failed += 1;
            return Err(error);
        }
        let key = checkpoint.key;
        let covered = self.covered_endpoint(checkpoint);
        if let Some(outbound) = self.outbound.get(&key) {
            self.stats.store_skipped += 1;
            if self.parked.contains_key(&key) && self.resident(&key, outbound.tail_pages, !covered)
            {
                let header = &mut self.disk.index_mut()[&key].location.header;
                let role = header.capture_role().merge(checkpoint.capture_role);
                if role != header.capture_role() {
                    if self.parked[&key].writing {
                        return Ok(StoreOutcome::Retry(StoreReason::Inflight));
                    }
                    *header = header.clone().with_capture_role(role);
                    self.memory.promote_role(key, role);
                }
                self.backfill_prefill_saved_ns(&key, checkpoint.prefill_saved_ns);
                self.disk.index_mut().touch_ancestors(&key);
                return Ok(StoreOutcome::Present);
            }
            // A protected recapture can replace the parked page-only record once its link is durable.
            if !covered && self.parked.get(&key).is_some_and(|p| !p.writing) {
                let progress_before = self.disk.progress();
                match self.try_spill(key) {
                    SpillAttempt::Started(_) => {}
                    SpillAttempt::ReserveBlocked => {
                        let target = self.unwritten_ancestor(&key).unwrap_or(key);
                        if self.disk.progress() == progress_before {
                            let state = self.startable_spill_state();
                            let mut stall_key = self.spill_stall_key(state);
                            stall_key.disk_progress = progress_before;
                            match &mut self.recapture_spill_stalled {
                                Some((prev_key, keys)) if *prev_key == stall_key => {
                                    keys.insert(target);
                                }
                                slot => {
                                    let mut keys = HashSet::new();
                                    keys.insert(target);
                                    *slot = Some((stall_key, keys));
                                }
                            }
                        } else {
                            self.recapture_spill_stalled = None;
                        }
                    }
                    SpillAttempt::SubmitFailed => {
                        self.recapture_spill_stalled = None;
                    }
                    SpillAttempt::Skipped => {}
                }
            }
            let reason = if self.parked.get(&key).is_some_and(|p| !p.writing) {
                StoreReason::Slabs
            } else {
                StoreReason::Inflight
            };
            return Ok(StoreOutcome::Retry(reason));
        }
        if self.dram_only.contains(&key) {
            if let Some(node) = self.disk.index().node(&key)
                && self.resident(&key, node.tail_pages, !covered)
            {
                self.stats.store_skipped += 1;
                let header = &mut self.disk.index_mut()[&key].location.header;
                let role = header.capture_role().merge(checkpoint.capture_role);
                if role != header.capture_role() {
                    *header = header.clone().with_capture_role(role);
                    self.memory.promote_role(key, role);
                }
                self.backfill_prefill_saved_ns(&key, checkpoint.prefill_saved_ns);
                self.disk.index_mut().touch_ancestors(&key);
                self.memory.reused(key);
                return Ok(StoreOutcome::Present);
            }
            if self.disk.remove_uncharged(&key)? {
                self.dram_only.remove(&key);
                self.dram_only_descendants.remove(&key);
                self.remove_copy(key);
            } else {
                self.stats.store_skipped += 1;
                return Ok(StoreOutcome::Retry(StoreReason::Inflight));
            }
        }
        if let Some(outcome) = self.disk.store_status_with_row_excluding(
            checkpoint,
            !covered,
            Some(&self.dram_only),
        )? {
            self.stats.store_skipped += 1;
            if outcome == StoreOutcome::Present {
                self.backfill_prefill_saved_ns(&key, checkpoint.prefill_saved_ns);
                self.disk.index_mut().touch_ancestors(&key);
            }
            self.stats.dropped[4] += u64::from(outcome == StoreOutcome::Oversize);
            return Ok(outcome);
        }
        if self.disk.index().contains(&key) {
            if self
                .memory
                .index()
                .node(&key)
                .is_some_and(|node| node.pinned())
            {
                self.stats.store_skipped += 1;
                return Ok(StoreOutcome::Retry(StoreReason::Inflight));
            }
            self.remove_copy(key);
            return self.store_excluding_reclaiming_dram_only(checkpoint, Some(key));
        }
        if self.memory.index().contains(&key) {
            self.stats.store_skipped += 1;
            return Ok(StoreOutcome::Retry(StoreReason::Inflight));
        }
        let (parent, tail) = self
            .disk
            .plan_record_slice_excluding(checkpoint, Some(&self.dram_only));
        let needed = if covered {
            0
        } else {
            self.memory.layout().record_slots(tail.len(), true)
        };
        if needed > 0 && self.memory.fits(needed) && self.memory.free_retention_slots() < needed {
            self.thin_rows_for(needed);
        }
        let short = if needed > 0 {
            self.memory.shortfall(needed)
        } else {
            0
        };
        if short > 0 && !self.has_spillable_slots(short) {
            if let Some(parent) = &parent
                && (self.outbound.contains_key(parent) || self.unwritten_ancestor(parent).is_some())
            {
                let root = self.unwritten_ancestor(parent).unwrap_or(*parent);
                if self.parked.get(&root).is_some_and(|p| !p.writing) {
                    let _ = self.spill(root);
                }
                self.stats.store_skipped += 1;
                return Ok(StoreOutcome::Retry(StoreReason::Inflight));
            }
            let result = self.store_excluding_reclaiming_dram_only(checkpoint, parent);
            match &result {
                Ok(StoreOutcome::Queued) => {
                    self.suppressed_fork_votes.remove(&key);
                }
                Ok(_) => self.stats.store_skipped += 1,
                Err(_) => self.stats.store_failed += 1,
            }
            return result;
        }
        if short > 0 {
            self.stats.store_skipped += 1;
            // Skip `spill_parked()` when `MAX_SPILLS` writes are already in
            // flight: no new spill can start, and calling it per rejected
            // publication would inflate `held[0]` on every retry while
            // `poll()` maintenance still accounts for `held[0]` once per tick.
            if self.writing_spills().0 < MAX_SPILLS {
                self.spill_parked(short);
            }
            return Ok(StoreOutcome::Retry(StoreReason::Slabs));
        }
        // The parent stays in the disk index while the memory copy is in
        // flight, so the record can be reserved under it once its tail lands.
        if let Some(parent) = &parent
            && let Err(error) = self.disk.index_mut().pin(parent)
        {
            self.stats.store_failed += 1;
            return Err(error);
        }
        let accepted = if covered {
            self.memory.store_empty(checkpoint, parent)
        } else {
            self.memory.store_record(checkpoint, parent, tail, false)
        };
        self.reap_evicted_dram_only();
        match accepted {
            Ok(true) => {}
            Ok(false) => {
                if let Some(parent) = &parent {
                    let _ = self.disk.index_mut().unpin(parent);
                }
                self.stats.store_skipped += 1;
                if self.writing_spills().0 < MAX_SPILLS {
                    self.spill_parked(self.memory.shortfall(needed));
                }
                return Ok(StoreOutcome::Retry(StoreReason::Slabs));
            }
            Err(error) => {
                if let Some(parent) = &parent {
                    let _ = self.disk.index_mut().unpin(parent);
                }
                self.stats.store_failed += 1;
                return Err(error);
            }
        }
        self.suppressed_fork_votes.remove(&key);
        self.parked_outbound_epoch = self.parked_outbound_epoch.wrapping_add(1);
        self.outbound.insert(
            key,
            Outbound {
                parent,
                memory_parent: None,
                bucket: checkpoint.bucket,
                tail_pages: tail.len(),
                prefill_saved_ns: checkpoint.prefill_saved_ns,
                parent_failed: false,
                write: None,
            },
        );
        Ok(StoreOutcome::Queued)
    }

    fn can_retry_slabs(&self, checkpoint: &PublishedCheckpoint) -> bool {
        if Self::validate_tail(checkpoint).is_err() {
            return true;
        }
        let key = checkpoint.key;
        if let Some(outbound) = self.outbound.get(&key) {
            let covered = self.covered_endpoint(checkpoint);
            // Preserve the immediate `Present` path (and writing role-promotion
            // `Retry(Inflight)` transition) when a usable resident copy exists.
            if self.parked.contains_key(&key) && self.resident(&key, outbound.tail_pages, !covered)
            {
                return true;
            }
            let Some(parked) = self.parked.get(&key) else {
                // Non-parked outbound write in flight: `store` returns `Retry(Inflight)`.
                return true;
            };
            if parked.writing {
                // Parked write already in flight: `store` returns `Retry(Inflight)`.
                return true;
            }
            if covered {
                // Idle parked record without a usable resident copy; `store` skips
                // `spill(key)` when `covered` and would return `Retry(Slabs)` again.
                return false;
            }
            // Idle parked endpoint reoffered as a row-requiring recapture (`!covered`):
            // `unwritten_ancestor` returns the root-most unwritten ancestor, so checking
            // `can_start_spill_key(target)` mirrors `try_spill`'s recursive target.
            let target = self.unwritten_ancestor(&key).unwrap_or(key);
            return self.can_start_spill_key(target);
        }
        if self.dram_only.contains(&key)
            || self.disk.index().contains(&key)
            || self.disk.has_pending_reclaim(key)
            || self.memory.index().contains(&key)
            || self.covered_endpoint(checkpoint)
        {
            return true;
        }
        let (_, tail_pages) = self
            .disk
            .plan_record_meta_excluding(checkpoint, Some(&self.dram_only));
        let needed = self.memory.layout().record_slots(tail_pages, true);
        if needed == 0 || !self.memory.fits(needed) {
            return true;
        }
        let short = self.memory.shortfall(needed);
        if short == 0 {
            return true;
        }
        if !self.thinning.is_empty() {
            let mut thinnable_slots = 0usize;
            for key in &self.thinning {
                thinnable_slots += self.thinnable_non_durable_row_slots(key);
                if thinnable_slots >= short {
                    return true;
                }
            }
        }
        if !self.has_spillable_slots(short) {
            return true;
        }
        let (writing, covered_slots) = self.writing_spills();
        writing < MAX_SPILLS && covered_slots < short && self.has_startable_spill()
    }

    fn can_fetch(&self, hit: &HostHit) -> bool {
        self.retains_chain(&hit.chain) || self.disk.can_fetch(hit)
    }

    fn inbound_in_flight(&self) -> usize {
        self.inbound.len() + self.disk.inbound_in_flight()
    }

    fn fetch(&mut self, hit: HostHit, ticket: InboundTicket) -> Result<()> {
        if !self.retains_chain(&hit.chain) {
            return self.disk.fetch(hit, ticket);
        }
        let chain = hit.chain;
        if ticket.key != chain.key {
            return Err(invalid(
                "inbound ticket and host chain name different endpoint keys",
            ));
        }
        if self.inbound.contains_key(&ticket.key) {
            return Err(invalid("an inbound transfer for this key is in flight"));
        }
        let Some(last) = chain.nodes.len().checked_sub(1) else {
            return Err(invalid("host chain names no records"));
        };
        let mut nodes = Vec::with_capacity(chain.nodes.len());
        let mut pages = 0usize;
        for (position, key) in chain.nodes.iter().enumerate() {
            let node =
                self.disk.index().node(key).ok_or_else(|| {
                    invalid("host chain names a record that is not indexed on disk")
                })?;
            let skip = if position == 0 { chain.skip_pages } else { 0 };
            pages += node.tail_pages.checked_sub(skip).ok_or_else(|| {
                invalid("host chain skips more pages than its first record holds")
            })?;
            let row = position == last;
            if row && !node.row {
                return Err(invalid("host chain ends at a record without a row"));
            }
            let resident = self.resident(key, node.tail_pages, row);
            if !resident && !node.ready {
                return Err(invalid(
                    "host chain names a record that is complete neither in memory nor on disk",
                ));
            }
            nodes.push(FetchNode {
                key: *key,
                tail_pages: node.tail_pages,
                bucket: node.bucket,
                row,
                state: if resident {
                    NodeState::Resident
                } else {
                    NodeState::Waiting
                },
            });
        }
        if pages != ticket.pages.len() || pages != chain.pages {
            return Err(invalid(format!(
                "host chain supplies {pages} pages for a ticket of {} and a match of {}",
                ticket.pages.len(),
                chain.pages
            )));
        }
        let mut inbound = Inbound {
            tokens: chain.consumed_tokens.saturating_sub(chain.resident_tokens),
            ticket,
            chain,
            nodes,
            disk_pinned: Vec::new(),
            reads: 0,
            disk_started: None,
            used_disk: false,
            disk_bytes: 0,
            disk_pages: 0,
            error: None,
            uploading: false,
        };
        // Pin before any job is issued, so a refusal here leaves nothing behind.
        for index in 0..inbound.nodes.len() {
            let key = inbound.nodes[index].key;
            let pinned = if matches!(inbound.nodes[index].state, NodeState::Resident) {
                self.memory.pin_record(&key)
            } else {
                let pinned = self.disk.index_mut().pin(&key);
                if pinned.is_ok() {
                    inbound.disk_pinned.push(key);
                }
                pinned
            };
            if let Err(error) = pinned {
                inbound.nodes.truncate(index);
                self.release(&mut inbound);
                return Err(error);
            }
        }
        self.advance(&mut inbound);
        if let Some(error) = inbound.error.take() {
            if inbound.reads == 0 {
                self.release(&mut inbound);
                return Err(error);
            }
            // Reads already issued reply later; the failure follows them as an event.
            inbound.error = Some(error);
        } else if inbound
            .nodes
            .iter()
            .all(|node| matches!(node.state, NodeState::Resident))
        {
            if let Err(error) = self
                .memory
                .fetch_chain(&inbound.chain, inbound.ticket.clone())
            {
                self.release(&mut inbound);
                return Err(error);
            }
            inbound.uploading = true;
        }
        self.inbound.insert(inbound.ticket.key, inbound);
        Ok(())
    }

    fn poll(&mut self, events: &mut Vec<StoreEvent>) -> Result<()> {
        if self.disk.poll_write_backoff() {
            self.clear_spill_stalls();
        }
        self.reap_evicted_dram_only();
        for key in self.disk.index_mut().expired(|node| {
            !node.pinned()
                // A parked or DRAM-only record holds its own single pin until spilling or eviction.
                || (node.pins() == 1
                    && (self.parked.get(&node.key).is_some_and(|p| !p.writing)
                        || self.dram_only.contains(&node.key))
                    && self
                        .memory
                        .index()
                        .node(&node.key)
                        .is_some_and(|n| !n.pinned()))
        }) {
            if self.parked.remove(&key).is_some() {
                self.parked_outbound_epoch = self.parked_outbound_epoch.wrapping_add(1);
                if let Some(mut outbound) = self.outbound.remove(&key) {
                    self.release_parent(&mut outbound);
                }
                self.disk.unpin_record(&key)?;
                self.disk.expire(key)?;
                self.stats.progress += 1;
            } else if self.dram_only.contains(&key) {
                if self.disk.expire_uncharged(&key)? {
                    self.dram_only.remove(&key);
                    self.dram_only_descendants.remove(&key);
                    self.remove_copy(key);
                }
            } else {
                self.disk.expire(key)?;
            }
        }
        let mut memory_events = std::mem::take(&mut self.memory_events);
        self.memory.poll(&mut memory_events)?;
        for event in memory_events.drain(..) {
            match event {
                StoreEvent::Stored {
                    checkpoint,
                    key,
                    result,
                } => self.memory_stored(checkpoint, key, result, events),
                StoreEvent::Fetched { key, result } => self.memory_fetched(key, result, events),
                other => events.push(other),
            }
        }
        self.memory_events = memory_events;
        let mut transport_events = std::mem::take(&mut self.transport_events);
        let polled = self.disk.poll_transport(&mut transport_events);
        for event in transport_events.drain(..) {
            match event {
                TransportEvent::Stored { id, result, header } if self.jobs.contains_key(&id) => {
                    if self.disk_stored(id, result, header) {
                        self.stats.progress += 1;
                    }
                }
                TransportEvent::StoreInvalidated { id, error } if self.jobs.contains_key(&id) => {
                    if self.disk_stored(id, Err(error), None) {
                        self.stats.progress += 1;
                    }
                }
                TransportEvent::Fetched { id, result, .. } if self.jobs.contains_key(&id) => {
                    self.stats.progress += 1;
                    self.disk_read(id, result, events);
                }
                other => {
                    self.stats.progress += 1;
                    self.streamed_event(other, events);
                }
            }
        }
        self.transport_events = transport_events;
        // Fetches attached to another fetch's reads advance as those copies complete.
        let waiting: Vec<PrefixKey> = self
            .inbound
            .iter()
            .filter(|(_, inbound)| {
                !inbound.uploading
                    && inbound.error.is_none()
                    && inbound
                        .nodes
                        .iter()
                        .any(|node| matches!(node.state, NodeState::Waiting))
            })
            .map(|(key, _)| *key)
            .collect();
        for key in waiting {
            self.settle(key, events);
        }
        self.drop_evicted_copies();
        self.reap_evicted_dram_only();
        self.retry_stale();
        self.thin_rows();
        self.disk.thin_rows();
        // The flat memory records are announced under their parents in the disk index.
        // The disk tier announces first, so a record leaving memory for a file
        // is announced as one spill.
        self.disk.flush_announcements();
        let disk = &self.disk;
        self.memory.flush_announcements(
            &|key, _| disk.index().node(key).and_then(|node| node.parent),
            &|key| disk.announced_entry(key),
        );
        let progress = self.stats().progress;
        if !self.disk.preserve_committed && self.maintenance_progress != progress {
            self.maintenance_progress = progress;
            #[cfg(any(debug_assertions, test))]
            self.assert_write_jobs_match_parked();
            let need = self
                .memory
                .reserve(2 * self.memory.pool().intake_slots() + self.memory.compressing_slots());
            // A spill moves records to disk with their rows; rows are reclaimed
            // only where an allocation needs room.
            self.spill_parked(need);
            self.disk.maintain();
        }
        polled
    }

    fn stats(&self) -> StoreStats {
        #[cfg(any(debug_assertions, test))]
        self.assert_cached_startable_coherent();
        let memory = self.memory.stats();
        let disk = self.disk.stats();
        // A parked record has its outbound entry but no copy running.
        let parked = self
            .parked
            .values()
            .filter(|parked| !parked.writing)
            .count();
        StoreStats {
            decode: crate::codec_copy::DecodeStats {
                original_bytes: memory.decode.original_bytes + disk.decode.original_bytes,
                stored_bytes: memory.decode.stored_bytes + disk.decode.stored_bytes,
                transform_ns: memory.decode.transform_ns + disk.decode.transform_ns,
                failed_windows: memory.decode.failed_windows + disk.decode.failed_windows,
                stored_failures: memory.decode.stored_failures + disk.decode.stored_failures,
                original_failures: memory.decode.original_failures + disk.decode.original_failures,
            },
            outbound_in_flight: self.outbound.len().saturating_sub(parked)
                + disk.outbound_in_flight,
            parked_records: parked,
            inbound_in_flight: self.inbound.len() + disk.inbound_in_flight,
            memory_records: memory.memory_records,
            slots_used: memory.slots_used,
            slots_total: memory.slots_total,
            intake_slots: memory.intake_slots,
            memory_bytes: memory.memory_bytes,
            disk_records: disk.disk_records,
            disk_bytes: disk.disk_bytes,
            disk_reserved_records: disk.disk_reserved_records,
            disk_reserved_bytes: disk.disk_reserved_bytes,
            disk_write_backoff: disk.disk_write_backoff,
            row_refills: disk.row_refills,
            packed_records: std::array::from_fn(|i| {
                disk.packed_records[i] + memory.packed_records[i]
            }),
            per_rank_records: std::array::from_fn(|i| {
                disk.per_rank_records[i] + memory.per_rank_records[i]
            }),
            root_records: std::array::from_fn(|tier| {
                std::array::from_fn(|reason| {
                    memory.root_records[tier][reason] + disk.root_records[tier][reason]
                })
            }),
            root_pages: std::array::from_fn(|tier| {
                std::array::from_fn(|reason| {
                    memory.root_pages[tier][reason] + disk.root_pages[tier][reason]
                })
            }),
            deeper_link_records: std::array::from_fn(|i| {
                memory.deeper_link_records[i] + disk.deeper_link_records[i]
            }),
            deeper_link_pages: std::array::from_fn(|i| {
                memory.deeper_link_pages[i] + disk.deeper_link_pages[i]
            }),
            abandoned_stores: disk.abandoned_stores,
            rows_thinned: std::array::from_fn(|i| disk.rows_thinned[i] + memory.rows_thinned[i]),
            expired: std::array::from_fn(|i| disk.expired[i] + memory.expired[i]),
            held: std::array::from_fn(|i| self.stats.held[i] + disk.held[i]),
            dropped: std::array::from_fn(|i| self.stats.dropped[i] + disk.dropped[i]),
            spill_skipped_unprofitable: std::array::from_fn(|i| {
                self.stats.spill_skipped_unprofitable[i]
                    + disk.spill_skipped_unprofitable[i]
                    + memory.spill_skipped_unprofitable[i]
            }),
            spill_skipped_unprofitable_bytes: std::array::from_fn(|i| {
                self.stats.spill_skipped_unprofitable_bytes[i]
                    + disk.spill_skipped_unprofitable_bytes[i]
                    + memory.spill_skipped_unprofitable_bytes[i]
            }),
            progress: disk.progress + memory.progress + self.stats.progress,
            ..self.stats
        }
    }

    fn evicted(&mut self, key: PrefixKey, heir: Option<&PublishedCheckpoint>) {
        if let Some(heir) = heir {
            self.record_compacted_parent(heir.key, key);
        }
    }

    fn compacted(&mut self, evicted: PrefixKey, heir: PrefixKey) {
        self.record_compacted_parent(heir, evicted);
    }

    fn evictions_lost(&mut self) {
        self.compacted_parent.clear();
        self.compacted_order.clear();
        self.invalidate_fork_votes();
    }

    /// Finish the copy-outs, disk writes, and restores in flight within
    /// [`CLOSE_TIMEOUT`], then drain the disk and memory tiers. An error leaves
    /// ownership intact until their transfers can be drained.
    fn close(&mut self) -> Result<()> {
        crate::store::TierStore::drain_on_shutdown(self);
        self.disk.preserve_committed = true;
        let deadline = Instant::now() + CLOSE_TIMEOUT;
        let mut events = Vec::new();
        loop {
            let stats = self.stats();
            if stats.outbound_in_flight == 0 && stats.inbound_in_flight == 0 {
                break;
            }
            let _ = self.poll(&mut events);
            events.clear();
            let stats = self.stats();
            if stats.outbound_in_flight == 0 && stats.inbound_in_flight == 0 {
                break;
            }
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            let mem = self.memory.stats();
            let waited = mem.outbound_in_flight == 0
                && mem.inbound_in_flight == 0
                && !self.jobs.is_empty()
                && self
                    .disk
                    .wait_disk_reply(remaining.min(crate::store::DRAIN_WAIT_CAP));
            if !waited {
                std::thread::sleep(remaining.min(Duration::from_millis(1)));
            }
        }
        let disk = self.disk.close();
        let memory = self.memory.close();
        self.outbound.clear();
        self.parked.clear();
        self.clear_spill_stalls();
        self.parked_outbound_epoch = self.parked_outbound_epoch.wrapping_add(1);
        self.dram_only.clear();
        self.dram_only_descendants.clear();
        self.compacted_parent.clear();
        self.compacted_order.clear();
        self.suppressed_fork_votes.clear();
        self.inbound.clear();
        self.jobs.clear();
        self.stale.clear();
        disk.and(memory)
    }
}

impl crate::store::TierStore for CompositeStore {
    fn drain_on_shutdown(&mut self) {
        self.disk.preserve_committed = true;
        let timeout = std::mem::take(&mut self.drain_on_shutdown);
        if timeout.is_zero() {
            return;
        }
        let started = Instant::now();
        let mut remaining: HashSet<_> = self.outbound.keys().copied().collect();
        let records = remaining.len();
        let layout = self.disk.layout();
        let pages: usize = self.outbound.values().map(|o| o.tail_pages).sum();
        let bytes =
            pages as u64 * layout.page_record_bytes + records as u64 * layout.row_record_bytes;
        eprintln!("prefix cache shutdown drain: records={records} bytes={bytes}");
        let before = self.stats;
        let before_disk_evicted = self.disk.stats().dropped[3];
        let before_disk_thinned = self.disk.stats().rows_thinned[1];
        let (mut skipped, mut failed) = (0, 0);
        let mut events = Vec::new();
        let mut mru: BinaryHeap<(Option<u64>, PrefixKey)> = BinaryHeap::with_capacity(records);
        let mut unparked: Vec<PrefixKey> = Vec::new();
        for &key in &remaining {
            if self.parked.contains_key(&key) {
                mru.push((self.memory.index().node(&key).map(|n| n.accessed()), key));
            } else {
                unparked.push(key);
            }
        }
        let mut drain_eviction = crate::disk_store::DrainEviction::default();
        for (&key, parked) in &self.parked {
            if parked.writing {
                drain_eviction.protected.insert(key);
            }
        }
        drain_eviction.protected.extend(self.disk.outbound_keys());
        self.disk.drain_eviction = Some(drain_eviction);
        let mut next_progress = started + crate::store::DRAIN_PROGRESS_INTERVAL;
        while started.elapsed() < timeout {
            if self.poll(&mut events).is_err() {
                failed += remaining.len();
                break;
            }
            events.clear();
            let now = Instant::now();
            if now >= next_progress {
                let drained = self.stats.stored - before.stored;
                eprintln!(
                    "prefix cache shutdown drain: progress drained={drained}/{records} skipped_for_space={skipped} failed={failed} elapsed={:?}",
                    now.saturating_duration_since(started),
                );
                next_progress = now + crate::store::DRAIN_PROGRESS_INTERVAL;
            }
            if self.stats().outbound_in_flight != 0 || self.disk.pending_bytes() != 0 {
                let Some(wait) = timeout.checked_sub(started.elapsed()) else {
                    break;
                };
                let waited = self.memory.stats().outbound_in_flight == 0
                    && (!self.jobs.is_empty() || self.disk.pending_bytes() != 0)
                    && self
                        .disk
                        .wait_disk_reply(wait.min(crate::store::DRAIN_WAIT_CAP));
                if !waited {
                    std::thread::sleep(wait.min(Duration::from_millis(1)));
                }
                continue;
            }
            if !unparked.is_empty() {
                unparked.retain(|key| {
                    if !remaining.contains(key) {
                        return false;
                    }
                    if self.parked.contains_key(key) {
                        mru.push((self.memory.index().node(key).map(|n| n.accessed()), *key));
                        return false;
                    }
                    true
                });
            }
            let Some((accessed, candidate)) = (loop {
                let Some((accessed, candidate)) = mru.pop() else {
                    break None;
                };
                if remaining.contains(&candidate) && self.parked.contains_key(&candidate) {
                    break Some((accessed, candidate));
                }
            }) else {
                break;
            };
            // Persist the dependencies of the newest endpoint first.
            let mut key = candidate;
            let index = self.disk.index();
            while let Some(parent) = index
                .node(&key)
                .and_then(|n| n.parent)
                .filter(|p| remaining.contains(p) && self.parked.contains_key(p))
            {
                key = parent;
            }
            if key != candidate {
                mru.push((accessed, candidate));
            }
            if started.elapsed() >= timeout {
                break;
            }
            let cutoff = self
                .disk
                .index()
                .node(&key)
                .map(|n| n.accessed())
                .into_iter()
                .chain(self.disk.index().node(&candidate).map(|n| n.accessed()))
                .max()
                .unwrap_or(0);
            if self.unwritten_ancestor(&key).is_some() {
                // A started ancestor is waited on by the in-flight branch above;
                // if it cannot start, neither can this record.
                if self.spill_for_drain(key, cutoff).is_none() {
                    if self.disk.pending_bytes() > 0 {
                        if key == candidate {
                            mru.push((accessed, candidate));
                        }
                    } else {
                        remaining.remove(&key);
                        skipped += 1;
                    }
                } else if key == candidate {
                    mru.push((accessed, candidate));
                }
                continue;
            }
            if self.spill_for_drain(key, cutoff).is_none() && self.disk.pending_bytes() > 0 {
                if key == candidate {
                    mru.push((accessed, candidate));
                }
                continue;
            }
            remaining.remove(&key);
            if let Some(p) = self.parked.get(&key).filter(|p| !p.writing) {
                let space = !p.reserved || self.disk.retry_after.is_some();
                skipped += usize::from(space);
                failed += usize::from(!space);
            }
        }
        self.disk.drain_eviction = None;
        if self.disk.retry_after.is_some() {
            skipped = self.parked.len();
        }
        let drained = self.stats.stored - before.stored;
        let evicted = self.disk.stats().dropped[3] - before_disk_evicted;
        let rows_thinned = self.disk.stats().rows_thinned[1] - before_disk_thinned;
        failed += (self.stats.store_failed - before.store_failed) as usize
            + self.parked.values().filter(|p| p.failures > 0).count();
        eprintln!(
            "prefix cache shutdown drain: drained={drained} skipped_for_space={skipped} failed={failed} evicted={evicted} rows_thinned={rows_thinned} elapsed={:?} limited={}",
            started.elapsed(),
            started.elapsed() >= timeout
        );
    }

    fn announce_to(&mut self, announcer: Announcer) {
        if let Err(error) = self.memory.announce_records(announcer.clone()) {
            eprintln!("warning: host memory records will not be shared: {error}");
        }
        self.disk.announce_records(announcer);
    }
    fn pin_export(
        &mut self,
        tier: PoolTier,
        key: PrefixKey,
        begin_tokens: u64,
        want_row: bool,
    ) -> std::result::Result<Box<dyn HostPin>, ExportRefusal> {
        if tier == PoolTier::Nvme {
            return self.disk.pin_export_files(key, begin_tokens, want_row);
        }
        // The memory records are flat: the disk index supplies the chain, and
        // each record on it must be resident with all its pages (and the row,
        // at the endpoint when wanted).
        let page_tokens = self.disk.layout().page_tokens;
        let start_page = begin_tokens / page_tokens;
        let mut chain = Vec::new();
        let mut cursor = key;
        loop {
            let node = self
                .disk
                .index()
                .node(&cursor)
                .ok_or(ExportRefusal::NotFound)?;
            let row = want_row && cursor == key;
            if !self.resident(&cursor, node.tail_pages, row) {
                return Err(ExportRefusal::ChainGap);
            }
            chain.push(cursor);
            let start =
                (cursor.consumed_tokens / page_tokens).saturating_sub(node.tail_pages as u64);
            if start <= start_page {
                break;
            }
            cursor = node.parent.ok_or(ExportRefusal::ChainGap)?;
        }
        chain.reverse();
        self.memory.pin_export_chain(&chain, begin_tokens, want_row)
    }
    fn set_spill(&mut self, enabled: bool) {
        self.disk.set_spill(enabled);
    }
    fn set_pool_spill_policy(&mut self, policy: Option<crate::store::PoolSpillPolicy>) {
        self.disk.set_pool_spill_policy(policy);
    }
    fn spill_eligible_pool(&self, key: PrefixKey) -> bool {
        self.disk.spill_eligible_pool(key)
    }
    fn take_retiring(&mut self) -> Vec<Retiring> {
        self.disk.take_retiring()
    }
    fn record_is_packed(&self, key: PrefixKey) -> bool {
        self.disk.record_is_packed(key)
    }
    fn retirement_predecessor(&self, key: PrefixKey, candidates: bool) -> Option<Retiring> {
        self.disk.retirement_predecessor(key, candidates)
    }
    fn retired(&mut self, key: PrefixKey, tier: PoolTier, how: Retirement, offered: &[Retiring]) {
        self.disk.retired(key, tier, how, offered);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{Ids, checkpoint, pattern, test_directory};
    use crate::testing::{StoppedCopier, TestHistory as PrefixHistory};
    use crate::{
        CacheGeometry, INITIAL_MEMORY_RATE, Layout, PageId, StateSlotId,
        disk::DiskThread,
        memory::MemoryRecord,
        record,
        slab::{SlabPool, Slot},
        testing::geometry as rank,
    };
    use std::{fs, path::Path};

    const IDENTITY: [u8; 32] = [0x3c; 32];
    const FINGERPRINT: [u8; 16] = [0xc3; 16];
    const PAGE_TOKENS: u64 = 64;
    /// Page record bytes of the test geometry: two 8 KiB planes.
    const PAGE_RECORD: u64 = 16384;
    /// Row record bytes of the test geometry: three slots.
    const ROW_RECORD: u64 = 3 * PAGE_RECORD;

    fn geometry() -> Vec<CacheGeometry> {
        vec![rank(PAGE_TOKENS, &[("k", 8192), ("v", 8192)], ROW_RECORD)]
    }

    fn history(tokens: u64) -> PrefixHistory {
        let mut history = PrefixHistory::new(IDENTITY);
        let tokens: Vec<u32> = (0..tokens as u32)
            .map(|t| t.wrapping_mul(2654435761))
            .collect();
        history.append(&tokens, &[]).unwrap();
        history
    }

    fn pages(range: std::ops::Range<u32>) -> Vec<PageId> {
        range.map(PageId).collect()
    }

    /// A composite over `pages` page slots and `rows` row slots of
    /// unregistered memory, transfer threads that accept nothing, and a disk
    /// store under `directory` with `limit` bytes.
    fn composite(directory: &Path, pages: usize, rows: usize, limit: u64) -> CompositeStore {
        composite_with_faults(
            directory,
            pages,
            rows,
            limit,
            crate::disk::Faults::default(),
        )
    }

    fn composite_with_faults(
        directory: &Path,
        pages: usize,
        rows: usize,
        limit: u64,
        faults: crate::disk::Faults,
    ) -> CompositeStore {
        composite_with_intake(directory, pages, rows, limit, faults, 0, None)
    }

    fn composite_with_intake(
        directory: &Path,
        pages: usize,
        rows: usize,
        limit: u64,
        faults: crate::disk::Faults,
        intake: usize,
        copier: Option<crate::SharedCopier>,
    ) -> CompositeStore {
        let geometry = geometry();
        let transfers = StoppedCopier::shared(&geometry).unwrap();
        let layout = Layout::new(&geometry).unwrap();
        let minimum = crate::offload::intake_slots(&layout, 1);
        let pool = SlabPool::new(
            PAGE_RECORD,
            pages
                + rows * layout.row_slots()
                + minimum.saturating_sub(intake),
            intake.max(minimum),
        )
        .unwrap();
        let shared_pool = pool.clone();
        let memory = MemoryStore::new_flat(IDENTITY, pool, transfers.clone()).unwrap();
        let directory_lock = crate::testing::directory_lock(directory).unwrap();
        let scanned = record::scan(
            &directory_lock,
            &IDENTITY,
            &FINGERPRINT,
            geometry[0].page_tokens,
            &record::rank_sizes(&geometry),
        )
        .unwrap();
        let disk_transfers = copier.unwrap_or_else(|| StoppedCopier::shared(&geometry).unwrap());
        let disk = DiskStore::new(
            directory_lock,
            IDENTITY,
            FINGERPRINT,
            limit,
            geometry,
            scanned,
            Box::new(Staged::new(
                Some(shared_pool),
                disk_transfers,
                DiskThread::start_with_faults("flare-offload-disk", faults).unwrap(),
            )),
        )
        .unwrap();
        CompositeStore::new(memory, disk).unwrap()
    }

    /// Fill a slot through its address. The pool's mapping is valid for its
    /// lifetime and the test touches a slot only while no job references it.
    fn fill_page(pool: &SlabPool, slot: Slot, seed: u64) {
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(pool.slot_address(slot) as *mut u8, pool.page_bytes())
        };
        pattern(bytes, seed);
    }

    fn fill_row(pool: &SlabPool, slots: &[Slot], seed: u64) {
        let mut bytes = vec![0; ROW_RECORD as usize];
        pattern(&mut bytes, seed);
        let layout = Layout::new(&geometry()).unwrap();
        for (address, offset, length) in crate::slab::row_pieces(&layout, &pool.addresses(slots)) {
            let target = unsafe { std::slice::from_raw_parts_mut(address as *mut u8, length) };
            target.copy_from_slice(&bytes[offset as usize..offset as usize + length]);
        }
    }

    /// A complete memory copy of `tail` pages and a row for `key`, as a landed
    /// copy-out leaves it, filled with patterns derived from `seed`.
    fn landed(
        store: &mut CompositeStore,
        key: PrefixKey,
        bucket: [u8; 16],
        tail: usize,
        seed: u64,
    ) -> MemoryRecord {
        let record = store
            .memory
            .allocate_record(key, bucket, tail, true)
            .unwrap()
            .unwrap();
        for (index, slot) in record.pages.iter().enumerate() {
            fill_page(store.memory.pool(), *slot, seed + index as u64);
        }
        fill_row(
            store.memory.pool(),
            record.row.as_ref().unwrap(),
            seed + 1000,
        );
        store.memory.complete_record(&key, true).unwrap();
        record
    }

    /// The bytes of a memory record's slots, pages then row.
    fn record_bytes(store: &CompositeStore, record: &MemoryRecord) -> Vec<Vec<u8>> {
        let pool = store.memory.pool();
        let mut bytes: Vec<Vec<u8>> = record
            .pages
            .iter()
            .map(|slot| pool.page(*slot).to_vec())
            .collect();
        if let Some(row) = &record.row {
            let mut gathered = vec![0; ROW_RECORD as usize];
            for (address, offset, length) in
                crate::slab::row_pieces(store.memory.layout(), &pool.addresses(row))
            {
                let piece = unsafe { std::slice::from_raw_parts(address as *const u8, length) };
                gathered[offset as usize..offset as usize + length].copy_from_slice(piece);
            }
            bytes.push(gathered);
        }
        bytes
    }

    /// The memory copy of `key` as a landed copy-out leaves it, with the
    /// outbound state `store` keeps for it under `parent`.
    fn copy_landed(
        store: &mut CompositeStore,
        checkpoint: &PublishedCheckpoint,
        parent: Option<PrefixKey>,
        seed: u64,
    ) -> (MemoryRecord, u64) {
        let tail = checkpoint.tail_pages;
        let record = landed(store, checkpoint.key, checkpoint.bucket, tail, seed);
        store
            .memory
            .promote_role(checkpoint.key, checkpoint.capture_role);
        store.outbound.insert(
            checkpoint.key,
            Outbound {
                parent,
                memory_parent: None,
                bucket: checkpoint.bucket,
                tail_pages: tail,
                prefill_saved_ns: checkpoint.prefill_saved_ns,
                parent_failed: false,
                write: None,
            },
        );
        store.parked_outbound_epoch = store.parked_outbound_epoch.wrapping_add(1);
        (record, tail as u64 * PAGE_RECORD + ROW_RECORD)
    }

    fn poll_until(
        store: &mut CompositeStore,
        events: &mut Vec<StoreEvent>,
        mut done: impl FnMut(&CompositeStore) -> bool,
    ) {
        let deadline = Instant::now() + Duration::from_secs(60);
        while !done(store) {
            assert!(
                Instant::now() < deadline,
                "condition not reached within 60 s"
            );
            store.poll(events).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Write `checkpoint` through to disk from a synthetic memory copy and
    /// wait for the file; returns the memory record and the copy-out bytes.
    fn written(
        store: &mut CompositeStore,
        checkpoint: &PublishedCheckpoint,
        parent: Option<PrefixKey>,
        seed: u64,
    ) -> (MemoryRecord, u64) {
        let (record, bytes) = copy_landed(store, checkpoint, parent, seed);
        let mut events = Vec::new();
        store.memory_stored(checkpoint.id, checkpoint.key, Ok(bytes), &mut events);
        store.spill(checkpoint.key);
        assert!(matches!(
            events.as_slice(),
            [StoreEvent::Stored { result: Ok(_), .. }]
        ));
        events.clear();
        let key = checkpoint.key;
        poll_until(store, &mut events, |store| {
            !store.outbound.contains_key(&key)
        });
        assert!(events.is_empty(), "{events:?}");
        let node = store.disk.index().node(&key).unwrap();
        assert!(node.ready && !node.pinned());
        assert!(store.memory.record(&key).unwrap().durable);
        (record, bytes)
    }

    fn stored(events: &[StoreEvent]) -> Vec<(PrefixKey, bool)> {
        events
            .iter()
            .map(|event| match event {
                StoreEvent::Stored { key, result, .. } => (*key, result.is_ok()),
                StoreEvent::Fetched { .. } => panic!("unexpected fetch event"),
                _ => panic!("unexpected event"),
            })
            .collect()
    }

    fn fetched(events: &[StoreEvent]) -> Vec<(PrefixKey, bool)> {
        events
            .iter()
            .map(|event| match event {
                StoreEvent::Fetched { key, result } => (*key, result.is_ok()),
                StoreEvent::Stored { .. } => panic!("unexpected store event"),
                _ => panic!("unexpected event"),
            })
            .collect()
    }

    #[test]
    fn conversation_rows_survive_spill_and_restore_after_recovery() {
        let Some(directory) = test_directory("composite", "conversation-rows") else {
            return;
        };
        let mut store = composite(&directory, 128, 16, 1 << 30);
        let announcer = crate::pool::Announcer::new(Arc::new(tokio::sync::Notify::new()));
        announcer.begin_session();
        store.announce_to(announcer.clone());
        let full = history(8 * PAGE_TOKENS);
        let mut ids = Ids::new();
        let mut checkpoints = Vec::new();
        let mut expected_pages = Vec::new();
        let mut expected_row = Vec::new();
        for turn in 1..=8u32 {
            let mut checkpoint = checkpoint(
                &mut ids,
                &full,
                u64::from(turn) * PAGE_TOKENS,
                (turn > 1).then(|| u64::from(turn - 1) * PAGE_TOKENS),
                pages(0..turn),
                1,
                StateSlotId(turn),
            );
            checkpoint.capture_role = crate::CaptureRole::Message;
            if let Some(parent) = checkpoint.parent() {
                store.disk.index_mut().pin(&parent).unwrap();
            }
            let (record, bytes) =
                copy_landed(&mut store, &checkpoint, checkpoint.parent(), u64::from(turn));
            let contents = record_bytes(&store, &record);
            expected_pages.push(contents[0].clone());
            expected_row = contents[1].clone();
            store.memory_stored(checkpoint.id, checkpoint.key, Ok(bytes), &mut Vec::new());
            checkpoints.push(checkpoint);
        }
        assert_eq!(store.memory.index().nodes().filter(|n| n.row).count(), 8);
        assert_eq!(store.stats().rows_thinned, [0, 0]);
        assert_eq!(store.store(&checkpoints[5]).unwrap(), StoreOutcome::Present);
        assert_eq!(
            store.memory.stats().slots_used,
            8 + 8 * store.memory.layout().row_slots()
        );
        let rewind = store
            .lookup(&history(7 * PAGE_TOKENS), 0, u64::MAX)
            .unwrap();
        assert_eq!(rewind.consumed_tokens, 7 * PAGE_TOKENS);
        let tip = store.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!(tip.chain.nodes.len(), 8);
        assert_eq!(tip.tier, Tier::Dram);

        let mut announced = HashMap::new();
        let deadline = Instant::now() + Duration::from_secs(60);
        while announced.len() != 8 {
            assert!(Instant::now() < deadline);
            let disk = &store.disk;
            store.memory.flush_announcements(
                &|key, _| disk.index().node(key).and_then(|n| n.parent),
                &|_| None,
            );
            if let Some(batch) = announcer.take_batch(32) {
                for notice in batch {
                    if let crate::pool::Notice::Saved(entry) = notice {
                        announced.insert(entry.key, entry.row);
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        for checkpoint in &checkpoints {
            assert!(announced[&checkpoint.key]);
        }
        let keys: Vec<_> = checkpoints[..6].iter().map(|c| c.key).collect();
        drop(store.memory.pin_export_chain(&keys, 0, true).unwrap());

        for checkpoint in &checkpoints {
            assert_eq!(store.spill(checkpoint.key), Some(checkpoint.key));
            poll_until(&mut store, &mut Vec::new(), |s| {
                !s.outbound.contains_key(&checkpoint.key)
            });
        }
        let mut total = 0;
        for (index, checkpoint) in checkpoints.iter().enumerate() {
            let record = store.disk.record(&checkpoint.key).unwrap();
            let row = true;
            assert_eq!(record.bytes, record.header.length(row));
            let bytes = fs::read(&record.path).unwrap();
            assert_eq!(bytes.len() as u64, record.header.length(row));
            assert_eq!(
                &bytes[record.header.page_segment as usize..record.header.row_segment as usize],
                expected_pages[index]
            );
            total += record.bytes;
        }
        assert_eq!(store.disk.used(), total);

        // A late fork retains its parent's endpoint as well as its pages.
        let mut fork_history = history(6 * PAGE_TOKENS);
        fork_history
            .append(&vec![42; PAGE_TOKENS as usize], &[])
            .unwrap();
        let fork = checkpoint(
            &mut ids,
            &fork_history,
            7 * PAGE_TOKENS,
            Some(6 * PAGE_TOKENS),
            pages(0..7),
            1,
            StateSlotId(9),
        );
        written(&mut store, &fork, fork.parent(), 9);
        assert!(store.disk.index()[&checkpoints[5].key].row);
        assert_eq!(store.disk.index()[&checkpoints[5].key].children(), 2);
        total += store.disk.record(&fork.key).unwrap().bytes;
        store.close().unwrap();
        drop(store);

        // Recover with no warm slots, then restore through disk staging into simulated GPU storage.
        let (copier, gpu) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        let mut recovered = composite_with_intake(
            &directory,
            0,
            0,
            1 << 30,
            crate::disk::Faults::default(),
            0,
            Some(copier),
        );
        assert_eq!(recovered.disk.index().nodes().filter(|n| n.row).count(), 9);
        assert_eq!(recovered.disk.used(), total);
        let rewind = recovered
            .lookup(&history(6 * PAGE_TOKENS), 0, u64::MAX)
            .unwrap();
        assert_eq!(rewind.consumed_tokens, 6 * PAGE_TOKENS);
        let hit = recovered.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!(hit.tier, Tier::Nvme);
        recovered
            .fetch(
                hit.clone(),
                InboundTicket {
                    key: hit.key,
                    pages: pages(100..108),
                    slot: StateSlotId(20),
                },
            )
            .unwrap();
        let mut events = Vec::new();
        poll_until(&mut recovered, &mut events, |s| s.stats().fetched == 1);
        assert_eq!(fetched(&events), [(hit.key, true)]);
        for (index, expected) in expected_pages.iter().enumerate() {
            assert_eq!(&gpu.pages.lock().unwrap()[&(100 + index as u32)], expected);
        }
        assert_eq!(gpu.rows.lock().unwrap()[&20], expected_row);
        recovered.close().unwrap();
        drop(recovered);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn composite_keeps_the_row_at_a_message_boundary() {
        let Some(directory) = test_directory("composite", "keep-parent-row") else {
            return;
        };
        let mut store = composite(&directory, 128, 16, 1 << 30);
        let full = history(3 * PAGE_TOKENS);
        let mut ids = Ids::new();
        let mut checkpoints = Vec::new();
        for turn in 1..=3u32 {
            let mut checkpoint = checkpoint(
                &mut ids,
                &full,
                u64::from(turn) * PAGE_TOKENS,
                (turn > 1).then(|| u64::from(turn - 1) * PAGE_TOKENS),
                pages(0..turn),
                1,
                StateSlotId(turn),
            );
            checkpoint.capture_role = crate::CaptureRole::Message;
            if let Some(parent) = checkpoint.parent() {
                store.disk.index_mut().pin(&parent).unwrap();
            }
            let (_, bytes) =
                copy_landed(&mut store, &checkpoint, checkpoint.parent(), u64::from(turn));
            store.memory_stored(checkpoint.id, checkpoint.key, Ok(bytes), &mut Vec::new());
            checkpoints.push(checkpoint);
        }
        assert!(
            store
                .memory
                .record(&checkpoints[1].key)
                .unwrap()
                .row
                .is_some(),
            "the message boundary must retain its row"
        );
        let mut branch = history(2 * PAGE_TOKENS);
        branch
            .append(&vec![7; PAGE_TOKENS as usize + 5], &[])
            .unwrap();
        let hit = store.lookup(&branch, 0, u64::MAX).unwrap();
        assert_eq!(hit.consumed_tokens, 2 * PAGE_TOKENS);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn pressure_reclaims_the_oldest_parent_row_and_stops_with_headroom() {
        let Some(directory) = test_directory("composite", "parent-row-pressure") else {
            return;
        };
        let mut store = composite(&directory, 22, 0, 1 << 30);
        let full = history(4 * PAGE_TOKENS);
        let mut ids = Ids::new();
        let mut checkpoints = Vec::new();
        for turn in 1..=4u32 {
            let checkpoint = checkpoint(
                &mut ids,
                &full,
                u64::from(turn) * PAGE_TOKENS,
                (turn > 1).then(|| u64::from(turn - 1) * PAGE_TOKENS),
                pages(0..turn),
                1,
                StateSlotId(turn),
            );
            if turn == 4 {
                store.reused(checkpoints[1]);
            }
            if let Some(parent) = checkpoint.parent() {
                store.disk.index_mut().pin(&parent).unwrap();
            }
            let (_, bytes) =
                copy_landed(&mut store, &checkpoint, checkpoint.parent(), u64::from(turn));
            store.memory_stored(checkpoint.id, checkpoint.key, Ok(bytes), &mut Vec::new());
            checkpoints.push(checkpoint.key);
        }
        assert!(store.memory.record(&checkpoints[1]).unwrap().row.is_some());
        assert!(store.memory.record(&checkpoints[2]).unwrap().row.is_none());
        assert_eq!(store.stats().rows_thinned, [1, 0]);
        assert_eq!(
            store.memory.pool().free_slots() - store.memory.pool().intake_slots(),
            9
        );
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn thinning_queue_keeps_only_resident_records_after_removal_and_eviction() {
        for remove_explicitly in [false, true] {
            let Some(directory) = test_directory("composite", "thinning-queue-bound") else {
                return;
            };
            let mut store = composite(&directory, 1024, 0, 1 << 30);
            let mut ids = Ids::new();
            for salt in 1..=64 {
                let mut full = PrefixHistory::new(IDENTITY);
                full.append(&vec![salt; 192], &[]).unwrap();
                let mut checkpoints = Vec::new();
                for turn in 1..=3u32 {
                    let checkpoint = checkpoint(
                        &mut ids,
                        &full,
                        u64::from(turn) * PAGE_TOKENS,
                        (turn > 1).then(|| u64::from(turn - 1) * PAGE_TOKENS),
                        pages(0..turn),
                        1,
                        StateSlotId(turn),
                    );
                    if let Some(parent) = checkpoint.parent() {
                        store.disk.index_mut().pin(&parent).unwrap();
                    }
                    written(&mut store, &checkpoint, checkpoint.parent(), u64::from(salt));
                    if turn == 2 {
                        store.memory.pin_record(&checkpoint.key).unwrap();
                    }
                    checkpoints.push(checkpoint);
                }
                assert!(store.thinning.contains(&checkpoints[1].key));
                store.memory.unpin_record(&checkpoints[1].key).unwrap();
                if remove_explicitly {
                    for checkpoint in checkpoints.iter().rev() {
                        store.disk.expire(checkpoint.key).unwrap();
                        store.drop_evicted_copies();
                    }
                } else {
                    let bytes = store.disk.used();
                    store.disk.set_limit(bytes);
                    let key = PrefixKey {
                        consumed_tokens: 8 * PAGE_TOKENS,
                        digest: [salt as u8; 16],
                    };
                    store
                        .disk
                        .reserve_capture(
                            key,
                            None,
                            [0; 16],
                            8,
                            true,
                            true,
                            crate::CaptureRole::Endpoint,
                        )
                        .unwrap();
                    store.drop_evicted_copies();
                    assert!(
                        checkpoints
                            .iter()
                            .all(|checkpoint| !store.disk.index().contains(&checkpoint.key))
                    );
                    store
                        .disk
                        .commit_record(key, Err(invalid("unused reservation")), None)
                        .unwrap();
                    store.disk.set_limit(1 << 30);
                }
                assert!(
                    store
                        .thinning
                        .iter()
                        .all(|key| store.memory.index().contains(key)),
                    "stale thinning keys after chain {salt}, explicit removal={remove_explicitly}"
                );
                assert!(store.thinning.len() <= store.memory.index().len());
            }
            store.close().unwrap();
            drop(store);
            fs::remove_dir_all(directory).unwrap();
        }
    }

    #[test]
    fn composite_pressure_keeps_the_row_above_a_covered_tip() {
        let Some(directory) = test_directory("composite", "last-row") else {
            return;
        };
        let mut store = composite(&directory, 32, 0, 1 << 30);
        let full = history(192);
        let mut ids = Ids::new();
        let root = checkpoint(&mut ids, &full, 64, None, pages(0..1), 1, StateSlotId(0));
        let parent = checkpoint(
            &mut ids,
            &full,
            128,
            Some(64),
            pages(0..2),
            1,
            StateSlotId(1),
        );
        let tip = checkpoint(
            &mut ids,
            &full,
            134,
            Some(128),
            pages(0..2),
            0,
            StateSlotId(2),
        );
        written(&mut store, &root, None, 1);
        written(&mut store, &parent, parent.parent(), 2);
        assert_eq!(store.store(&tip).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut Vec::new(), |s| {
            s.parked.contains_key(&tip.key)
        });
        assert!(store.memory.record(&tip.key).unwrap().row.is_none());
        store.thin_rows_for(usize::MAX);
        assert!(store.memory.record(&parent.key).unwrap().row.is_some());
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_covered_endpoint_is_stored_under_the_ancestor_that_covers_it() {
        let Some(directory) = test_directory("composite", "covered-list") else {
            return;
        };
        let mut store = composite(&directory, 18, 0, 1 << 30);
        let full = history(3 * PAGE_TOKENS);
        let mut ids = Ids::new();
        // The Message at 128 tokens is on disk with its row. The prompt-end Endpoint at
        // 130 was never stored. The terminal Endpoint at 133 shares their page.
        let mut message = checkpoint(&mut ids, &full, 128, None, pages(0..2), 2, StateSlotId(1));
        message.capture_role = crate::CaptureRole::Message;
        written(&mut store, &message, None, 1);
        let mut endpoint = checkpoint(
            &mut ids,
            &full,
            133,
            Some(130),
            pages(0..2),
            0,
            StateSlotId(2),
        );
        endpoint.ancestors = vec![full.key_at(130).unwrap(), message.key];
        assert_eq!(store.store(&endpoint).unwrap(), StoreOutcome::Queued);
        assert_eq!(store.outbound[&endpoint.key].parent, Some(message.key));
        assert!(!store.memory.index().node(&endpoint.key).unwrap().row);
        poll_until(&mut store, &mut Vec::new(), |s| {
            !s.outbound.contains_key(&endpoint.key)
        });
        let node = store.disk.index().node(&endpoint.key).unwrap();
        assert_eq!(node.parent, Some(message.key));
        assert!(!node.row);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn a_same_page_endpoint_spills_its_link_and_preserves_the_message_row() {
        let Some(directory) = test_directory("composite", "same-page-spill") else {
            return;
        };
        let mut store = composite(&directory, 18, 0, 1 << 30);
        let full = history(3 * PAGE_TOKENS);
        let mut ids = Ids::new();
        let root = checkpoint(&mut ids, &full, 64, None, pages(0..1), 1, StateSlotId(0));
        let mut anchor = checkpoint(
            &mut ids,
            &full,
            128,
            Some(64),
            pages(0..2),
            1,
            StateSlotId(1),
        );
        anchor.capture_role = crate::CaptureRole::Message;
        let deep = checkpoint(
            &mut ids,
            &full,
            133,
            Some(128),
            pages(0..2),
            0,
            StateSlotId(2),
        );
        let next = checkpoint(
            &mut ids,
            &full,
            192,
            Some(133),
            pages(0..3),
            1,
            StateSlotId(3),
        );

        written(&mut store, &root, None, 1);
        store.disk.index_mut().pin(&root.key).unwrap();
        let (record, bytes) = copy_landed(&mut store, &anchor, anchor.parent(), 2);
        let expected = record_bytes(&store, &record);
        store.memory_stored(anchor.id, anchor.key, Ok(bytes), &mut Vec::new());
        anchor.capture_role = crate::CaptureRole::Anchor;
        assert_eq!(store.store(&anchor).unwrap(), StoreOutcome::Present);
        assert_eq!(store.store(&deep).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut Vec::new(), |s| {
            s.parked.contains_key(&deep.key)
        });
        assert!(store.memory.record(&deep.key).unwrap().row.is_none());
        assert_eq!(store.store(&deep).unwrap(), StoreOutcome::Present);
        store.disk.index_mut().pin(&deep.key).unwrap();
        let (_, bytes) = copy_landed(&mut store, &next, next.parent(), 3);
        store.memory_stored(next.id, next.key, Ok(bytes), &mut Vec::new());
        assert!(store.memory.record(&anchor.key).unwrap().row.is_some());

        for capture in [&anchor, &deep, &next] {
            if store.parked.get(&capture.key).is_some_and(|p| !p.writing) {
                assert_eq!(store.spill(capture.key), Some(capture.key));
            }
            poll_until(&mut store, &mut Vec::new(), |s| {
                !s.outbound.contains_key(&capture.key)
            });
        }
        let anchor_file = store.disk.record(&anchor.key).unwrap();
        let bytes = fs::read(&anchor_file.path).unwrap();
        assert_eq!(bytes.len() as u64, anchor_file.header.length(true));
        assert_eq!(
            Header::decode(&bytes[..4096]).unwrap().capture_role(),
            crate::CaptureRole::Anchor
        );
        assert_eq!(
            &bytes
                [anchor_file.header.page_segment as usize..anchor_file.header.row_segment as usize],
            expected[0]
        );
        assert_eq!(
            &bytes[anchor_file.header.row_segment as usize..],
            expected[1]
        );
        let deep_file = store.disk.record(&deep.key).unwrap();
        assert_eq!(
            fs::metadata(&deep_file.path).unwrap().len(),
            deep_file.header.length(false)
        );
        assert_eq!(store.lookup(&full, 0, 134).unwrap().key, anchor.key);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn thinning_waits_for_a_spill_then_for_the_disk_child_commit() {
        let Some(directory) = test_directory("composite", "thinning-during-spill") else {
            return;
        };
        let mut store = composite(&directory, 18, 0, 1 << 30);
        let full = history(3 * PAGE_TOKENS);
        let mut ids = Ids::new();
        let checkpoints: Vec<_> = (1..=3u32)
            .map(|turn| {
                checkpoint(
                    &mut ids,
                    &full,
                    u64::from(turn) * PAGE_TOKENS,
                    (turn > 1).then(|| u64::from(turn - 1) * PAGE_TOKENS),
                    pages(0..turn),
                    1,
                    StateSlotId(turn),
                )
            })
            .collect();
        let [root, parent, child] = checkpoints.as_slice() else {
            unreachable!()
        };
        written(&mut store, root, None, 1);
        let file_bytes = store
            .disk
            .record(&root.key)
            .unwrap()
            .header
            .length_with_row();
        store.disk.set_limit(3 * file_bytes + 2 * ROW_RECORD);
        // Match `store`'s parent pin for each synthetic copy-out.
        store.disk.index_mut().pin(&root.key).unwrap();
        let (record, bytes) = copy_landed(&mut store, parent, parent.parent(), 2);
        let expected = record_bytes(&store, &record);
        store.memory_stored(parent.id, parent.key, Ok(bytes), &mut Vec::new());
        store.spill(parent.key).unwrap();
        assert!(store.parked[&parent.key].writing);
        store.disk.index_mut().pin(&parent.key).unwrap();
        let (_, bytes) = copy_landed(&mut store, child, child.parent(), 3);
        store.memory_stored(child.id, child.key, Ok(bytes), &mut Vec::new());
        assert_eq!(store.disk.index()[&parent.key].pins(), 1);
        assert!(store.memory.record(&parent.key).unwrap().row.is_some());
        assert_eq!(store.stats().rows_thinned, [0, 0]);
        poll_until(&mut store, &mut Vec::new(), |s| {
            !s.outbound.contains_key(&parent.key)
        });
        assert_eq!(store.stats().store_failed, 0);
        let resident = store.memory.record(&parent.key).unwrap();
        assert!(resident.durable && resident.row.is_none());
        assert_eq!(resident.pages, record.pages);
        assert!(store.disk.index()[&parent.key].ready);
        assert!(store.disk.index()[&parent.key].row);
        assert!(!store.disk.index()[&child.key].ready);
        let record = store.disk.record(&parent.key).unwrap();
        let bytes = fs::read(&record.path).unwrap();
        assert_eq!(&bytes[record.header.row_segment as usize..], expected[1]);
        assert_eq!(store.stats().rows_thinned, [1, 0]);
        if !store.parked[&child.key].writing {
            store.spill(child.key).unwrap();
        }
        assert!(store.parked[&child.key].writing);
        poll_until(&mut store, &mut Vec::new(), |s| {
            !s.disk.index()[&parent.key].row
        });
        assert_eq!(store.stats().store_failed, 0);
        assert_eq!(store.stats().rows_thinned, [1, 1]);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn oversized_chains_stream_without_evicting_retained_records() {
        let Some(directory) = test_directory("composite", "oversized-chain") else {
            return;
        };
        let full = history(10000);
        let mut ids = Ids::new();
        let root = checkpoint(&mut ids, &full, 70 * PAGE_TOKENS, None, pages(0..70), 70, StateSlotId(1));
        let child = checkpoint(
            &mut ids,
            &full,
            140 * PAGE_TOKENS,
            Some(70 * PAGE_TOKENS),
            pages(0..140),
            70,
            StateSlotId(2),
        );
        let mut store = composite(&directory, 192, 4, 1 << 30);
        written(&mut store, &root, None, 1);
        written(&mut store, &child, Some(root.key), 2);
        store.close().unwrap();
        drop(store);

        // Both an oversized record and individually fitting records whose
        // combined chain exceeds retention must use the streaming path.
        for capacity in [66, 100] {
            let mut store = composite(&directory, capacity, 2, 1 << 30);
            let useful_record =
                checkpoint(&mut ids, &full, 100, None, pages(0..1), 1, StateSlotId(1));
            let useful = useful_record.key;
            // Replace the retained copy after reopening the directory.
            let retained = landed(&mut store, useful, useful_record.bucket, 1, 3);
            let bytes = record_bytes(&store, &retained);
            let hit = store.lookup(&full, 0, u64::MAX).unwrap();
            assert_eq!((hit.key, hit.tier, hit.pages), (child.key, Tier::Nvme, 140));
            assert!(!store.retains_chain(&hit.chain));
            store
                .fetch(
                    hit,
                    InboundTicket {
                        key: child.key,
                        pages: pages(200..340),
                        slot: StateSlotId(3),
                    },
                )
                .unwrap();
            assert!(store.inbound.is_empty());
            assert_eq!(store.disk.stats().inbound_in_flight, 1);
            assert_eq!(
                record_bytes(&store, store.memory.record(&useful).unwrap()),
                bytes
            );
            let mut events = Vec::new();
            poll_until(&mut store, &mut events, |store| {
                store.stats().inbound_in_flight == 0
            });
            // Stopped CUDA workers fail the upload after disk I/O; the record
            // remains retriable and no retained slot was borrowed or evicted.
            assert_eq!(fetched(&events), [(child.key, false)]);
            assert_eq!(store.stats().fetch_failed, 1);
            assert_eq!(
                record_bytes(&store, store.memory.record(&useful).unwrap()),
                bytes
            );
            assert!(store.disk.index().nodes().all(|node| !node.pinned()));
            assert!(store.lookup(&full, 0, u64::MAX).is_some());
            store.close().unwrap();
        }
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn can_fetch_gates_streamed_disk_chains_while_allowing_retained_chains() {
        let Some(directory) = test_directory("composite", "can-fetch") else {
            return;
        };
        let large_history = history(10000);
        let mut small_history = PrefixHistory::new(IDENTITY);
        let small_tokens: Vec<u32> = (0..1000u32)
            .map(|t| t.wrapping_add(77).wrapping_mul(2654435761))
            .collect();
        small_history.append(&small_tokens, &[]).unwrap();
        let mut ids = Ids::new();
        let root = checkpoint(
            &mut ids,
            &large_history,
            70 * PAGE_TOKENS,
            None,
            pages(0..70),
            70,
            StateSlotId(1),
        );
        let child = checkpoint(
            &mut ids,
            &large_history,
            140 * PAGE_TOKENS,
            Some(70 * PAGE_TOKENS),
            pages(0..140),
            70,
            StateSlotId(2),
        );
        let small = checkpoint(
            &mut ids,
            &small_history,
            PAGE_TOKENS,
            None,
            pages(150..151),
            1,
            StateSlotId(3),
        );
        let mut store = composite(&directory, 192, 4, 1 << 30);
        written(&mut store, &root, None, 1);
        written(&mut store, &child, Some(root.key), 2);
        written(&mut store, &small, None, 3);
        store.close().unwrap();
        drop(store);

        // `large_hit` (140 pages) exceeds DRAM retention so it streams through `disk`;
        // `small_hit` (1 page) remains retainable even while streamed disk reads hold intake slabs.
        let mut store = composite(&directory, 120, 4, 1 << 30);
        let large_hit = store.lookup(&large_history, 0, u64::MAX).unwrap();
        let small_hit = store.lookup(&small_history, 0, u64::MAX).unwrap();
        assert!(!store.retains_chain(&large_hit.chain));
        assert!(store.retains_chain(&small_hit.chain));
        let large_ticket = InboundTicket {
            key: child.key,
            pages: pages(200..340),
            slot: StateSlotId(4),
        };
        for idx in 0..crate::disk_store::RECORDS_IN_FLIGHT {
            assert!(store.can_fetch(&large_hit), "slot {idx} should be open");
            assert!(store.can_fetch(&small_hit));
            store.fetch(large_hit.clone(), large_ticket.clone()).unwrap();
        }
        assert_eq!(store.inbound_in_flight(), crate::disk_store::RECORDS_IN_FLIGHT);
        assert!(store.retains_chain(&small_hit.chain));
        assert!(!store.can_fetch(&large_hit));
        assert!(store.can_fetch(&small_hit));
        assert!(store.fetch(large_hit.clone(), large_ticket).is_err());

        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |s| {
            s.inbound_in_flight() < crate::disk_store::RECORDS_IN_FLIGHT
        });
        assert!(store.can_fetch(&large_hit));
        poll_until(&mut store, &mut events, |s| s.inbound_in_flight() == 0);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn streamed_store_failure_preserves_ram_and_releases_parent_pins() {
        let Some(directory) = test_directory("composite", "streamed-failure") else {
            return;
        };
        let mut store = composite(&directory, 66, 2, 1 << 30);
        let full = history(5000);
        let mut ids = Ids::new();
        let root = checkpoint(&mut ids, &full, 70 * PAGE_TOKENS, None, pages(0..70), 70, StateSlotId(1));
        let child = checkpoint(
            &mut ids,
            &full,
            72 * PAGE_TOKENS,
            Some(70 * PAGE_TOKENS),
            pages(0..72),
            2,
            StateSlotId(2),
        );
        assert_eq!(store.store(&root).unwrap(), StoreOutcome::Queued);
        assert_eq!(store.disk.stats().outbound_in_flight, 1);
        assert!(store.outbound.is_empty());
        assert_eq!(
            store.memory.pool().free_slots(),
            store.memory.pool().intake_slots() + 72
        );
        assert_eq!(store.store(&child).unwrap(), StoreOutcome::Queued);
        assert_eq!(store.outbound[&child.key].parent, Some(root.key));
        let parent_pins = store.disk.index().node(&root.key).unwrap().pins();
        assert!(parent_pins > 0);
        // Deliver the parent's failure first, while the child's copy is still
        // pending, and verify that its dependency cannot retain a dead parent.
        let mut events = Vec::new();
        let mut transport = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(60);
        while transport.is_empty() {
            assert!(Instant::now() < deadline);
            store.disk.poll_transport(&mut transport).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        for event in transport {
            store.streamed_event(event, &mut events);
        }
        assert_eq!(stored(&events), [(root.key, false)]);
        assert!(store.outbound[&child.key].parent_failed);
        assert_eq!(store.outbound[&child.key].parent, None);
        assert!(!store.disk.index().contains(&root.key));
        poll_until(&mut store, &mut events, |store| {
            store.stats().outbound_in_flight == 0
        });
        assert_eq!(stored(&events), [(root.key, false), (child.key, false)]);
        assert_eq!(store.stats().store_failed, 2);
        assert!(store.memory.index().is_empty());
        assert!(store.disk.index().is_empty());
        assert_eq!(
            store.memory.pool().free_slots(),
            store.memory.pool().intake_slots() + 72
        );
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn retention_planning_accounts_for_pinned_and_incomplete_copies() {
        let Some(directory) = test_directory("composite", "retention-pressure") else {
            return;
        };
        let mut store = composite(&directory, 20, 3, 1 << 30);
        let full = history(2000);
        let mut ids = Ids::new();
        let root = checkpoint(&mut ids, &full, 700, None, pages(0..10), 10, StateSlotId(1));
        written(&mut store, &root, None, 1);
        store.memory.remove_record(&root.key).unwrap();
        let other = full.key_at(1000).unwrap();
        landed(&mut store, other, full.bucket_at(1000).unwrap(), 15, 2);
        let chain = store
            .disk
            .index_mut()
            .lookup_below(&full, 0, u64::MAX, |node| node.ready)
            .unwrap();
        assert!(store.retains_chain(&chain));
        store.memory.pin_record(&other).unwrap();
        assert!(!store.retains_chain(&chain));
        store.memory.unpin_record(&other).unwrap();
        assert!(store.retains_chain(&chain));
        store.memory.remove_record(&other).unwrap();
        store
            .memory
            .allocate_record(other, full.bucket_at(1000).unwrap(), 15, true)
            .unwrap()
            .unwrap();
        assert!(!store.retains_chain(&chain));
        store.memory.complete_record(&other, true).unwrap();
        assert!(store.retains_chain(&chain));
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn new_requires_matching_flat_tiers_and_independent_staged_transfers() {
        let Some(directory) = test_directory("composite", "new") else {
            return;
        };
        let geometry = geometry();
        let transfers = StoppedCopier::shared(&geometry).unwrap();
        let pool = SlabPool::new(
            PAGE_RECORD,
            4 + 2 * 3 + crate::offload::intake_slots(&Layout::new(&geometry).unwrap(), 1),
            crate::offload::intake_slots(&Layout::new(&geometry).unwrap(), 1),
        )
        .unwrap();
        let disk = |identity: [u8; 32], staging: Option<SlabPool>, shared: bool| {
            let disk_transfers = if shared {
                transfers.clone()
            } else {
                StoppedCopier::shared(&geometry).unwrap()
            };
            DiskStore::new(
                crate::testing::directory_lock(&directory).unwrap(),
                identity,
                FINGERPRINT,
                1 << 30,
                geometry.clone(),
                Vec::new(),
                Box::new(Staged::new(
                    staging,
                    disk_transfers,
                    DiskThread::start("flare-offload-disk").unwrap(),
                )),
            )
            .unwrap()
        };
        let flat = || MemoryStore::new_flat(IDENTITY, pool.clone(), transfers.clone()).unwrap();
        let tree = MemoryStore::new(IDENTITY, pool.clone(), transfers.clone()).unwrap();
        assert!(CompositeStore::new(tree, disk(IDENTITY, Some(pool.clone()), false)).is_err());
        assert!(CompositeStore::new(flat(), disk([1; 32], Some(pool.clone()), false)).is_err());
        assert!(CompositeStore::new(flat(), disk(IDENTITY, None, false)).is_err());
        assert!(
            CompositeStore::new(
                flat(),
                disk(
                    IDENTITY,
                    Some(SlabPool::new(PAGE_RECORD, 10, 0).unwrap()),
                    false
                )
            )
            .is_err()
        );
        assert!(CompositeStore::new(flat(), disk(IDENTITY, Some(pool.clone()), true)).is_err());
        let mut store =
            CompositeStore::new(flat(), disk(IDENTITY, Some(pool.clone()), false)).unwrap();
        assert_eq!(
            store.stats(),
            StoreStats {
                slots_total: store.memory.pool().slot_count(),
                intake_slots: store.memory.pool().intake_slots(),
                outbound_rate: INITIAL_MEMORY_RATE,
                inbound_rate: INITIAL_MEMORY_RATE,
                active_inbound_rate: INITIAL_MEMORY_RATE,
                ..StoreStats::default()
            }
        );
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn rejected_disk_endpoint_does_not_hide_a_warm_ancestor() {
        let Some(directory) = test_directory("composite", "cost-fallback") else {
            return;
        };
        let full = history(2000);
        let mut ids = Ids::new();
        let root = checkpoint(&mut ids, &full, 700, None, pages(0..10), 10, StateSlotId(1));
        let child = checkpoint(
            &mut ids,
            &full,
            1300,
            Some(700),
            pages(0..20),
            10,
            StateSlotId(2),
        );
        let mut store = composite(&directory, 32, 4, 1 << 30);
        written(&mut store, &root, None, 1);
        written(&mut store, &child, Some(root.key), 2);
        store.memory.remove_record(&child.key).unwrap();
        let deep = store.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!(deep.key, child.key);
        assert!(!super::super::worth_fetching(&deep, 20e6));
        let warm = store.lookup(&full, 0, deep.consumed_tokens).unwrap();
        assert_eq!((warm.key, warm.tier), (root.key, Tier::Dram));
        assert!(super::super::worth_fetching(&warm, 20e6));
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn store_dedupes_pins_the_parent_and_reports_a_failed_memory_copy() {
        let Some(directory) = test_directory("composite", "store") else {
            return;
        };
        let mut store = composite(&directory, 48, 4, 1 << 30);
        let full = history(2000);
        let mut ids = Ids::new();
        let root = checkpoint(&mut ids, &full, 700, None, pages(0..10), 10, StateSlotId(1));
        written(&mut store, &root, None, 1);
        assert_ne!(store.store(&root).unwrap(), StoreOutcome::Queued);
        assert_eq!(store.stats().store_skipped, 1);

        // A child is shaped by the disk index and holds its parent in place
        // while its memory copy is in flight.
        let child = checkpoint(
            &mut ids,
            &full,
            1300,
            Some(700),
            pages(0..20),
            10,
            StateSlotId(2),
        );
        assert_eq!(store.store(&child).unwrap(), StoreOutcome::Queued);
        assert_ne!(store.store(&child).unwrap(), StoreOutcome::Queued);
        assert_eq!(store.stats().store_skipped, 2);
        assert_eq!(store.stats().outbound_in_flight, 1);
        assert_eq!(store.disk.index().node(&root.key).unwrap().pins(), 1);
        assert_eq!(store.outbound[&child.key].parent, Some(root.key));
        assert_eq!(store.outbound[&child.key].tail_pages, 10);
        assert!(!store.disk.index().contains(&child.key));

        // Without transfer threads the memory copy fails: the event reports
        // it, the parent is released, and nothing is left in either tier.
        let mut events = Vec::new();
        store.poll(&mut events).unwrap();
        assert_eq!(stored(&events), [(child.key, false)]);
        assert!(!store.memory.index().contains(&child.key));
        assert!(!store.disk.index().contains(&child.key));
        assert_eq!(store.disk.index().node(&root.key).unwrap().pins(), 0);
        assert!(store.outbound.is_empty());
        let stats = store.stats();
        assert_eq!(
            (stats.store_failed, stats.stored, stats.outbound_in_flight),
            (1, 1, 0)
        );
        assert_eq!((stats.memory_records, stats.disk_records), (1, 1));

        // A checkpoint whose parent is unknown is planned as a root record
        // holding its whole chain.
        let orphan = checkpoint(
            &mut ids,
            &full,
            1990,
            Some(1500),
            pages(0..31),
            8,
            StateSlotId(3),
        );
        assert_eq!(store.store(&orphan).unwrap(), StoreOutcome::Queued);
        assert_eq!(store.outbound[&orphan.key].parent, None);
        assert_eq!(store.outbound[&orphan.key].tail_pages, 31);
        store.poll(&mut events).unwrap();

        let mut short = checkpoint(&mut ids, &full, 1000, None, pages(0..3), 3, StateSlotId(1));
        short.tail_pages = 15;
        assert!(store.store(&short).is_err());
        assert_eq!(store.stats().store_failed, 3);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn a_spilled_root_keeps_every_offered_ancestor_for_the_pool_put() {
        let Some(directory) = test_directory("composite", "published-parent") else {
            return;
        };
        let mut store = composite(&directory, 48, 4, 1 << 30);
        let full = history(2000);
        let mut ids = Ids::new();
        // No ancestor is indexed in either tier, so the record is a root; the pool put
        // still names every offered ancestor as a candidate, so the whole list must
        // reach the disk index, nearest first.
        let mut root = checkpoint(
            &mut ids,
            &full,
            1990,
            Some(1500),
            pages(0..31),
            8,
            StateSlotId(1),
        );
        let offered = [1500, 1200, 400].map(|tokens| full.key_at(tokens).unwrap());
        root.ancestors = offered.to_vec();
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
        assert_eq!(store.store(&root).unwrap(), StoreOutcome::Queued);
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&root.key));
        assert_eq!(store.memory.index().ancestor_keys(&root.key), offered);
        assert_eq!(store.disk.index().ancestor_keys(&root.key), offered);
        store.spill(root.key);
        poll_until(&mut store, &mut events, |s| s.outbound.is_empty());
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn composite_counts_root_and_deeper_link_copies() {
        let Some(directory) = test_directory("composite", "deeper-link") else {
            return;
        };
        let mut store = composite(&directory, 16, 4, 1 << 30);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
        let full = history(256);
        let mut ids = Ids::new();
        let root = checkpoint(&mut ids, &full, 128, None, pages(0..2), 2, StateSlotId(1));
        let mut child = checkpoint(&mut ids, &full, 192, Some(130), pages(0..3), 1, StateSlotId(2));
        child.ancestors.push(root.key);
        let mut events = Vec::new();
        for publication in [&root, &child] {
            assert_eq!(store.store(publication).unwrap(), StoreOutcome::Queued);
            poll_until(&mut store, &mut events, |s| s.disk.index().contains(&publication.key));
        }
        let stats = store.stats();
        assert_eq!(stats.root_records[0], [1, 0]);
        assert_eq!(stats.root_pages[0], [2, 0]);
        assert_eq!(stats.deeper_link_records[0], 1);
        assert_eq!(stats.deeper_link_pages[0], 1);
        let node = &store.disk.index()[&child.key];
        assert_eq!(node.parent, Some(root.key));
        assert_eq!(node.published_ancestors, [full.key_at(130).unwrap()]);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn spilling_reserves_the_file_and_marks_the_memory_copy_durable() {
        let Some(directory) = test_directory("composite", "write-through") else {
            return;
        };
        let mut store = composite(&directory, 48, 4, 1 << 30);
        let full = history(2000);
        let mut ids = Ids::new();
        let root = checkpoint(&mut ids, &full, 700, None, pages(0..10), 10, StateSlotId(1));
        let (record, bytes) = copy_landed(&mut store, &root, None, 1);
        let mut events = Vec::new();
        store.memory_stored(root.id, root.key, Ok(bytes), &mut events);
        store.spill(root.key);
        match &events[..] {
            [
                StoreEvent::Stored {
                    checkpoint,
                    key,
                    result,
                },
            ] => {
                assert_eq!((*checkpoint, *key), (root.id, root.key));
                assert_eq!(*result.as_ref().unwrap(), bytes);
            }
            other => panic!("unexpected events {other:?}"),
        }
        events.clear();
        let node = store.disk.index().node(&root.key).unwrap();
        assert!(!node.ready && node.pinned() && node.row);
        assert_eq!(node.location.header.tail_pages, 10);
        assert!(store.outbound[&root.key].write.is_some());
        assert_eq!(store.jobs.len(), 1);

        // While the write is in flight the record matches lookups from memory.
        let hit = store.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!((hit.key, hit.tier, hit.pages), (root.key, Tier::Dram, 10));
        assert_eq!(hit.bytes, 10 * PAGE_RECORD + ROW_RECORD);
        assert!((hit.estimated_seconds - hit.bytes as f64 / INITIAL_MEMORY_RATE).abs() < 1e-12);
        assert!(store.lookup(&history(300), 0, u64::MAX).is_none());
        assert_eq!((store.stats().lookups, store.stats().hits), (2, 1));

        poll_until(&mut store, &mut events, |store| store.outbound.is_empty());
        assert!(events.is_empty(), "{events:?}");
        let node = store.disk.index().node(&root.key).unwrap();
        assert!(node.ready && !node.pinned());
        let header = node.location.header.clone();
        let path = directory.join(record::file_name(&root.key));
        assert_eq!(fs::metadata(&path).unwrap().len(), header.length_with_row());
        assert!(!directory.join(record::temporary_name(&root.key)).exists());
        assert!(store.memory.record(&root.key).unwrap().durable);
        assert!(store.jobs.is_empty());
        let stats = store.stats();
        assert_eq!(
            (stats.stored, stats.bytes_out, stats.store_failed),
            (1, bytes, 0)
        );
        assert_eq!((stats.memory_records, stats.disk_records), (1, 1));
        assert_eq!(stats.memory_bytes, 13 * PAGE_RECORD);
        assert_eq!(stats.disk_bytes, header.length_with_row());
        assert_eq!(stats.outbound_in_flight, 0);

        // The file holds the slot bytes: every page record and the row.
        let file = fs::read(&path).unwrap();
        let slots = record_bytes(&store, &record);
        for (index, page) in slots[..10].iter().enumerate() {
            let start = (header.page_segment + index as u64 * PAGE_RECORD) as usize;
            assert!(
                file[start..start + PAGE_RECORD as usize] == page[..],
                "page {index}"
            );
        }
        let row = header.row_segment as usize;
        assert!(file[row..row + ROW_RECORD as usize] == slots[10][..]);

        // An infeasible record is refused before copying.
        let small_directory = directory.join("small");
        fs::create_dir(&small_directory).unwrap();
        let mut small = composite(&small_directory, 32, 4, 1);
        let big = checkpoint(
            &mut ids,
            &full,
            1300,
            None,
            pages(0..20),
            20,
            StateSlotId(2),
        );
        assert_eq!(small.store(&big).unwrap(), StoreOutcome::Oversize);
        assert_eq!(small.stats().memory_records, 0);
        assert_eq!(small.stats().disk_records, 0);
        assert_eq!(small.stats().bytes_out, 0);
        small.close().unwrap();
        drop(small);

        // A parent that left the disk index fails the child, whose memory copy
        // holds only its tail pages.
        let child = checkpoint(
            &mut ids,
            &full,
            1300,
            Some(700),
            pages(0..20),
            10,
            StateSlotId(2),
        );
        let missing = full.key_at(1000).unwrap();
        let (_, bytes) = copy_landed(&mut store, &child, Some(missing), 3);
        store.memory_stored(child.id, child.key, Ok(bytes), &mut events);
        assert_eq!(stored(&events), [(child.key, false)]);
        events.clear();
        assert!(!store.memory.index().contains(&child.key));
        assert_eq!(store.stats().store_failed, 1);

        // A failed memory copy only counts; the memory store removed its record.
        store.outbound.insert(
            child.key,
            Outbound {
                parent: Some(root.key),
                memory_parent: None,
                bucket: child.bucket,
                tail_pages: 10,
                prefill_saved_ns: 0,
                parent_failed: false,
                write: None,
            },
        );
        store.disk.index_mut().pin(&root.key).unwrap();
        store.memory_stored(
            child.id,
            child.key,
            Err(invalid("copy engine fault")),
            &mut events,
        );
        assert_eq!(stored(&events), [(child.key, false)]);
        events.clear();
        assert_eq!(store.disk.index().node(&root.key).unwrap().pins(), 0);
        assert_eq!(store.stats().store_failed, 2);

        // Under its parent the child is written as a child record.
        let (_, child_bytes) = written(&mut store, &child, Some(root.key), 4);
        let node = store.disk.index().node(&child.key).unwrap();
        assert_eq!(node.parent, Some(root.key));
        assert_eq!(node.location.header.parent, Some(root.key));
        assert_eq!(node.tail_pages, 10);
        assert_eq!(store.memory.index().node(&child.key).unwrap().parent, None);
        let hit = store.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!(hit.chain.nodes, [root.key, child.key]);
        assert_eq!(hit.tier, Tier::Dram);
        let stats = store.stats();
        // Copy-out bytes count every landed memory copy: the root, the child
        // whose parent was missing, and the child written under its parent.
        assert_eq!(
            (stats.stored, stats.bytes_out),
            (2, bytes + bytes + child_bytes)
        );
        assert!(stats.outbound_rate > 0.0);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn a_failed_disk_write_removes_the_memory_copy_and_fails_waiting_children() {
        let Some(directory) = test_directory("composite", "write-failure") else {
            return;
        };
        let mut store = composite(&directory, 16, 4, 1 << 30);
        let full = history(2000);
        let mut ids = Ids::new();
        let root = checkpoint(&mut ids, &full, 700, None, pages(0..10), 10, StateSlotId(1));
        let child = checkpoint(
            &mut ids,
            &full,
            1300,
            Some(700),
            pages(0..20),
            10,
            StateSlotId(2),
        );
        let blocked = directory.join(record::temporary_name(&root.key));
        fs::create_dir(&blocked).unwrap();
        let (_, bytes) = copy_landed(&mut store, &root, None, 1);
        let mut events = Vec::new();
        store.memory_stored(root.id, root.key, Ok(bytes), &mut events);
        store.spill(root.key);
        assert_eq!(stored(&events), [(root.key, true)]);
        events.clear();
        // The child's copy-out is in flight under the root: it holds the root pinned.
        store.outbound.insert(
            child.key,
            Outbound {
                parent: Some(root.key),
                memory_parent: None,
                bucket: child.bucket,
                tail_pages: 10,
                prefill_saved_ns: 0,
                parent_failed: false,
                write: None,
            },
        );
        store.disk.index_mut().pin(&root.key).unwrap();
        assert_eq!(store.disk.index().node(&root.key).unwrap().pins(), 2);

        poll_until(&mut store, &mut events, |store| {
            store.parked[&root.key].failures == 1
        });
        store.spill(root.key);
        poll_until(&mut store, &mut events, |store| {
            !store.outbound.contains_key(&root.key)
        });
        assert!(events.is_empty(), "{events:?}");
        assert!(!store.memory.index().contains(&root.key));
        assert!(!store.disk.index().contains(&root.key));
        assert!(!directory.join(record::file_name(&root.key)).exists());
        assert!(blocked.is_dir());
        let stats = store.stats();
        assert_eq!(
            (stats.store_failed, stats.stored, stats.store_skipped),
            (1, 0, 0)
        );
        assert_eq!(
            (stats.memory_records, stats.disk_records, stats.disk_bytes),
            (0, 0, 0)
        );
        assert_eq!(stats.outbound_in_flight, 1);
        let waiting = &store.outbound[&child.key];
        assert!(waiting.parent_failed && waiting.parent.is_none());
        fs::remove_dir(&blocked).unwrap();

        // The child's copy lands without a parent to extend: it fails too.
        let record = landed(&mut store, child.key, child.bucket, 10, 2);
        assert_eq!(record.pages.len(), 10);
        store.memory_stored(child.id, child.key, Ok(bytes), &mut events);
        assert_eq!(stored(&events), [(child.key, false)]);
        assert!(!store.memory.index().contains(&child.key));
        assert!(store.outbound.is_empty());
        assert_eq!(store.stats().store_failed, 2);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn read_through_restores_a_file_into_memory_before_the_upload() {
        let Some(directory) = test_directory("composite", "read-through") else {
            return;
        };
        let mut store = composite(&directory, 48, 4, 1 << 30);
        let full = history(2000);
        let mut ids = Ids::new();
        let root = checkpoint(&mut ids, &full, 700, None, pages(0..10), 10, StateSlotId(1));
        let (record, _) = written(&mut store, &root, None, 1);
        let original = record_bytes(&store, &record);
        store.memory.remove_record(&root.key).unwrap();
        assert_eq!(store.stats().memory_records, 0);

        // The hit comes from disk and is priced for the file read plus the upload.
        let hit = store.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!((hit.key, hit.tier, hit.pages), (root.key, Tier::Nvme, 10));
        let bytes = 10 * PAGE_RECORD + ROW_RECORD;
        assert_eq!(hit.bytes, bytes);
        let expected = bytes as f64 / INITIAL_STAGED_DISK_RATE + bytes as f64 / INITIAL_MEMORY_RATE;
        assert!((hit.estimated_seconds - expected).abs() < 1e-12);
        let ticket = |pages: u32, slot: u32| InboundTicket {
            key: root.key,
            pages: (100..100 + pages).map(PageId).collect(),
            slot: StateSlotId(slot),
        };

        // Refusals leave no pins and no memory allocation behind.
        assert!(store.fetch(hit.clone(), ticket(9, 2)).is_err());
        let mut wrong = ticket(10, 2);
        wrong.key = full.key_at(300).unwrap();
        assert!(store.fetch(hit.clone(), wrong).is_err());
        let mut hollow = hit.clone();
        hollow.chain.nodes.clear();
        assert!(store.fetch(hollow, ticket(10, 2)).is_err());
        let mut stranger = hit.clone();
        stranger.chain.nodes[0] = full.key_at(300).unwrap();
        assert!(store.fetch(stranger, ticket(10, 2)).is_err());
        assert!(!store.disk.index().node(&root.key).unwrap().pinned());
        assert!(!store.memory.index().contains(&root.key));
        assert!(store.inbound.is_empty());

        // The fetch pins the file, allocates slots, and reads the record.
        store.fetch(hit.clone(), ticket(10, 2)).unwrap();
        assert!(store.fetch(hit.clone(), ticket(10, 3)).is_err());
        assert_eq!(store.stats().inbound_in_flight, 1);
        assert_eq!(store.disk.index().node(&root.key).unwrap().pins(), 1);
        let node = store.memory.index().node(&root.key).unwrap();
        assert!(!node.ready && node.pinned());
        assert_eq!(node.location.pages.len(), 10);
        assert!(node.location.row.is_some());
        assert_eq!(store.jobs.len(), 1);
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |store| {
            !store.inbound.is_empty() && store.jobs.is_empty()
        });
        // The copy is complete and resident; the upload fails without
        // transfer threads, which the event reports once.
        poll_until(&mut store, &mut events, |store| store.inbound.is_empty());
        assert_eq!(fetched(&events), [(root.key, false)]);
        let node = store.memory.index().node(&root.key).unwrap();
        assert!(node.ready && !node.pinned() && node.location.durable);
        assert_eq!(record_bytes(&store, &node.location), original);
        assert!(!store.disk.index().node(&root.key).unwrap().pinned());
        let stats = store.stats();
        assert_eq!(
            (stats.fetched, stats.fetch_failed, stats.inbound_in_flight),
            (0, 1, 0)
        );
        assert!(stats.inbound_rate > 0.0);
        assert!(store.disk_inbound_rate.get() != INITIAL_STAGED_DISK_RATE);

        // Resident again, the record is a memory hit whose upload is handed
        // to the memory store at once; without transfer threads that upload
        // fails before `fetch` returns, leaving only the composite's pin.
        let hit = store.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!(hit.tier, Tier::Dram);
        store.fetch(hit, ticket(10, 2)).unwrap();
        assert!(store.inbound[&root.key].uploading);
        assert_eq!(store.memory.index().node(&root.key).unwrap().pins(), 1);
        assert!(!store.disk.index().node(&root.key).unwrap().pinned());
        events.clear();
        poll_until(&mut store, &mut events, |store| store.inbound.is_empty());
        assert_eq!(fetched(&events), [(root.key, false)]);
        assert!(!store.memory.index().node(&root.key).unwrap().pinned());
        assert_eq!(store.stats().fetch_failed, 2);

        // A row-less ancestor copy gives way to a fresh read when the record
        // is the endpoint, and a chain mixes resident and read records.
        let child = checkpoint(
            &mut ids,
            &full,
            1300,
            Some(700),
            pages(0..20),
            10,
            StateSlotId(2),
        );
        written(&mut store, &child, Some(root.key), 2);
        store.memory.remove_record(&root.key).unwrap();
        let partial = store
            .memory
            .allocate_record(root.key, root.bucket, 10, false)
            .unwrap()
            .unwrap();
        assert!(partial.row.is_none());
        store.memory.complete_record(&root.key, true).unwrap();
        let hit = store.lookup(&history(700), 0, u64::MAX).unwrap();
        assert_eq!((hit.key, hit.tier), (root.key, Tier::Nvme));
        store.fetch(hit, ticket(10, 2)).unwrap();
        let node = store.memory.index().node(&root.key).unwrap();
        assert!(!node.ready && node.location.row.is_some());
        events.clear();
        poll_until(&mut store, &mut events, |store| store.inbound.is_empty());
        assert_eq!(fetched(&events), [(root.key, false)]);
        assert_eq!(
            record_bytes(&store, store.memory.record(&root.key).unwrap()),
            original
        );

        let hit = store.lookup(&full, 500, u64::MAX).unwrap();
        assert_eq!(hit.chain.nodes, [root.key, child.key]);
        assert_eq!(
            (hit.chain.skip_pages, hit.pages, hit.tier),
            (7, 13, Tier::Dram)
        );
        store.memory.remove_record(&child.key).unwrap();
        let hit = store.lookup(&full, 500, u64::MAX).unwrap();
        assert_eq!(hit.tier, Tier::Nvme);
        let expected = (10 * PAGE_RECORD + ROW_RECORD) as f64 / store.disk_inbound_rate.get()
            + hit.bytes as f64 / store.memory.active_inbound_rate();
        assert!((hit.estimated_seconds - expected).abs() < 1e-9);
        store
            .fetch(
                hit,
                InboundTicket {
                    key: child.key,
                    pages: (100..113).map(PageId).collect(),
                    slot: StateSlotId(3),
                },
            )
            .unwrap();
        assert_eq!(store.memory.index().node(&root.key).unwrap().pins(), 1);
        assert_eq!(store.disk.index().node(&child.key).unwrap().pins(), 1);
        assert!(!store.disk.index().node(&root.key).unwrap().pinned());
        events.clear();
        poll_until(&mut store, &mut events, |store| store.inbound.is_empty());
        assert_eq!(fetched(&events), [(child.key, false)]);
        assert!(store.memory.record(&child.key).unwrap().durable);
        assert!(store.memory.index().nodes().all(|node| !node.pinned()));
        assert!(store.disk.index().nodes().all(|node| !node.pinned()));
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn a_slow_disk_read_does_not_refuse_disk_restores_for_good() {
        let Some(directory) = test_directory("composite", "slow-read-recovers") else {
            return;
        };
        let mut store = composite(&directory, 32, 4, 1 << 30);
        let full = history(1280);
        let mut ids = Ids::new();
        let root = checkpoint(&mut ids, &full, 640, None, pages(0..10), 10, StateSlotId(1));
        written(&mut store, &root, None, 1);
        store.memory.remove_record(&root.key).unwrap();
        let seeded = store.lookup(&full, 0, u64::MAX).unwrap().estimated_seconds;
        // The only disk read so far ran under contention.
        store.disk_inbound_rate.observe(1 << 20, Duration::from_secs(5));
        let slow = store.lookup(&full, 0, u64::MAX).unwrap().estimated_seconds;
        assert!(slow > 1000.0 * seeded, "{slow} vs {seeded}");
        // Refused restores read nothing; the estimate recovers on its own.
        store.disk_inbound_rate.age(Duration::from_secs(200));
        let later = store.lookup(&full, 0, u64::MAX).unwrap().estimated_seconds;
        assert!(later < 2.0 * seeded, "{later} vs {seeded}");
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn parallel_disk_reads_are_timed_as_one_fetch() {
        let Some(directory) = test_directory("composite", "parallel-read-rate") else {
            return;
        };
        let mut store = composite(&directory, 32, 4, 1 << 30);
        let full = history(1280);
        let mut ids = Ids::new();
        let root = checkpoint(&mut ids, &full, 640, None, pages(0..10), 10, StateSlotId(1));
        let child = checkpoint(
            &mut ids,
            &full,
            1280,
            Some(640),
            pages(0..20),
            10,
            StateSlotId(2),
        );
        written(&mut store, &root, None, 1);
        written(&mut store, &child, Some(root.key), 2);
        for key in [root.key, child.key] {
            store.memory.remove_record(&key).unwrap();
        }
        let hit = store.lookup(&full, 0, u64::MAX).unwrap();
        store
            .fetch(
                hit,
                InboundTicket {
                    key: child.key,
                    pages: pages(100..120),
                    slot: StateSlotId(3),
                },
            )
            .unwrap();
        assert_eq!(store.inbound[&child.key].reads, 2);
        // Give both outstanding reads the same measured wall interval.
        let started = Instant::now() - Duration::from_secs(1);
        store.inbound.get_mut(&child.key).unwrap().disk_started = Some(started);
        let before = started.elapsed();
        poll_until(&mut store, &mut Vec::new(), |s| s.jobs.is_empty());
        let bytes = (20 * PAGE_RECORD + ROW_RECORD) as f64;
        assert!(store.disk_inbound_rate.get() >= bytes / started.elapsed().as_secs_f64());
        assert!(store.disk_inbound_rate.get() <= bytes / before.as_secs_f64());
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_fetch_attaches_to_a_record_another_fetch_is_reading() {
        let Some(directory) = test_directory("composite", "attach") else {
            return;
        };
        let mut store = composite(&directory, 16, 4, 1 << 30);
        let full = history(400);
        let mut branch = history(133);
        branch.append(&[5; 100], &[]).unwrap();
        let mut ids = Ids::new();
        let root = checkpoint(&mut ids, &full, 133, None, pages(0..2), 2, StateSlotId(1));
        let left = checkpoint(
            &mut ids,
            &full,
            197,
            Some(133),
            pages(0..3),
            1,
            StateSlotId(2),
        );
        let right = checkpoint(
            &mut ids,
            &branch,
            197,
            Some(133),
            pages(0..3),
            1,
            StateSlotId(3),
        );
        written(&mut store, &root, None, 1);
        written(&mut store, &left, Some(root.key), 2);
        written(&mut store, &right, Some(root.key), 3);
        for key in [root.key, left.key, right.key] {
            store.memory.remove_record(&key).unwrap();
        }
        let ticket = |key, slot| InboundTicket {
            key,
            pages: (100..103).map(PageId).collect(),
            slot: StateSlotId(slot),
        };
        let first = store.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!(first.chain.nodes, [root.key, left.key]);
        store.fetch(first, ticket(left.key, 1)).unwrap();
        let second = store.lookup(&branch, 0, u64::MAX).unwrap();
        assert_eq!(second.chain.nodes, [root.key, right.key]);
        store.fetch(second, ticket(right.key, 2)).unwrap();
        assert!(matches!(
            store.inbound[&right.key].nodes[0].state,
            NodeState::Waiting
        ));
        assert!(matches!(
            store.inbound[&right.key].nodes[1].state,
            NodeState::Reading
        ));
        assert_eq!(store.disk.index().node(&root.key).unwrap().pins(), 2);
        assert_eq!(store.memory.index().node(&root.key).unwrap().pins(), 1);

        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |store| store.inbound.is_empty());
        let mut outcomes = fetched(&events);
        outcomes.sort_by_key(|(key, _)| key.digest);
        let mut expected = vec![(left.key, false), (right.key, false)];
        expected.sort_by_key(|(key, _)| key.digest);
        assert_eq!(outcomes, expected);
        for key in [root.key, left.key, right.key] {
            let node = store.memory.index().node(&key).unwrap();
            assert!(node.ready && !node.pinned() && node.location.durable);
            assert!(!store.disk.index().node(&key).unwrap().pinned());
        }
        assert_eq!(store.stats().memory_records, 3);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn disk_eviction_removes_memory_copies_once_their_pins_are_released() {
        let Some(directory) = test_directory("composite", "eviction") else {
            return;
        };
        let full = history(4000);
        let mut ids = Ids::new();
        // Record files of 10, 20, 31, and 15 pages: a header block, a checksum
        // block, the page records, and the row record.
        let file_bytes = |pages: u64| 2 * 4096 + pages * PAGE_RECORD + ROW_RECORD;
        let limit = 900_000 + 2 * (ROW_RECORD - 4096);
        assert!(file_bytes(10) + file_bytes(20) <= limit);
        assert!(file_bytes(10) + file_bytes(20) + file_bytes(31) > limit);
        assert!(file_bytes(20) + file_bytes(31) <= limit);
        assert!(file_bytes(20) + file_bytes(31) + file_bytes(15) > limit);
        assert!(file_bytes(31) + file_bytes(15) <= limit);
        let mut store = composite(&directory, 80, 8, limit);
        let first = checkpoint(&mut ids, &full, 700, None, pages(0..10), 10, StateSlotId(1));
        let second = checkpoint(
            &mut ids,
            &full,
            1300,
            None,
            pages(0..20),
            20,
            StateSlotId(2),
        );
        let third = checkpoint(
            &mut ids,
            &full,
            1990,
            None,
            pages(0..31),
            31,
            StateSlotId(3),
        );
        let fourth = checkpoint(
            &mut ids,
            &full,
            1000,
            None,
            pages(0..15),
            15,
            StateSlotId(4),
        );
        let mut events = Vec::new();

        // Both records fit; the third evicts the oldest, whose memory copy
        // goes with its file.
        written(&mut store, &first, None, 1);
        written(&mut store, &second, None, 2);
        assert_eq!(store.disk.used(), file_bytes(10) + file_bytes(20));
        let (_, bytes) = copy_landed(&mut store, &third, None, 3);
        store.memory_stored(third.id, third.key, Ok(bytes), &mut events);
        store.spill(third.key);
        assert_eq!(stored(&events), [(third.key, true)]);
        events.clear();
        assert!(!store.disk.index().contains(&first.key));
        assert!(!store.memory.index().contains(&first.key));
        assert!(store.disk.index().contains(&second.key));
        assert!(store.memory.index().contains(&second.key));
        poll_until(&mut store, &mut events, |store| store.outbound.is_empty());
        assert!(!directory.join(record::file_name(&first.key)).exists());
        assert!(store.memory.record(&third.key).unwrap().durable);

        // A pinned memory copy outlives its file until the pin is released.
        store.memory.pin_record(&second.key).unwrap();
        let (_, bytes) = copy_landed(&mut store, &fourth, None, 4);
        store.memory_stored(fourth.id, fourth.key, Ok(bytes), &mut events);
        store.spill(fourth.key);
        assert_eq!(stored(&events), [(fourth.key, true)]);
        events.clear();
        assert!(!store.disk.index().contains(&second.key));
        assert!(store.memory.index().contains(&second.key));
        assert_eq!(store.stale, HashSet::from([second.key]));
        assert_eq!(
            store.lookup(&history(1300), 0, u64::MAX).unwrap().key,
            fourth.key
        );
        store.poll(&mut events).unwrap();
        assert!(store.memory.index().contains(&second.key));
        store.memory.unpin_record(&second.key).unwrap();
        poll_until(&mut store, &mut events, |store| store.stale.is_empty());
        assert!(!store.memory.index().contains(&second.key));
        poll_until(&mut store, &mut events, |store| store.outbound.is_empty());
        assert!(events.is_empty(), "{events:?}");
        let stats = store.stats();
        assert_eq!(
            (stats.memory_records, stats.disk_records, stats.stored),
            (2, 2, 4)
        );
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn sigkill_during_restore_preserves_committed_records() {
        use std::io::{BufRead, Write};
        use std::os::unix::process::ExitStatusExt;
        use std::process::{Command, Stdio};

        const CHILD_DIR: &str = "FLARE_TEST_COMPOSITE_CRASH_DIRECTORY";
        if let Some(directory) = std::env::var_os(CHILD_DIR) {
            let directory = Path::new(&directory);
            let mut store = composite(directory, 48, 4, 1 << 30);
            let full = history(2000);
            let mut ids = Ids::new();
            let root = checkpoint(&mut ids, &full, 700, None, pages(0..10), 10, StateSlotId(1));
            let child = checkpoint(
                &mut ids,
                &full,
                1500,
                Some(700),
                pages(0..23),
                13,
                StateSlotId(2),
            );
            written(&mut store, &root, None, 1);
            written(&mut store, &child, Some(root.key), 2);
            store.memory.remove_record(&root.key).unwrap();
            store.memory.remove_record(&child.key).unwrap();
            // An interrupted write has not been renamed to a checkpoint file.
            let pending = full.key_at(1800).unwrap();
            fs::write(
                directory.join(record::temporary_name(&pending)),
                b"partial write",
            )
            .unwrap();
            let hit = store.lookup(&full, 0, u64::MAX).unwrap();
            assert_eq!(hit.key, child.key);
            store
                .fetch(
                    hit,
                    InboundTicket {
                        key: child.key,
                        pages: pages(100..123),
                        slot: StateSlotId(3),
                    },
                )
                .unwrap();
            assert_eq!(store.inbound.len(), 1);
            assert!(store.disk.index().node(&root.key).unwrap().pinned());
            assert!(store.disk.index().node(&child.key).unwrap().pinned());
            println!("restore-started");
            std::io::stdout().flush().unwrap();
            // The parent kills us with reads outstanding; no store close or Drop runs.
            let mut line = String::new();
            std::io::stdin().read_line(&mut line).unwrap();
            panic!("expected SIGKILL");
        }

        let Some(directory) = test_directory("composite", "sigkill") else {
            return;
        };
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "composite::tests::sigkill_during_restore_preserves_committed_records",
                "--nocapture",
            ])
            .env(CHILD_DIR, &directory)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let (send, receive) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            let ready = std::io::BufReader::new(stdout)
                .lines()
                .any(|line| line.unwrap().contains("restore-started"));
            let _ = send.send(ready);
        });
        let ready = receive.recv_timeout(Duration::from_secs(60));
        child.kill().unwrap();
        let status = child.wait().unwrap();
        reader.join().unwrap();
        assert!(ready.unwrap());
        assert_eq!(status.signal(), Some(libc::SIGKILL));

        let full = history(2000);
        let root = full.key_at(700).unwrap();
        let endpoint = full.key_at(1500).unwrap();
        let pending = directory.join(record::temporary_name(&full.key_at(1800).unwrap()));
        assert!(pending.exists());
        let before: Vec<_> = [root, endpoint]
            .map(|key| {
                let path = directory.join(record::file_name(&key));
                (path.clone(), fs::read(path).unwrap())
            })
            .into();
        // The killed process's directory lock and read pins do not survive it.
        let mut store = composite(&directory, 48, 4, 1 << 30);
        assert!(!pending.exists());
        assert_eq!(store.stats().disk_records, 2);
        for (path, bytes) in &before {
            assert_eq!(&fs::read(path).unwrap(), bytes);
        }
        let hit = store.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!((hit.key, hit.tier, hit.pages), (endpoint, Tier::Nvme, 23));
        store
            .fetch(
                hit,
                InboundTicket {
                    key: endpoint,
                    pages: pages(100..123),
                    slot: StateSlotId(3),
                },
            )
            .unwrap();
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |store| store.inbound.is_empty());
        // The CPU fixture stops the GPU upload; the verified disk reads still fill RAM.
        assert_eq!(fetched(&events), [(endpoint, false)]);
        for key in [root, endpoint] {
            let node = store.disk.index().node(&key).unwrap();
            let file = fs::read(&node.location.path).unwrap();
            let header = &node.location.header;
            let memory = record_bytes(&store, store.memory.record(&key).unwrap());
            for (index, page) in memory[..header.tail_pages as usize].iter().enumerate() {
                let start = header.page_segment as usize + index * PAGE_RECORD as usize;
                assert_eq!(page, &file[start..start + PAGE_RECORD as usize]);
            }
            let start = header.row_segment as usize;
            let record = store.memory.record(&key).unwrap();
            if record.row.is_some() {
                assert_eq!(
                    memory.last().unwrap(),
                    &file[start..start + ROW_RECORD as usize]
                );
            }
        }
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn staged_starvation_does_not_block_memory_spill_or_eviction() {
        let Some(directory) = test_directory("composite", "staged-starvation") else {
            return;
        };
        let mut store = composite(&directory, 6, 4, 1 << 30);
        let full = history(2000);
        let mut ids = Ids::new();
        let root = checkpoint(
            &mut ids,
            &full,
            15 * PAGE_TOKENS,
            None,
            pages(0..15),
            15,
            StateSlotId(1),
        );
        let (record, bytes) = copy_landed(&mut store, &root, None, 1);
        let expected = record_bytes(&store, &record);
        let mut events = Vec::new();
        store.memory_stored(root.id, root.key, Ok(bytes), &mut events);
        let staging = store
            .memory
            .pool()
            .allocate(store.memory.pool().intake_slots())
            .unwrap();
        assert_eq!(store.memory.pool().free_slots(), 0);
        assert_eq!(store.staged().unwrap().pool().unwrap().free_slots(), 0);

        let blocked = full.key_at(128).unwrap();
        let header = Header::new(
            &geometry(),
            IDENTITY,
            FINGERPRINT,
            blocked,
            None,
            full.bucket_at(128).unwrap(),
            2,
            std::time::SystemTime::now(),
        )
        .unwrap();
        store
            .staged()
            .unwrap()
            .store_pages(
                JobId(u64::MAX),
                header,
                directory.join(record::temporary_name(&blocked)),
                directory.join(record::file_name(&blocked)),
                pages(100..102),
                StateSlotId(2),
                false,
            )
            .unwrap();
        assert_eq!(store.staged().unwrap().in_flight(), (1, 0));
        // Spill reads the resident record directly, even with staging out of slots.
        store.spill(root.key);
        poll_until(&mut store, &mut events, |store| store.jobs.is_empty());
        assert!(store.memory.record(&root.key).unwrap().durable);
        assert_eq!(store.staged().unwrap().in_flight(), (1, 0));
        let file = fs::read(directory.join(record::file_name(&root.key))).unwrap();
        let header = &store.disk.index().node(&root.key).unwrap().location.header;
        for (index, page) in expected[..15].iter().enumerate() {
            let start = header.page_segment as usize + index * PAGE_RECORD as usize;
            assert_eq!(&file[start..start + PAGE_RECORD as usize], page);
        }
        let start = header.row_segment as usize;
        assert_eq!(
            &file[start..start + ROW_RECORD as usize],
            expected.last().unwrap()
        );
        store.memory.pool().release(staging);
        // On-demand eviction can release memory without advancing the staged job.
        let next = full.key_at(64).unwrap();
        assert!(
            store
                .memory
                .allocate_record(next, full.bucket_at(64).unwrap(), 1, true)
                .unwrap()
                .is_some()
        );
        assert!(store.memory.record(&root.key).is_none());
        store.memory.complete_record(&next, false).unwrap();
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn direct_fetch_finishes_with_the_warm_pool_full_of_clean_records() {
        let Some(directory) = test_directory("composite", "clean-pool-fetch") else {
            return;
        };
        let (copier, gpu) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        let mut store = composite_with_intake(
            &directory,
            9,
            2,
            1 << 30,
            Default::default(),
            5,
            Some(copier),
        );
        let full = history(2000);
        let mut ids = Ids::new();
        let target = checkpoint(&mut ids, &full, 128, None, pages(0..2), 2, StateSlotId(1));
        let (record, _) = written(&mut store, &target, None, 1);
        let expected = record_bytes(&store, &record);
        store.memory.remove_record(&target.key).unwrap();
        let mut warm = Vec::new();
        for salt in 1..=3 {
            let checkpoint = parked_root(&mut store, &mut ids, salt, 128);
            store.spill(checkpoint.key);
            poll_until(&mut store, &mut Vec::new(), |s| s.outbound.is_empty());
            warm.push(checkpoint.key);
        }
        assert!(store.memory.record(&warm[0]).is_none());
        assert_eq!(
            store.memory.pool().free_slots(),
            store.memory.pool().intake_slots()
        );
        assert_eq!(
            store.memory.pool().slot_count() - store.memory.held_slots(),
            store.memory.pool().intake_slots() + 10
        );
        let hit = store.lookup(&full, 0, u64::MAX).unwrap();
        // Bypass memory admission, as an oversized chain does.
        store
            .disk
            .fetch(
                hit,
                InboundTicket {
                    key: target.key,
                    pages: pages(100..102),
                    slot: StateSlotId(3),
                },
            )
            .unwrap();
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |s| {
            s.stats().inbound_in_flight == 0
        });
        assert_eq!(fetched(&events), [(target.key, true)]);
        for (page, expected) in (100..102).zip(&expected) {
            assert_eq!(&gpu.pages.lock().unwrap()[&page], expected);
        }
        assert_eq!(&gpu.rows.lock().unwrap()[&3], expected.last().unwrap());
        assert!(
            warm[1..]
                .iter()
                .all(|key| store.memory.record(key).is_some())
        );
        assert_eq!(
            store.memory.pool().free_slots(),
            store.memory.pool().intake_slots()
        );
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn close_finishes_a_pending_disk_write() {
        let Some(directory) = test_directory("composite", "close") else {
            return;
        };
        let mut store = composite(&directory, 16, 4, 1 << 30);
        let full = history(2000);
        let mut ids = Ids::new();
        let root = checkpoint(&mut ids, &full, 700, None, pages(0..10), 10, StateSlotId(1));
        let (_, bytes) = copy_landed(&mut store, &root, None, 1);
        let mut events = Vec::new();
        store.memory_stored(root.id, root.key, Ok(bytes), &mut events);
        store.spill(root.key);
        assert!(!store.outbound.is_empty());
        store.close().unwrap();
        assert!(store.outbound.is_empty() && store.jobs.is_empty());
        let node = store.disk.index().node(&root.key).unwrap();
        assert!(node.ready && !node.pinned());
        assert_eq!(
            fs::metadata(directory.join(record::file_name(&root.key)))
                .unwrap()
                .len(),
            node.location.header.length_with_row()
        );
        assert!(store.memory.record(&root.key).unwrap().durable);
        assert_eq!(store.stats().stored, 1);
        // The closed store still answers: the key is indexed, so it is skipped.
        assert_ne!(store.store(&root).unwrap(), StoreOutcome::Queued);
        assert_eq!(store.stats().store_skipped, 1);
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn memory_and_disk_records_are_announced_under_the_disk_parents_and_exported_per_tier() {
        use crate::pool::{Announcer, HostWindow, Notice, Tier as PoolTier};
        let Some(directory) = test_directory("composite", "announce") else {
            return;
        };
        let full = history(2000);
        let mut ids = Ids::new();
        let root = checkpoint(&mut ids, &full, 700, None, pages(0..10), 10, StateSlotId(1));
        let child = checkpoint(
            &mut ids,
            &full,
            1300,
            Some(700),
            pages(0..20),
            10,
            StateSlotId(2),
        );
        let mut store = composite(&directory, 32, 4, 1 << 30);
        let announcer = Announcer::new(std::sync::Arc::new(tokio::sync::Notify::new()));
        announcer.begin_session();
        store.announce_to(announcer.clone());
        let (_, root_bytes) = written(&mut store, &root, None, 1);
        written(&mut store, &child, Some(root.key), 2);
        // Memory records are hashed before they are announced.
        let mut notices = Vec::new();
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |store| {
            let _ = store;
            if let Some(batch) = announcer.take_batch(100) {
                notices.extend(batch);
            }
            notices
                .iter()
                .filter(|n| matches!(n, Notice::Saved(e) if e.tier == PoolTier::Dram))
                .count()
                == 2
        });
        let entry = |key: PrefixKey, tier: PoolTier| {
            notices
                .iter()
                .find_map(|n| match n {
                    Notice::Saved(e) if e.key == key && e.tier == tier => Some(e.clone()),
                    _ => None,
                })
                .unwrap()
        };
        for tier in [PoolTier::Dram, PoolTier::Nvme] {
            assert_eq!(entry(child.key, tier).parent, Some(root.key));
            assert_eq!(entry(root.key, tier).parent, None);
        }
        // DRAM serves the resident copy, NVMe the file; both with committed checksums.
        let mut pins = Vec::new();
        for tier in [PoolTier::Dram, PoolTier::Nvme] {
            let mut pin = store.pin_export(tier, child.key, 0, true).unwrap();
            assert_eq!(pin.chain().total_pages, 20);
            let mut dst = vec![0u8; (PAGE_RECORD + ROW_RECORD) as usize];
            let window = HostWindow {
                record: 1,
                first_page: 9,
                page_count: 1,
                row: true,
            };
            let sums = pin.read(&window, &mut dst).unwrap();
            assert_eq!(
                sums.pages[0],
                crate::record::checksum(&dst[..PAGE_RECORD as usize])
            );
            assert_eq!(
                sums.row,
                Some(crate::record::checksum(&dst[PAGE_RECORD as usize..]))
            );
            pins.push((tier, dst));
        }
        assert_eq!(pins[0].1, pins[1].1, "both tiers serve the same bytes");
        let _ = root_bytes;
        // Releasing happens when the pins go.
        drop(pins);
        let mut events = Vec::new();
        store.poll(&mut events).unwrap();
        assert!(store.memory.index().nodes().all(|n| !n.pinned()));
        assert!(store.disk.index().nodes().all(|n| !n.pinned()));
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn spilling_an_announced_record_reuses_its_checksums() {
        use crate::pool::{Announcer, HostWindow, Tier as PoolTier};
        let Some(directory) = test_directory("composite", "spill-sums") else {
            return;
        };
        let mut store = composite(&directory, 48, 4, 1 << 30);
        let full = history(2000);
        let mut ids = Ids::new();
        let root = checkpoint(&mut ids, &full, 700, None, pages(0..10), 10, StateSlotId(1));
        let announcer = Announcer::new(std::sync::Arc::new(tokio::sync::Notify::new()));
        announcer.begin_session();
        store.announce_to(announcer.clone());
        let (_, bytes) = copy_landed(&mut store, &root, None, 1);
        let mut events = Vec::new();
        store.memory_stored(root.id, root.key, Ok(bytes), &mut events);
        poll_until(&mut store, &mut events, |store| {
            let _ = announcer.take_batch(100);
            store.memory.announced_sums(&root.key).is_some()
        });
        let sums = store.memory.announced_sums(&root.key).unwrap();
        store.spill(root.key);
        poll_until(&mut store, &mut events, |store| store.outbound.is_empty());
        let node = store.disk.index().node(&root.key).unwrap();
        assert!(node.ready);
        // The file's persisted checksums equal the announced ones and match the bytes.
        let mut pin = store.pin_export(PoolTier::Nvme, root.key, 0, true).unwrap();
        let mut dst = vec![0u8; (10 * PAGE_RECORD + ROW_RECORD) as usize];
        let window = HostWindow {
            record: 0,
            first_page: 0,
            page_count: 10,
            row: true,
        };
        let read = pin.read(&window, &mut dst).unwrap();
        assert_eq!((read.pages.clone(), read.row), (sums.pages.clone(), sums.row));
        // The served sums are the persisted ones, so hash the bytes themselves.
        let page = PAGE_RECORD as usize;
        for (i, sum) in read.pages.iter().enumerate() {
            assert_eq!(*sum, crate::record::checksum(&dst[i * page..(i + 1) * page]));
        }
        assert_eq!(read.row, Some(crate::record::checksum(&dst[10 * page..])));
        drop(pin);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    /// A record of `tokens` tokens in its own history (a root), landed in
    /// memory and parked behind its disk reservation.
    fn parked_root(
        store: &mut CompositeStore,
        ids: &mut Ids,
        salt: u32,
        tokens: u64,
    ) -> PublishedCheckpoint {
        let mut history = PrefixHistory::new(IDENTITY);
        let list: Vec<u32> = (0..tokens as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(salt))
            .collect();
        history.append(&list, &[]).unwrap();
        let pages = (tokens / PAGE_TOKENS) as u32;
        let root = checkpoint(
            ids,
            &history,
            tokens,
            None,
            self::pages(0..pages),
            pages as usize,
            StateSlotId(salt),
        );
        let (_, bytes) = copy_landed(store, &root, None, u64::from(salt));
        // A copy-out is not durable until its file commits.
        store.memory.mark_volatile(&root.key);
        let mut events = Vec::new();
        store.memory_stored(root.id, root.key, Ok(bytes), &mut events);
        assert!(matches!(
            events.as_slice(),
            [StoreEvent::Stored { result: Ok(_), .. }]
        ));
        root
    }

    #[test]
    fn filesystem_full_keeps_the_record_until_space_returns() {
        for pages in [12, 64] {
            let Some(directory) = test_directory("composite", "filesystem-full") else {
                return;
            };
            let flag = directory.join("full");
            let faults = crate::disk::Faults {
                disk_full: Some(flag.clone()),
                ..Default::default()
            };
            let mut store =
                composite_with_intake(&directory, pages, 4, 1 << 30, faults, pages / 2, None);
            fs::write(&flag, []).unwrap();
            let root = parked_root(&mut store, &mut Ids::new(), 1, 640);
            store.spill_parked(store.memory.layout().record_slots(10, true));
            poll_until(&mut store, &mut Vec::new(), |s| s.disk.retry_after.is_some());
            let deadline = Instant::now() + Duration::from_millis(120);
            while Instant::now() < deadline {
                store.poll(&mut Vec::new()).unwrap();
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(store.memory.record(&root.key).is_some());
            assert!(!store.memory.record(&root.key).unwrap().durable);
            assert_eq!(store.parked[&root.key].failures, 0);
            assert_eq!(store.stats().store_failed, 0);
            assert_eq!(store.stats().dropped, [0; 8]);
            assert!(store.stats().held[0] > 0);
            fs::remove_file(flag).unwrap();
            poll_until(&mut store, &mut Vec::new(), |s| s.outbound.is_empty());
            assert!(store.memory.record(&root.key).unwrap().durable);
            store.close().unwrap();
            drop(store);
            fs::remove_dir_all(directory).unwrap();
        }
    }

    #[test]
    fn an_infeasible_chain_is_oversize_before_copying() {
        for durable in [false, true] {
            let Some(directory) = test_directory("composite", "infeasible-chain") else {
                return;
            };
            let mut store = composite(&directory, 32, 4, 1 << 30);
            let mut ids = Ids::new();
            let full = history(1280);
            let root = checkpoint(&mut ids, &full, 640, None, pages(0..10), 10, StateSlotId(1));
            let (_, bytes) = copy_landed(&mut store, &root, None, 1);
            store.memory.mark_volatile(&root.key);
            store.memory_stored(root.id, root.key, Ok(bytes), &mut Vec::new());
            if durable {
                store.spill(root.key);
                poll_until(&mut store, &mut Vec::new(), |s| s.outbound.is_empty());
            }
            let required = store
                .disk
                .record(&root.key)
                .unwrap()
                .header
                .length_with_row();
            store.disk.set_limit(required * 2 - 1);
            let child = checkpoint(
                &mut ids,
                &full,
                1280,
                Some(640),
                pages(0..20),
                10,
                StateSlotId(2),
            );
            let before = store.stats().bytes_out;
            assert_eq!(store.store(&child).unwrap(), StoreOutcome::Oversize);
            assert_eq!(store.stats().dropped[4], 1);
            assert_eq!(store.stats().bytes_out, before);
            assert!(!store.memory.index().contains(&child.key));
            assert!(!store.disk.index().contains(&child.key));
            store.disk.set_limit(required * 2);
            assert_eq!(store.store(&child).unwrap(), StoreOutcome::Queued);
            store.close().unwrap();
            drop(store);
            fs::remove_dir_all(directory).unwrap();
        }
    }

    #[test]
    fn a_durable_parent_can_release_its_dram_slabs_for_a_child_copy() {
        let Some(directory) = test_directory("composite", "parent-slots") else {
            return;
        };
        let mut store = composite(&directory, 12, 4, 1 << 30);
        let mut ids = Ids::new();
        let full = history(1280);
        let root = checkpoint(&mut ids, &full, 640, None, pages(0..10), 10, StateSlotId(1));
        written(&mut store, &root, None, 1);
        let child = checkpoint(
            &mut ids,
            &full,
            1280,
            Some(640),
            pages(0..20),
            10,
            StateSlotId(2),
        );
        assert_eq!(store.store(&child).unwrap(), StoreOutcome::Queued);
        assert!(store.memory.record(&root.key).is_none());
        assert!(store.disk.index().node(&root.key).unwrap().ready);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_burst_waits_for_slow_handovers_without_losing_records() {
        let Some(directory) = test_directory("composite", "slow-handovers") else {
            return;
        };
        let intake = crate::offload::intake_slots(&Layout::new(&geometry()).unwrap(), 1);
        let mut store = composite_with_intake(
            &directory,
            2 * intake + 38,
            0,
            1 << 30,
            Default::default(),
            intake,
            None,
        );
        let mut ids = Ids::new();
        let mut events = Vec::new();
        let mut old = Vec::new();
        for salt in 1..=3 {
            old.push(parked_root(&mut store, &mut ids, salt, 640));
            store.spill(old.last().unwrap().key);
            poll_until(&mut store, &mut events, |s| s.outbound.is_empty());
        }
        store.disk.set_limit(store.disk.used());
        let announcer =
            crate::pool::Announcer::new(std::sync::Arc::new(tokio::sync::Notify::new()));
        announcer.begin_session();
        store.announce_to(announcer);
        store.disk.flush_announcements();
        store.set_spill(true);
        let burst: Vec<_> = (4..=6)
            .map(|salt| parked_root(&mut store, &mut ids, salt, 640))
            .collect();
        for _ in 0..10 {
            store.poll(&mut events).unwrap();
        }
        assert!(old.iter().all(|r| store.disk.index().contains(&r.key)));
        assert!(burst.iter().all(|r| store.memory.record(&r.key).is_some()));
        assert_eq!(store.parked.len(), burst.len());
        let deadline = Instant::now() + Duration::from_secs(10);
        while store.memory.reserve(2 * intake) != 0 || !store.jobs.is_empty() {
            assert!(
                Instant::now() < deadline,
                "parked {:?}, disk {:?}",
                store
                    .parked
                    .iter()
                    .map(|(k, p)| (k.consumed_tokens, p.reserved, p.writing))
                    .collect::<Vec<_>>(),
                store
                    .disk
                    .index()
                    .nodes()
                    .map(|n| (n.key.digest, n.ready, n.pins()))
                    .collect::<Vec<_>>()
            );
            for r in store.take_retiring() {
                let how = if old.iter().any(|o| o.key == r.key) {
                    Retirement::Moved
                } else {
                    Retirement::Failed
                };
                store.retired(r.key, r.tier, how, &[]);
            }
            if old.iter().all(|r| !store.disk.index().contains(&r.key)) {
                store.set_spill(false);
            }
            store.poll(&mut events).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        // A restored floor may leave the rest of the burst dirty in warm memory.
        assert_eq!(store.memory.reserve(2 * intake), 0);
        for checkpoint in &burst {
            let record = store.memory.record(&checkpoint.key).unwrap();
            assert_eq!(record.pages.len(), 10);
            assert_eq!(record.row.as_ref().unwrap().len(), 3);
            assert!(store.disk.index().contains(&checkpoint.key));
        }
        let persisted = burst
            .iter()
            .filter(|r| store.disk.index().node(&r.key).unwrap().ready)
            .count();
        assert!(persisted > 0);
        assert_eq!(store.stats().stored, 3 + persisted as u64);
        for _ in 0..10 {
            store.poll(&mut events).unwrap();
        }
        assert_eq!(store.stats().stored, 3 + persisted as u64);
        assert!(store.jobs.is_empty());
        assert_eq!(store.stats().store_failed, 0);
        assert_eq!(store.stats().dropped, [0; 8]);
        assert!(store.stats().held[0] > 0);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_completed_spill_advances_disk_retirement_without_another_store() {
        let Some(directory) = test_directory("composite", "disk-progress") else {
            return;
        };
        let mut store = composite(&directory, 32, 4, 1 << 30);
        let announcer =
            crate::pool::Announcer::new(std::sync::Arc::new(tokio::sync::Notify::new()));
        announcer.begin_session();
        store.announce_to(announcer);
        let root = parked_root(&mut store, &mut Ids::new(), 1, 640);
        store.disk.set_limit(store.disk.used());
        store.set_spill(true);
        store.disk.maintain();
        assert!(store.take_retiring().is_empty());
        store.spill_parked(store.memory.layout().record_slots(10, true));
        poll_until(&mut store, &mut Vec::new(), |s| {
            s.disk
                .index()
                .node(&root.key)
                .is_some_and(|n| n.ready && n.pinned())
        });
        let retiring = store.take_retiring();
        assert_eq!(retiring.len(), 1);
        assert_eq!(retiring[0].key, root.key);
        store.retired(root.key, PoolTier::Nvme, Retirement::Failed, &[]);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn progress_spills_parked_records_below_the_clean_floor() {
        let Some(directory) = test_directory("composite", "headroom") else {
            return;
        };
        let intake = crate::offload::intake_slots(&Layout::new(&geometry()).unwrap(), 1);
        let mut store = composite_with_intake(
            &directory,
            2 * intake + 10,
            0,
            1 << 30,
            Default::default(),
            intake,
            None,
        );
        let mut ids = Ids::new();
        let root = parked_root(&mut store, &mut ids, 1, 640);
        assert!(store.jobs.is_empty());
        store.poll(&mut Vec::new()).unwrap();
        assert!(store.parked[&root.key].writing);
        poll_until(&mut store, &mut Vec::new(), |s| s.outbound.is_empty());
        assert!(store.memory.record(&root.key).unwrap().durable);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn progress_spills_only_enough_to_cover_the_clean_floor() {
        let Some(directory) = test_directory("composite", "large-record-headroom") else {
            return;
        };
        let intake = crate::offload::intake_slots(&Layout::new(&geometry()).unwrap(), 1);
        let mut store = composite_with_intake(
            &directory,
            2 * intake + 98,
            0,
            1 << 30,
            Default::default(),
            intake,
            None,
        );
        let mut ids = Ids::new();
        for salt in 1..=4 {
            parked_root(&mut store, &mut ids, salt, 22 * PAGE_TOKENS);
        }
        assert_eq!(store.memory.reserve(2 * intake), 2);
        assert_eq!(store.memory.pool().free_slots(), 2 * intake - 2);
        assert!(store.jobs.is_empty());
        store.poll(&mut Vec::new()).unwrap();
        assert!(store.parked.values().any(|record| record.writing));
        poll_until(&mut store, &mut Vec::new(), |s| s.jobs.is_empty());
        assert_eq!(store.parked.len(), 3);
        assert_eq!(store.memory.reserve(2 * intake), 0);
        let next = checkpoint(
            &mut ids,
            &history(22 * PAGE_TOKENS),
            22 * PAGE_TOKENS,
            None,
            pages(0..22),
            22,
            StateSlotId(5),
        );
        assert_eq!(store.store(&next).unwrap(), StoreOutcome::Queued);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn disk_pressure_parks_complete_dram_records() {
        let Some(directory) = test_directory("composite", "disk-pressure-parked") else {
            return;
        };
        let mut store = composite(&directory, 80, 16, 1 << 30);
        let mut ids = Ids::new();
        let root = parked_root(&mut store, &mut ids, 1, 640);
        store.spill_parked(10);
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |s| s.outbound.is_empty());
        store.disk.set_limit(store.disk.used());
        store.disk.index_mut().pin(&root.key).unwrap();
        let held = parked_root(&mut store, &mut ids, 2, 640);
        assert!(!store.parked[&held.key].reserved);
        assert!(store.memory.record(&held.key).is_some());
        assert!(!store.memory.record(&held.key).unwrap().durable);
        let mut history = PrefixHistory::new(IDENTITY);
        history
            .append(
                &(0..640u32)
                    .map(|t| t.wrapping_mul(2654435761).wrapping_add(2))
                    .collect::<Vec<_>>(),
                &[],
            )
            .unwrap();
        assert_eq!(store.lookup(&history, 0, u64::MAX).unwrap().key, held.key);
        assert_eq!(store.store(&held).unwrap(), StoreOutcome::Present);
        store.disk.index_mut().unpin(&root.key).unwrap();
        store.spill_parked(10);
        poll_until(&mut store, &mut events, |s| s.outbound.is_empty());
        assert!(store.disk.index().node(&held.key).unwrap().ready);
        assert!(store.memory.record(&held.key).unwrap().durable);
        let disk = store.disk.record(&held.key).unwrap();
        let mut expected = disk.header.clone();
        let memory = store.memory.record(&held.key).unwrap();
        expected.row_checksum = record::row_checksum(
            store.memory.layout(),
            &store.memory.pool().addresses(memory.row.as_ref().unwrap()),
        );
        assert_eq!(
            Header::decode(&fs::read(&disk.path).unwrap()).unwrap(),
            expected
        );
        assert_eq!(store.stats.store_failed, 0);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn unreserved_child_keeps_its_parent_in_memory() {
        let Some(directory) = test_directory("composite", "parked-parent") else {
            return;
        };
        let mut store = composite(&directory, 80, 16, 1 << 30);
        let mut ids = Ids::new();
        let full = history(1280);
        let root = checkpoint(&mut ids, &full, 640, None, pages(0..10), 10, StateSlotId(1));
        let child = checkpoint(
            &mut ids,
            &full,
            1280,
            Some(640),
            pages(0..20),
            10,
            StateSlotId(2),
        );
        written(&mut store, &root, None, 1);
        store.disk.set_limit(store.disk.used());
        store.disk.index_mut().pin(&root.key).unwrap();
        let (_, bytes) = copy_landed(&mut store, &child, Some(root.key), 2);
        store.memory.mark_volatile(&child.key);
        store.memory_stored(child.id, child.key, Ok(bytes), &mut Vec::new());
        assert!(!store.parked[&child.key].reserved);
        assert!(store.memory.remove_record(&root.key).is_err());
        assert_eq!(store.lookup(&full, 0, u64::MAX).unwrap().key, child.key);
        store.disk.set_limit(1 << 30);
        store.spill_parked(10);
        assert!(!store.memory.index().node(&root.key).unwrap().pinned());
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn sigkill_after_pooled_publication_recovers_only_committed_files() {
        use std::io::{BufRead, Write};
        use std::os::unix::process::ExitStatusExt;
        use std::process::{Command, Stdio};

        const CHILD_DIR: &str = "FLARE_TEST_POOLED_CRASH_DIRECTORY";
        if let Some(directory) = std::env::var_os(CHILD_DIR) {
            let directory = Path::new(&directory);
            let mut store = composite(directory, 24, 4, 1 << 30);
            let mut ids = Ids::new();
            let committed = parked_root(&mut store, &mut ids, 1, 640);
            store.spill_parked(10);
            let mut events = Vec::new();
            poll_until(&mut store, &mut events, |store| store.outbound.is_empty());
            assert!(directory.join(record::file_name(&committed.key)).exists());
            let parked = parked_root(&mut store, &mut ids, 2, 640);
            assert!(!directory.join(record::file_name(&parked.key)).exists());
            let stats = store.stats();
            assert_eq!(
                (
                    stats.memory_records,
                    stats.disk_records,
                    stats.disk_reserved_records,
                    stats.parked_records
                ),
                (2, 1, 1, 1)
            );
            println!("published");
            std::io::stdout().flush().unwrap();
            let mut line = String::new();
            std::io::stdin().read_line(&mut line).unwrap();
            panic!("expected SIGKILL");
        }

        let Some(directory) = test_directory("composite", "pooled-sigkill") else {
            return;
        };
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "composite::tests::sigkill_after_pooled_publication_recovers_only_committed_files",
                "--nocapture",
            ])
            .env(CHILD_DIR, &directory)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let (send, receive) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            let ready = std::io::BufReader::new(stdout)
                .lines()
                .any(|line| line.unwrap() == "published");
            let _ = send.send(ready);
        });
        let ready = receive.recv_timeout(Duration::from_secs(60));
        child.kill().unwrap();
        let status = child.wait().unwrap();
        reader.join().unwrap();
        assert!(ready.unwrap());
        assert_eq!(status.signal(), Some(libc::SIGKILL));

        let mut store = composite(&directory, 24, 4, 1 << 30);
        assert_eq!(store.stats().disk_records, 1);
        for salt in 1..=2u32 {
            let mut history = PrefixHistory::new(IDENTITY);
            let tokens: Vec<u32> = (0..640u32)
                .map(|t| t.wrapping_mul(2654435761).wrapping_add(salt))
                .collect();
            history.append(&tokens, &[]).unwrap();
            let hit = store.lookup(&history, 0, u64::MAX);
            if salt == 1 {
                assert_eq!(hit.unwrap().tier, Tier::Nvme);
            } else {
                assert!(hit.is_none());
            }
        }
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn shutdown_drain_sigterm_recovery() {
        use std::io::{BufRead, Write};
        use std::process::{Command, Stdio};
        use std::sync::atomic::{AtomicBool, Ordering};
        static STOP: AtomicBool = AtomicBool::new(false);
        extern "C" fn stop(_: libc::c_int) {
            STOP.store(true, Ordering::SeqCst);
        }
        const CHILD: &str = "FLARE_TEST_SHUTDOWN_DIRECTORY";
        const MODE: &str = "FLARE_TEST_SHUTDOWN_MODE";
        if let Some(directory) = std::env::var_os(CHILD) {
            unsafe {
                libc::signal(libc::SIGTERM, stop as *const () as libc::sighandler_t);
            }
            let directory = Path::new(&directory);
            let mode = std::env::var(MODE).unwrap();
            let mut store = composite_with_faults(
                directory,
                80,
                8,
                1 << 30,
                crate::disk::Faults {
                    delay_ms: if mode == "limit" { 100 } else { 0 },
                    ..Default::default()
                },
            );
            let mut ids = Ids::new();
            let committed = parked_root(&mut store, &mut ids, 1, 640);
            store.spill(committed.key);
            poll_until(&mut store, &mut Vec::new(), |s| s.outbound.is_empty());
            let path = directory.join(record::file_name(&committed.key));
            fs::write(directory.join("committed-before"), fs::read(&path).unwrap()).unwrap();
            let modified = fs::metadata(&path).unwrap().modified().unwrap();
            for salt in 2..=4 {
                parked_root(&mut store, &mut ids, salt, 640);
            }
            // Access the oldest publication last, so MRU differs from publication order.
            let key = store
                .memory
                .index()
                .nodes()
                .find(|n| n.key == shutdown_key(2))
                .unwrap()
                .key;
            store.reused(key);
            store.drain_on_shutdown = match mode.as_str() {
                "on" => Duration::MAX,
                "limit" => Duration::from_millis(30),
                _ => Duration::ZERO,
            };
            println!("ready");
            std::io::stdout().flush().unwrap();
            while !STOP.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
            let started = Instant::now();
            store.drain_on_shutdown();
            store.close().unwrap();
            let bound = if mode == "off" {
                Duration::from_millis(200)
            } else {
                Duration::from_secs(5)
            };
            assert!(started.elapsed() < bound);
            assert_eq!(fs::metadata(&path).unwrap().modified().unwrap(), modified);
            assert_eq!(
                fs::read(&path).unwrap(),
                fs::read(directory.join("committed-before")).unwrap()
            );
            return;
        }
        for mode in ["off", "on", "limit"] {
            let Some(directory) = test_directory("composite", "shutdown-sigterm") else {
                return;
            };
            let mut child = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "composite::tests::shutdown_drain_sigterm_recovery",
                    "--nocapture",
                ])
                .env(CHILD, &directory)
                .env(MODE, mode)
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            let stdout = child.stdout.take().unwrap();
            let (send, receive) = std::sync::mpsc::channel();
            let reader = std::thread::spawn(move || {
                for line in std::io::BufReader::new(stdout).lines() {
                    if line.unwrap() == "ready" {
                        let _ = send.send(true);
                    }
                }
            });
            let ready = receive.recv_timeout(Duration::from_secs(60));
            if ready != Ok(true) {
                child.kill().unwrap();
            } else {
                assert_eq!(unsafe { libc::kill(child.id() as i32, libc::SIGTERM) }, 0);
            }
            let status = child.wait().unwrap();
            reader.join().unwrap();
            assert_eq!(ready, Ok(true));
            assert!(status.success(), "{mode}: {status}");
            let mut store = composite(&directory, 80, 8, 1 << 30);
            for salt in 1..=4 {
                let key = shutdown_key(salt);
                let expected = salt == 1 || mode == "on" || (mode == "limit" && salt == 2);
                assert_eq!(
                    store.disk.index().contains(&key),
                    expected,
                    "{mode}: {salt}"
                );
                if expected {
                    let node = store.disk.record(&key).unwrap();
                    assert_eq!(node.header.key, key);
                    let bytes = fs::read(&node.path).unwrap();
                    let header = &node.header;
                    for page in 0..10 {
                        let mut expected = vec![0; PAGE_RECORD as usize];
                        pattern(&mut expected, u64::from(salt) + page);
                        let start = (header.page_segment + page * PAGE_RECORD) as usize;
                        assert_eq!(&bytes[start..start + expected.len()], expected);
                    }
                    let mut expected = vec![0; ROW_RECORD as usize];
                    pattern(&mut expected, u64::from(salt) + 1000);
                    let start = header.row_segment as usize;
                    assert_eq!(&bytes[start..start + expected.len()], expected);
                }
            }
            store.close().unwrap();
            drop(store);
            fs::remove_dir_all(directory).unwrap();
        }
    }

    #[cfg(unix)]
    fn shutdown_key(salt: u32) -> PrefixKey {
        let mut history = PrefixHistory::new(IDENTITY);
        history
            .append(
                &(0..640u32)
                    .map(|t| t.wrapping_mul(2654435761).wrapping_add(salt))
                    .collect::<Vec<_>>(),
                &[],
            )
            .unwrap();
        history.key_at(640).unwrap()
    }

    #[test]
    fn shutdown_drain_keeps_committed_files_when_disk_is_full() {
        let Some(directory) = test_directory("composite", "shutdown-full") else {
            return;
        };
        let mut store = composite(&directory, 80, 8, 1 << 30);
        let mut ids = Ids::new();
        let mut warm = PrefixHistory::new(IDENTITY);
        warm.append(&[17; 192], &[]).unwrap();
        let warm_keys = [64, 128, 192].map(|tokens| warm.key_at(tokens).unwrap());
        for (i, key) in warm_keys.iter().enumerate() {
            let parent = i.checked_sub(1).map(|p| warm_keys[p]);
            let node = checkpoint(
                &mut ids,
                &warm,
                key.consumed_tokens,
                parent.map(|p| p.consumed_tokens),
                pages(0..i as u32 + 1),
                1,
                StateSlotId(1),
            );
            written(&mut store, &node, parent, i as u64 + 1);
        }
        let before = warm_keys.map(|key| {
            fs::read(directory.join(record::file_name(&key))).unwrap()
        });
        store.disk.set_limit(store.disk.used());
        // Prevent normal admission from reclaiming the chain before shutdown.
        for key in warm_keys {
            store.disk.index_mut().pin(&key).unwrap();
        }
        let parked = parked_root(&mut store, &mut ids, 2, 640);
        for key in warm_keys {
            store.disk.index_mut().unpin(&key).unwrap();
            // Refresh every committed node after `parked` so none is strictly colder.
            store.disk.index_mut().touch(&key);
        }
        assert!(!store.parked[&parked.key].reserved);
        store.drain_on_shutdown = Duration::MAX;
        store.drain_on_shutdown();
        assert!(!directory.join(record::file_name(&parked.key)).exists());
        for (key, original) in warm_keys.iter().zip(before) {
            assert_eq!(
                fs::read(directory.join(record::file_name(key))).unwrap(),
                original,
                "committed bytes changed at {} tokens",
                key.consumed_tokens
            );
        }
        assert!(store.disk.preserves_all_committed());
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn shutdown_drain_evicts_colder_committed_records_for_warmer_mru_dram() {
        let Some(directory) = test_directory("composite", "shutdown-evict-cold") else {
            return;
        };
        let mut store = composite(&directory, 160, 16, 1 << 30);
        let mut ids = Ids::new();
        let cold_a = parked_root(&mut store, &mut ids, 1, 640);
        let cold_b = parked_root(&mut store, &mut ids, 2, 640);
        store.spill(cold_a.key);
        store.spill(cold_b.key);
        poll_until(&mut store, &mut Vec::new(), |s| s.outbound.is_empty());
        // Lock disk budget to exactly the two committed cold records.
        store.disk.set_limit(store.disk.used());
        store.disk.index_mut().pin(&cold_a.key).unwrap();
        store.disk.index_mut().pin(&cold_b.key).unwrap();
        let warm_a = parked_root(&mut store, &mut ids, 3, 640);
        let warm_b = parked_root(&mut store, &mut ids, 4, 640);
        store.disk.index_mut().unpin(&cold_a.key).unwrap();
        store.disk.index_mut().unpin(&cold_b.key).unwrap();
        assert!(!store.parked[&warm_a.key].reserved);
        assert!(!store.parked[&warm_b.key].reserved);

        store.drain_on_shutdown = Duration::MAX;
        store.drain_on_shutdown();
        assert!(store.disk.preserves_all_committed());
        store.close().unwrap();
        drop(store);

        assert!(directory.join(record::file_name(&warm_a.key)).exists());
        assert!(directory.join(record::file_name(&warm_b.key)).exists());
        assert!(!directory.join(record::file_name(&cold_a.key)).exists());
        assert!(!directory.join(record::file_name(&cold_b.key)).exists());
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn shutdown_drain_does_not_evict_cold_records_when_space_is_still_insufficient() {
        let Some(directory) = test_directory("composite", "shutdown-no-partial-evict") else {
            return;
        };
        let mut store = composite(&directory, 160, 16, 1 << 30);
        let mut ids = Ids::new();
        // One small cold committed record (128 tokens) and one large warm committed record (640 tokens).
        let cold = parked_root(&mut store, &mut ids, 1, 128);
        let warm = parked_root(&mut store, &mut ids, 2, 640);
        store.spill(cold.key);
        store.spill(warm.key);
        poll_until(&mut store, &mut Vec::new(), |s| s.outbound.is_empty());
        let cold_before = fs::read(directory.join(record::file_name(&cold.key))).unwrap();
        let warm_before = fs::read(directory.join(record::file_name(&warm.key))).unwrap();
        store.disk.set_limit(store.disk.used());
        store.disk.index_mut().pin(&cold.key).unwrap();
        store.disk.index_mut().pin(&warm.key).unwrap();
        // Incoming 640-token record fits in `limit`, but evicting only `cold` (128 tokens) is not enough.
        let parked = parked_root(&mut store, &mut ids, 3, 640);
        store.disk.index_mut().unpin(&cold.key).unwrap();
        store.disk.index_mut().unpin(&warm.key).unwrap();
        store.disk.index_mut().touch(&warm.key);
        assert!(!store.parked[&parked.key].reserved);

        store.drain_on_shutdown = Duration::MAX;
        store.drain_on_shutdown();
        store.close().unwrap();
        drop(store);

        assert!(!directory.join(record::file_name(&parked.key)).exists());
        assert_eq!(
            fs::read(directory.join(record::file_name(&cold.key))).unwrap(),
            cold_before
        );
        assert_eq!(
            fs::read(directory.join(record::file_name(&warm.key))).unwrap(),
            warm_before
        );
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn shutdown_drain_protects_drain_generation_writes_from_later_drain_records() {
        let Some(directory) = test_directory("composite", "shutdown-drain-gen-protect") else {
            return;
        };
        let mut store = composite(&directory, 240, 24, 1 << 30);
        let mut ids = Ids::new();
        let cold_a = parked_root(&mut store, &mut ids, 1, 640);
        let cold_b = parked_root(&mut store, &mut ids, 2, 640);
        store.spill(cold_a.key);
        store.spill(cold_b.key);
        poll_until(&mut store, &mut Vec::new(), |s| s.outbound.is_empty());
        // Disk fits exactly two 640-token records.
        store.disk.set_limit(store.disk.used());
        store.disk.index_mut().pin(&cold_a.key).unwrap();
        store.disk.index_mut().pin(&cold_b.key).unwrap();
        let dram_1 = parked_root(&mut store, &mut ids, 3, 640);
        let dram_2 = parked_root(&mut store, &mut ids, 4, 640);
        let dram_3 = parked_root(&mut store, &mut ids, 5, 640);
        store.disk.index_mut().unpin(&cold_a.key).unwrap();
        store.disk.index_mut().unpin(&cold_b.key).unwrap();

        store.drain_on_shutdown = Duration::MAX;
        store.drain_on_shutdown();
        store.close().unwrap();
        drop(store);

        // The two hottest DRAM records (`dram_3`, `dram_2`) persist; `dram_1` is skipped
        // without evicting either drain-generation write.
        assert!(directory.join(record::file_name(&dram_3.key)).exists());
        assert!(directory.join(record::file_name(&dram_2.key)).exists());
        assert!(!directory.join(record::file_name(&dram_1.key)).exists());
        assert!(!directory.join(record::file_name(&cold_a.key)).exists());
        assert!(!directory.join(record::file_name(&cold_b.key)).exists());
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn shutdown_drain_uses_endpoint_recency_for_unwritten_ancestor() {
        let Some(directory) = test_directory("composite", "shutdown-ancestor-recency") else {
            return;
        };
        let mut store = composite(&directory, 160, 16, 1 << 30);
        let mut ids = Ids::new();
        let full = history(1280);
        let parent = checkpoint(&mut ids, &full, 640, None, pages(0..10), 10, StateSlotId(1));
        let child = checkpoint(
            &mut ids,
            &full,
            1280,
            Some(640),
            pages(0..20),
            10,
            StateSlotId(2),
        );
        // Commit two cold records and lock the disk budget to exactly their size.
        let cold = parked_root(&mut store, &mut ids, 99, 640);
        let cold_2 = parked_root(&mut store, &mut ids, 100, 640);
        store.spill(cold.key);
        store.spill(cold_2.key);
        poll_until(&mut store, &mut Vec::new(), |s| s.outbound.is_empty());
        store.disk.set_limit(store.disk.used());
        store.disk.index_mut().pin(&cold.key).unwrap();
        store.disk.index_mut().pin(&cold_2.key).unwrap();

        // Park `parent` unreserved, then refresh `cold` and `cold_2` so they are warmer than
        // `parent`, then park `child` unreserved so `child` is warmer than both cold records.
        let (_, bytes) = copy_landed(&mut store, &parent, None, 1);
        store.memory.mark_volatile(&parent.key);
        store.memory_stored(parent.id, parent.key, Ok(bytes), &mut Vec::new());
        store.disk.index_mut().touch(&cold.key);
        store.disk.index_mut().touch(&cold_2.key);
        store.disk.index_mut().pin(&parent.key).unwrap();
        let (_, child_bytes) = copy_landed(&mut store, &child, Some(parent.key), 1);
        store.memory.mark_volatile(&child.key);
        store.memory_stored(child.id, child.key, Ok(child_bytes), &mut Vec::new());
        store.disk.index_mut().unpin(&parent.key).unwrap();
        store.disk.index_mut().unpin(&cold.key).unwrap();
        store.disk.index_mut().unpin(&cold_2.key).unwrap();

        assert!(!store.parked[&parent.key].reserved);
        assert!(!store.parked[&child.key].reserved);
        assert!(
            store.disk.index().node(&parent.key).unwrap().accessed()
                < store.disk.index().node(&cold.key).unwrap().accessed()
        );
        assert!(
            store.disk.index().node(&cold_2.key).unwrap().accessed()
                < store.disk.index().node(&child.key).unwrap().accessed()
        );

        store.drain_on_shutdown = Duration::MAX;
        store.drain_on_shutdown();
        store.close().unwrap();
        drop(store);

        assert!(directory.join(record::file_name(&parent.key)).exists());
        assert!(directory.join(record::file_name(&child.key)).exists());
        assert!(!directory.join(record::file_name(&cold.key)).exists());
        assert!(!directory.join(record::file_name(&cold_2.key)).exists());
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn shutdown_drain_thins_cold_redundant_parent_row_to_fit_warmer_dram() {
        let Some(directory) = test_directory("composite", "shutdown-thin-cold-row") else {
            return;
        };
        let mut store = composite(&directory, 160, 16, 1 << 30);
        let mut ids = Ids::new();
        let mut chain = PrefixHistory::new(IDENTITY);
        chain.append(&[23; 192], &[]).unwrap();
        let chain_keys = [64, 128, 192].map(|tokens| chain.key_at(tokens).unwrap());
        for (i, key) in chain_keys.iter().enumerate() {
            let parent = i.checked_sub(1).map(|p| chain_keys[p]);
            let node = checkpoint(
                &mut ids,
                &chain,
                key.consumed_tokens,
                parent.map(|p| p.consumed_tokens),
                pages(0..i as u32 + 1),
                1,
                StateSlotId(1),
            );
            written(&mut store, &node, parent, i as u64 + 1);
        }
        // Leave room for one 64-token record (header + 1 page + 1 row) ONLY after thinning
        // the middle 128-token parent's redundant row.
        let incoming_bytes = store.disk.index().node(&chain_keys[0]).unwrap().location.bytes;
        let middle = store.disk.index().node(&chain_keys[1]).unwrap();
        let thin_freed = middle
            .location
            .bytes
            .saturating_sub(middle.location.header.row_segment);
        let extra = incoming_bytes.saturating_sub(thin_freed);
        store.disk.set_limit(store.disk.used() + extra);
        for key in chain_keys {
            store.disk.index_mut().pin(&key).unwrap();
        }
        let parked = parked_root(&mut store, &mut ids, 5, 64);
        for key in chain_keys {
            store.disk.index_mut().unpin(&key).unwrap();
        }
        // Keep the 192-token leaf warmer than `parked`, so the chain cannot be evicted,
        // while the 128-token middle node remains strictly colder and eligible for row thinning.
        store.disk.index_mut().touch(&chain_keys[2]);
        assert!(!store.parked[&parked.key].reserved);
        assert!(store.disk.index().node(&chain_keys[1]).unwrap().row);

        store.drain_on_shutdown = Duration::MAX;
        store.drain_on_shutdown();
        assert!(!store.disk.index().node(&chain_keys[1]).unwrap().row);
        store.close().unwrap();
        drop(store);

        assert!(directory.join(record::file_name(&parked.key)).exists());
        for key in chain_keys {
            assert!(directory.join(record::file_name(&key)).exists());
        }
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn shutdown_drain_evicts_colder_committed_records_under_shared_disk_budget() {
        let Some(directory) = test_directory("composite", "shutdown-shared-budget-cold") else {
            return;
        };
        let mut store = composite(&directory, 160, 16, 1 << 30);
        let mut ids = Ids::new();
        let cold_a = parked_root(&mut store, &mut ids, 1, 640);
        let cold_b = parked_root(&mut store, &mut ids, 2, 640);
        store.spill(cold_a.key);
        store.spill(cold_b.key);
        poll_until(&mut store, &mut Vec::new(), |s| s.outbound.is_empty());
        // Match `selene::offload::open()`, which attaches a shared `DiskBudget`.
        let limit = store.disk.used();
        store.disk.set_limit(limit);
        store
            .disk
            .share_budget(crate::input::DiskBudget::new(limit, limit));
        store.disk.index_mut().pin(&cold_a.key).unwrap();
        store.disk.index_mut().pin(&cold_b.key).unwrap();
        let warm_a = parked_root(&mut store, &mut ids, 3, 640);
        let warm_b = parked_root(&mut store, &mut ids, 4, 640);
        store.disk.index_mut().unpin(&cold_a.key).unwrap();
        store.disk.index_mut().unpin(&cold_b.key).unwrap();
        assert!(!store.parked[&warm_a.key].reserved);
        assert!(!store.parked[&warm_b.key].reserved);

        store.drain_on_shutdown = Duration::MAX;
        store.drain_on_shutdown();
        assert_eq!(store.disk.pending_bytes(), 0);
        assert!(store.disk.preserves_all_committed());
        store.close().unwrap();
        drop(store);

        assert!(directory.join(record::file_name(&warm_a.key)).exists());
        assert!(directory.join(record::file_name(&warm_b.key)).exists());
        assert!(!directory.join(record::file_name(&cold_a.key)).exists());
        assert!(!directory.join(record::file_name(&cold_b.key)).exists());
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn shutdown_drain_does_not_evict_when_over_limit_deficit_exceeds_cold_bytes() {
        let Some(directory) = test_directory("composite", "shutdown-over-limit-deficit") else {
            return;
        };
        let mut store = composite(&directory, 160, 16, 1 << 30);
        let mut ids = Ids::new();
        let cold = parked_root(&mut store, &mut ids, 1, 128);
        let warm = parked_root(&mut store, &mut ids, 2, 640);
        store.spill(cold.key);
        store.spill(warm.key);
        poll_until(&mut store, &mut Vec::new(), |s| s.outbound.is_empty());
        let cold_before = fs::read(directory.join(record::file_name(&cold.key))).unwrap();
        let warm_before = fs::read(directory.join(record::file_name(&warm.key))).unwrap();
        // Lower the limit below `used` so evicting `cold` alone only clears the deficit
        // and still cannot fit an incoming 128-token record.
        let warm_bytes = store.disk.index().node(&warm.key).unwrap().location.bytes;
        let used = store.disk.used();
        assert!(used > warm_bytes);
        store.disk.set_limit(warm_bytes);
        store
            .disk
            .share_budget(crate::input::DiskBudget::new(warm_bytes, used));
        store.disk.index_mut().pin(&cold.key).unwrap();
        store.disk.index_mut().pin(&warm.key).unwrap();
        let incoming = parked_root(&mut store, &mut ids, 3, 128);
        store.disk.index_mut().unpin(&cold.key).unwrap();
        store.disk.index_mut().unpin(&warm.key).unwrap();
        store.disk.index_mut().touch(&warm.key);
        assert!(!store.parked[&incoming.key].reserved);

        store.drain_on_shutdown = Duration::MAX;
        store.drain_on_shutdown();
        store.close().unwrap();
        drop(store);

        assert!(!directory.join(record::file_name(&incoming.key)).exists());
        assert_eq!(
            fs::read(directory.join(record::file_name(&cold.key))).unwrap(),
            cold_before
        );
        assert_eq!(
            fs::read(directory.join(record::file_name(&warm.key))).unwrap(),
            warm_before
        );
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn shutdown_drain_preserves_dram_only_shadows_under_warm_roots() {
        let Some(directory) = test_directory("composite", "shutdown-warm-dram-only") else {
            return;
        };
        let mut store = composite(&directory, 64, 16, 1 << 30);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
        let mut ids = Ids::new();
        let mut events = Vec::new();

        let ha = history(4 * PAGE_TOKENS);
        let mut a = checkpoint(
            &mut ids,
            &ha,
            2 * PAGE_TOKENS,
            None,
            pages(0..2),
            2,
            StateSlotId(1),
        );
        a.prefill_saved_ns = 1_000_000_000;
        assert_eq!(store.store(&a).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.parked.contains_key(&a.key));
        store.spill(a.key);
        poll_until(&mut store, &mut events, |s| {
            !s.outbound.contains_key(&a.key) && s.disk.index().node(&a.key).is_some_and(|n| n.ready)
        });
        let root_disk_bytes = store.disk.used();
        store.disk.set_limit(2 * root_disk_bytes - PAGE_RECORD);

        let mut b = checkpoint(
            &mut ids,
            &ha,
            3 * PAGE_TOKENS,
            Some(2 * PAGE_TOKENS),
            pages(0..3),
            1,
            StateSlotId(2),
        );
        b.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&b).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&b.key));

        store.disk.index_mut().pin(&a.key).unwrap();
        let parked = parked_root(&mut store, &mut ids, 9, 2 * PAGE_TOKENS);
        store.disk.index_mut().unpin(&a.key).unwrap();
        // Refresh `a` after `parked` so `a` is warmer and non-reclaimable during drain.
        store.disk.index_mut().touch(&a.key);
        assert!(!store.parked[&parked.key].reserved);

        store.drain_on_shutdown = Duration::MAX;
        store.drain_on_shutdown();
        assert!(
            store.dram_only.contains(&b.key),
            "dram_only shadow under a warm committed root must not be torn down during drain"
        );
        store.close().unwrap();
        drop(store);

        assert!(directory.join(record::file_name(&a.key)).exists());
        assert!(!directory.join(record::file_name(&parked.key)).exists());
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn shutdown_drain_recovers_a_complete_parent_chain() {
        let Some(directory) = test_directory("composite", "shutdown-chain") else {
            return;
        };
        let mut store = composite(&directory, 80, 8, 1 << 30);
        let full = history(1280);
        let mut ids = Ids::new();
        let root = checkpoint(&mut ids, &full, 640, None, pages(0..10), 10, StateSlotId(1));
        let child = checkpoint(
            &mut ids,
            &full,
            1280,
            Some(640),
            pages(0..20),
            10,
            StateSlotId(2),
        );
        for (record, parent) in [(&root, None), (&child, Some(root.key))] {
            if let Some(parent) = parent {
                store.disk.index_mut().pin(&parent).unwrap();
            }
            let (_, bytes) = copy_landed(&mut store, record, parent, 1);
            store.memory.mark_volatile(&record.key);
            store.memory_stored(record.id, record.key, Ok(bytes), &mut Vec::new());
        }
        assert!(store.parked.len() == 2);
        store.drain_on_shutdown = Duration::MAX;
        store.drain_on_shutdown();
        assert_eq!(store.stats.stored, 2);
        store.close().unwrap();
        drop(store);
        let mut store = composite(&directory, 80, 8, 1 << 30);
        let hit = store.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!(hit.key, child.key);
        assert_eq!(hit.chain.nodes, [root.key, child.key]);
        assert_eq!(hit.chain.pages, 20);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn shutdown_drain_persists_many_records_without_polling_stalls() {
        let Some(directory) = test_directory("composite", "shutdown-many") else {
            return;
        };
        let count: u32 = 64;
        let mut store = composite(&directory, 1280, 16, 1 << 30);
        let mut ids = Ids::new();
        let mut keys = Vec::with_capacity(count as usize);
        for salt in 1..=count {
            let root = parked_root(&mut store, &mut ids, salt, 640);
            keys.push(root.key);
        }
        // Windows FlushFileBuffers on network-attached block storage takes ~100 ms per file.
        let (budget, limit) = if cfg!(windows) {
            (Duration::from_secs(30), Duration::from_secs(20))
        } else {
            (Duration::from_secs(10), Duration::from_secs(5))
        };
        store.drain_on_shutdown = budget;
        let started = Instant::now();
        store.drain_on_shutdown();
        let elapsed = started.elapsed();
        assert!(
            elapsed < limit,
            "event-driven 64-record shutdown drain took unexpectedly long: {elapsed:?}"
        );
        assert!(store.outbound.is_empty());
        assert!(store.parked.is_empty());
        for key in &keys {
            assert!(store.disk.index().contains(key));
        }
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn shutdown_drain_prioritizes_mru_endpoint_chain_under_tight_budget() {
        let Some(directory) = test_directory("composite", "shutdown-mru-chain") else {
            return;
        };
        let (gate, ready, release) = crate::disk::IoGate::new();
        let mut store = composite_with_faults(
            &directory,
            128,
            16,
            1 << 30,
            crate::disk::Faults {
                io_gate: Some(gate.clone()),
                ..Default::default()
            },
        );
        let mut ids = Ids::new();
        // Two independent chains: chain 1 (older) and chain 2 (touched last -> MRU).
        let (root1, child1) = parked_pair(&mut store, &mut ids, 1);
        let (root2, child2) = parked_pair(&mut store, &mut ids, 2);
        let older_solo = parked_root(&mut store, &mut ids, 3, 640);
        // Make chain 2 child the MRU endpoint while root2 itself is older than older_solo.
        store.reused(child2.key);
        // Deterministically gate the first two spills (root2 then child2):
        // release root2 immediately so child2 starts within budget, then hold child2
        // past the drain budget so no older chain starts, and let close() finish child2.
        let budget = if cfg!(windows) {
            Duration::from_secs(2)
        } else {
            Duration::from_millis(60)
        };
        let driver = std::thread::spawn(move || {
            ready.recv_timeout(Duration::from_secs(5)).unwrap();
            gate.arm();
            release.send(()).unwrap();
            ready.recv_timeout(Duration::from_secs(5)).unwrap();
            std::thread::sleep(budget + Duration::from_millis(40));
            release.send(()).unwrap();
        });
        store.drain_on_shutdown = budget;
        store.drain_on_shutdown();
        store.close().unwrap();
        driver.join().unwrap();
        drop(store);
        let reopened = composite(&directory, 128, 16, 1 << 30);
        assert!(
            reopened.disk.index().contains(&root2.key)
                && reopened.disk.index().contains(&child2.key),
            "MRU endpoint ancestor chain must persist first"
        );
        assert!(
            !reopened.disk.index().contains(&child1.key)
                && !reopened.disk.index().contains(&root1.key)
                && !reopened.disk.index().contains(&older_solo.key),
            "older chains must not preempt the MRU chain or overrun budget"
        );
        drop(reopened);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn shutdown_drain_drains_record_that_parks_mid_drain() {
        let Some(directory) = test_directory("composite", "shutdown-mid-park") else {
            return;
        };
        let geometry = geometry();
        let layout = Layout::new(&geometry).unwrap();
        let minimum = crate::offload::intake_slots(&layout, 1);
        let pool = SlabPool::new(
            PAGE_RECORD,
            64 + 16 * layout.row_slots() + minimum,
            minimum,
        )
        .unwrap();
        let shared_pool = pool.clone();
        let (mem_copier, _gpu) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let memory = MemoryStore::new_flat(IDENTITY, pool, mem_copier).unwrap();
        let directory_lock = crate::testing::directory_lock(&directory).unwrap();
        let scanned = record::scan(
            &directory_lock,
            &IDENTITY,
            &FINGERPRINT,
            geometry[0].page_tokens,
            &record::rank_sizes(&geometry),
        )
        .unwrap();
        let disk_transfers = StoppedCopier::shared(&geometry).unwrap();
        let disk = DiskStore::new(
            directory_lock,
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geometry,
            scanned,
            Box::new(Staged::new(
                Some(shared_pool),
                disk_transfers,
                DiskThread::start("shutdown-mid-park").unwrap(),
            )),
        )
        .unwrap();
        let mut store = CompositeStore::new(memory, disk).unwrap();
        let mut ids = Ids::new();
        let full = history(640);
        let root = checkpoint(
            &mut ids,
            &full,
            640,
            None,
            pages(0..10),
            10,
            StateSlotId(1),
        );
        // Submit into memory copy-out without polling yet: key is in `outbound`, not `parked`.
        assert_eq!(store.store(&root).unwrap(), StoreOutcome::Queued);
        assert!(store.outbound.contains_key(&root.key));
        assert!(!store.parked.contains_key(&root.key));
        store.drain_on_shutdown = Duration::from_secs(10);
        store.drain_on_shutdown();
        assert!(store.outbound.is_empty());
        assert!(store.parked.is_empty());
        assert!(store.disk.index().contains(&root.key));
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn shutdown_drain_write_failure_does_not_fail_close() {
        let Some(directory) = test_directory("composite", "shutdown-failure") else {
            return;
        };
        let (gate, ready, release) = crate::disk::IoGate::new();
        drop((ready, release));
        let mut store = composite_with_faults(
            &directory,
            80,
            8,
            1 << 30,
            crate::disk::Faults {
                io_gate: Some(gate),
                ..Default::default()
            },
        );
        parked_root(&mut store, &mut Ids::new(), 1, 640);
        store.drain_on_shutdown = Duration::MAX;
        let started = Instant::now();
        store.drain_on_shutdown();
        assert!(store.parked.values().any(|p| p.failures == 1));
        store.close().unwrap();
        assert!(started.elapsed() < Duration::from_secs(1));
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_pooled_record_waits_in_memory_and_is_written_when_memory_needs_the_room() {
        let Some(directory) = test_directory("composite", "pooled-parked") else {
            return;
        };
        let mut store = composite(&directory, 12, 4, 1 << 30);
        let mut ids = Ids::new();
        let root = parked_root(&mut store, &mut ids, 1, 640);

        // The copy landed and the file is reserved, but nothing is written, and
        // nothing is in flight: the record is parked, not copying.
        let stats = store.stats();
        assert_eq!((stats.outbound_in_flight, stats.parked_records), (0, 1));
        let node = store.disk.index().node(&root.key).unwrap();
        assert!(!node.ready && node.pinned() && node.row);
        assert!(store.outbound[&root.key].write.is_none());
        assert!(store.jobs.is_empty());
        assert!(!store.memory.record(&root.key).unwrap().durable);
        let mut events = Vec::new();
        store.poll(&mut events).unwrap();
        assert!(!directory.join(record::file_name(&root.key)).exists());
        // It serves lookups from memory, and a republication finds it present.
        let mut history = PrefixHistory::new(IDENTITY);
        let list: Vec<u32> = (0..640u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(1))
            .collect();
        history.append(&list, &[]).unwrap();
        let hit = store.lookup(&history, 0, u64::MAX).unwrap();
        assert_eq!((hit.key, hit.tier), (root.key, Tier::Dram));
        assert_eq!(store.store(&root).unwrap(), StoreOutcome::Present);

        // A record that cannot fit beside it makes memory write it.
        let mut other_history = PrefixHistory::new(IDENTITY);
        let list: Vec<u32> = (0..640u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(2))
            .collect();
        other_history.append(&list, &[]).unwrap();
        let other = checkpoint(
            &mut ids,
            &other_history,
            640,
            None,
            pages(0..10),
            10,
            StateSlotId(2),
        );
        assert_eq!(
            store.store(&other).unwrap(),
            StoreOutcome::Retry(StoreReason::Slabs)
        );
        assert!(store.parked[&root.key].writing);
        assert_eq!(store.jobs.len(), 1);
        // Once its write runs it is in flight and no longer parked.
        let stats = store.stats();
        assert_eq!((stats.outbound_in_flight, stats.parked_records), (1, 0));
        poll_until(&mut store, &mut events, |store| store.outbound.is_empty());
        assert_eq!(store.stats().parked_records, 0);
        let node = store.disk.index().node(&root.key).unwrap();
        assert!(node.ready && !node.pinned());
        assert!(store.memory.record(&root.key).unwrap().durable);
        assert!(store.parked.is_empty());
        assert_eq!(store.stats().stored, 1);

        // Written once, its memory copy now gives way to the new record.
        assert_eq!(store.store(&other).unwrap(), StoreOutcome::Queued);
        assert!(store.memory.record(&root.key).is_none());
        assert!(store.disk.index().node(&root.key).unwrap().ready);
        assert_eq!(store.stats().stored, 1);
        store.close().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_write_is_tried_once_more_and_then_the_record_is_dropped() {
        let Some(directory) = test_directory("composite", "pooled-failed-write") else {
            return;
        };
        for recovers in [true, false] {
            let mut store = composite(&directory, 12, 4, 1 << 30);
            let mut ids = Ids::new();
            let root = parked_root(&mut store, &mut ids, 1, 640);
            let mut events = Vec::new();

            // The directory disappears under the first write.
            fs::remove_dir_all(&directory).unwrap();
            store.spill_parked(10);
            let deadline = Instant::now() + Duration::from_secs(10);
            while store.parked[&root.key].writing {
                assert!(Instant::now() < deadline);
                let mut completed = Vec::new();
                store.disk.poll_transport(&mut completed).unwrap();
                for event in completed {
                    if let TransportEvent::Stored { id, result, header } = event {
                        store.disk_stored(id, result, header);
                    }
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            // The record stays, reserved and in memory, for the next pass.
            assert_eq!(store.parked[&root.key].failures, 1);
            assert!(store.outbound[&root.key].write.is_none());
            assert!(store.memory.record(&root.key).is_some());
            let node = store.disk.index().node(&root.key).unwrap();
            assert!(!node.ready && node.pinned());
            assert_eq!(store.stats().store_failed, 0);

            if recovers {
                fs::create_dir_all(&directory).unwrap();
            }
            store.spill_parked(10);
            poll_until(&mut store, &mut events, |store| store.outbound.is_empty());
            if recovers {
                assert!(store.disk.index().node(&root.key).unwrap().ready);
                assert!(store.memory.record(&root.key).unwrap().durable);
                assert_eq!(store.stats().store_failed, 0);
            } else {
                // The second failure drops it from memory and the disk index.
                assert!(store.memory.record(&root.key).is_none());
                assert!(!store.disk.index().contains(&root.key));
                assert!(store.parked.is_empty());
                assert_eq!(store.stats().store_failed, 1);
                assert_eq!(store.stats().dropped[2], 1);
                fs::create_dir_all(&directory).unwrap();
            }
            drop(store);
            let _ = fs::remove_dir_all(&directory);
            fs::create_dir_all(&directory).unwrap();
        }
    }

    #[test]
    fn spill_demand_counts_every_row_slot() {
        let Some(directory) = test_directory("composite", "spill-slots") else {
            return;
        };
        let mut store = composite(&directory, 16, 4, 1 << 30);
        let mut ids = Ids::new();
        for salt in 1..=3 {
            parked_root(&mut store, &mut ids, salt, PAGE_TOKENS);
        }
        store.spill_parked(5);
        assert_eq!(store.parked.values().filter(|record| record.writing).count(), 2);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    fn parked_pair(
        store: &mut CompositeStore,
        ids: &mut Ids,
        salt: u32,
    ) -> (PublishedCheckpoint, PublishedCheckpoint) {
        let mut history = PrefixHistory::new(IDENTITY);
        let list: Vec<u32> = (0..2 * PAGE_TOKENS as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(salt))
            .collect();
        history.append(&list, &[]).unwrap();
        let root = checkpoint(
            ids,
            &history,
            PAGE_TOKENS,
            None,
            pages(0..1),
            1,
            StateSlotId(salt),
        );
        let child = checkpoint(
            ids,
            &history,
            2 * PAGE_TOKENS,
            Some(PAGE_TOKENS),
            pages(0..2),
            1,
            StateSlotId(salt),
        );
        for (record, parent) in [(&root, None), (&child, Some(root.key))] {
            let (_, bytes) = copy_landed(store, record, parent, u64::from(salt));
            if let Some(parent) = parent {
                // As `store` pins the parent for the child's copy-out.
                store.disk.index_mut().pin(&parent).unwrap();
            }
            store.memory.mark_volatile(&record.key);
            let mut events = Vec::new();
            store.memory_stored(record.id, record.key, Ok(bytes), &mut events);
            assert!(matches!(
                events.as_slice(),
                [StoreEvent::Stored { result: Ok(_), .. }]
            ));
        }
        (root, child)
    }

    #[test]
    fn a_cold_child_waits_for_its_parked_ancestor_to_reach_disk() {
        let Some(directory) = test_directory("composite", "ancestor-first") else {
            return;
        };
        let mut store = composite(&directory, 64, 32, 1 << 30);
        let mut ids = Ids::new();
        let (root, child) = parked_pair(&mut store, &mut ids, 1);
        // The shared ancestor is hotter than the child.
        store.memory.index_mut().touch(&root.key);
        let writing = |store: &CompositeStore, key: &PrefixKey| {
            store.parked.get(key).is_some_and(|parked| parked.writing)
        };

        // The child is the coldest, yet the parent is written and the child waits.
        store.spill_parked(1);
        assert!(writing(&store, &root.key));
        assert!(!writing(&store, &child.key));
        store.spill_parked(1000);
        assert!(!writing(&store, &child.key));
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |store| {
            !store.parked.contains_key(&root.key)
        });
        assert!(store.disk.index().node(&root.key).unwrap().ready);

        store.spill_parked(1);
        assert!(writing(&store, &child.key));
        poll_until(&mut store, &mut events, |store| store.outbound.is_empty());
        assert!(store.disk.index().node(&child.key).unwrap().ready);
        assert!(store.disk.index().complete(&child.key));
        assert_eq!(
            store.disk.store_status(&child).unwrap(),
            Some(StoreOutcome::Present)
        );
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn ancestors_written_for_cold_children_respect_the_write_cap() {
        let Some(directory) = test_directory("composite", "ancestor-cap") else {
            return;
        };
        let mut store = composite(&directory, 128, 64, 1 << 30);
        let mut ids = Ids::new();
        let pairs: Vec<_> = (1..=MAX_SPILLS as u32 + 2)
            .map(|salt| parked_pair(&mut store, &mut ids, salt))
            .collect();
        for (root, _) in &pairs {
            store.memory.index_mut().touch(&root.key);
        }
        store.spill_parked(1000);
        let writing: Vec<_> = store
            .parked
            .iter()
            .filter(|(_, parked)| parked.writing)
            .map(|(key, _)| *key)
            .collect();
        assert_eq!(writing.len(), MAX_SPILLS);
        assert!(pairs.iter().all(|(_, child)| !writing.contains(&child.key)));
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |store| store.jobs.is_empty());
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn the_drain_gives_up_a_child_whose_ancestor_cannot_start() {
        let Some(directory) = test_directory("composite", "ancestor-drain") else {
            return;
        };
        let mut store = composite(&directory, 64, 32, 1 << 30);
        let mut ids = Ids::new();
        let (root, child) = parked_pair(&mut store, &mut ids, 1);
        store.memory.index_mut().touch(&child.key);
        // No write can start.
        store.disk.retry_after = Some(Instant::now() + Duration::from_secs(3600));
        store.drain_on_shutdown = Duration::from_secs(30);
        let began = Instant::now();
        store.drain_on_shutdown();
        assert!(began.elapsed() < Duration::from_secs(10));
        assert!(!store.parked[&root.key].writing);
        assert!(!store.parked[&child.key].writing);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_parent_that_cannot_be_written_takes_its_parked_children_with_it() {
        let Some(directory) = test_directory("composite", "ancestor-fails") else {
            return;
        };
        let mut store = composite(&directory, 64, 32, 1 << 30);
        let mut ids = Ids::new();
        let (root, child) = parked_pair(&mut store, &mut ids, 1);
        // The directory disappears under the root's writes.
        fs::remove_dir_all(&directory).unwrap();
        let mut events = Vec::new();
        for _ in 0..2 {
            store.spill_parked(1000);
            poll_until(&mut store, &mut events, |store| {
                !store.parked.get(&root.key).is_some_and(|p| p.writing)
            });
        }
        assert!(store.parked.is_empty());
        assert!(store.outbound.is_empty());
        assert!(store.memory.record(&child.key).is_none());
        assert!(!store.disk.index().contains(&child.key));
        assert!(!store.disk.index().contains(&root.key));
        assert_eq!(store.stats().store_failed, 2);
        fs::create_dir_all(&directory).unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_full_write_queue_keeps_the_coldest_parked_leaves() {
        let Some(directory) = test_directory("composite", "pooled-queue-full") else {
            return;
        };
        let mut store = composite(&directory, 16, 16, 1 << 30);
        let mut ids = Ids::new();
        let roots: Vec<_> = (1..=MAX_SPILLS as u32 + 2)
            .map(|salt| parked_root(&mut store, &mut ids, salt, 64))
            .collect();
        // Warm the most recent two so the coldest are the first ten.
        store.spill_parked(roots.len() * store.memory.layout().record_slots(1, true));
        let writing = store.parked.values().filter(|p| p.writing).count();
        assert_eq!(writing, MAX_SPILLS);
        assert!(
            roots
                .iter()
                .all(|root| store.memory.record(&root.key).is_some())
        );
        assert_eq!(store.parked.len(), roots.len());
        assert_eq!(store.stats().dropped, [0; 8]);
        assert!(store.stats().held[0] > 0);
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |store| store.jobs.is_empty());
        assert_eq!(
            store.stats().stored + store.stats().parked_records as u64,
            roots.len() as u64
        );
        let committed = store.stats().stored;
        store.close().unwrap();
        assert_eq!(
            roots
                .iter()
                .filter(|r| store.disk.index().node(&r.key).is_some_and(|n| n.ready))
                .count() as u64,
            committed
        );
    }

    #[test]
    fn a_full_disk_holds_its_coldest_file_for_the_manager_and_drops_it_once_moved() {
        let Some(directory) = test_directory("composite", "pooled-disk-full") else {
            return;
        };
        let record_bytes = PAGE_RECORD + ROW_RECORD;
        // Room for one one-page record's file beside the header overhead.
        let limit = 2 * (record_bytes + 4096 * 3);
        let mut store = composite(&directory, 16, 16, limit);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory =
            MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
        let announcer =
            crate::pool::Announcer::new(std::sync::Arc::new(tokio::sync::Notify::new()));
        announcer.begin_session();
        store.announce_to(announcer);
        let mut ids = Ids::new();
        let mut events = Vec::new();
        let mut roots = Vec::new();
        for salt in 1..=2u32 {
            roots.push(parked_root(&mut store, &mut ids, salt, 64));
            store.spill_parked(1);
            poll_until(&mut store, &mut events, |store| store.outbound.is_empty());
        }
        store.set_spill(true);
        assert!(store.disk.used() * 2 > limit, "the disk is nearly full");

        // The next record needs file room: the coldest file is held for the
        // manager, and the new publication is skipped after one copy.
        let mut history = PrefixHistory::new(IDENTITY);
        let list: Vec<u32> = (0..64u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(9))
            .collect();
        history.append(&list, &[]).unwrap();
        let wanted = checkpoint(&mut ids, &history, 64, None, pages(0..1), 1, StateSlotId(9));
        let bytes_before = store.stats().bytes_out;
        let stored_before = store.stats().stored;
        assert_eq!(store.store(&wanted).unwrap(), StoreOutcome::Queued);
        let mut landed_events = Vec::new();
        store.poll(&mut landed_events).unwrap();
        assert!(matches!(
            landed_events.as_slice(),
            [StoreEvent::Stored { checkpoint, result: Ok(_), .. }] if *checkpoint == wanted.id
        ));
        // Follow the worker's retry rule through unrelated progress while the
        // full disk's retiring record remains held by the manager.
        for _ in 0..128 {
            for event in landed_events.drain(..) {
                if matches!(event, StoreEvent::Deferred { .. }) {
                    assert_eq!(store.store(&wanted).unwrap(), StoreOutcome::Queued);
                }
            }
            store.poll(&mut landed_events).unwrap();
        }
        assert_eq!(store.stats().stored, stored_before);
        assert_eq!(store.stats().bytes_out - bytes_before, record_bytes);
        assert!(store.stats().bytes_out <= (store.stats().stored + 1) * record_bytes);
        store.poll(&mut events).unwrap();
        let retiring = store.take_retiring();
        assert_eq!(retiring.len(), 1);
        assert_eq!(retiring[0].key, roots[0].key);
        assert_eq!(retiring[0].tier, PoolTier::Nvme);
        assert!(store.disk.index().contains(&roots[0].key));

        // When the manager holds it, the file and its memory copy go.
        store.retired(roots[0].key, PoolTier::Nvme, Retirement::Moved, &[]);
        store.poll(&mut events).unwrap();
        assert!(!store.disk.index().contains(&roots[0].key));
        poll_until(&mut store, &mut events, |store| {
            store.memory.record(&roots[0].key).is_none()
        });
        assert!(store.disk.index().contains(&roots[1].key));
        store.close().unwrap();
    }

    #[test]
    fn a_record_leaving_memory_for_its_file_is_announced_as_one_spill() {
        use crate::pool::{Announcer, Notice, Tier as Pool};
        let Some(directory) = test_directory("composite", "pooled-spill-notice") else {
            return;
        };
        let intake = crate::offload::intake_slots(&Layout::new(&geometry()).unwrap(), 1);
        let mut store = composite(&directory, intake + 13, 4, 1 << 30);
        let announcer = Announcer::new(std::sync::Arc::new(tokio::sync::Notify::new()));
        announcer.begin_session();
        store.announce_to(announcer.clone());
        let mut ids = Ids::new();
        let root = parked_root(&mut store, &mut ids, 1, 640);
        let mut notices = Vec::new();
        let collect = |store: &mut CompositeStore,
                       notices: &mut Vec<Notice>,
                       done: &dyn Fn(&[Notice]) -> bool| {
            let deadline = Instant::now() + Duration::from_secs(20);
            while !done(notices) {
                assert!(Instant::now() < deadline, "notices: {notices:?}");
                store.poll(&mut Vec::new()).unwrap();
                if let Some(batch) = announcer.take_batch(100) {
                    notices.extend(batch);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        // Hashed, the memory copy is announced; the file does not exist yet.
        collect(&mut store, &mut notices, &|notices| {
            notices
                .iter()
                .any(|n| matches!(n, Notice::Saved(e) if e.tier == Pool::Dram && e.key == root.key))
        });
        assert!(
            !notices
                .iter()
                .any(|n| matches!(n, Notice::Saved(e) if e.tier == Pool::Nvme))
        );
        // Memory needs the room: a larger record than any seen does not fit
        // beside the first, so the first is written and announced...
        let other_pages = intake + 22;
        let other_tokens = other_pages as u64 * PAGE_TOKENS;
        let mut other_history = PrefixHistory::new(IDENTITY);
        let list: Vec<u32> = (0..other_tokens as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(2))
            .collect();
        other_history.append(&list, &[]).unwrap();
        let other = checkpoint(
            &mut ids,
            &other_history,
            other_tokens,
            None,
            pages(0..other_pages as u32),
            other_pages,
            StateSlotId(2),
        );
        assert_eq!(
            store.store(&other).unwrap(),
            StoreOutcome::Retry(StoreReason::Slabs)
        );
        collect(&mut store, &mut notices, &|notices| {
            notices
                .iter()
                .any(|n| matches!(n, Notice::Saved(e) if e.tier == Pool::Nvme && e.key == root.key))
        });
        // ...and when the memory copy gives way, the move is one notice.
        assert_eq!(store.store(&other).unwrap(), StoreOutcome::Queued);
        collect(&mut store, &mut notices, &|notices| {
            notices.iter().any(|n| matches!(n, Notice::Spilled { .. }))
        });
        let spills: Vec<_> = notices
            .iter()
            .filter_map(|n| match n {
                Notice::Spilled { to, from_tier } => Some((to.key, to.tier, *from_tier)),
                _ => None,
            })
            .collect();
        assert_eq!(spills, [(root.key, Pool::Nvme, Pool::Dram)]);
        assert!(!notices.iter().any(|n| matches!(
            n,
            Notice::Evicted { key, tier, .. } if *key == root.key && *tier == Pool::Dram
        )));
        store.close().unwrap();
    }

    #[test]
    fn a_local_publication_stays_in_memory_until_shutdown_drain() {
        let Some(directory) = test_directory("composite", "publish-local") else {
            return;
        };
        let intake = crate::offload::intake_slots(&Layout::new(&geometry()).unwrap(), 1);
        let mut store = composite(&directory, 80 + intake, 8, 1 << 30);
        let root = parked_root(&mut store, &mut Ids::new(), 1, 640);
        store.poll(&mut Vec::new()).unwrap();
        let path = directory.join(record::file_name(&root.key));
        assert!(!path.exists());
        assert!(store.jobs.is_empty());
        assert!(store.outbound[&root.key].write.is_none());
        store.drain_on_shutdown = Duration::MAX;
        store.close().unwrap();
        drop(store);
        let mut recovered = composite(&directory, 80 + intake, 8, 1 << 30);
        assert!(recovered.disk.index().node(&root.key).unwrap().ready);
        recovered.close().unwrap();
        drop(recovered);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn expiry_drops_parked_records_and_recovers_disk_stamps() {
        for (persisted, restart) in [(false, false), (true, false), (true, true)] {
            let Some(directory) = test_directory("composite", "expiry") else {
                return;
            };
            let mut store = composite(&directory, 80, 8, 1 << 30);
            let root = parked_root(&mut store, &mut Ids::new(), 1, 640);
            let old = std::time::SystemTime::now() - Duration::from_secs(10800);
            let path = directory.join(record::file_name(&root.key));
            if persisted {
                store.spill(root.key);
                poll_until(&mut store, &mut Vec::new(), |s| s.outbound.is_empty());
                fs::File::options()
                    .write(true)
                    .open(&path)
                    .unwrap()
                    .set_modified(old)
                    .unwrap();
                if restart {
                    store.close().unwrap();
                    drop(store);
                    store = composite(&directory, 80, 8, 1 << 30);
                    assert_eq!(store.disk.index().node(&root.key).unwrap().last_used, old);
                } else {
                    assert!(store.memory.index().contains(&root.key));
                }
            }
            store
                .disk
                .index_mut()
                .node_mut(&root.key)
                .unwrap()
                .last_used = old;
            store.disk.index_mut().max_age = Duration::from_secs(7200);
            store.poll(&mut Vec::new()).unwrap();
            assert!(!store.disk.index().contains(&root.key));
            assert!(!store.memory.index().contains(&root.key));
            assert_eq!(
                store.stats().expired,
                if persisted { [0, 1] } else { [1, 0] }
            );
            assert!(store.parked.is_empty() && store.outbound.is_empty());
            store.close().unwrap();
            assert!(!path.exists());
            drop(store);
            fs::remove_dir_all(directory).unwrap();
        }
    }

    #[test]
    fn disk_hits_refresh_last_use_only_in_memory() {
        let Some(directory) = test_directory("composite", "stamp") else {
            return;
        };
        let mut store = composite(&directory, 80, 8, 1 << 30);
        let root = parked_root(&mut store, &mut Ids::new(), 1, 640);
        store.spill(root.key);
        poll_until(&mut store, &mut Vec::new(), |s| s.outbound.is_empty());
        let path = directory.join(record::file_name(&root.key));
        let before = fs::read(&path).unwrap();
        let last_used = store.disk.index().node(&root.key).unwrap().last_used;
        let modified = fs::metadata(&path).unwrap().modified().unwrap();
        store.reused(root.key);
        assert_eq!(
            store.disk.index().node(&root.key).unwrap().last_used,
            last_used
        );
        assert!(!store.disk.index().node(&root.key).unwrap().pinned());
        assert_eq!(store.disk.stats().outbound_in_flight, 0);
        store.poll(&mut Vec::new()).unwrap();
        assert_eq!(fs::metadata(&path).unwrap().modified().unwrap(), modified);
        store.disk.index_mut().max_age = Duration::from_secs(7200);
        store.reused(root.key);
        assert!(store.disk.index().node(&root.key).unwrap().last_used > last_used);
        store.reused(root.key);
        assert!(!store.disk.index().node(&root.key).unwrap().pinned());
        store.close().unwrap();
        assert_eq!(fs::metadata(&path).unwrap().modified().unwrap(), modified);
        assert_eq!(fs::read(&path).unwrap(), before);
        drop(store);
        let mut store = composite(&directory, 80, 8, 1 << 30);
        assert_eq!(
            store.disk.index().node(&root.key).unwrap().last_used,
            modified
        );
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(feature = "codec")]
    #[test]
    fn packed_composite_spills_v4_and_promotes_across_restart() {
        use crate::shared::codec::Plan;
        let Some(directory) = test_directory("composite", "packed-spill-promote") else {
            return;
        };

        let geometry = geometry();
        let layout = Layout::new(&geometry).unwrap();
        let gpu = crate::testing::GpuMemory::default();
        let profile = [0xCC; 32];
        let open_composite = || -> CompositeStore {
            let pool = SlabPool::new(layout.page_record_bytes, 64, 8).unwrap();
            let make_copier = || -> crate::SharedCopier {
                crate::testing::CodecCopier::new(
                    layout.clone(),
                    profile,
                    Arc::new(Plan::new(layout.page_record_bytes as usize, &[]).unwrap()),
                    Arc::new(Plan::new(layout.row_record_bytes as usize, &[]).unwrap()),
                    gpu.clone(),
                )
                .shared()
            };
            let memory = MemoryStore::new_flat(IDENTITY, pool.clone(), make_copier()).unwrap();
            let guard = crate::testing::directory_lock(&directory).unwrap();
            let scanned = record::scan(
                &guard,
                &IDENTITY,
                &FINGERPRINT,
                PAGE_TOKENS,
                &record::rank_sizes(&geometry),
            )
            .unwrap();
            let disk = DiskStore::new(
                guard,
                IDENTITY,
                FINGERPRINT,
                1 << 30,
                geometry.clone(),
                scanned,
                Box::new(Staged::new(
                    Some(pool),
                    make_copier(),
                    crate::disk::DiskThread::start("packed-composite-test").unwrap(),
                )),
            )
            .unwrap();
            CompositeStore::new(memory, disk).unwrap()
        };

        let mut ids = Ids::new();
        let h = history(6 * PAGE_TOKENS + 5);
        let expected_pages: Vec<Vec<u8>> = (0..6u32)
            .map(|p| {
                (0..layout.page_record_bytes as usize)
                    .map(|j| ((j / 32 + p as usize) % 4) as u8)
                    .collect()
            })
            .collect();
        let expected_row: Vec<u8> = (0..layout.row_record_bytes as usize)
            .map(|j| ((j / 16) % 3) as u8)
            .collect();
        for (i, p) in expected_pages.iter().enumerate() {
            gpu.pages.lock().unwrap().insert(i as u32, p.clone());
        }
        gpu.rows.lock().unwrap().insert(0, expected_row.clone());
        gpu.rows.lock().unwrap().insert(1, expected_row.clone());
        let c1 = checkpoint(
            &mut ids,
            &h,
            4 * PAGE_TOKENS + 1,
            None,
            (0..4).map(crate::PageId).collect(),
            4,
            crate::StateSlotId(0),
        );
        let c2 = checkpoint(
            &mut ids,
            &h,
            6 * PAGE_TOKENS + 2,
            Some(c1.key.consumed_tokens),
            (0..6).map(crate::PageId).collect(),
            2,
            crate::StateSlotId(1),
        );

        let mut store = open_composite();
        for c in [&c1, &c2] {
            assert_eq!(store.store(c).unwrap(), StoreOutcome::Queued);
            poll_until(&mut store, &mut Vec::new(), |s| s.memory.record(&c.key).is_some());
            assert!(store.memory.record(&c.key).unwrap().packed.is_some());
        }
        store.spill(c1.key);
        poll_until(&mut store, &mut Vec::new(), |s| {
            s.disk.index().node(&c1.key).is_some_and(|n| n.ready)
        });
        store.spill(c2.key);
        poll_until(&mut store, &mut Vec::new(), |s| {
            s.disk.index().node(&c2.key).is_some_and(|n| n.ready)
        });
        assert!(store.disk.record(&c1.key).unwrap().header.packed.is_some());
        assert!(store.disk.record(&c2.key).unwrap().header.packed.is_some());
        store.close().unwrap();
        drop(store);

        // Restart CompositeStore over the v4 files on disk (memory starts empty),
        // promote from disk into packed DRAM slabs, and restore to GPU bit-identical.
        let mut store = open_composite();
        assert_eq!(store.memory.index().len(), 0);
        assert_eq!(store.disk.index().len(), 2);
        let hit = store.lookup(&h, 0, u64::MAX).unwrap();
        assert_eq!(hit.key, c2.key);
        store
            .fetch(
                hit,
                InboundTicket {
                    key: c2.key,
                    pages: (100..106).map(crate::PageId).collect(),
                    slot: crate::StateSlotId(9),
                },
            )
            .unwrap();
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |s| s.inbound.is_empty());
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StoreEvent::Fetched { result: Ok(_), .. }))
        );
        assert!(store.memory.record(&c1.key).unwrap().packed.is_some());
        assert!(store.memory.record(&c2.key).unwrap().packed.is_some());
        for i in 0..6usize {
            assert_eq!(gpu.pages.lock().unwrap()[&(100 + i as u32)], expected_pages[i]);
        }
        assert_eq!(gpu.rows.lock().unwrap()[&9], expected_row);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(feature = "codec")]
    #[test]
    fn retains_chain_serves_resident_compressed_chain_without_disk_reads() {
        use crate::shared::codec::Plan;
        use crate::testing::{CodecCopier, GpuMemory};

        let Some(directory) = test_directory("packed-retains", "1") else {
            return;
        };
        let geometry = vec![rank(PAGE_TOKENS, &[("kv", 4096)], 4096)];
        let layout = Layout::new(&geometry).unwrap();
        let gpu = GpuMemory::default();
        let plan = Arc::new(Plan::new(4096, &[]).unwrap());
        let h = history(10 * PAGE_TOKENS + 2);
        let expected_pages: Vec<Vec<u8>> = (0..10usize)
            .map(|p| (0..4096).map(|j| ((j / 64 + p) % 3) as u8).collect())
            .collect();
        for (p, data) in expected_pages.iter().enumerate() {
            gpu.pages.lock().unwrap().insert(p as u32, data.clone());
        }
        let expected_row: Vec<u8> = (0..4096).map(|j| ((j / 64) % 2) as u8).collect();
        gpu.rows.lock().unwrap().insert(0, expected_row.clone());
        gpu.rows.lock().unwrap().insert(1, expected_row.clone());

        // Pool capacity of 9 slots: smaller than raw 10-page + 1-row chain (11 slots),
        // but comfortably holds both compressed records in DRAM simultaneously.
        let pool = SlabPool::new(layout.page_record_bytes, 9, 0).unwrap();
        let mem_copier = CodecCopier::new(
            layout.clone(),
            [13; 32],
            plan.clone(),
            plan.clone(),
            gpu.clone(),
        )
        .shared();
        let disk_copier = CodecCopier::new(
            layout.clone(),
            [13; 32],
            plan.clone(),
            plan,
            gpu.clone(),
        )
        .shared();
        let memory = MemoryStore::new_flat(IDENTITY, pool.clone(), mem_copier).unwrap();
        let guard = crate::testing::directory_lock(&directory).unwrap();
        let disk = DiskStore::new(
            guard,
            IDENTITY,
            FINGERPRINT,
            1 << 30,
            geometry,
            Vec::new(),
            Box::new(Staged::new(
                Some(pool),
                disk_copier,
                DiskThread::start("packed-retains").unwrap(),
            )),
        )
        .unwrap();
        let mut store = CompositeStore::new(memory, disk).unwrap();

        let mut ids = Ids::new();
        let c1 = checkpoint(
            &mut ids,
            &h,
            5 * PAGE_TOKENS + 1,
            None,
            (0..5).map(crate::PageId).collect(),
            5,
            crate::StateSlotId(0),
        );
        let c2 = checkpoint(
            &mut ids,
            &h,
            10 * PAGE_TOKENS + 2,
            Some(c1.key.consumed_tokens),
            (0..10).map(crate::PageId).collect(),
            5,
            crate::StateSlotId(1),
        );

        for c in [&c1, &c2] {
            assert_eq!(store.store(c).unwrap(), StoreOutcome::Queued);
            poll_until(&mut store, &mut Vec::new(), |s| s.memory.record(&c.key).is_some());
            store.spill(c.key);
            poll_until(&mut store, &mut Vec::new(), |s| {
                s.disk.index().node(&c.key).is_some_and(|n| n.ready)
            });
        }
        let hit = store.lookup(&h, 0, u64::MAX).unwrap();
        assert_eq!(hit.key, c2.key);
        assert!(
            store.retains_chain(&hit.chain),
            "resident compressed chain must satisfy retains_chain by physical slabs"
        );
        // Remove the backing disk files so any disk fallback or promotion would fail I/O.
        let p1 = store.disk.record(&c1.key).unwrap().path.clone();
        let p2 = store.disk.record(&c2.key).unwrap().path.clone();
        fs::remove_file(&p1).unwrap();
        fs::remove_file(&p2).unwrap();

        store
            .fetch(
                hit,
                InboundTicket {
                    key: c2.key,
                    pages: (100..110).map(crate::PageId).collect(),
                    slot: crate::StateSlotId(8),
                },
            )
            .unwrap();
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |s| s.inbound.is_empty());
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StoreEvent::Fetched { result: Ok(_), .. })),
            "resident compressed chain must restore purely from DRAM with backing files absent"
        );
        for (i, expected) in expected_pages.iter().enumerate() {
            assert_eq!(&gpu.pages.lock().unwrap()[&(100 + i as u32)], expected);
        }
        assert_eq!(gpu.rows.lock().unwrap()[&8], expected_row);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(feature = "codec")]
    #[test]
    fn corrupt_ancestor_packed_page_is_quarantined_and_row_only_keeps_ancestor_pages() {
        use crate::shared::codec::Plan;
        use crate::testing::{CodecCopier, GpuMemory};

        let Some(directory) = test_directory("packed-quarantine", "1") else {
            return;
        };
        let geometry = vec![rank(PAGE_TOKENS, &[("kv", 4096)], 4096)];
        let layout = Layout::new(&geometry).unwrap();
        let gpu = GpuMemory::default();
        let plan = Arc::new(Plan::new(4096, &[]).unwrap());
        let h = history(10 * PAGE_TOKENS + 2);
        for p in 0..10u32 {
            let data: Vec<u8> = (0..4096).map(|j| ((j / 64 + p as usize) % 3) as u8).collect();
            gpu.pages.lock().unwrap().insert(p, data);
        }
        let row_bytes: Vec<u8> = (0..4096).map(|j| ((j / 64) % 2) as u8).collect();
        gpu.rows.lock().unwrap().insert(0, row_bytes.clone());
        gpu.rows.lock().unwrap().insert(1, row_bytes);

        let open_store = || {
            let pool = SlabPool::new(layout.page_record_bytes, 32, 0).unwrap();
            let mem_copier = CodecCopier::new(
                layout.clone(),
                [14; 32],
                plan.clone(),
                plan.clone(),
                gpu.clone(),
            )
            .shared();
            let disk_copier = CodecCopier::new(
                layout.clone(),
                [14; 32],
                plan.clone(),
                plan.clone(),
                gpu.clone(),
            )
            .shared();
            let memory = MemoryStore::new_flat(IDENTITY, pool.clone(), mem_copier).unwrap();
            let guard = crate::testing::directory_lock(&directory).unwrap();
            let scanned = record::scan(
                &guard,
                &IDENTITY,
                &FINGERPRINT,
                PAGE_TOKENS,
                &record::rank_sizes(&geometry),
            )
            .unwrap();
            let disk = DiskStore::new(
                guard,
                IDENTITY,
                FINGERPRINT,
                1 << 30,
                geometry.clone(),
                scanned,
                Box::new(Staged::new(
                    Some(pool),
                    disk_copier,
                    DiskThread::start("packed-quarantine").unwrap(),
                )),
            )
            .unwrap();
            CompositeStore::new(memory, disk).unwrap()
        };

        let mut ids = Ids::new();
        let c1 = checkpoint(
            &mut ids,
            &h,
            5 * PAGE_TOKENS + 1,
            None,
            (0..5).map(crate::PageId).collect(),
            5,
            crate::StateSlotId(0),
        );
        let c2 = checkpoint(
            &mut ids,
            &h,
            10 * PAGE_TOKENS + 2,
            Some(c1.key.consumed_tokens),
            (0..10).map(crate::PageId).collect(),
            5,
            crate::StateSlotId(1),
        );

        let mut store = open_store();
        for c in [&c1, &c2] {
            assert_eq!(store.store(c).unwrap(), StoreOutcome::Queued);
            poll_until(&mut store, &mut Vec::new(), |s| s.memory.record(&c.key).is_some());
            store.spill(c.key);
            poll_until(&mut store, &mut Vec::new(), |s| {
                s.disk.index().node(&c.key).is_some_and(|n| n.ready)
            });
        }
        let c1_rec = store.disk.record(&c1.key).unwrap().clone();
        let c2_rec = store.disk.record(&c2.key).unwrap().clone();
        store.close().unwrap();
        drop(store);

        // 1. Corrupt ONLY c2's row (last byte of c2 file): c2's row is dropped, while
        //    healthy parent c1 remains selectable on the next lookup.
        let mut c2_bytes = fs::read(&c2_rec.path).unwrap();
        let c2_orig = c2_bytes.clone();
        *c2_bytes.last_mut().unwrap() ^= 0xFF;
        fs::write(&c2_rec.path, &c2_bytes).unwrap();

        let mut store = open_store();
        let hit = store.lookup(&h, 0, u64::MAX).unwrap();
        assert_eq!(hit.key, c2.key);
        store
            .fetch(
                hit,
                InboundTicket {
                    key: c2.key,
                    pages: (200..210).map(crate::PageId).collect(),
                    slot: crate::StateSlotId(7),
                },
            )
            .unwrap();
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |s| s.inbound.is_empty());
        assert!(events.iter().any(|e| matches!(e, StoreEvent::Fetched { result: Err(_), .. })));
        let next_hit = store.lookup(&h, 0, u64::MAX).unwrap();
        assert_eq!(next_hit.key, c1.key, "row-only failure on c2 must keep healthy parent c1");
        store.close().unwrap();
        drop(store);

        // 2. Restore c2 cleanly, then corrupt a PAGE byte inside parent c1's file:
        //    fetching child c2 must fail and quarantine c1's damaged pages so a second
        //    lookup cannot select [c1, c2] again.
        fs::write(&c2_rec.path, &c2_orig).unwrap();
        let mut c1_bytes = fs::read(&c1_rec.path).unwrap();
        let page_off = c1_rec.header.page_segment as usize;
        c1_bytes[page_off + 4] ^= 0xFF;
        fs::write(&c1_rec.path, &c1_bytes).unwrap();

        let mut store = open_store();
        let hit = store.lookup(&h, 0, u64::MAX).unwrap();
        assert_eq!(hit.key, c2.key);
        store
            .fetch(
                hit,
                InboundTicket {
                    key: c2.key,
                    pages: (300..310).map(crate::PageId).collect(),
                    slot: crate::StateSlotId(6),
                },
            )
            .unwrap();
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |s| s.inbound.is_empty());
        assert!(events.iter().any(|e| matches!(e, StoreEvent::Fetched { result: Err(_), .. })));
        assert!(store.memory.record(&c1.key).is_none());
        assert!(
            store.lookup(&h, 0, u64::MAX).is_none(),
            "corrupt ancestor c1 pages must be quarantined from subsequent child lookups"
        );

        // 3. Recomputing and recapturing c1 must replace the quarantined disk copy cleanly
        //    (not spin in Retry(Inflight)) so both c1 and intact child c2 become restorable
        //    byte-for-byte again.
        let c1_repair = checkpoint(
            &mut ids,
            &h,
            5 * PAGE_TOKENS + 1,
            None,
            (0..5).map(crate::PageId).collect(),
            5,
            crate::StateSlotId(0),
        );
        assert_eq!(
            store.store(&c1_repair).unwrap(),
            StoreOutcome::Queued,
            "recapturing quarantined ancestor c1 must be admitted for replacement"
        );
        poll_until(&mut store, &mut Vec::new(), |s| {
            s.disk.index().node(&c1.key).is_some_and(|n| n.ready)
        });

        let repaired_hit = store
            .lookup(&h, 0, u64::MAX)
            .expect("child c2 must be selectable again once ancestor c1 is repaired");
        assert_eq!(repaired_hit.key, c2.key);
        store
            .fetch(
                repaired_hit,
                InboundTicket {
                    key: c2.key,
                    pages: (400..410).map(crate::PageId).collect(),
                    slot: crate::StateSlotId(5),
                },
            )
            .unwrap();
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |s| s.inbound.is_empty());
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StoreEvent::Fetched { result: Ok(_), .. })),
            "child c2 must restore cleanly after ancestor c1 replacement"
        );
        for p in 0..10u32 {
            let expected: Vec<u8> = (0..4096)
                .map(|j| ((j / 64 + p as usize) % 3) as u8)
                .collect();
            assert_eq!(gpu.pages.lock().unwrap()[&(400 + p)], expected);
        }
        let expected_row: Vec<u8> = (0..4096).map(|j| ((j / 64) % 2) as u8).collect();
        assert_eq!(gpu.rows.lock().unwrap()[&5], expected_row);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn corrupt_ancestor_v3_page_is_quarantined_and_replaceable() {
        let Some(directory) = test_directory("v3-quarantine", "1") else {
            return;
        };
        let geometry = vec![rank(PAGE_TOKENS, &[("kv", 4096)], 4096)];
        let layout = Layout::new(&geometry).unwrap();
        let (copier, gpu) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let h = history(10 * PAGE_TOKENS + 2);
        for p in 0..10u32 {
            let data: Vec<u8> = (0..4096).map(|j| ((j / 64 + p as usize) % 7) as u8).collect();
            gpu.pages.lock().unwrap().insert(p, data);
        }
        let row_bytes: Vec<u8> = (0..4096).map(|j| ((j / 64) % 5) as u8).collect();
        gpu.rows.lock().unwrap().insert(0, row_bytes.clone());
        gpu.rows.lock().unwrap().insert(1, row_bytes);

        let open_store = || {
            let pool = SlabPool::new(layout.page_record_bytes, 32, 0).unwrap();
            let memory = MemoryStore::new_flat(IDENTITY, pool.clone(), copier.clone()).unwrap();
            let guard = crate::testing::directory_lock(&directory).unwrap();
            let scanned = record::scan(
                &guard,
                &IDENTITY,
                &FINGERPRINT,
                PAGE_TOKENS,
                &record::rank_sizes(&geometry),
            )
            .unwrap();
            let disk_copier =
                crate::testing::SimulatedGpu::shared_with(&geometry, gpu.clone()).unwrap();
            let disk = DiskStore::new(
                guard,
                IDENTITY,
                FINGERPRINT,
                1 << 30,
                geometry.clone(),
                scanned,
                Box::new(Staged::new(
                    Some(pool),
                    disk_copier,
                    DiskThread::start("v3-quarantine").unwrap(),
                )),
            )
            .unwrap();
            CompositeStore::new(memory, disk).unwrap()
        };

        let mut ids = Ids::new();
        let c1 = checkpoint(
            &mut ids,
            &h,
            5 * PAGE_TOKENS + 1,
            None,
            (0..5).map(crate::PageId).collect(),
            5,
            crate::StateSlotId(0),
        );
        let c2 = checkpoint(
            &mut ids,
            &h,
            10 * PAGE_TOKENS + 2,
            Some(c1.key.consumed_tokens),
            (0..10).map(crate::PageId).collect(),
            5,
            crate::StateSlotId(1),
        );

        let mut store = open_store();
        for c in [&c1, &c2] {
            assert_eq!(store.store(c).unwrap(), StoreOutcome::Queued);
            poll_until(&mut store, &mut Vec::new(), |s| s.memory.record(&c.key).is_some());
            store.spill(c.key);
            poll_until(&mut store, &mut Vec::new(), |s| {
                s.disk.index().node(&c.key).is_some_and(|n| n.ready)
            });
        }
        let c1_rec = store.disk.record(&c1.key).unwrap().clone();
        assert!(c1_rec.header.packed.is_none(), "test expects unpacked v3 record");
        store.close().unwrap();
        drop(store);

        // Corrupt a page byte inside parent c1's v3 file.
        let mut c1_bytes = fs::read(&c1_rec.path).unwrap();
        let page_off = c1_rec.header.page_segment as usize;
        c1_bytes[page_off + 4] ^= 0xFF;
        fs::write(&c1_rec.path, &c1_bytes).unwrap();

        let mut store = open_store();
        let hit = store.lookup(&h, 0, u64::MAX).unwrap();
        assert_eq!(hit.key, c2.key);
        store
            .fetch(
                hit,
                InboundTicket {
                    key: c2.key,
                    pages: (300..310).map(crate::PageId).collect(),
                    slot: crate::StateSlotId(6),
                },
            )
            .unwrap();
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |s| s.inbound.is_empty());
        assert!(events
            .iter()
            .any(|e| matches!(e, StoreEvent::Fetched { result: Err(_), .. })));
        assert!(store.memory.record(&c1.key).is_none());
        assert!(
            store.lookup(&h, 0, u64::MAX).is_none(),
            "corrupt v3 ancestor c1 must be quarantined from subsequent child lookups"
        );

        // Recapturing c1 replaces the quarantined disk copy cleanly so c2 restores again.
        let c1_repair = checkpoint(
            &mut ids,
            &h,
            5 * PAGE_TOKENS + 1,
            None,
            (0..5).map(crate::PageId).collect(),
            5,
            crate::StateSlotId(0),
        );
        assert_eq!(store.store(&c1_repair).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut Vec::new(), |s| {
            s.disk.index().node(&c1.key).is_some_and(|n| n.ready)
        });
        let repaired_hit = store
            .lookup(&h, 0, u64::MAX)
            .expect("child c2 must be selectable once v3 ancestor c1 is repaired");
        assert_eq!(repaired_hit.key, c2.key);
        store
            .fetch(
                repaired_hit,
                InboundTicket {
                    key: c2.key,
                    pages: (400..410).map(crate::PageId).collect(),
                    slot: crate::StateSlotId(5),
                },
            )
            .unwrap();
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |s| s.inbound.is_empty());
        assert!(events
            .iter()
            .any(|e| matches!(e, StoreEvent::Fetched { result: Ok(_), .. })));
        for p in 0..10u32 {
            let expected: Vec<u8> = (0..4096)
                .map(|j| ((j / 64 + p as usize) % 7) as u8)
                .collect();
            assert_eq!(gpu.pages.lock().unwrap()[&(400 + p)], expected);
        }
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    fn populate_durable_and_parked(
        store: &mut CompositeStore,
        ids: &mut Ids,
    ) -> (PublishedCheckpoint, PublishedCheckpoint) {
        let durable = parked_root(store, ids, 1, 640);
        store.spill_parked(13);
        let mut events = Vec::new();
        poll_until(store, &mut events, |s| s.outbound.is_empty());
        assert!(store.memory.record(&durable.key).unwrap().durable);
        let parked = parked_root(store, ids, 2, 640);
        assert!(!store.parked[&parked.key].writing);
        (durable, parked)
    }

    #[test]
    fn doomed_store_preserves_durable_l1_records_and_spills_parked() {
        let Some(directory) = test_directory("composite", "doomed-store") else {
            return;
        };
        // 28 warm slots: 13 (durable clean) + 13 (unspilled parked) + 2 free.
        let mut store = composite(&directory, 22, 2, 1 << 30);
        let mut ids = Ids::new();
        let (durable, parked) = populate_durable_and_parked(&mut store, &mut ids);
        assert_eq!(store.spillable_slots(), 13);

        // Incoming 16-slot record (13 pages + 3 row slots): free+clean=15 < 16,
        // so short=1 <= spillable_slots=13.
        let incoming_history = history(832);
        let incoming = checkpoint(
            &mut ids,
            &incoming_history,
            832,
            None,
            pages(0..13),
            13,
            StateSlotId(3),
        );
        assert_eq!(
            store.store(&incoming).unwrap(),
            StoreOutcome::Retry(StoreReason::Slabs)
        );
        assert!(store.parked[&parked.key].writing);
        assert!(
            store.memory.record(&durable.key).is_some(),
            "doomed store must not evict durable clean L1 records"
        );
        assert_eq!(store.stats().memory_records, 2);

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn doomed_start_read_preserves_durable_l1_records_and_spills_parked() {
        let Some(directory) = test_directory("composite", "doomed-start-read") else {
            return;
        };
        // 28 warm slots: 13 (durable clean) + 13 (unspilled parked) + 2 free.
        let mut store = composite(&directory, 22, 2, 1 << 30);
        let mut ids = Ids::new();

        // Commit a 16-slot record to disk and drop its L1 copy so it must be read from disk.
        let cold = parked_root(&mut store, &mut ids, 3, 832);
        store.spill_parked(16);
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |s| s.outbound.is_empty());
        assert!(store.disk.index().node(&cold.key).unwrap().ready);
        store.remove_copy(cold.key);
        assert!(store.memory.record(&cold.key).is_none());

        // Populate L1 with 13-slot durable clean + 13-slot unspilled parked.
        let (durable, parked) = populate_durable_and_parked(&mut store, &mut ids);

        // Reading `cold` (16 slots) cannot fit without spilling `parked` (short=1).
        let err = store
            .start_read(cold.key, cold.key, 13, cold.bucket, true)
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("no host memory slots could be freed for the record"),
            "{err}"
        );
        assert!(store.parked[&parked.key].writing);
        assert!(
            store.memory.record(&durable.key).is_some(),
            "doomed start_read must not evict durable clean L1 records"
        );
        assert_eq!(store.stats().memory_records, 2);

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn disk_stats_separate_committed_records_from_reserved_entries() {
        let Some(directory) = test_directory("composite", "disk-stats-sep") else {
            return;
        };
        let mut store = composite(&directory, 32, 4, 1 << 30);
        let mut ids = Ids::new();
        let accounting = |store: &CompositeStore| {
            let stats = store.stats();
            (
                stats.disk_records,
                stats.disk_bytes,
                stats.disk_reserved_records,
                stats.disk_reserved_bytes,
                stats.parked_records,
            )
        };

        assert_eq!(accounting(&store), (0, 0, 0, 0, 0));

        // Parked before spill: counted in disk_reserved_*, not disk_records/disk_bytes.
        let first = parked_root(&mut store, &mut ids, 1, 640);
        let first_len = store
            .disk
            .record(&first.key)
            .unwrap()
            .header
            .length_with_row();
        assert_eq!(accounting(&store), (0, 0, 1, first_len, 1));

        // After spill commits: moved to disk_records/disk_bytes; reserved returns to 0.
        store.spill_parked(13);
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |s| s.outbound.is_empty());
        assert_eq!(accounting(&store), (1, first_len, 0, 0, 0));

        // Expire/remove committed record: both committed and reserved drop to 0.
        store.disk.expire(first.key).unwrap();
        assert_eq!(accounting(&store), (0, 0, 0, 0, 0));
        assert_eq!(store.disk.used(), 0);

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn covered_zero_slot_endpoint_stores_while_staged_io_occupies_intake() {
        let Some(directory) = test_directory("composite", "covered-zero-slot-intake") else {
            return;
        };
        let mut store = composite(&directory, 16, 2, 1 << 30);
        let full = history(256);
        let mut ids = Ids::new();
        let mut message = checkpoint(
            &mut ids,
            &full,
            128,
            None,
            pages(0..2),
            2,
            StateSlotId(1),
        );
        message.capture_role = crate::CaptureRole::Message;
        written(&mut store, &message, None, 1);
        store.memory.pin_record(&message.key).unwrap();

        // Occupy every free slab to simulate staged I/O consuming intake headroom so
        // shortfall(0) > 0 while spillable_slots() == 0.
        let free = store.memory.pool().free_slots();
        let staged = store.memory.pool().allocate(free).unwrap();
        assert!(store.memory.shortfall(0) > 0);
        assert_eq!(store.spillable_slots(), 0);

        // A same-page Endpoint covered by the ready Message requires 0 slots and must
        // queue through memory.store_empty without taking the direct-to-disk bypass.
        let mut endpoint = checkpoint(
            &mut ids,
            &full,
            134,
            Some(128),
            pages(0..2),
            0,
            StateSlotId(2),
        );
        endpoint.capture_role = crate::CaptureRole::Endpoint;
        assert_eq!(store.store(&endpoint).unwrap(), StoreOutcome::Queued);
        assert_eq!(store.stats().store_skipped, 0);
        assert!(store.outbound.contains_key(&endpoint.key));
        assert!(store.memory.index().node(&endpoint.key).is_some());
        assert_eq!(store.disk.stats().outbound_in_flight, 0);

        store.memory.pool().release(staged);
        store.memory.unpin_record(&message.key).unwrap();
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn row_only_disk_restore_does_not_train_bulk_disk_inbound_rate() {
        let Some(directory) = test_directory("composite", "row-only-disk-rate") else {
            return;
        };
        let mut store = composite(&directory, 48, 4, 1 << 30);
        let full = history(1000);
        let mut ids = Ids::new();
        let root = checkpoint(
            &mut ids,
            &full,
            2 * PAGE_TOKENS + 5,
            None,
            pages(0..2),
            2,
            StateSlotId(1),
        );
        written(&mut store, &root, None, 1);
        store.memory.remove_record(&root.key).unwrap();

        // Lookup from `2 * PAGE_TOKENS` requires 0 KV pages (row-only disk restore).
        let hit = store.lookup(&full, 2 * PAGE_TOKENS, u64::MAX).unwrap();
        assert_eq!((hit.key, hit.tier, hit.pages), (root.key, Tier::Nvme, 0));
        store
            .fetch(
                hit,
                InboundTicket {
                    key: root.key,
                    pages: Vec::new(),
                    slot: StateSlotId(2),
                },
            )
            .unwrap();
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |store| store.inbound.is_empty());
        assert_eq!(
            store.disk_inbound_rate.get(),
            INITIAL_STAGED_DISK_RATE,
            "row-only disk restore must not train bulk disk_inbound_rate"
        );

        // A bulk disk restore (`pages > 0`) still trains `disk_inbound_rate`.
        store.memory.remove_record(&root.key).unwrap();
        let bulk_hit = store.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!(
            (bulk_hit.key, bulk_hit.tier, bulk_hit.pages),
            (root.key, Tier::Nvme, 2)
        );
        store
            .fetch(
                bulk_hit,
                InboundTicket {
                    key: root.key,
                    pages: vec![PageId(100), PageId(101)],
                    slot: StateSlotId(3),
                },
            )
            .unwrap();
        events.clear();
        poll_until(&mut store, &mut events, |store| store.inbound.is_empty());
        assert!(store.disk_inbound_rate.get() != INITIAL_STAGED_DISK_RATE);

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn spill_store_invalidated_completes_through_disk_stored_and_cleans_up() {
        let Some(directory) = test_directory("composite", "spill-store-invalidated") else {
            return;
        };
        for recovers in [true, false] {
            let sub = directory.join(if recovers { "recovers" } else { "drops" });
            fs::create_dir_all(&sub).unwrap();
            let fail_dir_sync = sub.join("fail-dir-sync");
            let mut store = composite_with_faults(
                &sub,
                32,
                4,
                1 << 30,
                crate::disk::Faults {
                    fail_dir_sync: Some(fail_dir_sync.clone()),
                    ..crate::disk::Faults::default()
                },
            );
            // Drive spill retries explicitly so `poll()` does not auto-launch the
            // second attempt before we inspect the post-first-failure state.
            store.disk.preserve_committed = true;
            let mut ids = Ids::new();
            let root = parked_root(&mut store, &mut ids, 1, 640);
            let mut events = Vec::new();

            // Arm post-rename directory-sync failure so `Staged` emits `StoreInvalidated`
            // for the composite spill job.
            fs::write(&fail_dir_sync, b"fail").unwrap();
            store.spill_parked(10);
            assert!(store.parked[&root.key].writing);
            assert_eq!(store.jobs.len(), 1);

            poll_until(&mut store, &mut events, |s| {
                !s.parked.get(&root.key).is_some_and(|p| p.writing)
            });
            assert_eq!(store.parked[&root.key].failures, 1);
            assert!(store.jobs.is_empty());
            assert!(store.outbound[&root.key].write.is_none());
            assert_eq!(store.stats().store_failed, 0);

            if recovers {
                fs::remove_file(&fail_dir_sync).unwrap();
            }
            store.spill_parked(10);
            assert!(store.parked[&root.key].writing);
            poll_until(&mut store, &mut events, |s| s.outbound.is_empty());
            assert!(store.jobs.is_empty());
            assert!(store.parked.is_empty());
            if recovers {
                assert!(store.disk.index().node(&root.key).unwrap().ready);
                assert!(store.memory.record(&root.key).unwrap().durable);
                assert_eq!(store.stats().store_failed, 0);
            } else {
                assert!(store.memory.record(&root.key).is_none());
                assert!(store.disk.index().node(&root.key).is_none());
                assert_eq!(store.stats().store_failed, 1);
            }

            store.close().unwrap();
            drop(store);
        }
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn unprofitable_turn1_stays_dram_only_and_profitable_turn2_writes_root_without_parent_spill() {
        let Some(directory) = test_directory("composite", "spill-profitability-turn1-turn2") else {
            return;
        };
        let mut store = composite(&directory, 32, 8, 1 << 30);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();

        let full = history(512);
        let mut ids = Ids::new();
        // Turn 1 (64 tokens, 1 page): raw = 1 * 16 KiB + 48 KiB = 64 KiB.
        // At 3 GB/s disk + 20 GB/s DRAM, standalone restore takes ~25 us; with
        // prefill_saved_ns = 20_000 ns (half = 10 us), NVMe spill is unprofitable.
        let mut turn1 = checkpoint(&mut ids, &full, 64, None, pages(0..1), 1, StateSlotId(1));
        turn1.prefill_saved_ns = 20_000;
        assert_eq!(store.store(&turn1).unwrap(), StoreOutcome::Queued);
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&turn1.key));
        assert!(store.dram_only.contains(&turn1.key));
        assert!(!store.parked.contains_key(&turn1.key));
        assert!(!store.outbound.contains_key(&turn1.key));
        assert!(store.memory.record(&turn1.key).unwrap().durable);
        assert_eq!(store.stats().disk_records, 0);
        assert_eq!(store.stats().spill_skipped_unprofitable, [1, 0]);
        assert_eq!(
            store.stats().spill_skipped_unprofitable_bytes,
            [PAGE_RECORD + ROW_RECORD, 0]
        );

        // Turn 1 hits L1 DRAM at DRAM tier, and re-offering returns Present without spilling.
        let hit1 = store.lookup(&full, 0, 128).expect("DRAM-only lookup hit");
        assert_eq!((hit1.key, hit1.tier, hit1.pages), (turn1.key, Tier::Dram, 1));
        assert_eq!(store.store(&turn1).unwrap(), StoreOutcome::Present);
        assert!(store.dram_only.contains(&turn1.key));

        // Turn 2 (256 tokens, 4 pages) offers Turn 1 as ancestor with high prefill_saved_ns:
        // must plan as an NVMe root carrying all 4 pages + Turn 2's row, with Turn 1 untouched.
        let mut turn2 = checkpoint(
            &mut ids,
            &full,
            256,
            Some(64),
            pages(0..4),
            3,
            StateSlotId(2),
        );
        turn2.prefill_saved_ns = 50_000_000; // 50 ms -> easily profitable
        assert_eq!(store.store(&turn2).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&turn2.key));
        assert!(store.parked.contains_key(&turn2.key));
        assert_eq!(store.disk.index().node(&turn2.key).unwrap().parent, None);
        assert_eq!(store.disk.index().node(&turn2.key).unwrap().tail_pages, 4);

        // Spill Turn 2 to NVMe: only Turn 2 is written as a single root file.
        store.spill(turn2.key);
        poll_until(&mut store, &mut events, |s| s.outbound.is_empty());
        assert!(store.disk.index().node(&turn2.key).unwrap().ready);
        assert!(!store.disk.index().node(&turn1.key).unwrap().ready);
        assert_eq!(store.stats().disk_records, 1);

        // Shutdown drain skips the remaining DRAM-only Turn 1 record.
        store.drain_on_shutdown = Duration::from_secs(5);
        store.close().unwrap();
        assert_eq!(store.stats().disk_records, 1);
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn dram_eviction_of_dram_only_record_cleans_uncharged_disk_index_without_io() {
        let Some(directory) = test_directory("composite", "dram-only-eviction-cleanup") else {
            return;
        };
        // Pool holds 1 page + 1 row (4 slots total): fits one 1-page record at a time.
        let mut store = composite(&directory, 1, 1, 1 << 30);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();

        let h1 = history(128);
        let mut h2 = PrefixHistory::new(IDENTITY);
        h2.append(&vec![777u32; 128], &[]).unwrap();
        let mut ids = Ids::new();

        let mut short = checkpoint(&mut ids, &h1, 64, None, pages(0..1), 1, StateSlotId(1));
        short.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&short).unwrap(), StoreOutcome::Queued);
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&short.key));
        assert!(store.memory.record(&short.key).unwrap().durable);

        // Storing a second record evicts `short` directly from DRAM without any disk write.
        let mut other = checkpoint(&mut ids, &h2, 64, None, pages(1..2), 1, StateSlotId(2));
        other.prefill_saved_ns = 50_000_000;
        assert_eq!(store.store(&other).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&other.key));
        assert!(!store.memory.index().contains(&short.key));
        assert!(!store.dram_only.contains(&short.key));
        assert!(!store.disk.index().contains(&short.key));
        assert_eq!(store.stats().disk_records, 0);

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn fork_dedup_promotes_shared_dram_only_ancestor_only_across_distinct_branches() {
        let Some(directory) = test_directory("composite", "dram-only-fork-promotion") else {
            return;
        };
        let mut store = composite(&directory, 64, 16, 1 << 30);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // Shared 1-page prefix A (PAGE_RECORD = 16 KiB, ROW_RECORD = 48 KiB):
        // fork_dedup_profitable(1, k, 16 KiB, 48 KiB) triggers at k = 5 distinct forks.
        let base_tokens: Vec<u32> = (0..64u32).map(|t| t.wrapping_mul(17) + 3).collect();
        let branch_history = |branch: u32, extra: usize| {
            let mut h = PrefixHistory::new(IDENTITY);
            let mut toks = base_tokens.clone();
            toks.extend((0..extra as u32).map(|i| 10_000 * branch + i + 1));
            h.append(&toks, &[]).unwrap();
            h
        };
        let h_base = branch_history(1, 256);
        let mut shared = checkpoint(&mut ids, &h_base, 64, None, pages(0..1), 1, StateSlotId(1));
        shared.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&shared).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&shared.key));

        // Linear continuation A -> B1 -> C1 -> D1 counts as only 1 branch off A.
        let mut b1 = checkpoint(&mut ids, &h_base, 128, Some(64), pages(0..2), 1, StateSlotId(2));
        b1.prefill_saved_ns = 50_000_000;
        assert_eq!(store.store(&b1).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&b1.key));
        let mut c1 = checkpoint(&mut ids, &h_base, 192, Some(128), pages(0..3), 1, StateSlotId(3));
        c1.ancestors.push(shared.key);
        c1.prefill_saved_ns = 50_000_000;
        assert_eq!(store.store(&c1).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&c1.key));
        assert_eq!(store.disk.index().node(&c1.key).unwrap().parent, Some(b1.key));
        assert!(store.dram_only.contains(&shared.key));
        assert_eq!(store.dram_only_descendants[&shared.key].len(), 1);

        // Distinct branches 2, 3, 4 remain below threshold (4 - 1) * 16 KiB == 48 KiB <= 48 KiB.
        for branch in 2..=4u32 {
            let hb = branch_history(branch, 64);
            let mut child =
                checkpoint(&mut ids, &hb, 128, Some(64), pages(0..2), 1, StateSlotId(branch + 2));
            child.prefill_saved_ns = 50_000_000;
            assert_eq!(store.store(&child).unwrap(), StoreOutcome::Queued);
            poll_until(&mut store, &mut events, |s| s.disk.index().contains(&child.key));
            assert!(store.dram_only.contains(&shared.key));
        }

        // Branch 5 crosses `(5 - 1) * 16 KiB > 48 KiB` and promotes `shared` into parked/outbound.
        let h5 = branch_history(5, 64);
        let mut b5 = checkpoint(&mut ids, &h5, 128, Some(64), pages(0..2), 1, StateSlotId(7));
        b5.prefill_saved_ns = 50_000_000;
        assert_eq!(store.store(&b5).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&b5.key));
        assert!(!store.dram_only.contains(&shared.key));
        assert!(store.parked.contains_key(&shared.key));
        assert!(store.outbound.contains_key(&shared.key));
        assert!(!store.memory.record(&shared.key).unwrap().durable);

        // Branch 6 now links under the promoted shared ancestor instead of duplicating its page.
        let h6 = branch_history(6, 64);
        let mut b6 = checkpoint(&mut ids, &h6, 128, Some(64), pages(0..2), 1, StateSlotId(8));
        b6.prefill_saved_ns = 50_000_000;
        assert_eq!(store.store(&b6).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&b6.key));
        assert_eq!(store.disk.index().node(&b6.key).unwrap().parent, Some(shared.key));
        assert_eq!(store.disk.index().node(&b6.key).unwrap().tail_pages, 1);

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn linear_unprofitable_chain_never_falsely_promotes_and_failed_copy_casts_no_vote() {
        let Some(directory) = test_directory("composite", "linear-unprofitable-no-false-fork")
        else {
            return;
        };
        let mut store = composite(&directory, 256, 32, 1 << 30);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // Shared 1-page prefix A (PAGE_RECORD = 16 KiB, ROW_RECORD = 48 KiB):
        // fork_dedup_profitable(1, k, 16 KiB, 48 KiB) triggers only at k = 5 distinct branches.
        let base_tokens: Vec<u32> = (0..64u32).map(|t| t.wrapping_mul(31) + 5).collect();
        let branch_history = |branch: u32, extra: usize| {
            let mut h = PrefixHistory::new(IDENTITY);
            let mut toks = base_tokens.clone();
            toks.extend((0..extra as u32).map(|i| 20_000 * branch + i + 1));
            h.append(&toks, &[]).unwrap();
            h
        };
        let h_linear = branch_history(1, 13 * 64);
        let mut shared = checkpoint(&mut ids, &h_linear, 64, None, pages(0..1), 1, StateSlotId(1));
        shared.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&shared).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&shared.key));

        // 12 consecutive unprofitable turns along ONE linear conversation all share the same
        // direct branch child under `shared`, so branch count stays at 1 with zero false promotion.
        let direct_child_key = h_linear.key_at(2 * PAGE_TOKENS).unwrap();
        for turn in 2..=13u64 {
            let mut cp = checkpoint(
                &mut ids,
                &h_linear,
                turn * PAGE_TOKENS,
                Some((turn - 1) * PAGE_TOKENS),
                pages(0..turn as u32),
                1,
                StateSlotId(turn as u32),
            );
            cp.ancestors = (1..turn)
                .rev()
                .map(|t| h_linear.key_at(t * PAGE_TOKENS).unwrap())
                .collect();
            cp.prefill_saved_ns = 10_000;
            assert_eq!(store.store(&cp).unwrap(), StoreOutcome::Queued);
            poll_until(&mut store, &mut events, |s| s.dram_only.contains(&cp.key));
            assert!(
                store.dram_only.contains(&shared.key),
                "linear turn {turn} must not falsely promote shared ancestor"
            );
            assert_eq!(
                store.dram_only_descendants[&shared.key].len(),
                1,
                "linear turn {turn} must map to the single direct branch child"
            );
            assert!(store.dram_only_descendants[&shared.key].contains(&direct_child_key));
        }

        // A queued branch whose memory copy fails must cast zero votes.
        let h_fail = branch_history(99, 64);
        let failed_cp = checkpoint(
            &mut ids,
            &h_fail,
            2 * PAGE_TOKENS,
            Some(PAGE_TOKENS),
            pages(0..2),
            1,
            StateSlotId(50),
        );
        store.outbound.insert(
            failed_cp.key,
            Outbound {
                parent: None,
                memory_parent: None,
                bucket: failed_cp.bucket,
                tail_pages: 2,
                prefill_saved_ns: 50_000_000,
                parent_failed: false,
                write: None,
            },
        );
        store.memory_stored(
            failed_cp.id,
            failed_cp.key,
            Err(invalid("injected copy failure")),
            &mut events,
        );
        assert_eq!(store.dram_only_descendants[&shared.key].len(), 1);
        assert!(store.dram_only.contains(&shared.key));

        // Distinct sibling branches 2..=4 stay below the threshold; queueing branch 2 does not
        // record a vote until its copy completes in `memory_stored`.
        for branch in 2..=4u32 {
            let hb = branch_history(branch, 64);
            let mut child = checkpoint(
                &mut ids,
                &hb,
                2 * PAGE_TOKENS,
                Some(PAGE_TOKENS),
                pages(0..2),
                1,
                StateSlotId(20 + branch),
            );
            child.prefill_saved_ns = 50_000_000;
            let before_count = store.dram_only_descendants[&shared.key].len();
            assert_eq!(store.store(&child).unwrap(), StoreOutcome::Queued);
            assert_eq!(
                store.dram_only_descendants[&shared.key].len(),
                before_count,
                "queueing a descendant must not record a fork vote before copy completion"
            );
            poll_until(&mut store, &mut events, |s| s.disk.index().contains(&child.key));
            assert!(store.dram_only.contains(&shared.key));
            assert_eq!(store.dram_only_descendants[&shared.key].len(), branch as usize);
        }

        // Branch 5 crosses `(5 - 1) * 16 KiB > 48 KiB` and promotes `shared`.
        let h5 = branch_history(5, 64);
        let mut b5 = checkpoint(
            &mut ids,
            &h5,
            2 * PAGE_TOKENS,
            Some(PAGE_TOKENS),
            pages(0..2),
            1,
            StateSlotId(30),
        );
        b5.prefill_saved_ns = 50_000_000;
        assert_eq!(store.store(&b5).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&b5.key));
        assert!(!store.dram_only.contains(&shared.key));
        assert!(store.parked.contains_key(&shared.key));
        assert!(store.outbound.contains_key(&shared.key));

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn standalone_nvme_bytes_excludes_row_when_row_is_absent() {
        let Some(directory) = test_directory("composite", "rowless-nvme-pricing") else {
            return;
        };
        let mut store = composite(&directory, 16, 4, 1 << 30);
        let h = history(256);
        let key = h.key_at(2 * PAGE_TOKENS).unwrap();

        assert_eq!(
            store.standalone_nvme_bytes(&key, true),
            2 * PAGE_RECORD + ROW_RECORD
        );
        assert_eq!(store.standalone_nvme_bytes(&key, false), 2 * PAGE_RECORD);

        // At INITIAL_STAGED_DISK_RATE (3 GB/s) and INITIAL_MEMORY_RATE (20 GB/s):
        // - 2 pages + row (80 KiB): ~31.4 us transfer -> needs > 62.8 us saved prefill
        // - 2 pages only  (32 KiB): ~12.6 us transfer -> needs > 25.2 us saved prefill
        let saved_ns = 40_000; // 40 us (half = 20 us): unprofitable with row, profitable without
        assert!(!store.spill_eligible_nvme(&key, None, true, saved_ns).0);
        assert!(store.spill_eligible_nvme(&key, None, false, saved_ns).0);

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn gpu_compaction_omitting_intermediate_ancestor_does_not_falsely_promote_linear_chain() {
        let Some(directory) = test_directory("composite", "gpu-compaction-no-false-fork") else {
            return;
        };
        let mut store = composite(&directory, 64, 16, 1 << 30);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // Linear chain A (64) -> B (128) -> C (192) -> D (256) -> E (320) -> F (384).
        let h = history(6 * PAGE_TOKENS);
        let mut a = checkpoint(&mut ids, &h, 64, None, pages(0..1), 1, StateSlotId(1));
        a.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&a).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&a.key));

        let mut b = checkpoint(&mut ids, &h, 128, Some(64), pages(0..2), 1, StateSlotId(2));
        b.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&b).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&b.key));
        assert_eq!(store.dram_only_descendants[&a.key].len(), 1);
        assert!(store.dram_only_descendants[&a.key].contains(&b.key));

        let mut c = checkpoint(&mut ids, &h, 192, Some(128), pages(0..3), 1, StateSlotId(3));
        c.ancestors = vec![b.key, a.key];
        c.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&c).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&c.key));
        assert_eq!(store.dram_only_descendants[&a.key].len(), 1);

        // GPU cache compacts B (128) into C (192), so D (256) offers only [C (192), A (64)].
        // `branch_representative(C, A)` must resolve C -> B so A stays at 1 branch vote.
        let mut d = checkpoint(&mut ids, &h, 256, Some(192), pages(0..4), 1, StateSlotId(4));
        d.ancestors = vec![c.key, a.key];
        d.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&d).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&d.key));
        assert!(store.dram_only.contains(&a.key));
        assert_eq!(store.dram_only_descendants[&a.key].len(), 1);
        assert!(store.dram_only_descendants[&a.key].contains(&b.key));

        // Further compaction omits both B and C: E (320) offers [D (256), A (64)] and F (384)
        // offers [E (320), A (64)]. All resolve transitively back to B, never promoting A.
        let mut e = checkpoint(&mut ids, &h, 320, Some(256), pages(0..5), 1, StateSlotId(5));
        e.ancestors = vec![d.key, a.key];
        e.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&e).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&e.key));
        assert!(store.dram_only.contains(&a.key));
        assert_eq!(store.dram_only_descendants[&a.key].len(), 1);

        let mut f = checkpoint(&mut ids, &h, 384, Some(320), pages(0..6), 1, StateSlotId(6));
        f.ancestors = vec![e.key, a.key];
        f.prefill_saved_ns = 50_000_000;
        assert_eq!(store.store(&f).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&f.key));
        assert!(store.dram_only.contains(&a.key));
        assert_eq!(store.dram_only_descendants[&a.key].len(), 1);
        assert!(store.dram_only_descendants[&a.key].contains(&b.key));

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn fork_dedup_credits_only_marginal_pages_below_durable_disk_parent() {
        let Some(directory) = test_directory("composite", "fork-dedup-marginal-pages") else {
            return;
        };
        let mut store = composite(&directory, 256, 32, 1 << 30);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // Shared 101-page prefix: first 100 pages live in a durable NVMe parent `P`,
        // while `A` (101 pages) is DRAM-only and adds only 1 marginal page above `P`.
        let base_tokens: Vec<u32> = (0..(101 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(19) + 7)
            .collect();
        let branch_history = |branch: u32| {
            let mut h = PrefixHistory::new(IDENTITY);
            let mut toks = base_tokens.clone();
            toks.extend((0..PAGE_TOKENS as u32).map(|i| 100_000 * branch + i + 1));
            h.append(&toks, &[]).unwrap();
            h
        };
        let h1 = branch_history(1);

        let mut p = checkpoint(
            &mut ids,
            &h1,
            100 * PAGE_TOKENS,
            None,
            pages(0..100),
            100,
            StateSlotId(1),
        );
        p.prefill_saved_ns = 1_000_000_000;
        assert_eq!(store.store(&p).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.parked.contains_key(&p.key));
        store.spill(p.key);
        poll_until(&mut store, &mut events, |s| s.outbound.is_empty());
        assert!(store.disk.index().node(&p.key).unwrap().ready);

        // `A` adds 1 page above durable `P`, unprofitable standalone -> stays `dram_only`.
        let mut a = checkpoint(
            &mut ids,
            &h1,
            101 * PAGE_TOKENS,
            Some(100 * PAGE_TOKENS),
            pages(0..101),
            1,
            StateSlotId(2),
        );
        a.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&a).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&a.key));
        assert_eq!(store.disk.index().node(&a.key).unwrap().parent, Some(p.key));

        // With PAGE_RECORD = 16 KiB and ROW_RECORD = 48 KiB, 1 marginal page needs 5 distinct
        // branches (`(5 - 1) * 16 KiB > 48 KiB`). Branches 1..=4 must NOT promote `A`
        // (whereas crediting all 101 pages would have falsely promoted at branch 2).
        for branch in 1..=4u32 {
            let hb = branch_history(branch);
            let mut child = checkpoint(
                &mut ids,
                &hb,
                102 * PAGE_TOKENS,
                Some(101 * PAGE_TOKENS),
                pages(0..102),
                1,
                StateSlotId(10 + branch),
            );
            child.ancestors = vec![a.key, p.key];
            child.prefill_saved_ns = 1_000_000_000;
            assert_eq!(store.store(&child).unwrap(), StoreOutcome::Queued);
            poll_until(&mut store, &mut events, |s| s.disk.index().contains(&child.key));
            assert_eq!(
                store.disk.index().node(&child.key).unwrap().parent,
                Some(p.key)
            );
            assert!(
                store.dram_only.contains(&a.key),
                "branch {branch} must not promote 1-marginal-page ancestor above durable parent"
            );
            assert_eq!(store.dram_only_descendants[&a.key].len(), branch as usize);
        }

        // Branch 5 crosses `(5 - 1) * 1 * 16 KiB > 48 KiB` and promotes `A`.
        let h5 = branch_history(5);
        let mut b5 = checkpoint(
            &mut ids,
            &h5,
            102 * PAGE_TOKENS,
            Some(101 * PAGE_TOKENS),
            pages(0..102),
            1,
            StateSlotId(20),
        );
        b5.ancestors = vec![a.key, p.key];
        b5.prefill_saved_ns = 1_000_000_000;
        assert_eq!(store.store(&b5).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&b5.key));
        assert!(!store.dram_only.contains(&a.key));
        assert!(store.parked.contains_key(&a.key));

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn composite_pool_spill_gate_keeps_nvme_profitable_pool_unprofitable_record_on_nvme() {
        let Some(directory) = test_directory("composite", "nvme-to-pool-profitability") else {
            return;
        };
        let h1 = history(128);
        let mut h2 = PrefixHistory::new(IDENTITY);
        h2.append(&vec![888u32; 128], &[]).unwrap();
        let mut ids = Ids::new();
        let mut cp1 = checkpoint(&mut ids, &h1, 64, None, pages(0..1), 1, StateSlotId(1));
        let mut cp2 = checkpoint(&mut ids, &h2, 64, None, pages(1..2), 1, StateSlotId(2));
        // 1 page (16 KiB) + row (48 KiB) = 64 KiB:
        // - local NVMe @ 3 GB/s + DRAM @ 20 GB/s: ~25.1 us -> profitable at 100 us saved (half = 50 us)
        // - remote pool @ 0.4 GB/s: ~163.8 us -> unprofitable at 100 us saved!
        cp1.prefill_saved_ns = 100_000;
        cp2.prefill_saved_ns = 100_000;

        let limit = Header::new(
            &geometry(),
            IDENTITY,
            FINGERPRINT,
            cp1.key,
            None,
            cp1.bucket,
            1,
            std::time::SystemTime::now(),
        )
        .unwrap()
        .length_with_row();
        let mut store = composite(&directory, 32, 8, limit);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
        store.announce_to(Announcer::new(Arc::new(tokio::sync::Notify::new())));
        store.set_spill(true);
        store.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
            level: crate::levels::Level::RemoteNvme,
            rate_bytes_per_sec: 400_000_000.0,
        }));

        let mut events = Vec::new();
        assert_eq!(store.store(&cp1).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.parked.contains_key(&cp1.key));
        store.spill(cp1.key);
        poll_until(&mut store, &mut events, |s| s.outbound.is_empty());
        assert_eq!(store.stats().disk_records, 1);
        assert!(!store.spill_eligible_pool(cp1.key));

        // Maintenance / polling must leave `cp1` on local NVMe without retiring it to the pool.
        store.poll(&mut events).unwrap();
        assert!(store.take_retiring().is_empty());
        assert!(store.disk.index().contains(&cp1.key));

        // Storing a second NVMe-profitable record triggers NVMe space pressure, which evicts `cp1`
        // locally instead of handing it over to the slower remote pool.
        assert_eq!(store.store(&cp2).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.parked.contains_key(&cp2.key));
        store.spill(cp2.key);
        poll_until(&mut store, &mut events, |s| s.outbound.is_empty());
        assert!(store.take_retiring().is_empty());
        assert!(!store.disk.index().contains(&cp1.key));
        assert!(store.disk.index().node(&cp2.key).unwrap().ready);
        let stats = store.stats();
        assert_eq!(stats.spill_skipped_unprofitable, [0, 1]);
        assert_eq!(
            stats.spill_skipped_unprofitable_bytes,
            [0, PAGE_RECORD + ROW_RECORD]
        );

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn evicting_dram_only_shadow_preserves_durable_rowless_nvme_parent() {
        let Some(directory) = test_directory("composite", "dram-only-shadow-preserves-parent")
        else {
            return;
        };
        // Pool holds 1 page + 1 row: fits one 1-page record at a time.
        let mut store = composite(&directory, 1, 1, 1 << 30);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();

        let full = history(192);
        let mut h_other = PrefixHistory::new(IDENTITY);
        h_other.append(&vec![555u32; 64], &[]).unwrap();
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // Store and commit durable NVMe parent `p`, then thin its row so it is a rowless
        // committed ancestor on disk.
        let mut p = checkpoint(&mut ids, &full, 64, None, pages(0..1), 1, StateSlotId(1));
        p.prefill_saved_ns = 50_000_000;
        assert_eq!(store.store(&p).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.parked.contains_key(&p.key));
        store.spill(p.key);
        poll_until(&mut store, &mut events, |s| s.outbound.is_empty());
        store.disk.index_mut().drop_row(&p.key);
        let parent_path = store.disk.record(&p.key).unwrap().path.clone();
        assert!(parent_path.exists());
        assert!(!store.disk.index().node(&p.key).unwrap().row);

        // Store an unprofitable child `c` below `p` -> `p`'s DRAM copy is evicted, `c` lands as
        // an uncharged `dram_only` shadow linked under `p`.
        let mut c = checkpoint(&mut ids, &full, 128, Some(64), pages(0..2), 1, StateSlotId(2));
        c.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&c).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&c.key));
        assert_eq!(store.disk.index().node(&c.key).unwrap().parent, Some(p.key));

        // Storing an unrelated record evicts `c` from DRAM and reaps its uncharged shadow node.
        // The durable rowless NVMe parent `p` and its file must remain completely intact.
        let mut other = checkpoint(&mut ids, &h_other, 64, None, pages(2..3), 1, StateSlotId(3));
        other.prefill_saved_ns = 50_000_000;
        assert_eq!(store.store(&other).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&other.key));
        assert!(!store.dram_only.contains(&c.key));
        assert!(!store.disk.index().contains(&c.key));
        assert!(store.disk.index().contains(&p.key));
        assert!(store.disk.index().node(&p.key).unwrap().ready);
        assert!(parent_path.exists());
        assert_eq!(store.stats().disk_records, 1);

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn missing_host_intermediate_does_not_create_false_second_fork_vote() {
        let Some(directory) = test_directory("composite", "missing-intermediate-no-false-fork")
        else {
            return;
        };
        let mut store = composite(&directory, 64, 16, 1 << 30);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // Linear chain A (256 = 4p) -> B (320 = 5p) -> C (384 = 6p, absent from host) -> D (448 = 7p).
        // With 4 pages (64 KiB > 48 KiB ROW_RECORD), a false 2nd vote would immediately promote A.
        let h = history(7 * PAGE_TOKENS);
        let mut a = checkpoint(&mut ids, &h, 256, None, pages(0..4), 4, StateSlotId(1));
        a.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&a).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&a.key));

        let mut b = checkpoint(&mut ids, &h, 320, Some(256), pages(0..5), 1, StateSlotId(2));
        b.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&b).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&b.key));
        assert_eq!(store.dram_only_descendants[&a.key].len(), 1);
        assert!(store.dram_only_descendants[&a.key].contains(&b.key));

        // C (384) failed to copy to host (absent from both disk and memory indexes),
        // GPU compacted B, and D (448) offers [C, A].
        let c_key = h.key_at(384).unwrap();
        assert!(!store.disk.index().contains(&c_key));
        assert!(!store.memory.index().contains(&c_key));
        let mut d = checkpoint(&mut ids, &h, 448, Some(384), pages(0..7), 1, StateSlotId(3));
        d.ancestors = vec![c_key, a.key];
        d.prefill_saved_ns = 50_000_000;
        assert_eq!(store.store(&d).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&d.key));

        assert!(
            store.dram_only.contains(&a.key),
            "missing intermediate C must not falsely promote linear ancestor A"
        );
        assert!(!store.parked.contains_key(&a.key));
        assert_eq!(store.dram_only_descendants[&a.key].len(), 1);
        assert!(store.dram_only_descendants[&a.key].contains(&b.key));

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn ttl_expiry_of_dram_only_child_preserves_recently_used_rowless_disk_parent() {
        let Some(directory) = test_directory("composite", "ttl-expire-dram-only-preserves-parent")
        else {
            return;
        };
        let mut store = composite(&directory, 32, 8, 1 << 30);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();

        let full = history(192);
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // Commit durable NVMe parent `p`, then thin its row so it is a rowless ancestor on disk.
        let mut p = checkpoint(&mut ids, &full, 64, None, pages(0..1), 1, StateSlotId(1));
        p.prefill_saved_ns = 50_000_000;
        assert_eq!(store.store(&p).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.parked.contains_key(&p.key));
        store.spill(p.key);
        poll_until(&mut store, &mut events, |s| s.outbound.is_empty());
        store.disk.index_mut().drop_row(&p.key);
        let parent_path = store.disk.record(&p.key).unwrap().path.clone();
        assert!(parent_path.exists());
        assert!(!store.disk.index().node(&p.key).unwrap().row);

        // Store an unprofitable child `c` below `p` -> `dram_only` shadow linked under `p`.
        let mut c = checkpoint(&mut ids, &full, 128, Some(64), pages(0..2), 1, StateSlotId(2));
        c.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&c).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&c.key));
        assert_eq!(store.disk.index().node(&c.key).unwrap().parent, Some(p.key));

        // Age only `c` past TTL while keeping durable rowless parent `p` fresh.
        let now = std::time::SystemTime::now();
        store.disk.index_mut().max_age = Duration::from_secs(7200);
        store.disk.index_mut().node_mut(&p.key).unwrap().last_used = now;
        store.disk.index_mut().node_mut(&c.key).unwrap().last_used =
            now - Duration::from_secs(10_000);

        store.poll(&mut events).unwrap();
        assert!(!store.dram_only.contains(&c.key));
        assert!(!store.disk.index().contains(&c.key));
        assert!(!store.memory.index().contains(&c.key));
        assert_eq!(store.stats().expired, [1, 0]);
        assert!(
            store.disk.index().contains(&p.key),
            "recently-used durable rowless disk parent must survive dram_only child TTL expiry"
        );
        assert!(store.disk.index().node(&p.key).unwrap().ready);
        assert!(parent_path.exists());
        assert_eq!(store.stats().disk_records, 1);
        assert_eq!(store.stats().disk_reserved_records, 0);

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn republishing_recovered_disk_record_backfills_prefill_saved_ns_for_pool_gating() {
        use crate::store::TierStore;

        let Some(directory) = test_directory("composite", "recovered-backfill-pool-gate") else {
            return;
        };
        let full = history(128);
        let mut ids = Ids::new();
        let mut events = Vec::new();
        let mut r = checkpoint(&mut ids, &full, 64, None, pages(0..1), 1, StateSlotId(1));
        r.prefill_saved_ns = 50_000_000;

        {
            let mut store = composite(&directory, 32, 8, 1 << 30);
            let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
            store.memory =
                MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
            assert_eq!(store.store(&r).unwrap(), StoreOutcome::Queued);
            poll_until(&mut store, &mut events, |s| s.parked.contains_key(&r.key));
            store.spill(r.key);
            poll_until(&mut store, &mut events, |s| s.outbound.is_empty());
            assert!(store.disk.index().node(&r.key).unwrap().ready);
            store.close().unwrap();
        }

        // Reopen from disk: recovered record starts with `prefill_saved_ns == 0`.
        let mut recovered = composite(&directory, 32, 8, 1 << 30);
        assert!(recovered.disk.index().node(&r.key).unwrap().ready);
        assert_eq!(recovered.disk.index().prefill_saved_ns(&r.key), 0);
        recovered.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
            level: crate::levels::Level::RemoteNvme,
            rate_bytes_per_sec: 1_000_000.0,
        }));
        assert!(recovered.spill_eligible_pool(r.key));

        // Republishing with an unprofitable prefill price returns `Present` AND backfills
        // `prefill_saved_ns` so pool spill gating now rejects it.
        let mut reoffer = r.clone();
        reoffer.prefill_saved_ns = 10_000;
        assert_eq!(recovered.store(&reoffer).unwrap(), StoreOutcome::Present);
        assert_eq!(recovered.disk.index().prefill_saved_ns(&r.key), 10_000);
        assert!(!recovered.spill_eligible_pool(r.key));

        recovered.close().unwrap();
        drop(recovered);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn unaligned_marginal_pages_and_zero_page_fork_vote_bounds() {
        let Some(directory) = test_directory("composite", "unaligned-marginal-and-zero-page-fork")
        else {
            return;
        };
        let mut store = composite(&directory, 128, 16, 1 << 30);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // (a) Unaligned durable parent at 127 tokens (1 page) -> fork at 128 tokens (2 pages).
        // Page-count difference is 2 - 1 = 1 marginal page (whereas (128 - 127) / 64 == 0).
        let base_a: Vec<u32> = (0..128u32).map(|t| t.wrapping_mul(29) + 3).collect();
        let branch_a = |branch: u32| {
            let mut h = PrefixHistory::new(IDENTITY);
            let mut toks = base_a.clone();
            toks.extend((0..64u32).map(|i| 10_000 * branch + i + 1));
            h.append(&toks, &[]).unwrap();
            h
        };
        let h1 = branch_a(1);
        let mut p_unaligned =
            checkpoint(&mut ids, &h1, 127, None, pages(0..1), 1, StateSlotId(1));
        p_unaligned.prefill_saved_ns = 1_000_000_000;
        assert_eq!(store.store(&p_unaligned).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.parked.contains_key(&p_unaligned.key));
        store.spill(p_unaligned.key);
        poll_until(&mut store, &mut events, |s| s.outbound.is_empty());

        let mut fork_a =
            checkpoint(&mut ids, &h1, 128, Some(127), pages(0..2), 1, StateSlotId(2));
        fork_a.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&fork_a).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&fork_a.key));

        // 1 marginal page (16 KiB) vs 48 KiB row promotes on branch 5 (`4 * 16 > 48`).
        for branch in 1..=5u32 {
            let hb = branch_a(branch);
            let mut child = checkpoint(
                &mut ids,
                &hb,
                192,
                Some(128),
                pages(0..3),
                1,
                StateSlotId(10 + branch),
            );
            child.ancestors = vec![fork_a.key, p_unaligned.key];
            child.prefill_saved_ns = 1_000_000_000;
            assert_eq!(store.store(&child).unwrap(), StoreOutcome::Queued);
            poll_until(&mut store, &mut events, |s| s.disk.index().contains(&child.key));
        }
        assert!(
            !store.dram_only.contains(&fork_a.key) && store.parked.contains_key(&fork_a.key),
            "unaligned durable parent (127) -> fork (128) must credit 1 marginal page and promote"
        );

        // (b) Zero marginal pages: durable parent at 64 tokens (1 page) -> fork at 100 tokens (1 page).
        // Distinct branches below `fork_z` must NOT accumulate keys in `dram_only_descendants`.
        let base_z: Vec<u32> = (0..100u32).map(|t| t.wrapping_mul(37) + 11).collect();
        let branch_z = |branch: u32| {
            let mut h = PrefixHistory::new(IDENTITY);
            let mut toks = base_z.clone();
            toks.extend((0..92u32).map(|i| 50_000 * branch + i + 1));
            h.append(&toks, &[]).unwrap();
            h
        };
        let hz1 = branch_z(1);
        let mut p_z = checkpoint(&mut ids, &hz1, 64, None, pages(0..1), 1, StateSlotId(20));
        p_z.prefill_saved_ns = 1_000_000_000;
        assert_eq!(store.store(&p_z).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.parked.contains_key(&p_z.key));
        store.spill(p_z.key);
        poll_until(&mut store, &mut events, |s| {
            !s.outbound.contains_key(&p_z.key)
                && s.disk.index().node(&p_z.key).is_some_and(|n| n.ready)
        });

        let mut fork_z =
            checkpoint(&mut ids, &hz1, 100, Some(64), pages(0..1), 0, StateSlotId(21));
        fork_z.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&fork_z).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&fork_z.key));

        for branch in 1..=6u32 {
            let hzb = branch_z(branch);
            let mut child = checkpoint(
                &mut ids,
                &hzb,
                192,
                Some(100),
                pages(0..3),
                2,
                StateSlotId(30 + branch),
            );
            child.ancestors = vec![fork_z.key, p_z.key];
            child.prefill_saved_ns = 1_000_000_000;
            assert_eq!(store.store(&child).unwrap(), StoreOutcome::Queued);
            poll_until(&mut store, &mut events, |s| s.disk.index().contains(&child.key));
        }
        assert!(store.dram_only.contains(&fork_z.key));
        assert!(
            !store.dram_only_descendants.contains_key(&fork_z.key),
            "zero-marginal-page fork must not accumulate unbounded descendant votes"
        );

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn skipped_dram_only_tail_charges_only_own_write_bytes_and_no_disk_reservation() {
        let Some(directory) = test_directory("composite", "skipped-tail-accounting") else {
            return;
        };
        let mut store = composite(&directory, 256, 32, 1 << 30);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // Commit a durable 100-page parent on disk.
        let h = history(101 * PAGE_TOKENS);
        let mut p = checkpoint(
            &mut ids,
            &h,
            100 * PAGE_TOKENS,
            None,
            pages(0..100),
            100,
            StateSlotId(1),
        );
        p.prefill_saved_ns = 1_000_000_000;
        assert_eq!(store.store(&p).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.parked.contains_key(&p.key));
        store.spill(p.key);
        poll_until(&mut store, &mut events, |s| s.outbound.is_empty());

        // Store an unprofitable 1-page tail below the 100-page durable parent -> `dram_only`.
        let mut tail = checkpoint(
            &mut ids,
            &h,
            101 * PAGE_TOKENS,
            Some(100 * PAGE_TOKENS),
            pages(0..101),
            1,
            StateSlotId(2),
        );
        tail.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&tail).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&tail.key));

        let stats = store.stats();
        assert_eq!(stats.spill_skipped_unprofitable, [1, 0]);
        assert_eq!(
            stats.spill_skipped_unprofitable_bytes,
            [PAGE_RECORD + ROW_RECORD, 0],
            "skipped NVMe bytes must credit only the 1-page tail + row, not the 100-page parent"
        );
        assert_eq!(stats.disk_reserved_records, 0);
        assert_eq!(stats.disk_reserved_bytes, 0);

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn gpu_compaction_heir_lineage_prevents_false_second_fork_vote() {
        let Some(directory) = test_directory("composite", "gpu-compaction-heir-lineage") else {
            return;
        };
        let mut store = composite(&directory, 128, 16, 1 << 30);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // (a) Single-hop compaction B -> C before C is published:
        // A is 4 pages (64 KiB > 48 KiB row), so a second distinct vote would falsely promote A.
        let h = history(10 * PAGE_TOKENS);
        let mut a = checkpoint(&mut ids, &h, 4 * PAGE_TOKENS, None, pages(0..4), 4, StateSlotId(1));
        a.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&a).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&a.key));

        let mut b = checkpoint(
            &mut ids,
            &h,
            5 * PAGE_TOKENS,
            Some(4 * PAGE_TOKENS),
            pages(0..5),
            1,
            StateSlotId(2),
        );
        b.prefill_saved_ns = 1_000_000_000;
        assert_eq!(store.store(&b).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&b.key));
        assert_eq!(store.dram_only_descendants[&a.key], HashSet::from([b.key]));
        assert!(store.dram_only.contains(&a.key));

        // Helios compacts B into C before C publishes; C offers only `[a.key]` (without `b.key`).
        let mut c = checkpoint(
            &mut ids,
            &h,
            6 * PAGE_TOKENS,
            Some(4 * PAGE_TOKENS),
            pages(0..6),
            2,
            StateSlotId(3),
        );
        c.prefill_saved_ns = 1_000_000_000;
        store.evicted(b.key, Some(&c));
        assert_eq!(store.store(&c).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&c.key));
        assert_eq!(
            store.dram_only_descendants[&a.key],
            HashSet::from([b.key]),
            "compacted heir C must resolve back to B instead of adding a second fork vote"
        );
        assert!(store.dram_only.contains(&a.key));
        assert!(!store.parked.contains_key(&a.key));

        // (b) Multi-hop compaction B2 -> C2 -> D2 before D2 publishes (C2 is never published).
        let mut h2 = PrefixHistory::new(IDENTITY);
        let toks2: Vec<u32> = (0..(10 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(17) + 99)
            .collect();
        h2.append(&toks2, &[]).unwrap();

        let mut a2 = checkpoint(
            &mut ids,
            &h2,
            4 * PAGE_TOKENS,
            None,
            pages(0..4),
            4,
            StateSlotId(11),
        );
        a2.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&a2).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&a2.key));

        let mut b2 = checkpoint(
            &mut ids,
            &h2,
            5 * PAGE_TOKENS,
            Some(4 * PAGE_TOKENS),
            pages(0..5),
            1,
            StateSlotId(12),
        );
        b2.prefill_saved_ns = 1_000_000_000;
        assert_eq!(store.store(&b2).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&b2.key));
        assert_eq!(
            store.dram_only_descendants[&a2.key],
            HashSet::from([b2.key])
        );

        let c2 = checkpoint(
            &mut ids,
            &h2,
            6 * PAGE_TOKENS,
            Some(4 * PAGE_TOKENS),
            pages(0..6),
            2,
            StateSlotId(13),
        );
        let mut d2 = checkpoint(
            &mut ids,
            &h2,
            7 * PAGE_TOKENS,
            Some(4 * PAGE_TOKENS),
            pages(0..7),
            3,
            StateSlotId(14),
        );
        d2.prefill_saved_ns = 1_000_000_000;
        store.evicted(b2.key, Some(&c2));
        store.evicted(c2.key, Some(&d2));
        assert_eq!(store.store(&d2).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&d2.key));
        assert_eq!(
            store.dram_only_descendants[&a2.key],
            HashSet::from([b2.key]),
            "multi-hop compacted heir D2 must resolve through C2 back to B2"
        );
        assert!(store.dram_only.contains(&a2.key));
        assert!(!store.parked.contains_key(&a2.key));

        // (c) `evictions_lost` clears both compaction lineage and previously collected
        // `dram_only_descendants` votes so lost notices cannot cause false promotion.
        assert!(!store.compacted_parent.is_empty());
        assert!(!store.dram_only_descendants.is_empty());
        store.evictions_lost();
        assert!(store.compacted_parent.is_empty());
        assert!(store.compacted_order.is_empty());
        assert!(store.dram_only_descendants.is_empty());

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn dram_only_child_does_not_block_reclaiming_nvme_root_under_disk_pressure() {
        let Some(directory) = test_directory("composite", "dram-only-child-disk-reclaim") else {
            return;
        };
        let mut store = composite(&directory, 64, 16, 1 << 30);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // Commit durable NVMe root A (2 pages), then cap disk limit to exactly A's footprint.
        let ha = history(4 * PAGE_TOKENS);
        let mut a = checkpoint(
            &mut ids,
            &ha,
            2 * PAGE_TOKENS,
            None,
            pages(0..2),
            2,
            StateSlotId(1),
        );
        a.prefill_saved_ns = 1_000_000_000;
        assert_eq!(store.store(&a).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.parked.contains_key(&a.key));
        store.spill(a.key);
        poll_until(&mut store, &mut events, |s| {
            !s.outbound.contains_key(&a.key) && s.disk.index().node(&a.key).is_some_and(|n| n.ready)
        });
        let root_disk_bytes = store.disk.used();
        // Set disk limit large enough for `A -> B` (`root_disk_bytes + 1 page + row + header`)
        // to pass chain-feasibility checks, while `A + X` (`2 * root_disk_bytes`) still exceeds
        // the limit and forces A's eviction.
        store.disk.set_limit(2 * root_disk_bytes - PAGE_RECORD);

        // Attach unprofitable DRAM-only child B beneath durable NVMe root A.
        let mut b = checkpoint(
            &mut ids,
            &ha,
            3 * PAGE_TOKENS,
            Some(2 * PAGE_TOKENS),
            pages(0..3),
            1,
            StateSlotId(2),
        );
        b.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&b).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&b.key));
        assert_eq!(store.disk.index().node(&a.key).unwrap().children(), 1);

        // (a) Store an unrelated profitable root X needing A's disk space: reservation in
        // `memory_stored` must evict B's shadow, reclaim A from NVMe, and let X commit.
        let mut hx = PrefixHistory::new(IDENTITY);
        let toks_x: Vec<u32> = (0..(4 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(31) + 7)
            .collect();
        hx.append(&toks_x, &[]).unwrap();
        let mut x = checkpoint(
            &mut ids,
            &hx,
            2 * PAGE_TOKENS,
            None,
            pages(0..2),
            2,
            StateSlotId(3),
        );
        x.prefill_saved_ns = 1_000_000_000;
        assert_eq!(store.store(&x).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| {
            s.parked.get(&x.key).is_some_and(|p| p.reserved)
        });
        assert!(!store.dram_only.contains(&b.key));
        assert!(!store.disk.index().contains(&b.key));
        assert!(!store.disk.index().contains(&a.key));
        if !store.parked[&x.key].writing {
            assert_eq!(store.spill(x.key), Some(x.key));
        }
        assert!(store.parked[&x.key].writing);
        poll_until(&mut store, &mut events, |s| {
            !s.outbound.contains_key(&x.key) && s.disk.index().node(&x.key).is_some_and(|n| n.ready)
        });

        // (b) Same check through `spill()` for a parked unreserved record Y:
        // attach DRAM-only shadow B2 under X, pin X while Y lands so Y parks unreserved,
        // then unpin X and spill Y.
        let mut b2 = checkpoint(
            &mut ids,
            &hx,
            3 * PAGE_TOKENS,
            Some(2 * PAGE_TOKENS),
            pages(0..3),
            1,
            StateSlotId(4),
        );
        b2.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&b2).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&b2.key));

        store.disk.index_mut().pin(&x.key).unwrap();
        let mut hy = PrefixHistory::new(IDENTITY);
        let toks_y: Vec<u32> = (0..(4 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(43) + 19)
            .collect();
        hy.append(&toks_y, &[]).unwrap();
        let mut y = checkpoint(
            &mut ids,
            &hy,
            2 * PAGE_TOKENS,
            None,
            pages(0..2),
            2,
            StateSlotId(5),
        );
        y.prefill_saved_ns = 1_000_000_000;
        assert_eq!(store.store(&y).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| {
            s.parked.get(&y.key).is_some_and(|p| !p.reserved)
        });
        store.disk.index_mut().unpin(&x.key).unwrap();

        assert_eq!(store.spill(y.key), Some(y.key));
        assert!(!store.dram_only.contains(&b2.key));
        assert!(!store.disk.index().contains(&x.key));
        poll_until(&mut store, &mut events, |s| {
            !s.outbound.contains_key(&y.key) && s.disk.index().node(&y.key).is_some_and(|n| n.ready)
        });

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn packed_standalone_nvme_bytes_uses_raw_upload_and_packed_skipped_bytes() {
        use crate::memory::PackedMemory;
        use crate::shared::wire::{
            PackedUnit,
            packed_unit::{Kind, Representation},
        };

        let Some(directory) = test_directory("composite", "packed-nvme-upload-and-skipped-bytes")
        else {
            return;
        };
        let mut store = composite(&directory, 32, 8, 1 << 30);
        let mut ids = Ids::new();
        let mut events = Vec::new();

        let h = history(2 * PAGE_TOKENS);
        let mut cp = checkpoint(&mut ids, &h, PAGE_TOKENS, None, pages(0..1), 1, StateSlotId(1));
        // 1 us prefill saved: unprofitable against 256 B disk + 64 KiB logical upload (~3.36 us).
        cp.prefill_saved_ns = 1_000;
        copy_landed(&mut store, &cp, None, 1);

        let packed = Arc::new(PackedMemory {
            first_page: 0,
            page_count: 1,
            pages: vec![(
                PackedUnit {
                    kind: Kind::Page as i32,
                    logical_index: 0,
                    stored_rank: 0,
                    representation: Representation::Packet as i32,
                    profile: vec![1u8; 32],
                    original_length: PAGE_RECORD,
                    stored_length: 128,
                    stored_crc: 1,
                    original_crc: 2,
                    raw_xxh3: 0,
                    replicas: Vec::new(),
                },
                0,
            )],
            row: Some(vec![(
                PackedUnit {
                    kind: Kind::Row as i32,
                    logical_index: 0,
                    stored_rank: 0,
                    representation: Representation::Packet as i32,
                    profile: vec![1u8; 32],
                    original_length: ROW_RECORD,
                    stored_length: 128,
                    stored_crc: 3,
                    original_crc: 4,
                    raw_xxh3: 0,
                    replicas: Vec::new(),
                },
                0,
            )]),
        });
        assert_eq!(packed.stored_bytes(true), 256);
        store
            .memory
            .index_mut()
            .node_mut(&cp.key)
            .unwrap()
            .location
            .packed = Some(packed.clone());

        // `standalone_nvme_bytes` must match `CompositeStore::hit` cold-restore pricing:
        // both disk read and GPU upload charge uncompressed logical bytes (`PAGE_RECORD + ROW_RECORD`).
        let raw_bytes = PAGE_RECORD + ROW_RECORD;
        assert_eq!(store.standalone_nvme_bytes(&cp.key, true), raw_bytes);
        let disk_rate = store.disk_inbound_rate.get().max(1.0);
        let memory_rate = store.memory.active_inbound_rate().max(1.0);
        let write_gate_seconds = raw_bytes as f64 / disk_rate + raw_bytes as f64 / memory_rate;

        // When skipped as unprofitable, skipped NVMe write volume still credits packed stored bytes.
        store.memory_stored(cp.id, cp.key, Ok(256), &mut events);
        assert!(store.dram_only.contains(&cp.key));
        let stats = store.stats();
        assert_eq!(stats.spill_skipped_unprofitable, [1, 0]);
        assert_eq!(stats.spill_skipped_unprofitable_bytes, [256, 0]);

        // Verify `CompositeStore::hit` produces the exact same cold-restore duration
        // for a nonresident packed v4 record of the same geometry.
        let mut h2 = PrefixHistory::new(IDENTITY);
        let toks2: Vec<u32> = (0..(2 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(29) + 13)
            .collect();
        h2.append(&toks2, &[]).unwrap();
        let mut cp2 = checkpoint(
            &mut ids,
            &h2,
            PAGE_TOKENS,
            None,
            pages(0..1),
            1,
            StateSlotId(2),
        );
        cp2.prefill_saved_ns = 1_000_000_000;
        copy_landed(&mut store, &cp2, None, 2);
        store
            .memory
            .index_mut()
            .node_mut(&cp2.key)
            .unwrap()
            .location
            .packed = Some(packed);
        store.memory_stored(cp2.id, cp2.key, Ok(256), &mut events);
        assert!(store.parked.contains_key(&cp2.key));
        store.spill(cp2.key);
        poll_until(&mut store, &mut events, |s| {
            !s.outbound.contains_key(&cp2.key) && s.disk.index().node(&cp2.key).is_some_and(|n| n.ready)
        });
        assert!(
            store
                .disk
                .record(&cp2.key)
                .unwrap()
                .header
                .packed
                .is_some(),
            "spilled cold-hit fixture must be a packed v4 disk record"
        );
        store.remove_copy(cp2.key);
        let chain = store
            .disk
            .index_mut()
            .lookup_below(&h2, 0, u64::MAX, |n| n.ready)
            .unwrap();
        let cold_hit = store.hit(chain);
        assert!((cold_hit.estimated_seconds - write_gate_seconds).abs() < 1e-12);

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn batch_reclaim_clears_multiple_dram_only_siblings_and_skips_pinned_durable_parent() {
        let Some(directory) = test_directory("composite", "dram-only-batch-and-pinned-parent")
        else {
            return;
        };
        let mut store = composite(&directory, 64, 16, 1 << 30);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // Commit durable NVMe root A (2 pages).
        let base_toks: Vec<u32> = (0..(2 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(11) + 3)
            .collect();
        let mut ha = PrefixHistory::new(IDENTITY);
        ha.append(&base_toks, &[]).unwrap();
        let mut a = checkpoint(
            &mut ids,
            &ha,
            2 * PAGE_TOKENS,
            None,
            pages(0..2),
            2,
            StateSlotId(1),
        );
        a.prefill_saved_ns = 1_000_000_000;
        assert_eq!(store.store(&a).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.parked.contains_key(&a.key));
        store.spill(a.key);
        poll_until(&mut store, &mut events, |s| {
            !s.outbound.contains_key(&a.key) && s.disk.index().node(&a.key).is_some_and(|n| n.ready)
        });
        let root_disk_bytes = store.disk.used();

        // (a) Attach 4 unprofitable DRAM-only sibling shadows under A (fewer than the
        // fork-promotion threshold of 5 for 16 KiB pages / 48 KiB rows) and cap disk so
        // an unrelated durable root X must reclaim A.
        store.disk.set_limit(2 * root_disk_bytes - PAGE_RECORD);
        let mut siblings = Vec::new();
        for i in 0..4u32 {
            let mut hs = PrefixHistory::new(IDENTITY);
            let mut toks = base_toks.clone();
            toks.extend((0..PAGE_TOKENS as u32).map(|t| t + 10_000 * (i + 1)));
            hs.append(&toks, &[]).unwrap();
            let mut s = checkpoint(
                &mut ids,
                &hs,
                3 * PAGE_TOKENS,
                Some(2 * PAGE_TOKENS),
                pages(0..3),
                1,
                StateSlotId(10 + i),
            );
            s.prefill_saved_ns = 10_000;
            assert_eq!(store.store(&s).unwrap(), StoreOutcome::Queued);
            poll_until(&mut store, &mut events, |st| st.dram_only.contains(&s.key));
            siblings.push(s.key);
        }
        assert_eq!(store.disk.index().node(&a.key).unwrap().children(), 4);

        // One single `reclaimable_uncharged_subtree` call returns ALL 4 siblings in one batch.
        let batch = store.disk.reclaimable_uncharged_subtree(None, |k| {
            store.dram_only.contains(k)
        });
        assert_eq!(batch.len(), 4);
        assert_eq!(
            batch.iter().copied().collect::<HashSet<_>>(),
            siblings.iter().copied().collect::<HashSet<_>>()
        );

        // Storing unrelated root X clears all 4 siblings in one pass and reclaims A cleanly.
        let mut hx = PrefixHistory::new(IDENTITY);
        let toks_x: Vec<u32> = (0..(4 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(37) + 5)
            .collect();
        hx.append(&toks_x, &[]).unwrap();
        let mut x = checkpoint(
            &mut ids,
            &hx,
            2 * PAGE_TOKENS,
            None,
            pages(0..2),
            2,
            StateSlotId(20),
        );
        x.prefill_saved_ns = 1_000_000_000;
        assert_eq!(store.store(&x).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| {
            s.parked.get(&x.key).is_some_and(|p| p.reserved)
        });
        for key in &siblings {
            assert!(!store.dram_only.contains(key));
            assert!(!store.disk.index().contains(key));
        }
        assert!(!store.disk.index().contains(&a.key));
        if !store.parked[&x.key].writing {
            assert_eq!(store.spill(x.key), Some(x.key));
        }
        assert!(store.parked[&x.key].writing);
        poll_until(&mut store, &mut events, |s| {
            !s.outbound.contains_key(&x.key) && s.disk.index().node(&x.key).is_some_and(|n| n.ready)
        });

        // (b) A DRAM-only shadow beneath a PINNED durable parent P (whose grandparent X is
        // unpinned) must NOT be selected or spuriously evicted because removing it frees
        // zero disk bytes while P still blocks X.
        store.disk.set_limit(1 << 30);
        let mut p = checkpoint(
            &mut ids,
            &hx,
            3 * PAGE_TOKENS,
            Some(2 * PAGE_TOKENS),
            pages(0..3),
            1,
            StateSlotId(21),
        );
        p.prefill_saved_ns = 1_000_000_000;
        assert_eq!(store.store(&p).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.parked.contains_key(&p.key));
        store.spill(p.key);
        poll_until(&mut store, &mut events, |s| {
            !s.outbound.contains_key(&p.key) && s.disk.index().node(&p.key).is_some_and(|n| n.ready)
        });
        let mut shadow = checkpoint(
            &mut ids,
            &hx,
            4 * PAGE_TOKENS,
            Some(3 * PAGE_TOKENS),
            pages(0..4),
            1,
            StateSlotId(22),
        );
        shadow.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&shadow).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&shadow.key));

        // Pin durable parent P while leaving grandparent X unpinned.
        store.disk.index_mut().pin(&p.key).unwrap();
        assert!(!store.disk.index().node(&x.key).unwrap().pinned());
        assert!(store.disk.index().node(&p.key).unwrap().pinned());
        assert!(
            store
                .disk
                .reclaimable_uncharged_subtree(None, |k| store.dram_only.contains(k))
                .is_empty(),
            "shadow beneath pinned durable parent P must not be evicted for unpinned grandparent X"
        );
        assert!(!store.evict_blocking_dram_only_for_disk(None));
        assert!(store.dram_only.contains(&shadow.key));
        assert!(store.disk.index().contains(&shadow.key));
        store.disk.index_mut().unpin(&p.key).unwrap();

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn compacted_lineage_and_trim_prevent_double_fork_votes() {
        let Some(directory) = test_directory("composite", "compacted-lineage-and-trim") else {
            return;
        };
        let mut store = composite(&directory, 64, 16, 1 << 30);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // (a) Compaction into an unready/deferred child reports `evicted(b, None)` at eviction
        // time and delivers `compacted(b, c)` when C later publishes with only `[a]` as ancestor.
        let h = history(10 * PAGE_TOKENS);
        let mut a = checkpoint(&mut ids, &h, 4 * PAGE_TOKENS, None, pages(0..4), 4, StateSlotId(1));
        a.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&a).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&a.key));

        let mut b = checkpoint(
            &mut ids,
            &h,
            5 * PAGE_TOKENS,
            Some(4 * PAGE_TOKENS),
            pages(0..5),
            1,
            StateSlotId(2),
        );
        b.prefill_saved_ns = 1_000_000_000;
        assert_eq!(store.store(&b).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&b.key));
        assert_eq!(store.dram_only_descendants[&a.key], HashSet::from([b.key]));

        store.evicted(b.key, None);
        let mut c = checkpoint(
            &mut ids,
            &h,
            6 * PAGE_TOKENS,
            Some(4 * PAGE_TOKENS),
            pages(0..6),
            2,
            StateSlotId(3),
        );
        c.prefill_saved_ns = 1_000_000_000;
        store.compacted(b.key, c.key);
        assert_eq!(store.store(&c).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&c.key));
        assert_eq!(
            store.dram_only_descendants[&a.key],
            HashSet::from([b.key]),
            "compacted lineage for an unready/deferred heir must resolve back to B"
        );
        assert!(store.dram_only.contains(&a.key));

        // (b) Overflowing `MAX_COMPACTED_PARENTS` invalidates prior votes so trimming the
        // oldest lineage link cannot turn a linear continuation into a second vote.
        let mut d = checkpoint(
            &mut ids,
            &h,
            7 * PAGE_TOKENS,
            Some(4 * PAGE_TOKENS),
            pages(0..7),
            3,
            StateSlotId(4),
        );
        d.prefill_saved_ns = 1_000_000_000;
        store.compacted(c.key, d.key);
        for i in 0..=MAX_COMPACTED_PARENTS as u64 {
            let evicted = PrefixKey {
                consumed_tokens: (i + 1) * PAGE_TOKENS,
                digest: [(i & 0xff) as u8; 16],
            };
            let heir = PrefixKey {
                consumed_tokens: (i + 2) * PAGE_TOKENS,
                digest: [((i >> 8) & 0xff) as u8; 16],
            };
            store.compacted(evicted, heir);
        }
        assert!(
            store.dram_only_descendants.is_empty(),
            "trimming compacted lineage must invalidate prior votes that depended on trimmed links"
        );
        assert_eq!(store.store(&d).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&d.key));
        assert_eq!(
            store.dram_only_descendants.get(&a.key).map_or(0, HashSet::len),
            1,
            "publishing D after lineage trim must record at most one vote and not promote A"
        );
        assert!(store.dram_only.contains(&a.key));

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn streamed_composite_write_under_dram_pin_pressure_matches_cold_admission_price() {
        let Some(directory) = test_directory("composite", "streamed-pin-pressure-price") else {
            return;
        };
        // 6 warm slots (3 page slots + 1 three-slot row): holds a 6-slot pinned blocker with 0
        // free/spillable headroom, while a 4-slot (64 KiB: 1 page + 3-slot row) record still fits
        // in DRAM capacity (`memory.fits(4)`) once pins clear.
        let (mem_copier, gpu) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        let disk_copier = crate::testing::SimulatedGpu::shared_with(&geometry(), gpu).unwrap();
        let mut store = composite_with_intake(
            &directory,
            3,
            1,
            1 << 30,
            crate::disk::Faults::default(),
            0,
            Some(disk_copier),
        );
        store.memory =
            MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), mem_copier).unwrap();
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // Fill and pin all 6 warm slots in DRAM so a 4-slot capture (1 page + 3-slot row) fits in
        // DRAM capacity (`memory.fits(4)`) yet must stream through `DiskStore` under pin pressure.
        let h_pin = history(6 * PAGE_TOKENS);
        let mut blocker = checkpoint(
            &mut ids,
            &h_pin,
            3 * PAGE_TOKENS,
            None,
            pages(0..3),
            3,
            StateSlotId(1),
        );
        blocker.prefill_saved_ns = 1_000_000_000;
        assert_eq!(store.store(&blocker).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.parked.contains_key(&blocker.key));
        store.spill(blocker.key);
        poll_until(&mut store, &mut events, |s| {
            !s.outbound.contains_key(&blocker.key)
                && s.disk.index().node(&blocker.key).is_some_and(|n| n.ready)
        });
        store.memory.pin_record(&blocker.key).unwrap();
        assert_eq!(store.spillable_slots(), 0);

        // 64 KiB record (`PAGE_RECORD + ROW_RECORD = 65_536 B`) at initial rates (3 GB/s disk,
        // 20 GB/s memory): disk-only is ~21.85 us, composite disk+upload is ~25.12 us.
        // With 47 us saved prefill (threshold 23.5 us), streaming write must reject it just as
        // cold composite lookup would once the DRAM pin clears.
        let mut h_target = PrefixHistory::new(IDENTITY);
        let toks_target: Vec<u32> = (0..(2 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(37) + 5)
            .collect();
        h_target.append(&toks_target, &[]).unwrap();
        let mut target = checkpoint(
            &mut ids,
            &h_target,
            PAGE_TOKENS,
            None,
            pages(3..4),
            1,
            StateSlotId(2),
        );
        target.prefill_saved_ns = 47_000;
        assert_eq!(
            store.store(&target).unwrap(),
            StoreOutcome::Unprofitable,
            "streamed write under temporary DRAM pin pressure must charge composite disk+upload cost"
        );
        assert!(!store.disk.index().contains(&target.key));

        // Now stream a profitable copy of the same 64 KiB geometry, unpin DRAM, and confirm cold
        // composite lookup produces an `estimated_seconds` above the 23.5 us threshold.
        target.prefill_saved_ns = 1_000_000_000;
        assert_eq!(store.store(&target).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| {
            s.disk.index().node(&target.key).is_some_and(|n| n.ready)
        });
        store.memory.unpin_record(&blocker.key).unwrap();
        let cold_hit = store.lookup(&h_target, 0, u64::MAX).unwrap();
        assert!(
            cold_hit.estimated_seconds > 23.5e-6,
            "cold composite hit ({:.3} us) must exceed the 23.5 us half-prefill threshold",
            cold_hit.estimated_seconds * 1e6
        );

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn replaying_compaction_lineage_canonicalizes_existing_fork_votes() {
        let Some(directory) = test_directory("composite", "replay-compaction-canonical-votes")
        else {
            return;
        };
        let mut store = composite(&directory, 64, 16, 1 << 30);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // A (4 pages) -> B (5 pages) -> C (6 pages) all stay DRAM-only.
        // 4 pages > 3-page row record, so 2 distinct votes on A would promote A.
        let h = history(10 * PAGE_TOKENS);
        let mut a = checkpoint(
            &mut ids,
            &h,
            4 * PAGE_TOKENS,
            None,
            pages(0..4),
            4,
            StateSlotId(1),
        );
        a.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&a).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&a.key));

        let mut b = checkpoint(
            &mut ids,
            &h,
            5 * PAGE_TOKENS,
            Some(4 * PAGE_TOKENS),
            pages(0..5),
            1,
            StateSlotId(2),
        );
        b.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&b).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&b.key));

        // Compact B into C before publishing C so C's stored ancestor list contains only A.
        store.evicted(b.key, None);
        store.compacted(b.key, h.key_at(6 * PAGE_TOKENS).unwrap());
        let mut c = checkpoint(
            &mut ids,
            &h,
            6 * PAGE_TOKENS,
            Some(4 * PAGE_TOKENS),
            pages(0..6),
            2,
            StateSlotId(3),
        );
        c.ancestors = vec![a.key];
        c.prefill_saved_ns = 10_000;
        assert_eq!(store.store(&c).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.dram_only.contains(&c.key));

        // Drop eviction notices: compacted_parent and prior votes clear.
        store.evictions_lost();

        // Publish D under C without replaying C -> B yet: host records C as A's vote.
        let mut d = checkpoint(
            &mut ids,
            &h,
            7 * PAGE_TOKENS,
            Some(6 * PAGE_TOKENS),
            pages(0..7),
            1,
            StateSlotId(4),
        );
        d.ancestors = vec![c.key, a.key];
        d.prefill_saved_ns = 1_000_000_000;
        assert_eq!(store.store(&d).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&d.key));
        assert_eq!(store.dram_only_descendants[&a.key], HashSet::from([c.key]));

        // Reoffer C, replaying its retained C -> B compaction link.
        store.compacted(b.key, c.key);
        assert_eq!(store.store(&c).unwrap(), StoreOutcome::Present);

        // Publish E under D: resolves the same branch to B and must NOT add a second vote on A.
        let mut e = checkpoint(
            &mut ids,
            &h,
            8 * PAGE_TOKENS,
            Some(7 * PAGE_TOKENS),
            pages(0..8),
            1,
            StateSlotId(5),
        );
        e.ancestors = vec![d.key, c.key, a.key];
        e.prefill_saved_ns = 1_000_000_000;
        assert_eq!(store.store(&e).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&e.key));

        assert!(
            store.dram_only.contains(&a.key),
            "replaying compaction lineage must not promote A from one linear branch"
        );
        assert_eq!(
            store.dram_only_descendants[&a.key],
            HashSet::from([b.key]),
            "A must retain exactly one canonical vote (B) after C -> B replay"
        );

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn suppressed_fork_votes_clears_when_parked_writes_complete_after_reset() {
        let Some(directory) = test_directory("composite", "suppressed-votes-parked-completion")
        else {
            return;
        };
        let mut store = composite(&directory, 64, 16, 1 << 30);
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
        store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
        let mut ids = Ids::new();
        let mut events = Vec::new();

        for cycle in 0..4u32 {
            let mut h = PrefixHistory::new(IDENTITY);
            let toks: Vec<u32> = (0..(2 * PAGE_TOKENS) as u32)
                .map(|t| t.wrapping_mul(131).wrapping_add(cycle * 1009 + 7))
                .collect();
            h.append(&toks, &[]).unwrap();
            let mut cp = checkpoint(
                &mut ids,
                &h,
                2 * PAGE_TOKENS,
                None,
                pages(0..2),
                2,
                StateSlotId(1 + cycle),
            );
            cp.prefill_saved_ns = 1_000_000_000;
            assert_eq!(store.store(&cp).unwrap(), StoreOutcome::Queued);
            poll_until(&mut store, &mut events, |s| s.parked.contains_key(&cp.key));

            // Notice loss while parked must not leak `cp.key` in `suppressed_fork_votes`, and
            // finishing the parked write through `disk_stored` leaves the set empty.
            store.evictions_lost();
            assert!(
                store.suppressed_fork_votes.is_empty(),
                "already-parked records must not accumulate in suppressed_fork_votes on reset"
            );
            // Also verify `disk_stored` clears any suppression entry for the completed key.
            store.suppressed_fork_votes.insert(cp.key);
            store.spill(cp.key);
            poll_until(&mut store, &mut events, |s| {
                !s.outbound.contains_key(&cp.key)
                    && s.disk.index().node(&cp.key).is_some_and(|n| n.ready)
            });
            assert!(
                store.suppressed_fork_votes.is_empty(),
                "completing a parked write via disk_stored must clear suppressed_fork_votes"
            );
        }

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn no_space_spill_failure_does_not_advance_progress_while_dram_saturated() {
        let Some(directory) = test_directory("composite", "enospc-no-progress-storm") else {
            return;
        };
        let flag = directory.join("full");
        let faults = crate::disk::Faults {
            disk_full: Some(flag.clone()),
            ..Default::default()
        };
        let mut store = composite_with_intake(&directory, 12, 4, 1 << 30, faults, 8, None);
        let t0 = Instant::now();
        store.disk.test_now = Some(t0);
        fs::write(&flag, []).unwrap();
        let mut ids = Ids::new();
        let root = parked_root(&mut store, &mut ids, 1, 640);
        // Saturate DRAM below the 2*intake spill floor and trigger a failing spill.
        assert!(
            store.memory.reserve(2 * store.memory.pool().intake_slots()) > 0,
            "DRAM must be below the spill floor"
        );
        let progress_before_enospc = store.stats().progress;
        store.spill_parked(store.memory.layout().record_slots(10, true));
        poll_until(&mut store, &mut Vec::new(), |s| s.disk.retry_after.is_some());
        let retry_at = store.disk.retry_after.expect("ENOSPC must arm retry_after");
        assert_eq!(
            store.stats().progress,
            progress_before_enospc,
            "ENOSPC completion itself must not advance store progress"
        );
        // Repeated polls before `retry_after` must never advance `progress`.
        for ms in [0u64, 1, 25, 49] {
            store
                .poll_at(&mut Vec::new(), t0 + Duration::from_millis(ms))
                .unwrap();
            assert_eq!(store.stats().progress, progress_before_enospc);
        }
        // Expiring `retry_after` edge-triggers `progress += 1` once and probes disk.
        store.poll_at(&mut Vec::new(), retry_at).unwrap();
        assert_eq!(store.disk.retry_after, None);
        assert_eq!(store.stats().progress, progress_before_enospc + 1);
        // The retried spill fails with ENOSPC again and re-arms `retry_after`
        // without advancing `progress`.
        poll_until(&mut store, &mut Vec::new(), |s| s.disk.retry_after.is_some());
        let retry_at_2 = store
            .disk
            .retry_after
            .expect("second ENOSPC must re-arm retry_after");
        assert_eq!(
            store.stats().progress,
            progress_before_enospc + 1,
            "second ENOSPC failure must not advance store progress"
        );
        // Once disk space returns and the second backoff expires, the spill commits.
        fs::remove_file(&flag).unwrap();
        store.poll_at(&mut Vec::new(), retry_at_2).unwrap();
        poll_until(&mut store, &mut Vec::new(), |s| {
            s.disk.index().node(&root.key).is_some_and(|n| n.ready)
        });
        assert!(store.stats().progress > progress_before_enospc + 1);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn enospc_retry_after_expiry_wakes_sole_deferred_store_deterministically() {
        // Cover both DRAM above the 2*intake spill floor (`need == 0`) and
        // DRAM below the spill floor (`need > 0`).
        let layout = Layout::new(&geometry()).unwrap();
        let min_intake = crate::offload::intake_slots(&layout, 1);
        for (pages_total, intake, expect_need_zero) in
            [(2 * min_intake + 24, 0, true), (12, 0, false)]
        {
            let Some(directory) = test_directory("composite", "enospc-retry-after-wakeup") else {
                return;
            };
            let flag = directory.join("full");
            let faults = crate::disk::Faults {
                disk_full: Some(flag.clone()),
                ..Default::default()
            };
            let mut store =
                composite_with_intake(&directory, pages_total, 4, 1 << 30, faults, intake, None);
            let t0 = Instant::now();
            store.disk.test_now = Some(t0);
            fs::write(&flag, []).unwrap();
            let mut ids = Ids::new();
            let root = parked_root(&mut store, &mut ids, 1, 10 * PAGE_TOKENS);
            let need = store
                .memory
                .reserve(2 * store.memory.pool().intake_slots() + store.memory.compressing_slots());
            if expect_need_zero {
                assert_eq!(need, 0, "case must exercise need == 0");
            } else {
                assert!(need > 0, "case must exercise need > 0");
            }

            // Build a sole deferred publication whose size exceeds current free
            // retention slots (so it needs the parked root to spill) while still
            // fitting in memory once the parked root becomes durable.
            let free_now = store.memory.free_retention_slots();
            let row_slots = store.memory.layout().row_slots();
            let deferred_pages = free_now.saturating_sub(row_slots) + 2;
            let needed = store.memory.layout().record_slots(deferred_pages, true);
            assert!(store.memory.fits(needed));
            assert!(store.memory.shortfall(needed) > 0);
            assert!(store.has_spillable_slots(store.memory.shortfall(needed)));

            let mut history = PrefixHistory::new(IDENTITY);
            let tokens: Vec<u32> = (0..(deferred_pages as u64 * PAGE_TOKENS) as u32)
                .map(|t| t.wrapping_mul(2654435761).wrapping_add(77))
                .collect();
            history.append(&tokens, &[]).unwrap();
            let deferred = checkpoint(
                &mut ids,
                &history,
                deferred_pages as u64 * PAGE_TOKENS,
                None,
                pages(0..deferred_pages as u32),
                deferred_pages,
                StateSlotId(77),
            );

            // Initial store defers with Slabs and starts spilling the parked root.
            assert_eq!(
                store.store(&deferred).unwrap(),
                StoreOutcome::Retry(StoreReason::Slabs)
            );
            assert_eq!(store.writing_spills().0, 1);

            // Last in-flight write fails with ENOSPC; retry_after is armed.
            poll_until(&mut store, &mut Vec::new(), |s| s.disk.retry_after.is_some());
            assert_eq!(store.writing_spills().0, 0);
            let retry_at = store.disk.retry_after.expect("ENOSPC must arm retry_after");
            let mut seen_progress = store.stats().progress;

            // Free disk space; zero new publications arrive.
            fs::remove_file(&flag).unwrap();

            // Polls before `retry_after` must do 0 retries and keep progress flat.
            for ms in [0u64, 1, 25, 49] {
                store
                    .poll_at(&mut Vec::new(), t0 + Duration::from_millis(ms))
                    .unwrap();
                assert_eq!(store.stats().progress, seen_progress);
                assert!(!store.can_retry_slabs(&deferred));
            }
            assert_eq!(store.writing_spills().0, 0);
            assert_eq!(store.disk.retry_after, Some(retry_at));

            // First poll at `retry_after` clears the timer and edge-triggers progress += 1.
            store.poll_at(&mut Vec::new(), retry_at).unwrap();
            assert_eq!(store.disk.retry_after, None);
            assert_eq!(
                store.stats().progress,
                seen_progress + 1,
                "first poll after retry_after must edge-trigger progress += 1 once"
            );

            // Drive the worker retry loop (no sleeps!) until the sole deferred store queues.
            let mut final_outcome = None;
            let deadline = Instant::now() + Duration::from_secs(10);
            while Instant::now() < deadline {
                let current_progress = store.stats().progress;
                if current_progress != seen_progress {
                    seen_progress = current_progress;
                    if store.can_retry_slabs(&deferred) {
                        match store.store(&deferred).unwrap() {
                            StoreOutcome::Queued => {
                                final_outcome = Some(StoreOutcome::Queued);
                                break;
                            }
                            StoreOutcome::Retry(StoreReason::Slabs) => {}
                            other => panic!("unexpected store outcome: {other:?}"),
                        }
                    }
                }
                store.poll_at(&mut Vec::new(), retry_at).unwrap();
                std::thread::yield_now();
            }
            assert_eq!(
                final_outcome,
                Some(StoreOutcome::Queued),
                "deferred store never queued after retry_after expiry"
            );
            assert!(store.disk.index().node(&root.key).is_some_and(|n| n.ready));

            store.close().unwrap();
            drop(store);
            fs::remove_dir_all(directory).unwrap();
        }
    }

    #[test]
    fn disk_stored_returns_true_when_write_job_removed_without_outbound() {
        let Some(directory) = test_directory("composite", "disk-stored-missing-outbound") else {
            return;
        };
        let mut store = composite(&directory, 16, 4, 1 << 30);
        let mut ids = Ids::new();
        let root = parked_root(&mut store, &mut ids, 1, PAGE_TOKENS);
        let other = parked_root(&mut store, &mut ids, 2, PAGE_TOKENS);
        let id = JobId(999);
        store.jobs.insert(id, DiskJob::Write(root.key));
        store.parked.get_mut(&root.key).unwrap().writing = true;
        store.outbound.remove(&root.key);
        store.parked_outbound_epoch = store.parked_outbound_epoch.wrapping_add(1);
        assert!(
            store.disk_stored(id, Ok(0), None),
            "freeing a DiskJob::Write slot must signal waiters to reconsider even without outbound"
        );
        assert!(!store.jobs.contains_key(&id));
        assert!(!store.parked.contains_key(&root.key));
        // Subsequent spill must not panic on a dangling parked entry without outbound.
        store.spill_parked(store.memory.layout().record_slots(2, true));
        assert!(store.parked[&other.key].writing);
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn write_jobs_match_parked_writing_flags() {
        let Some(directory) = test_directory("composite", "write-jobs-match-parked") else {
            return;
        };
        let mut store = composite(&directory, 16, 4, 1 << 30);
        let mut ids = Ids::new();
        let root = parked_root(&mut store, &mut ids, 1, PAGE_TOKENS);
        // Idle parked record: no write job and no writing flag on either side.
        store.assert_write_jobs_match_parked();
        // A real spill in flight: one DiskJob::Write for the one writing record.
        store.spill_parked(1);
        assert!(store.parked[&root.key].writing);
        assert_eq!(
            store
                .jobs
                .values()
                .filter(|job| matches!(job, DiskJob::Write(_)))
                .count(),
            1
        );
        store.assert_write_jobs_match_parked();
        // Settled: the finished write leaves neither side behind.
        let mut events = Vec::new();
        poll_until(&mut store, &mut events, |store| store.jobs.is_empty());
        assert!(store.parked.is_empty());
        store.assert_write_jobs_match_parked();

        // The check must discriminate: a writing flag without a job trips it...
        let other = parked_root(&mut store, &mut ids, 2, PAGE_TOKENS);
        store.parked.get_mut(&other.key).unwrap().writing = true;
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                store.assert_write_jobs_match_parked()
            }))
            .is_err(),
            "a writing parked record without a DiskJob::Write must trip the invariant"
        );
        store.parked.get_mut(&other.key).unwrap().writing = false;
        store.assert_write_jobs_match_parked();
        // ...and a DiskJob::Write without the writing flag trips it.
        let fake = JobId(9_998);
        store.jobs.insert(fake, DiskJob::Write(other.key));
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                store.assert_write_jobs_match_parked()
            }))
            .is_err(),
            "a DiskJob::Write without a writing parked record must trip the invariant"
        );
        store.jobs.remove(&fake);
        store.assert_write_jobs_match_parked();

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn slab_retry_while_spills_saturated_does_not_inflate_held() {
        let Some(directory) = test_directory("composite", "slab-retry-held-bounded") else {
            return;
        };
        // Park MAX_SPILLS + 4 single-page roots with only 1 spare slot above intake.
        let mut store = composite(&directory, MAX_SPILLS + 5, MAX_SPILLS + 4, 1 << 30);
        let mut ids = Ids::new();
        let mut roots = Vec::new();
        for salt in 1..=MAX_SPILLS as u32 + 4 {
            roots.push(parked_root(&mut store, &mut ids, salt, 64));
        }
        let one_root_slots = store.memory.layout().record_slots(1, true);
        // Saturate MAX_SPILLS writes in flight (covering MAX_SPILLS * one_root_slots).
        store.spill_parked(roots.len() * one_root_slots);
        assert_eq!(
            store.parked.values().filter(|p| p.writing).count(),
            MAX_SPILLS
        );
        // Build a large publication whose shortfall exceeds what the MAX_SPILLS
        // in-flight writes cover while still fitting in total spillable DRAM.
        let large_pages = (MAX_SPILLS + 2) * one_root_slots;
        let mut history = PrefixHistory::new(IDENTITY);
        let tokens: Vec<u32> = (0..(large_pages as u64 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(99))
            .collect();
        history.append(&tokens, &[]).unwrap();
        let large = checkpoint(
            &mut ids,
            &history,
            large_pages as u64 * PAGE_TOKENS,
            None,
            pages(0..large_pages as u32),
            large_pages,
            StateSlotId(99),
        );
        let held_before = store.stats().held[0];
        let progress_before = store.stats().progress;
        for _ in 0..8 {
            assert_eq!(
                store.store(&large).unwrap(),
                StoreOutcome::Retry(StoreReason::Slabs)
            );
        }
        assert_eq!(
            store.stats().held[0],
            held_before,
            "repeated Retry(Slabs) while MAX_SPILLS writes are already in flight must not inflate held[0]"
        );
        assert_eq!(
            store.stats().progress,
            progress_before,
            "repeated Retry(Slabs) while MAX_SPILLS writes are in flight must not advance progress"
        );
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn can_retry_slabs_skips_unfit_large_publications_without_starving_small_ones() {
        let Some(directory) = test_directory("composite", "can-retry-slabs-headroom") else {
            return;
        };
        let mut store = composite(&directory, MAX_SPILLS + 6, MAX_SPILLS + 5, 1 << 30);
        let mut ids = Ids::new();
        let mut roots = Vec::new();
        // Park MAX_SPILLS + 4 single-page roots, leaving 2 pages + 1 row free above intake.
        for salt in 1..=MAX_SPILLS as u32 + 4 {
            roots.push(parked_root(&mut store, &mut ids, salt, 64));
        }
        let one_root_slots = store.memory.layout().record_slots(1, true);
        store.spill_parked(roots.len() * one_root_slots);
        assert_eq!(store.writing_spills().0, MAX_SPILLS);

        // A large publication cannot fit while MAX_SPILLS writes are saturated.
        let large_pages = (MAX_SPILLS + 2) * one_root_slots;
        let mut large_history = PrefixHistory::new(IDENTITY);
        let large_tokens: Vec<u32> = (0..(large_pages as u64 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(101))
            .collect();
        large_history.append(&large_tokens, &[]).unwrap();
        let large = checkpoint(
            &mut ids,
            &large_history,
            large_pages as u64 * PAGE_TOKENS,
            None,
            pages(0..large_pages as u32),
            large_pages,
            StateSlotId(101),
        );
        assert!(!store.can_retry_slabs(&large));

        // A small publication that fits in the remaining free slots is NOT starved.
        let mut small_history = PrefixHistory::new(IDENTITY);
        let small_tokens: Vec<u32> = (0..PAGE_TOKENS as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(102))
            .collect();
        small_history.append(&small_tokens, &[]).unwrap();
        let small = checkpoint(
            &mut ids,
            &small_history,
            PAGE_TOKENS,
            None,
            pages(0..1),
            1,
            StateSlotId(102),
        );
        assert!(store.can_retry_slabs(&small));
        assert_eq!(store.store(&small).unwrap(), StoreOutcome::Queued);

        // Once the parked spills commit, large becomes eligible again (no lost wakeup).
        poll_until(&mut store, &mut Vec::new(), |s| s.jobs.is_empty());
        assert!(store.can_retry_slabs(&large));
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn can_retry_slabs_ignores_clean_durable_rows_in_thinning() {
        let Some(directory) = test_directory("composite", "can-retry-slabs-durable-thinning")
        else {
            return;
        };
        let mut store = composite(&directory, MAX_SPILLS + 6, MAX_SPILLS + 5, 1 << 30);
        let mut ids = Ids::new();
        let mut events = Vec::new();
        let row_slots = store.memory.layout().row_slots();
        assert!(row_slots > 0);

        // Build a durable grandparent -> parent -> child chain where `parent` is
        // an eligible redundant endpoint row queued in `self.thinning`.
        let mut chain_history = PrefixHistory::new(IDENTITY);
        let chain_tokens: Vec<u32> = (0..(3 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(501))
            .collect();
        chain_history.append(&chain_tokens, &[]).unwrap();

        let grandparent = checkpoint(
            &mut ids,
            &chain_history,
            PAGE_TOKENS,
            None,
            pages(0..1),
            1,
            StateSlotId(501),
        );
        let (_, gp_bytes) = copy_landed(&mut store, &grandparent, None, 501);
        store.memory.mark_volatile(&grandparent.key);
        store.memory_stored(grandparent.id, grandparent.key, Ok(gp_bytes), &mut events);
        store.spill(grandparent.key).expect("spill grandparent");
        poll_until(&mut store, &mut events, |s| s.jobs.is_empty());

        let parent = checkpoint(
            &mut ids,
            &chain_history,
            2 * PAGE_TOKENS,
            Some(PAGE_TOKENS),
            pages(0..2),
            1,
            StateSlotId(502),
        );
        let (_, parent_bytes) = copy_landed(&mut store, &parent, Some(grandparent.key), 502);
        store.memory.mark_volatile(&parent.key);
        store.memory_stored(parent.id, parent.key, Ok(parent_bytes), &mut events);
        store.spill(parent.key).expect("spill parent");
        poll_until(&mut store, &mut events, |s| s.jobs.is_empty());

        // Pin parent while child lands so `thin_rows` keeps parent in `self.thinning`.
        store.memory.pin_record(&parent.key).unwrap();
        let child = checkpoint(
            &mut ids,
            &chain_history,
            3 * PAGE_TOKENS,
            Some(2 * PAGE_TOKENS),
            pages(0..3),
            1,
            StateSlotId(503),
        );
        let (_, child_bytes) = copy_landed(&mut store, &child, Some(parent.key), 503);
        store.memory.mark_volatile(&child.key);
        store.memory_stored(child.id, child.key, Ok(child_bytes), &mut events);
        store.spill(child.key).expect("spill child");
        poll_until(&mut store, &mut events, |s| s.jobs.is_empty());
        store.memory.unpin_record(&parent.key).unwrap();
        store.thinning.insert(parent.key);
        assert!(
            store
                .memory
                .index()
                .node(&parent.key)
                .is_some_and(|n| n.ready && n.row && n.location.durable && !n.pinned())
        );

        // Saturate MAX_SPILLS with volatile parked roots.
        let one_root_slots = store.memory.layout().record_slots(1, true);
        for salt in 1..=MAX_SPILLS as u32 + 2 {
            let _ = parked_root(&mut store, &mut ids, salt, PAGE_TOKENS);
        }
        store.spill_parked((MAX_SPILLS + 2) * one_root_slots);
        assert_eq!(store.writing_spills().0, MAX_SPILLS);

        // Pick a candidate whose shortfall is 1..=row_slots while fitting in DRAM.
        let max_slots = store.memory.pool().slot_count();
        let candidate_pages = (1..max_slots)
            .find(|&p| {
                let needed = store.memory.layout().record_slots(p, true);
                store.memory.fits(needed)
                    && matches!(store.memory.shortfall(needed), s if s > 0 && s <= row_slots)
            })
            .expect("candidate with 1 <= short <= row_slots");

        let mut cand_history = PrefixHistory::new(IDENTITY);
        let cand_tokens: Vec<u32> = (0..(candidate_pages as u64 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(601))
            .collect();
        cand_history.append(&cand_tokens, &[]).unwrap();
        let candidate = checkpoint(
            &mut ids,
            &cand_history,
            candidate_pages as u64 * PAGE_TOKENS,
            None,
            pages(0..candidate_pages as u32),
            candidate_pages,
            StateSlotId(601),
        );

        // Clean durable parent row is already counted in `reclaimable_clean_slots()`;
        // thinning it frees 0 net slots, so `can_retry_slabs` must return `false`.
        assert_eq!(store.thinnable_non_durable_row_slots(&parent.key), 0);
        assert!(!store.can_retry_slabs(&candidate));
        assert_eq!(
            store.store(&candidate).unwrap(),
            StoreOutcome::Retry(StoreReason::Slabs)
        );

        poll_until(&mut store, &mut events, |s| s.jobs.is_empty());
        assert!(store.can_retry_slabs(&candidate));
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn can_retry_slabs_counts_actual_non_durable_thinning_row_slots() {
        let Some(directory) = test_directory("composite", "can-retry-slabs-volatile-thinning")
        else {
            return;
        };
        let mut store = composite(&directory, MAX_SPILLS + 6, MAX_SPILLS + 5, 1 << 30);
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // Saturate MAX_SPILLS first with volatile parked roots.
        let one_root_slots = store.memory.layout().record_slots(1, true);
        for salt in 1..=MAX_SPILLS as u32 {
            let _ = parked_root(&mut store, &mut ids, salt, PAGE_TOKENS);
        }
        store.spill_parked(MAX_SPILLS * one_root_slots);
        assert_eq!(store.writing_spills().0, MAX_SPILLS);

        // Build a non-writing parked grandparent -> parent -> child chain so
        // `parent` is a non-durable, redundant endpoint row in `self.thinning`.
        let mut chain_history = PrefixHistory::new(IDENTITY);
        let chain_tokens: Vec<u32> = (0..(3 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(701))
            .collect();
        chain_history.append(&chain_tokens, &[]).unwrap();

        let grandparent = checkpoint(
            &mut ids,
            &chain_history,
            PAGE_TOKENS,
            None,
            pages(0..1),
            1,
            StateSlotId(701),
        );
        let (_, gp_bytes) = copy_landed(&mut store, &grandparent, None, 701);
        store.memory.mark_volatile(&grandparent.key);
        store.memory_stored(grandparent.id, grandparent.key, Ok(gp_bytes), &mut events);

        let parent = checkpoint(
            &mut ids,
            &chain_history,
            2 * PAGE_TOKENS,
            Some(PAGE_TOKENS),
            pages(0..2),
            1,
            StateSlotId(702),
        );
        // Mirror `CompositeStore::store()`'s parent pin released by `memory_stored`.
        store.disk.index_mut().pin(&grandparent.key).unwrap();
        let (_, parent_bytes) = copy_landed(&mut store, &parent, Some(grandparent.key), 702);
        store.memory.mark_volatile(&parent.key);
        store.memory_stored(parent.id, parent.key, Ok(parent_bytes), &mut events);
        store.memory.pin_record(&parent.key).unwrap();

        let child = checkpoint(
            &mut ids,
            &chain_history,
            3 * PAGE_TOKENS,
            Some(2 * PAGE_TOKENS),
            pages(0..3),
            1,
            StateSlotId(703),
        );
        store.disk.index_mut().pin(&parent.key).unwrap();
        let (_, child_bytes) = copy_landed(&mut store, &child, Some(parent.key), 703);
        store.memory.mark_volatile(&child.key);
        store.memory_stored(child.id, child.key, Ok(child_bytes), &mut events);
        store.memory.unpin_record(&parent.key).unwrap();
        assert!(store.thinning.contains(&parent.key));
        assert!(!store.parked[&parent.key].writing);

        let actual_row_slots = store
            .memory
            .index()
            .node(&parent.key)
            .and_then(|n| n.location.row.as_ref())
            .map_or(0, Vec::len);
        assert!(actual_row_slots > 0);
        assert_eq!(
            store.thinnable_non_durable_row_slots(&parent.key),
            actual_row_slots
        );
        // Root `grandparent` is not `row_redundant`, so it must contribute 0 slots.
        assert_eq!(store.thinnable_non_durable_row_slots(&grandparent.key), 0);

        // Find a candidate with `short == actual_row_slots` (fits via thinning)
        // and one with `short > actual_row_slots` (exceeds thinning capacity).
        let max_slots = store.memory.pool().slot_count();
        let fit_pages = (1..max_slots)
            .find(|&p| {
                let needed = store.memory.layout().record_slots(p, true);
                store.memory.fits(needed) && store.memory.shortfall(needed) == actual_row_slots
            })
            .expect("candidate with short == actual_row_slots");
        let over_pages = fit_pages + 1;
        let over_needed = store.memory.layout().record_slots(over_pages, true);
        assert!(store.memory.fits(over_needed));
        assert!(store.memory.shortfall(over_needed) > actual_row_slots);

        let make_cand = |ids: &mut Ids, n_pages: usize, salt: u32| {
            let mut h = PrefixHistory::new(IDENTITY);
            let toks: Vec<u32> = (0..(n_pages as u64 * PAGE_TOKENS) as u32)
                .map(|t| t.wrapping_mul(2654435761).wrapping_add(salt))
                .collect();
            h.append(&toks, &[]).unwrap();
            checkpoint(
                ids,
                &h,
                n_pages as u64 * PAGE_TOKENS,
                None,
                pages(0..n_pages as u32),
                n_pages,
                StateSlotId(salt),
            )
        };
        let over = make_cand(&mut ids, over_pages, 711);
        let fit = make_cand(&mut ids, fit_pages, 712);

        assert!(!store.can_retry_slabs(&over));
        assert!(store.can_retry_slabs(&fit));
        assert_eq!(store.store(&fit).unwrap(), StoreOutcome::Queued);
        assert!(
            store
                .memory
                .index()
                .node(&parent.key)
                .is_some_and(|n| !n.row),
            "thinning should have dropped the non-durable parent's row"
        );

        poll_until(&mut store, &mut events, |s| s.jobs.is_empty());
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn composite_admission_and_spill_use_active_inbound_rate_while_stats_keep_wall_rate() {
        struct SplitTimingCopier {
            layout: Layout,
            inner: crate::copier::SharedCopier,
            wall_elapsed: Duration,
            active_elapsed: Duration,
            delay_inbound: Duration,
            delayed: std::collections::VecDeque<(Instant, crate::copier::Reply)>,
        }
        impl crate::copier::PageCopier for SplitTimingCopier {
            fn layout(&self) -> &Layout {
                &self.layout
            }
            fn submit(&mut self, job: crate::copier::Job) -> Result<()> {
                self.inner.lock().unwrap().submit(job)
            }
            fn poll(&mut self, replies: &mut Vec<crate::copier::Reply>) {
                let mut fresh = Vec::new();
                self.inner.lock().unwrap().poll(&mut fresh);
                for mut reply in fresh {
                    if reply.direction == crate::copier::Direction::In && reply.result.is_ok() {
                        reply.elapsed = self.wall_elapsed;
                        reply.active_elapsed = Some(self.active_elapsed);
                        if !self.delay_inbound.is_zero() {
                            self.delayed
                                .push_back((Instant::now() + self.delay_inbound, reply));
                            continue;
                        }
                    }
                    replies.push(reply);
                }
                let now = Instant::now();
                while self
                    .delayed
                    .front()
                    .is_some_and(|(ready_at, _)| *ready_at <= now)
                {
                    replies.push(self.delayed.pop_front().unwrap().1);
                }
            }
            fn in_flight(&self) -> usize {
                self.inner.lock().unwrap().in_flight() + self.delayed.len()
            }
            fn close(&mut self) -> Result<()> {
                self.inner.lock().unwrap().close()
            }
        }

        let Some(directory) = test_directory("composite", "active-vs-wall-rate") else {
            return;
        };
        let geom = geometry();
        let layout = Layout::new(&geom).unwrap();
        let pool = SlabPool::new(layout.page_record_bytes, 45, 35).unwrap();
        let (base_copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geom).unwrap();
        let mem_copier: crate::copier::SharedCopier =
            Arc::new(std::sync::Mutex::new(SplitTimingCopier {
                layout: layout.clone(),
                inner: base_copier,
                wall_elapsed: Duration::from_millis(500),
                active_elapsed: Duration::from_micros(10),
                delay_inbound: Duration::ZERO,
                delayed: std::collections::VecDeque::new(),
            }));
        let (disk_base_copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geom).unwrap();
        let disk_copier: crate::copier::SharedCopier =
            Arc::new(std::sync::Mutex::new(SplitTimingCopier {
                layout,
                inner: disk_base_copier,
                wall_elapsed: Duration::from_millis(180),
                active_elapsed: Duration::from_micros(10),
                delay_inbound: Duration::from_millis(180),
                delayed: std::collections::VecDeque::new(),
            }));
        let memory = MemoryStore::new_flat(IDENTITY, pool.clone(), mem_copier).unwrap();
        let disk = DiskStore::new(
            crate::testing::directory_lock(&directory).unwrap(),
            IDENTITY,
            crate::geometry::fingerprint(&geom),
            1 << 30,
            geom,
            Vec::new(),
            Box::new(Staged::new(
                Some(pool),
                disk_copier,
                DiskThread::start("active-vs-wall-rate").unwrap(),
            )),
        )
        .unwrap();
        let mut store = CompositeStore::new(memory, disk).unwrap();

        let mut ids = Ids::new();
        let mut events = Vec::new();
        let h = history(2 * PAGE_TOKENS);
        let cp = checkpoint(
            &mut ids,
            &h,
            2 * PAGE_TOKENS,
            None,
            pages(0..2),
            2,
            StateSlotId(1),
        );
        assert_eq!(store.store(&cp).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, &mut events, |s| s.disk.index().contains(&cp.key));

        // Run a real DRAM restore whose reply reports 500 ms wall elapsed (contended)
        // and 10 us active elapsed (fast hardware copy).
        let hit = store.lookup(&h, 0, u64::MAX).unwrap();
        assert_eq!(hit.tier, crate::Tier::Dram);
        store
            .fetch(
                hit,
                InboundTicket {
                    key: cp.key,
                    pages: pages(10..12),
                    slot: StateSlotId(2),
                },
            )
            .unwrap();
        events.clear();
        poll_until(&mut store, &mut events, |s| s.stats().fetched >= 1);

        // Wall-clock observability (`stats().inbound_rate`) reflects contention, while online
        // restore pricing (`CompositeStore::hit`) uses `active_inbound_rate` to match idle prefill.
        let contended_hit = store.lookup(&h, 0, u64::MAX).unwrap();
        let wall_dram_seconds = contended_hit.bytes as f64 / store.stats().inbound_rate.max(1.0);
        assert!(
            !crate::worth_restore(wall_dram_seconds, 0.100),
            "StoreStats::inbound_rate lost wall-clock wait: wall_seconds={wall_dram_seconds}s"
        );
        assert!(
            crate::worth_restore(contended_hit.estimated_seconds, 0.100),
            "CompositeStore::hit should price with active_inbound_rate: estimated={}s (active_rate={}, wall_rate={})",
            contended_hit.estimated_seconds,
            store.stats().active_inbound_rate,
            store.stats().inbound_rate
        );

        // Parked write-side NVMe spill profitability uses active_inbound_rate.
        assert!(
            store
                .spill_eligible_nvme(&cp.key, None, true, 100_000_000)
                .0,
            "spill_eligible_nvme should use active_inbound_rate, not contended wall inbound_rate"
        );

        // Streamed temporary-pin write-side path (store_excluding_reclaiming_dram_only) also
        // prices DRAM upload with active_inbound_rate when the record fits in memory.
        let mut h2 = PrefixHistory::new(IDENTITY);
        let toks2: Vec<u32> = (0..(2 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(37) + 19)
            .collect();
        h2.append(&toks2, &[]).unwrap();
        let mut cp2 = checkpoint(
            &mut ids,
            &h2,
            2 * PAGE_TOKENS,
            None,
            pages(20..22),
            2,
            StateSlotId(3),
        );
        cp2.prefill_saved_ns = 100_000_000;
        let streamed_outcome = store
            .store_excluding_reclaiming_dram_only(&cp2, None)
            .unwrap();
        assert_eq!(
            streamed_outcome,
            StoreOutcome::Queued,
            "streamed NVMe spill should remain profitable under fast active_inbound_rate"
        );
        poll_until(&mut store, &mut events, |s| s.disk.index().complete(&cp2.key));

        // Oversize records that bypass DRAM (`!memory.fits(chain_slots)`) pass `None` to
        // `DiskStore`, which prices spills from `DiskStore::active_inbound_rate` rather than
        // contended wall-clock `DiskStore::inbound_rate`.
        let disk_hit = store.disk.lookup(&h2, 0, u64::MAX).unwrap();
        store
            .disk
            .fetch(
                disk_hit,
                InboundTicket {
                    key: cp2.key,
                    pages: pages(12..14),
                    slot: StateSlotId(5),
                },
            )
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while store.disk.stats().fetched < 1 {
            assert!(Instant::now() < deadline, "timed out waiting for contended disk fetch");
            let mut disk_events = Vec::new();
            store.disk.poll(&mut disk_events).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        let contended_disk_hit = store.disk.lookup(&h2, 0, u64::MAX).unwrap();
        let disk_wall_seconds =
            contended_disk_hit.bytes as f64 / store.disk.stats().inbound_rate.max(1.0);
        assert!(
            !crate::worth_restore(disk_wall_seconds, 0.100),
            "DiskStore::stats().inbound_rate lost wall-clock wait: wall_seconds={disk_wall_seconds}s"
        );
        assert!(
            crate::worth_restore(contended_disk_hit.estimated_seconds, 0.100),
            "DiskStore::hit should price with active_inbound_rate: estimated={}s (active_rate={}, wall_rate={})",
            contended_disk_hit.estimated_seconds,
            store.disk.stats().active_inbound_rate,
            store.disk.stats().inbound_rate
        );

        let mut h3 = PrefixHistory::new(IDENTITY);
        let over_pages = 10usize;
        let toks3: Vec<u32> = (0..(over_pages * PAGE_TOKENS as usize) as u32)
            .map(|t| t.wrapping_mul(53) + 7)
            .collect();
        h3.append(&toks3, &[]).unwrap();
        let mut cp3 = checkpoint(
            &mut ids,
            &h3,
            over_pages as u64 * PAGE_TOKENS,
            None,
            pages(30..30 + over_pages as u32),
            over_pages,
            StateSlotId(4),
        );
        // Choose a prefill saving that wall-clock contended inbound_rate still rejects
        // while allowing uncontended active_inbound_rate on slower direct-I/O volumes.
        cp3.prefill_saved_ns = 500_000_000;
        let cp3_raw_bytes = over_pages as u64 * PAGE_RECORD + ROW_RECORD;
        let cp3_wall_estimate = cp3_raw_bytes as f64 / store.disk.stats().inbound_rate.max(1.0);
        assert!(
            !crate::worth_restore(cp3_wall_estimate, 0.500),
            "cp3 must remain unprofitable under contended wall-clock inbound_rate: estimated={cp3_wall_estimate}s (inbound_rate={})",
            store.disk.stats().inbound_rate
        );
        assert!(
            !store.memory.fits(store.disk.layout().record_slots(over_pages, true)),
            "cp3 must exceed DRAM slab capacity to exercise the oversize disk bypass path"
        );
        assert_eq!(
            store.store_excluding_reclaiming_dram_only(&cp3, None).unwrap(),
            StoreOutcome::Queued,
            "oversize composite record bypassing DRAM must remain eligible under fast disk active_inbound_rate"
        );
        poll_until(&mut store, &mut events, |s| s.disk.index().complete(&cp3.key));

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn can_retry_slabs_blocks_when_all_parked_spills_are_ancestor_blocked() {
        let Some(directory) = test_directory("composite", "ancestor-blocked-can-retry-slabs")
        else {
            assert!(
                std::env::var_os("FLARE_REQUIRE_DIRECT_IO").is_none(),
                "direct I/O required for ancestor-blocked-can-retry-slabs"
            );
            return;
        };
        // Keep `2 * intake` retention slots free after `parked_pair` (root(4) -> child(4) = 8
        // slots) so `poll()` maintenance does not auto-spill `child` when `root` commits.
        // A publication needing `free + 6` slots has `short = 6`: writing only `root` covers
        // 4 < 6, `writing == 1 < MAX_SPILLS`, and `has_spillable_slots(6)` is true (8 >= 6), yet
        // `child` is blocked behind `root` until `root` commits to disk.
        let intake = crate::offload::intake_slots(&Layout::new(&geometry()).unwrap(), 1);
        let free_headroom = 2 * intake;
        let mut store = composite(&directory, free_headroom + 2, 2, 1 << 30);
        let mut ids = Ids::new();
        let (root, child) = parked_pair(&mut store, &mut ids, 1);
        let mut events = Vec::new();
        assert_eq!(store.memory.free_retention_slots(), free_headroom);

        // Start a real disk write via `spill(root.key)` without polling yet so `root` is
        // genuinely in flight while `child` remains parked behind it.
        assert_eq!(store.spill(root.key), Some(root.key));
        assert_eq!(store.writing_spills(), (1, 4));
        assert!(store.has_spillable_slots(6));
        assert!(
            !store.has_startable_spill(),
            "child is blocked behind uncommitted root"
        );

        let large_pages = free_headroom + 3; // + 3 row_slots = free_headroom + 6 -> short == 6
        let mut other = PrefixHistory::new(IDENTITY);
        let other_tokens: Vec<u32> = (0..(large_pages as u64 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(1103515245).wrapping_add(99))
            .collect();
        other.append(&other_tokens, &[]).unwrap();
        let large = checkpoint(
            &mut ids,
            &other,
            large_pages as u64 * PAGE_TOKENS,
            None,
            pages(20..20 + large_pages as u32),
            large_pages,
            StateSlotId(4),
        );
        let skipped_before = store.stats().store_skipped;
        for _ in 0..100 {
            assert!(
                !store.can_retry_slabs(&large),
                "can_retry_slabs must stay false while every idle parked record is ancestor-blocked"
            );
        }
        assert_eq!(store.stats().store_skipped, skipped_before);
        let held_before = store.stats.held[0];
        store.spill_parked(6);
        assert_eq!(store.writing_spills().0, 1);
        assert_eq!(store.stats.held[0], held_before);

        // Poll until `root`'s real disk write completes; progress must advance and `child`
        // must become startable so `can_retry_slabs(&large)` flips to true.
        let progress_before = store.stats().progress;
        poll_until(&mut store, &mut events, |s| {
            !s.parked.contains_key(&root.key)
        });
        assert!(store.disk.index().node(&root.key).is_some_and(|n| n.ready));
        assert!(
            store.stats().progress > progress_before,
            "completing root's disk write must advance composite progress"
        );
        // `root` is now durable & clean (4 slots) + 2 free = 6 slots, leaving short = 2 for
        // `large` (8 slots), which `child` (4 slots) can cover once spilled.
        assert!(
            store.has_startable_spill(),
            "once root commits to disk, parked child must be startable"
        );
        assert!(
            store.can_retry_slabs(&large),
            "once root commits, child is startable and can_retry_slabs must return true"
        );
        // Triggering `store(&large)` must now actually start spilling `child`.
        assert_eq!(
            store.store(&large).unwrap(),
            StoreOutcome::Retry(StoreReason::Slabs)
        );
        assert!(
            store.parked.get(&child.key).is_some_and(|p| p.writing),
            "retry after gate opens must launch child's spill"
        );

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn can_retry_slabs_blocks_when_sole_parked_record_has_pending_disk_reclaim() {
        let Some(directory) = test_directory("composite", "pending-reclaim-can-retry-slabs")
        else {
            assert!(
                std::env::var_os("FLARE_REQUIRE_DIRECT_IO").is_none(),
                "direct I/O required for pending-reclaim-can-retry-slabs"
            );
            return;
        };
        // 12 retention slots (6 pages + 2 rows * 3 row_slots): root occupies 7 slots
        // (4 pages + 3 row_slots), leaving 5 free slots. `deferred` needs 8 slots (5 pages +
        // 3 row_slots), so `short == 3 <= 7` (spillable by `root`).
        let mut store = composite(&directory, 6, 2, 1 << 30);
        let mut ids = Ids::new();
        let root = parked_root(&mut store, &mut ids, 5, 4 * PAGE_TOKENS);
        assert!(store.has_startable_spill());

        let mut other = PrefixHistory::new(IDENTITY);
        let other_tokens: Vec<u32> = (0..(5 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(42))
            .collect();
        other.append(&other_tokens, &[]).unwrap();
        let deferred = checkpoint(
            &mut ids,
            &other,
            5 * PAGE_TOKENS,
            None,
            pages(10..15),
            5,
            StateSlotId(2),
        );
        assert!(store.can_retry_slabs(&deferred));

        // Inject TWO pending disk reclaims on `root.key` (e.g. paired truncate + unlink) to
        // verify `pending_reclaims` reference-count multiplicity as well as gating/wakeup.
        let reclaim_id_1 = store.disk.inject_pending_reclaim_for_test(root.key);
        let reclaim_id_2 = store.disk.inject_pending_reclaim_for_test(root.key);
        assert!(store.disk.has_pending_reclaim(root.key));
        assert!(!store.has_startable_spill());
        assert!(
            !store.can_retry_slabs(&deferred),
            "can_retry_slabs must return false while the sole idle parked record has pending disk reclaims"
        );

        // Completing the first reclaim must keep `has_pending_reclaim(root.key) == true` and gated.
        store.disk.finish_pending_reclaim_for_test(reclaim_id_1);
        assert!(store.disk.has_pending_reclaim(root.key));
        assert!(!store.has_startable_spill());
        assert!(!store.can_retry_slabs(&deferred));

        // Completing the second reclaim clears the key, advances progress, and opens the gate.
        let progress_before = store.stats().progress;
        store.disk.finish_pending_reclaim_for_test(reclaim_id_2);
        assert!(!store.disk.has_pending_reclaim(root.key));
        assert_eq!(
            store.stats().progress,
            progress_before + 1,
            "clearing the pending disk reclaim must advance composite progress"
        );
        assert!(store.has_startable_spill());
        assert!(store.can_retry_slabs(&deferred));

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn can_retry_slabs_latches_on_disk_reservation_failure_and_recovers_on_disk_progress() {
        let Some(directory) = test_directory("composite", "disk-reserve-stall-recovery") else {
            assert!(
                std::env::var_os("FLARE_REQUIRE_DIRECT_IO").is_none(),
                "direct I/O required for disk-reserve-stall-recovery"
            );
            return;
        };
        // Disk limit allows only one 4-page+row file (plus header) so a pinned committed disk
        // record leaves no room to reserve an unreserved parked record.
        let one_file_bytes = 4 * PAGE_RECORD + ROW_RECORD + 16_384;
        // 10 retention slots (4 pages + 2 rows * 3 row_slots): `parked_rec` occupies 7 slots
        // leaving 3 free; `deferred` (3 pages + 3 row_slots = 6 slots) fits both memory and
        // `one_file_bytes` disk limit, with `short == 3 <= 7`.
        let mut store = composite(&directory, 4, 2, one_file_bytes);
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // Commit `committed` on disk and pin it in the disk index so disk eviction cannot free it.
        let committed = parked_root(&mut store, &mut ids, 10, 4 * PAGE_TOKENS);
        assert_eq!(store.spill(committed.key), Some(committed.key));
        poll_until(&mut store, &mut events, |s| {
            !s.parked.contains_key(&committed.key)
        });
        // Pin `committed` TWICE on disk so we verify non-final unpin (2 -> 1) stays latched
        // and only the final unpin (1 -> 0) advances `disk.stats().progress` and reopens retries.
        store.disk.index_mut().pin(&committed.key).unwrap();
        store.disk.index_mut().pin(&committed.key).unwrap();
        // Evict `committed` from memory so memory has room to park `parked_rec`.
        store.memory.remove_record(&committed.key).unwrap();

        // Park `parked_rec` (unreserved on disk) occupying 7 of 10 retention slots (3 free).
        let parked_rec = parked_root(&mut store, &mut ids, 11, 4 * PAGE_TOKENS);
        assert!(!store.parked[&parked_rec.key].reserved);
        let mut other = PrefixHistory::new(IDENTITY);
        let other_tokens: Vec<u32> = (0..(3 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(55))
            .collect();
        other.append(&other_tokens, &[]).unwrap();
        let deferred = checkpoint(
            &mut ids,
            &other,
            3 * PAGE_TOKENS,
            None,
            pages(20..23),
            3,
            StateSlotId(3),
        );

        // First store attempt tries `spill(parked_rec)`, fails `reserve_disk_capture()` because
        // `committed` is pinned and fills the disk limit, and latches `spill_stalled_at`.
        assert!(store.can_retry_slabs(&deferred));
        assert_eq!(
            store.store(&deferred).unwrap(),
            StoreOutcome::Retry(StoreReason::Slabs)
        );
        assert_eq!(store.writing_spills().0, 0);
        assert!(
            !store.has_startable_spill(),
            "zero-progress spill_parked must latch until disk progress or parked set changes"
        );
        assert!(!store.can_retry_slabs(&deferred));

        // Non-final unpin (2 -> 1): `committed` is still pinned and non-evictable, so
        // `disk.stats().progress` must NOT advance and `can_retry_slabs` must stay closed.
        let disk_prog_before = store.disk.stats().progress;
        store.disk.unpin_record(&committed.key).unwrap();
        assert_eq!(
            store.disk.stats().progress, disk_prog_before,
            "non-final disk unpin must not advance disk progress"
        );
        assert!(!store.has_startable_spill());
        assert!(!store.can_retry_slabs(&deferred));

        // Final unpin (1 -> 0) ALONE (no `expire()` or unlink completion) must advance
        // `disk.stats().progress`, invalidate `spill_stalled_at`, and allow `store(&deferred)`
        // to evict `committed` during `reserve_disk_capture()` and start spilling `parked_rec`!
        store.disk.unpin_record(&committed.key).unwrap();
        assert_eq!(store.disk.stats().progress, disk_prog_before + 1);
        assert!(
            store.has_startable_spill(),
            "final disk unpin progress must invalidate spill_stalled_at without needing expire()"
        );
        assert!(store.can_retry_slabs(&deferred));
        assert_eq!(
            store.store(&deferred).unwrap(),
            StoreOutcome::Retry(StoreReason::Slabs)
        );
        assert_eq!(
            store.writing_spills().0,
            1,
            "retry after unpinning disk victim must evict it and start writing parked_rec"
        );

        // Verify `retry_after` expiry clears `spill_stalled_at`.
        let st = store.startable_spill_state();
        store.spill_stalled_at = Some(store.spill_stall_key(st));
        let t0 = Instant::now();
        store.disk.retry_after = Some(t0);
        store.poll_at(&mut events, t0).unwrap();
        assert_eq!(
            store.spill_stalled_at, None,
            "backoff expiry must clear spill_stalled_at"
        );

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();

        let Some(directory2) = test_directory("composite", "submit-failed-no-latch") else {
            assert!(
                std::env::var_os("FLARE_REQUIRE_DIRECT_IO").is_none(),
                "direct I/O required for submit-failed-no-latch"
            );
            return;
        };
        // Disk limit fits `reserved_rec` (2p+1r = 5p) + `child_rec` (1p+1r = 4p) +
        // `grandchild_rec` (1p+1r = 4p) = 13p, and fits `unreserved_rec` (10p+1r = 13p) alone,
        // but NOT `unreserved_rec` alongside `reserved_rec` (18p > 13p).
        let store2_limit = 13 * PAGE_RECORD + 49_152;
        let mut store2 = composite(&directory2, 16, 6, store2_limit);
        let mut ids2 = Ids::new();
        let reserved_rec = parked_root(&mut store2, &mut ids2, 20, 2 * PAGE_TOKENS);
        assert!(store2.parked[&reserved_rec.key].reserved);
        // Verify parking a new record explicitly clears `spill_stalled_at` to `None`;
        // `unreserved_rec` cannot reserve alongside `reserved_rec`.
        let st2 = store2.startable_spill_state();
        store2.spill_stalled_at = Some(store2.spill_stall_key(st2));
        let unreserved_rec = parked_root(&mut store2, &mut ids2, 21, 10 * PAGE_TOKENS);
        assert!(!store2.parked[&unreserved_rec.key].reserved);
        assert_eq!(
            store2.spill_stalled_at, None,
            "parking a new record must clear spill_stalled_at"
        );

        // Verify a non-ENOSPC `disk_stored` retry returning a `writing` reserved sibling to idle
        // clears `spill_stalled_at` even when `disk.stats().progress` and `parked.len()` are unchanged.
        store2.parked.get_mut(&reserved_rec.key).unwrap().writing = true;
        store2.parked_outbound_epoch = store2.parked_outbound_epoch.wrapping_add(1);
        let fake_job = crate::JobId(9_999);
        store2.jobs.insert(fake_job, DiskJob::Write(reserved_rec.key));
        // Only `unreserved_rec` is idle and hits `ReserveBlocked`, latching `spill_stalled_at`.
        store2.spill_parked(10);
        assert!(!store2.has_startable_spill());
        let latched_prog = store2.disk.stats().progress;
        let latched_len = store2.parked.len();
        assert!(store2.disk_stored(fake_job, Err(invalid("transient i/o")), None));
        assert_eq!(store2.disk.stats().progress, latched_prog);
        assert_eq!(store2.parked.len(), latched_len);
        assert!(!store2.parked[&reserved_rec.key].writing);
        assert_eq!(
            store2.spill_stalled_at, None,
            "non-ENOSPC write retry returning a parked record to idle must clear spill_stalled_at"
        );
        assert!(store2.has_startable_spill());

        // Verify a `Skipped + ReserveBlocked` pass wakes when the skipped record becomes ready
        // at unchanged `disk.stats().progress` and `parked.len()` (`startable_spill_state` changes).
        store2.parked.get_mut(&reserved_rec.key).unwrap().reserved = false;
        store2.parked_outbound_epoch = store2.parked_outbound_epoch.wrapping_add(1);
        store2.memory.index_mut().set_ready(&reserved_rec.key, false).unwrap();
        let st = store2.startable_spill_state();
        assert_eq!((st.startable, st.unreserved_rows), (1, 1));
        store2.spill_parked(10);
        assert!(store2.spill_stalled_at.is_some());
        assert!(!store2.has_startable_spill());
        let prog_before_ready = store2.disk.stats().progress;
        let len_before_ready = store2.parked.len();
        store2.memory.index_mut().set_ready(&reserved_rec.key, true).unwrap();
        assert_eq!(store2.disk.stats().progress, prog_before_ready);
        assert_eq!(store2.parked.len(), len_before_ready);
        let st = store2.startable_spill_state();
        assert_eq!((st.startable, st.unreserved_rows), (2, 2));
        assert!(
            store2.has_startable_spill(),
            "skipped parked record becoming ready must wake spill_stalled_at at unchanged disk progress"
        );

        // Verify dropping an unreserved parked record's row shrinks its reservation size and wakes
        // `spill_stalled_at` at unchanged `(disk.stats().progress, parked.len(), startable_count)`.
        store2.spill_parked(10);
        assert!(store2.spill_stalled_at.is_some());
        assert!(!store2.has_startable_spill());
        let prog_before_drop = store2.disk.stats().progress;
        let len_before_drop = store2.parked.len();
        let count_before_drop = store2.startable_spill_state().startable;
        assert!(store2.memory.drop_row(&unreserved_rec.key));
        assert_eq!(store2.disk.stats().progress, prog_before_drop);
        assert_eq!(store2.parked.len(), len_before_drop);
        let st = store2.startable_spill_state();
        assert_eq!((st.startable, st.unreserved_rows), (count_before_drop, 1));
        assert!(
            store2.has_startable_spill(),
            "dropping an unreserved parked record's row must wake spill_stalled_at at unchanged count"
        );
        // Verify `CompositeStore::thin_rows_for` explicitly clears `spill_stalled_at` to `None`
        // when dropping an unreserved interior parked record's row via the production thinning path.
        let mut h_child = PrefixHistory::new(IDENTITY);
        let base_tokens: Vec<u32> = (0..(2 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(20))
            .collect();
        h_child.append(&base_tokens, &[]).unwrap();
        h_child.append(&vec![3333u32; PAGE_TOKENS as usize], &[]).unwrap();
        let child_rec = checkpoint(
            &mut ids2,
            &h_child,
            3 * PAGE_TOKENS,
            Some(2 * PAGE_TOKENS),
            pages(0..3),
            1,
            StateSlotId(4),
        );
        let (_, child_bytes) = copy_landed(&mut store2, &child_rec, Some(reserved_rec.key), 31);
        store2.memory.mark_volatile(&child_rec.key);
        store2.memory_stored(child_rec.id, child_rec.key, Ok(child_bytes), &mut events);
        assert!(store2.parked.contains_key(&child_rec.key));
        assert!(store2.parked[&child_rec.key].reserved);

        h_child.append(&vec![4444u32; PAGE_TOKENS as usize], &[]).unwrap();
        let grandchild_rec = checkpoint(
            &mut ids2,
            &h_child,
            4 * PAGE_TOKENS,
            Some(3 * PAGE_TOKENS),
            pages(0..4),
            1,
            StateSlotId(5),
        );
        // Pin `child_rec` during `grandchild_rec` landing so `memory_stored` does not thin it early.
        store2.memory.pin_record(&child_rec.key).unwrap();
        let (_, gc_bytes) = copy_landed(&mut store2, &grandchild_rec, Some(child_rec.key), 32);
        store2.memory.mark_volatile(&grandchild_rec.key);
        store2.memory_stored(grandchild_rec.id, grandchild_rec.key, Ok(gc_bytes), &mut events);
        store2.memory.unpin_record(&child_rec.key).unwrap();
        assert!(store2.parked[&grandchild_rec.key].reserved);
        assert!(store2.memory.record(&child_rec.key).unwrap().row.is_some());
        store2.parked.get_mut(&child_rec.key).unwrap().reserved = false;
        store2.parked_outbound_epoch = store2.parked_outbound_epoch.wrapping_add(1);
        store2.thinning.insert(child_rec.key);
        let st_thin = store2.startable_spill_state();
        store2.spill_stalled_at = Some(store2.spill_stall_key(st_thin));
        store2.thin_rows_for(usize::MAX);
        assert!(store2.memory.record(&child_rec.key).unwrap().row.is_none());
        assert_eq!(
            store2.spill_stalled_at, None,
            "thin_rows_for dropping an unreserved parked record's row must clear spill_stalled_at"
        );
        store2.parked.get_mut(&child_rec.key).unwrap().reserved = true;
        store2.parked_outbound_epoch = store2.parked_outbound_epoch.wrapping_add(1);

        // Verify equal-count memory-pin swap on `dram_only` blockers (`pin(B)` + `unpin(A)`
        // leaving pinned count == 1, `dram_only.len()`, `disk.stats().progress`, `parked.len()`,
        // and `startable_spill_state()` all unchanged!) still wakes `spill_stalled_at` via
        // `memory.unpin_epoch()`!
        store2.dram_only.insert(child_rec.key);
        store2.dram_only.insert(grandchild_rec.key);
        store2.memory.pin_record(&child_rec.key).unwrap();
        let st_dram = store2.startable_spill_state();
        store2.spill_stalled_at = Some(store2.spill_stall_key(st_dram));
        assert!(!store2.has_startable_spill());
        let prog_before_swap = store2.disk.stats().progress;
        let len_before_swap = store2.parked.len();
        let dram_len_before_swap = store2.dram_only.len();
        // Pin `grandchild_rec` and unpin `child_rec` so pinned dram_only count stays 1 == 1:
        store2.memory.pin_record(&grandchild_rec.key).unwrap();
        store2.memory.unpin_record(&child_rec.key).unwrap();
        assert_eq!(store2.disk.stats().progress, prog_before_swap);
        assert_eq!(store2.parked.len(), len_before_swap);
        assert_eq!(store2.dram_only.len(), dram_len_before_swap);
        assert_eq!(store2.startable_spill_state(), st_dram);
        assert!(
            store2.has_startable_spill(),
            "equal-count memory pin swap on dram_only blockers must wake spill_stalled_at via unpin_epoch"
        );
        store2.memory.unpin_record(&grandchild_rec.key).unwrap();
        store2.dram_only.remove(&child_rec.key);
        store2.dram_only.remove(&grandchild_rec.key);

        // Restore reserved flag and clear latch before mixed ReserveBlocked + SubmitFailed check.
        store2.parked.get_mut(&reserved_rec.key).unwrap().reserved = true;
        store2.parked_outbound_epoch = store2.parked_outbound_epoch.wrapping_add(1);
        store2.spill_stalled_at = None;

        // Put BOTH a reserved record (hits `SubmitFailed` on closed transport) AND an unreserved
        // record (hits `ReserveBlocked` under the tight 1-file disk limit) in the SAME
        // `spill_parked()` pass, proving `saw_submit_error` overrides `saw_reserve_blocked` so
        // `spill_stalled_at` stays `None` while `held[0]` records the submit error.
        store2.disk.transport_mut().close().unwrap();
        // Independently verify both attempt classifications before the combined pass:
        assert!(matches!(
            store2.try_spill(unreserved_rec.key),
            SpillAttempt::ReserveBlocked
        ));
        assert!(matches!(
            store2.try_spill(reserved_rec.key),
            SpillAttempt::SubmitFailed
        ));
        let held_before = store2.stats.held[0];
        store2.spill_parked(10);
        assert!(
            store2.stats.held[0] > held_before,
            "SubmitFailed must have been exercised during the mixed spill_parked pass"
        );
        assert_eq!(
            store2.spill_stalled_at, None,
            "mixed ReserveBlocked + SubmitFailed pass must NOT latch spill_stalled_at"
        );
        assert!(store2.has_startable_spill());
        drop(store2);
        fs::remove_dir_all(directory2).unwrap();

        // End-to-end real `ReserveBlocked` latch + equal-count `dram_only` memory-pin swap:
        // `committed_a` fills the disk limit and has a memory-pinned `dram_only` child `shadow_a`
        // blocking `evict_blocking_dram_only_for_disk()`, while an unrelated `dram_only` node
        // `shadow_b` is unpinned. `spill_parked()` hits real `ReserveBlocked` and latches; then
        // pinning `shadow_b` and unpinning `shadow_a` (equal pinned count 1 -> 1, unchanged disk
        // progress) wakes `has_startable_spill()` so the retry evicts `shadow_a` + `committed_a`
        // and starts a real disk write for `waiting_rec`!
        let Some(directory3) = test_directory("composite", "dram-only-swap-recovery") else {
            assert!(
                std::env::var_os("FLARE_REQUIRE_DIRECT_IO").is_none(),
                "direct I/O required for dram-only-swap-recovery"
            );
            return;
        };
        let mut store3 = composite(&directory3, 12, 6, one_file_bytes);
        let mut ids3 = Ids::new();
        let mut events3 = Vec::new();
        // 1. Commit `committed_a` (4p + 1r = `one_file_bytes`) on disk and drop its memory copy.
        let committed_a = parked_root(&mut store3, &mut ids3, 40, 4 * PAGE_TOKENS);
        assert_eq!(store3.spill(committed_a.key), Some(committed_a.key));
        poll_until(&mut store3, &mut events3, |s| {
            !s.parked.contains_key(&committed_a.key)
        });
        store3.memory.remove_record(&committed_a.key).unwrap();
        // 2. Index `shadow_a` under `committed_a` as a memory-pinned `dram_only` child (blocks
        //    `committed_a` from disk eviction until unpinned in memory), plus an unrelated
        //    unpinned `dram_only` root `shadow_b`.
        let mut h_sa = PrefixHistory::new(IDENTITY);
        let tok_a: Vec<u32> = (0..(4 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(40))
            .collect();
        h_sa.append(&tok_a, &[]).unwrap();
        h_sa.append(&vec![7777u32; PAGE_TOKENS as usize], &[]).unwrap();
        let shadow_a = checkpoint(
            &mut ids3,
            &h_sa,
            5 * PAGE_TOKENS,
            Some(4 * PAGE_TOKENS),
            pages(0..5),
            1,
            StateSlotId(1),
        );
        let (_, _) = copy_landed(&mut store3, &shadow_a, Some(committed_a.key), 41);
        store3
            .disk
            .reserve_capture(
                shadow_a.key,
                Some(committed_a.key),
                shadow_a.bucket,
                1,
                true,
                false,
                shadow_a.capture_role,
            )
            .unwrap()
            .unwrap();
        store3.dram_only.insert(shadow_a.key);
        store3.memory.pin_record(&shadow_a.key).unwrap();

        let mut h_sb = PrefixHistory::new(IDENTITY);
        let tok_b: Vec<u32> = (0..PAGE_TOKENS as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(42))
            .collect();
        h_sb.append(&tok_b, &[]).unwrap();
        let shadow_b = checkpoint(
            &mut ids3,
            &h_sb,
            PAGE_TOKENS,
            None,
            pages(10..11),
            1,
            StateSlotId(2),
        );
        let (_, _) = copy_landed(&mut store3, &shadow_b, None, 43);
        store3
            .disk
            .reserve_capture(
                shadow_b.key,
                None,
                shadow_b.bucket,
                1,
                true,
                false,
                shadow_b.capture_role,
            )
            .unwrap()
            .unwrap();
        store3.dram_only.insert(shadow_b.key);

        // 3. Park `waiting_rec` (unreserved because `committed_a` fills `one_file_bytes` and
        //    is blocked by memory-pinned `shadow_a`).
        let waiting_rec = parked_root(&mut store3, &mut ids3, 44, 4 * PAGE_TOKENS);
        assert!(!store3.parked[&waiting_rec.key].reserved);
        store3.spill_parked(10);
        assert_eq!(store3.writing_spills().0, 0);
        assert!(store3.spill_stalled_at.is_some());
        assert!(!store3.has_startable_spill());

        // 4. Equal-count memory pin swap: pin `shadow_b` and unpin `shadow_a` (pinned dram_only
        //    count remains 1 -> 1, disk progress unchanged). `memory.unpin_epoch()` advances,
        //    invalidating `spill_stalled_at` so `spill_parked()` evicts `shadow_a` + `committed_a`
        //    and starts a real disk write for `waiting_rec`!
        let disk_prog3 = store3.disk.stats().progress;
        store3.memory.pin_record(&shadow_b.key).unwrap();
        store3.memory.unpin_record(&shadow_a.key).unwrap();
        assert_eq!(store3.disk.stats().progress, disk_prog3);
        assert!(store3.has_startable_spill());
        store3.spill_parked(10);
        assert_eq!(
            store3.writing_spills().0,
            1,
            "equal-count dram_only pin swap must wake latch, evict shadow_a + committed_a, and start writing waiting_rec"
        );
        assert!(!store3.dram_only.contains(&shadow_a.key));
        store3.memory.unpin_record(&shadow_b.key).unwrap();
        store3.close().unwrap();
        drop(store3);
        fs::remove_dir_all(directory3).unwrap();
    }

    #[test]
    fn concurrent_shared_budget_release_during_spill_does_not_latch_stall() {
        let Some(directory) = test_directory("composite", "shared-budget-release-race") else {
            assert!(
                std::env::var_os("FLARE_REQUIRE_DIRECT_IO").is_none(),
                "direct I/O required for shared-budget-release-race"
            );
            return;
        };
        let one_file_bytes = 4 * PAGE_RECORD + ROW_RECORD + 16_384;
        let budget = crate::input::DiskBudget::new(one_file_bytes, one_file_bytes);
        let mut store = composite(&directory, 4, 2, one_file_bytes);
        store.disk.share_budget(budget.clone());
        let mut ids = Ids::new();

        // Input worker occupies the entire shared disk budget.
        assert!(budget.reserve_input(one_file_bytes));

        // Park one idle record (unreserved because shared budget is full).
        let parked_rec = parked_root(&mut store, &mut ids, 61, 4 * PAGE_TOKENS);
        assert!(!store.parked[&parked_rec.key].reserved);
        assert!(store.has_startable_spill());

        // Deterministically release the input worker's bytes BETWEEN the failed
        // reservation attempt and latch installation inside `spill_parked()`.
        let budget_hook = budget.clone();
        store.before_spill_latch = Some(Box::new(move || {
            budget_hook.release_input(one_file_bytes);
        }));
        store.spill_parked(10);
        assert_eq!(store.writing_spills().0, 0);
        assert_eq!(
            store.spill_stalled_at, None,
            "concurrent budget release before latch install must not latch a stale stall"
        );
        assert!(
            store.has_startable_spill(),
            "next retry must remain open after concurrent shared-budget release"
        );

        // Next retry immediately reserves disk space and starts writing `parked_rec`.
        store.spill_parked(10);
        assert_eq!(
            store.writing_spills().0,
            1,
            "retry after concurrent shared-budget release must start the parked write"
        );

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn outbound_row_recapture_respects_spill_gate_and_preserves_present_path() {
        let Some(directory) = test_directory("composite", "outbound-row-recapture-gate") else {
            assert!(
                std::env::var_os("FLARE_REQUIRE_DIRECT_IO").is_none(),
                "direct I/O required for outbound-row-recapture-gate"
            );
            return;
        };
        let mut store = composite(&directory, 16, 6, 1 << 30);
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // 1. Park `parent` (at 4 * PAGE_TOKENS, with row) and same-page `child`
        //    (at 4 * PAGE_TOKENS + 1, 0 tail pages, page-only after dropping its row).
        //    Because `parent` has a resident row in the same page (`4`), `child` is a covered
        //    Endpoint (`covered == true`), while re-offering `child` as an Anchor requires a row
        //    (`covered == false`).
        let mut h = PrefixHistory::new(IDENTITY);
        let tokens: Vec<u32> = (0..(4 * PAGE_TOKENS + 1) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(71))
            .collect();
        h.append(&tokens, &[]).unwrap();

        let parent = checkpoint(
            &mut ids,
            &h,
            4 * PAGE_TOKENS,
            None,
            pages(0..4),
            4,
            StateSlotId(71),
        );
        let child = checkpoint(
            &mut ids,
            &h,
            4 * PAGE_TOKENS + 1,
            Some(4 * PAGE_TOKENS),
            pages(0..4),
            0,
            StateSlotId(72),
        );

        for (cp, par, seed) in [(&parent, None, 71u64), (&child, Some(parent.key), 72u64)] {
            let (_, bytes) = copy_landed(&mut store, cp, par, seed);
            if let Some(p) = par {
                // Match `store()` pinning the parent for the child's copy-out.
                store.disk.index_mut().pin(&p).unwrap();
            }
            store.memory.mark_volatile(&cp.key);
            let mut ev = Vec::new();
            store.memory_stored(cp.id, cp.key, Ok(bytes), &mut ev);
            assert!(matches!(ev.as_slice(), [StoreEvent::Stored { result: Ok(_), .. }]));
        }

        // Drop `child`'s row so `child` is idle and page-only in memory under `parent`.
        assert!(store.memory.drop_row(&child.key));
        assert!(store.memory.record(&child.key).is_some_and(|r| r.row.is_none()));
        assert!(store.parked.contains_key(&child.key));
        assert!(store.outbound.contains_key(&child.key));

        // 2. Start writing `parent` so `child` is ancestor-blocked while `parent` is writing.
        assert_eq!(store.spill(parent.key), Some(parent.key));
        assert!(store.parked[&parent.key].writing);
        assert!(!store.parked[&child.key].writing);
        assert!(!store.can_start_spill_key(parent.key));

        // 3. Re-publishing `child` as an Endpoint (covered by same-page `parent`'s resident row):
        //    `child` is resident without needing a row, so `can_retry_slabs` MUST remain `true`
        //    and `store()` MUST take the immediate `Present` path!
        let mut child_endpoint = child.clone();
        child_endpoint.capture_role = crate::CaptureRole::Endpoint;
        assert!(
            store.covered_endpoint(&child_endpoint),
            "same-page parent with resident row must cover child Endpoint"
        );
        assert!(
            store.can_retry_slabs(&child_endpoint),
            "resident page-only parked Endpoint must stay open for immediate Present"
        );
        assert_eq!(
            store.store(&child_endpoint).unwrap(),
            StoreOutcome::Present,
            "resident page-only parked Endpoint must return Present"
        );

        // 4. Re-publishing `child` as an Anchor (requires its own row, which is absent in memory):
        //    while `parent` is still writing, `store()` would try `spill(parent)` (blocked)
        //    and return `Retry(Slabs)`. `can_retry_slabs` MUST return `false`!
        let mut child_anchor = child.clone();
        child_anchor.capture_role = crate::CaptureRole::Anchor;
        assert!(!store.covered_endpoint(&child_anchor));
        for _ in 0..8 {
            assert!(
                !store.can_retry_slabs(&child_anchor),
                "anchor recapture of idle page-only parked child must wait while parent is writing"
            );
        }
        assert_eq!(
            store.store(&child_anchor).unwrap(),
            StoreOutcome::Retry(StoreReason::Slabs)
        );

        // 5. Complete `parent`'s disk write: once `parent` leaves `outbound`, `child`'s anchor
        //    recapture reopens, starts spilling `child`, and returns `Retry(Inflight)`.
        poll_until(&mut store, &mut events, |s| {
            !s.outbound.contains_key(&parent.key)
        });
        assert!(
            store.can_retry_slabs(&child_anchor),
            "anchor recapture must reopen once writing parent completes"
        );
        assert_eq!(
            store.store(&child_anchor).unwrap(),
            StoreOutcome::Retry(StoreReason::Inflight),
            "reopened anchor recapture must start writing child and return Retry(Inflight)"
        );
        assert!(store.parked[&child.key].writing);

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn overlapping_export_handles_only_invalidate_stall_on_final_release() {
        use crate::pool::{Announcer, Tier as PoolTier};
        let Some(directory) = test_directory("composite", "overlapping-export-final-unpin") else {
            assert!(
                std::env::var_os("FLARE_REQUIRE_DIRECT_IO").is_none(),
                "direct I/O required for overlapping-export-final-unpin"
            );
            return;
        };
        let one_file_bytes = 4 * PAGE_RECORD + ROW_RECORD + 16_384;
        let mut store = composite(&directory, 4, 2, one_file_bytes);
        let announcer = Announcer::new(std::sync::Arc::new(tokio::sync::Notify::new()));
        announcer.begin_session();
        store.announce_to(announcer.clone());
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // 1. Commit `committed` to disk filling `one_file_bytes`, and flush announcements so
        //    `committed` is exportable via `pin_export(PoolTier::Nvme, ...)`.
        let committed = parked_root(&mut store, &mut ids, 81, 4 * PAGE_TOKENS);
        assert_eq!(store.spill(committed.key), Some(committed.key));
        poll_until(&mut store, &mut events, |s| {
            let _ = announcer.take_batch(100);
            !s.parked.contains_key(&committed.key)
        });
        store.memory.remove_record(&committed.key).unwrap();
        store.disk.flush_announcements();
        let _ = announcer.take_batch(100);

        // 2. Two overlapping export readers pin `committed` via actual `pin_export` handles.
        let handle1 = store
            .pin_export(PoolTier::Nvme, committed.key, 0, true)
            .expect("first export handle");
        let handle2 = store
            .pin_export(PoolTier::Nvme, committed.key, 0, true)
            .expect("second export handle");

        // 3. Park `parked_rec` and trigger `store(&deferred)` -> hits `ReserveBlocked`, latches stall.
        let _parked = parked_root(&mut store, &mut ids, 82, 4 * PAGE_TOKENS);
        let mut other = PrefixHistory::new(IDENTITY);
        let other_tokens: Vec<u32> = (0..(3 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(83))
            .collect();
        other.append(&other_tokens, &[]).unwrap();
        let deferred = checkpoint(
            &mut ids,
            &other,
            3 * PAGE_TOKENS,
            None,
            pages(20..23),
            3,
            StateSlotId(83),
        );
        assert_eq!(
            store.store(&deferred).unwrap(),
            StoreOutcome::Retry(StoreReason::Slabs)
        );
        assert_eq!(store.writing_spills().0, 0);
        assert!(!store.has_startable_spill());
        assert!(!store.can_retry_slabs(&deferred));

        // 4. Drop FIRST export handle and flush announcements: `committed` is still pinned (2 -> 1),
        //    so `disk.progress()` MUST NOT advance and the stall latch MUST stay closed!
        let prog_before = store.disk.progress();
        drop(handle1);
        store.disk.flush_announcements();
        assert_eq!(
            store.disk.progress(),
            prog_before,
            "non-final export handle drop must not advance disk progress"
        );
        assert!(!store.has_startable_spill());
        assert!(!store.can_retry_slabs(&deferred));

        // 5. Drop SECOND (final) export handle and flush announcements: pin count reaches 0,
        //    `disk.progress()` advances, stall invalidates, and retry evicts `committed` to start spill!
        drop(handle2);
        store.disk.flush_announcements();
        assert_eq!(store.disk.progress(), prog_before + 1);
        assert!(store.has_startable_spill());
        assert!(store.can_retry_slabs(&deferred));
        assert_eq!(
            store.store(&deferred).unwrap(),
            StoreOutcome::Retry(StoreReason::Slabs)
        );
        assert_eq!(
            store.writing_spills().0,
            1,
            "final export handle drop must reopen reservation and start writing parked record"
        );

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn startable_spill_state_reuses_cache_across_probes_and_invalidates_on_same_len_mutations() {
        let Some(directory) = test_directory("composite", "cached-startable-spill-summary") else {
            assert!(
                std::env::var_os("FLARE_REQUIRE_DIRECT_IO").is_none(),
                "direct I/O required for cached-startable-spill-summary"
            );
            return;
        };
        let one_file_bytes = 4 * PAGE_RECORD + ROW_RECORD + 16_384;
        // 17 retention slots (8 pages + 3 rows * 3 row_slots): two parked 4-page+row records
        // occupy 14 slots leaving 3 free; `deferred` (3 pages + 3 row_slots = 6 slots) has short=3.
        let mut store = composite(&directory, 8, 3, one_file_bytes);
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // Fill disk with a pinned committed record so parked spills hit `ReserveBlocked`.
        let committed = parked_root(&mut store, &mut ids, 90, 4 * PAGE_TOKENS);
        assert_eq!(store.spill(committed.key), Some(committed.key));
        poll_until(&mut store, &mut events, |s| {
            !s.parked.contains_key(&committed.key)
        });
        store.disk.index_mut().pin(&committed.key).unwrap();
        store.memory.remove_record(&committed.key).unwrap();

        // Park 2 records (occupying 14 of 17 retention slots, 3 free), then latch stall.
        let p1 = parked_root(&mut store, &mut ids, 91, 4 * PAGE_TOKENS);
        let p2 = parked_root(&mut store, &mut ids, 92, 4 * PAGE_TOKENS);
        let mut other = PrefixHistory::new(IDENTITY);
        let other_tokens: Vec<u32> = (0..(3 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(93))
            .collect();
        other.append(&other_tokens, &[]).unwrap();
        let deferred = checkpoint(
            &mut ids,
            &other,
            3 * PAGE_TOKENS,
            None,
            pages(20..23),
            3,
            StateSlotId(93),
        );
        assert_eq!(
            store.store(&deferred).unwrap(),
            StoreOutcome::Retry(StoreReason::Slabs)
        );
        assert!(store.spill_stalled_at.is_some());

        // 1. 32 repeated `can_retry_slabs` probes on unchanged state must perform ZERO new scans
        //    (after warming once), proving O(1) reuse instead of O(P * C).
        store.cached_startable.set(None);
        store.startable_scan_count.set(0);
        for _ in 0..32 {
            assert!(!store.can_retry_slabs(&deferred));
        }
        assert_eq!(
            store.startable_scan_count.get(),
            1,
            "32 probes on unchanged parked set must scan parked buckets only once"
        );

        // 2. Same-len mutation A: pending disk reclaim on `p1` (keeps `parked.len() == 2`)
        //    must invalidate cached `StartableSpillState` and decrement `startable` 2 -> 1.
        let s0 = store.startable_spill_state();
        assert_eq!(s0.startable, 2);
        assert_eq!(s0.unreserved_rows, 2);
        let job = store.disk.inject_pending_reclaim_for_test(p1.key);
        let s1 = store.startable_spill_state();
        assert_eq!(s1.startable, 1);
        assert_eq!(s1.unreserved_rows, 1);
        assert_eq!(store.startable_scan_count.get(), 2);
        store.disk.remove_maintenance_for_test(&job);
        let s2 = store.startable_spill_state();
        assert_eq!(s2.startable, 2);
        assert_eq!(store.startable_scan_count.get(), 3);

        // 3. Same-len mutation B: dropping memory row on unreserved `p2` (keeps `parked.len() == 2`)
        //    must invalidate cached `StartableSpillState` and decrement `unreserved_rows` 2 -> 1.
        assert!(store.memory.drop_row(&p2.key));
        let s3 = store.startable_spill_state();
        assert_eq!(s3.startable, 2);
        assert_eq!(s3.unreserved_rows, 1);
        assert_eq!(store.startable_scan_count.get(), 4);

        // 4. Same-len mutation C: toggling `parked[p1].writing` (keeps `parked.len() == 2`)
        //    must invalidate cache and update `startable` 2 -> 1.
        store.parked.get_mut(&p1.key).unwrap().writing = true;
        store.parked_outbound_epoch = store.parked_outbound_epoch.wrapping_add(1);
        let s4 = store.startable_spill_state();
        assert_eq!(s4.startable, 1);
        assert_eq!(store.startable_scan_count.get(), 5);

        store.disk.unpin_record(&committed.key).unwrap();
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn idle_outbound_row_recapture_latches_reserve_blocked_without_starving_siblings() {
        let Some(directory) = test_directory("composite", "recapture-reserve-blocked") else {
            assert!(
                std::env::var_os("FLARE_REQUIRE_DIRECT_IO").is_none(),
                "direct I/O required for recapture-reserve-blocked"
            );
            return;
        };
        // Disk limit holds `committed` (4 pages + row) PLUS a smaller `sibling` (1 page + row),
        // leaving enough free disk space for `sibling` to actually spill while `k` (7 pages,
        // page-only) cannot fit until `committed` is expired. DRAM has ample headroom so `poll()`
        // maintenance never runs `spill_parked()` on its own.
        let disk_limit = 5 * PAGE_RECORD + 2 * ROW_RECORD + 32_768;
        let mut store = composite(&directory, 64, 32, disk_limit);
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // 1. Commit and pin `committed` on disk, then drop its DRAM copy.
        let committed = parked_root(&mut store, &mut ids, 111, 4 * PAGE_TOKENS);
        assert_eq!(store.spill(committed.key), Some(committed.key));
        poll_until(&mut store, &mut events, |s| {
            !s.parked.contains_key(&committed.key)
        });
        store.disk.index_mut().pin(&committed.key).unwrap();
        store.memory.remove_record(&committed.key).unwrap();

        // 2. Park a larger unreserved record `k` (7 pages, page-only after drop_row) and a
        //    smaller genuinely startable sibling `sibling` (1 page + row) that fits in the
        //    remaining free disk capacity.
        let k = parked_root(&mut store, &mut ids, 112, 7 * PAGE_TOKENS);
        assert!(store.memory.drop_row(&k.key));
        assert!(store.memory.record(&k.key).is_some_and(|r| r.row.is_none()));
        let sibling = parked_root(&mut store, &mut ids, 113, PAGE_TOKENS);
        assert!(store.spill_stalled_at.is_none());

        // 3. Reoffer `k` as Anchor (`!covered`): `store()` calls `try_spill(k)` directly,
        //    hits `ReserveBlocked`, and latches `k` in `recapture_spill_stalled` WITHOUT
        //    setting the global `spill_stalled_at`.
        let mut k_anchor = k.clone();
        k_anchor.capture_role = crate::CaptureRole::Anchor;
        assert!(!store.covered_endpoint(&k_anchor));
        assert!(store.can_retry_slabs(&k_anchor));
        assert_eq!(
            store.store(&k_anchor).unwrap(),
            StoreOutcome::Retry(StoreReason::Slabs)
        );
        assert!(
            store.spill_stalled_at.is_none(),
            "per-target recapture ReserveBlocked must not set the global spill_stalled_at latch"
        );
        assert!(
            store.has_startable_spill(),
            "unrelated startable siblings must not be starved by a recapture ReserveBlocked"
        );
        assert!(
            store.can_start_spill_key(sibling.key),
            "smaller startable sibling must remain eligible in can_start_spill_key"
        );

        // 4. Across unrelated DRAM progress ticks, `can_retry_slabs(&k_anchor)` stays `false`.
        for i in 0..8u64 {
            let mut pure_dram_h = PrefixHistory::new(IDENTITY);
            let pure_dram_tokens: Vec<u32> = (0..PAGE_TOKENS as u32)
                .map(|t| t.wrapping_mul(2654435761).wrapping_add(140 + i as u32))
                .collect();
            pure_dram_h.append(&pure_dram_tokens, &[]).unwrap();
            let pure_dram = checkpoint(
                &mut ids,
                &pure_dram_h,
                PAGE_TOKENS,
                None,
                pages(40..41),
                1,
                StateSlotId(140 + i as u32),
            );
            let _ = copy_landed(&mut store, &pure_dram, None, 140 + i);
            assert!(
                !store.can_retry_slabs(&k_anchor),
                "unrelated DRAM progress tick {i} must not reopen a disk-blocked recapture"
            );
            events.clear();
            store.memory_stored(
                pure_dram.id,
                pure_dram.key,
                Err(invalid("cancelled")),
                &mut events,
            );
            assert!(
                !store.can_retry_slabs(&k_anchor),
                "cancelling unrelated DRAM copy {i} must not reopen a disk-blocked recapture"
            );
        }

        // 5. Prove real forward progress for `sibling`: `spill_parked(1)` actually starts
        //    writing `sibling` and commits it to disk while `k` remains blocked.
        store.spill_parked(1);
        assert!(
            store.parked.get(&sibling.key).is_some_and(|p| p.writing),
            "smaller startable sibling must enter writing via spill_parked"
        );
        poll_until(&mut store, &mut events, |s| {
            !s.parked.contains_key(&sibling.key)
        });
        assert!(store.disk.index().contains(&sibling.key));
        store.disk.index_mut().pin(&sibling.key).unwrap();
        store.memory.remove_record(&sibling.key).unwrap();

        // 6. Non-starvation under `preserve_committed == true`: latch `k` while disk is full
        //    and `preserve_committed` is enabled, then free disk capacity by expiring `committed`
        //    WITHOUT clearing `preserve_committed`. Because `k` now fits in free capacity,
        //    `can_retry_slabs` must reopen and `store()` must start writing `k`.
        store.disk.preserve_committed = true;
        assert_eq!(
            store.store(&k_anchor).unwrap(),
            StoreOutcome::Retry(StoreReason::Slabs)
        );
        assert!(
            !store.can_retry_slabs(&k_anchor),
            "blocked recapture must stay latched while preserve_committed blocks eviction"
        );
        store.disk.unpin_record(&committed.key).unwrap();
        store.disk.expire(committed.key).unwrap();
        assert!(store.disk.preserve_committed);
        assert!(
            store.can_retry_slabs(&k_anchor),
            "freeing disk capacity must reopen a fitting recapture even while preserve_committed is true"
        );
        assert_eq!(
            store.store(&k_anchor).unwrap(),
            StoreOutcome::Retry(StoreReason::Inflight)
        );
        assert!(store.parked[&k.key].writing);

        store.disk.unpin_record(&sibling.key).unwrap();
        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn idle_outbound_row_recapture_latches_unwritten_ancestor_and_reopens_on_unpin() {
        let Some(directory) = test_directory("composite", "recapture-unwritten-ancestor") else {
            assert!(
                std::env::var_os("FLARE_REQUIRE_DIRECT_IO").is_none(),
                "direct I/O required for recapture-unwritten-ancestor"
            );
            return;
        };
        let one_file_bytes = 4 * PAGE_RECORD + ROW_RECORD + 16_384;
        let mut store = composite(&directory, 32, 8, one_file_bytes);
        let mut ids = Ids::new();
        let mut events = Vec::new();

        // Fill and pin disk so any unreserved spill hits ReserveBlocked.
        let blocker = parked_root(&mut store, &mut ids, 161, 4 * PAGE_TOKENS);
        assert_eq!(store.spill(blocker.key), Some(blocker.key));
        poll_until(&mut store, &mut events, |s| {
            !s.parked.contains_key(&blocker.key)
        });
        store.disk.index_mut().pin(&blocker.key).unwrap();
        store.memory.remove_record(&blocker.key).unwrap();

        // Build a two-level parked chain: unwritten `ancestor` -> idle page-only `child`.
        let mut history = PrefixHistory::new(IDENTITY);
        let root_toks: Vec<u32> = (0..(4 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(162))
            .collect();
        history.append(&root_toks, &[]).unwrap();
        let ancestor = checkpoint(
            &mut ids,
            &history,
            4 * PAGE_TOKENS,
            None,
            pages(0..4),
            4,
            StateSlotId(162),
        );
        let (_, ancestor_bytes) = copy_landed(&mut store, &ancestor, None, 162);
        store.memory.mark_volatile(&ancestor.key);
        events.clear();
        store.memory_stored(ancestor.id, ancestor.key, Ok(ancestor_bytes), &mut events);

        let child_toks: Vec<u32> = (0..(2 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(163))
            .collect();
        history.append(&child_toks, &[]).unwrap();
        let child = checkpoint(
            &mut ids,
            &history,
            6 * PAGE_TOKENS,
            Some(4 * PAGE_TOKENS),
            pages(4..6),
            2,
            StateSlotId(163),
        );
        let (_, child_bytes) = copy_landed(&mut store, &child, Some(ancestor.key), 163);
        store.memory.mark_volatile(&child.key);
        events.clear();
        store.memory_stored(child.id, child.key, Ok(child_bytes), &mut events);
        assert!(store.memory.drop_row(&child.key));

        let mut child_anchor = child.clone();
        child_anchor.capture_role = crate::CaptureRole::Anchor;
        assert!(!store.covered_endpoint(&child_anchor));
        assert!(store.can_retry_slabs(&child_anchor));
        assert_eq!(
            store.store(&child_anchor).unwrap(),
            StoreOutcome::Retry(StoreReason::Slabs)
        );
        assert!(
            store
                .recapture_spill_stalled
                .as_ref()
                .is_some_and(|(_, keys)| keys.contains(&ancestor.key) && !keys.contains(&child.key)),
            "recapture latch must key on the root-most unwritten ancestor"
        );
        assert!(!store.can_retry_slabs(&child_anchor));

        store.disk.unpin_record(&blocker.key).unwrap();
        assert!(
            store.can_retry_slabs(&child_anchor),
            "unpinning blocker must reopen child recapture targeting unwritten ancestor"
        );
        assert_eq!(
            store.store(&child_anchor).unwrap(),
            StoreOutcome::Retry(StoreReason::Slabs)
        );
        assert!(
            store.parked[&ancestor.key].writing,
            "reopened child recapture must start writing its unwritten ancestor"
        );

        store.close().unwrap();
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    #[ignore = "component store-API benchmark comparing ungated vs can_retry_slabs gated polling"]
    fn bench_retry_slabs_storm_suppression() {
        let Some(directory_a) = test_directory("composite", "bench-retry-storm-a") else {
            assert!(
                std::env::var_os("FLARE_REQUIRE_DIRECT_IO").is_none(),
                "direct I/O required for bench-retry-storm-a"
            );
            return;
        };
        let Some(directory_b) = test_directory("composite", "bench-retry-storm-b") else {
            fs::remove_dir_all(directory_a).unwrap();
            assert!(
                std::env::var_os("FLARE_REQUIRE_DIRECT_IO").is_none(),
                "direct I/O required for bench-retry-storm-b"
            );
            return;
        };

        // Helper building an isolated saturated store (pinned disk + full DRAM retention)
        // plus 8 deferred checkpoints and 1 idle page-only recapture checkpoint.
        let build_fixture = |dir: &Path| {
            let one_file_bytes = 4 * PAGE_RECORD + ROW_RECORD + 16_384;
            let mut store = composite(dir, 8, 3, one_file_bytes);
            let mut ids = Ids::new();
            let mut events = Vec::new();

            let committed = parked_root(&mut store, &mut ids, 201, 4 * PAGE_TOKENS);
            assert_eq!(store.spill(committed.key), Some(committed.key));
            poll_until(&mut store, &mut events, |s| {
                !s.parked.contains_key(&committed.key)
            });
            store.disk.index_mut().pin(&committed.key).unwrap();
            store.memory.remove_record(&committed.key).unwrap();

            let p1 = parked_root(&mut store, &mut ids, 202, 4 * PAGE_TOKENS);
            let _p2 = parked_root(&mut store, &mut ids, 203, 4 * PAGE_TOKENS);

            let mut recapture = p1.clone();
            recapture.capture_role = crate::CaptureRole::Anchor;

            let deferred: Vec<PublishedCheckpoint> = (0..8u64)
                .map(|idx| {
                    let mut h = PrefixHistory::new(IDENTITY);
                    let toks: Vec<u32> = (0..(3 * PAGE_TOKENS) as u32)
                        .map(|t| t.wrapping_mul(2654435761).wrapping_add(210 + idx as u32))
                        .collect();
                    h.append(&toks, &[]).unwrap();
                    checkpoint(
                        &mut ids,
                        &h,
                        3 * PAGE_TOKENS,
                        None,
                        pages(20..23),
                        3,
                        StateSlotId(210 + idx as u32),
                    )
                })
                .collect();

            // Fresh initial offer matching Helios `fresh == true` first attempt.
            for cp in &deferred {
                assert_eq!(
                    store.store(cp).unwrap(),
                    StoreOutcome::Retry(StoreReason::Slabs)
                );
            }
            assert!(store.spill_stalled_at.is_some());

            (store, committed.key, deferred, recapture)
        };

        let (mut store_a, committed_a, deferred_a, recapture_a) = build_fixture(&directory_a);
        let (mut store_b, committed_b, deferred_b, recapture_b) = build_fixture(&directory_b);

        const TICKS: usize = 2_000;

        // Phase 1: deferred Retry(Slabs) checkpoints under global spill_stalled_at latch.
        let skipped_before_a = store_a.stats().store_skipped;
        let t_a = Instant::now();
        let mut calls_a = 0usize;
        for _ in 0..TICKS {
            for cp in &deferred_a {
                calls_a += 1;
                assert_eq!(
                    store_a.store(cp).unwrap(),
                    StoreOutcome::Retry(StoreReason::Slabs)
                );
            }
        }
        let elapsed_a = t_a.elapsed();
        let skipped_a = store_a.stats().store_skipped - skipped_before_a;

        let skipped_before_b = store_b.stats().store_skipped;
        let t_b = Instant::now();
        let mut probes_b = 0usize;
        let mut calls_b = 0usize;
        for _ in 0..TICKS {
            for cp in &deferred_b {
                probes_b += 1;
                if store_b.can_retry_slabs(cp) {
                    calls_b += 1;
                    let _ = store_b.store(cp).unwrap();
                }
            }
        }
        let elapsed_b = t_b.elapsed();
        let skipped_b = store_b.stats().store_skipped - skipped_before_b;

        assert_eq!(calls_a, TICKS * deferred_a.len());
        assert_eq!(skipped_a as usize, TICKS * deferred_a.len());
        assert_eq!(calls_b, 0);
        assert_eq!(skipped_b, 0);

        // Phase 2: idle outbound `!covered` recapture under per-target recapture_spill_stalled latch.
        store_a.clear_spill_stalls();
        store_b.clear_spill_stalls();
        assert!(store_a.memory.drop_row(&recapture_a.key));
        assert!(store_b.memory.drop_row(&recapture_b.key));
        assert_eq!(
            store_a.store(&recapture_a).unwrap(),
            StoreOutcome::Retry(StoreReason::Slabs)
        );
        assert_eq!(
            store_b.store(&recapture_b).unwrap(),
            StoreOutcome::Retry(StoreReason::Slabs)
        );
        assert!(store_a.recapture_spill_stalled.is_some());
        assert!(store_b.recapture_spill_stalled.is_some());
        let t_ra = Instant::now();
        let mut r_calls_a = 0usize;
        for _ in 0..TICKS {
            r_calls_a += 1;
            assert_eq!(
                store_a.store(&recapture_a).unwrap(),
                StoreOutcome::Retry(StoreReason::Slabs)
            );
        }
        let elapsed_ra = t_ra.elapsed();

        let t_rb = Instant::now();
        let mut r_probes_b = 0usize;
        let mut r_calls_b = 0usize;
        for _ in 0..TICKS {
            r_probes_b += 1;
            if store_b.can_retry_slabs(&recapture_b) {
                r_calls_b += 1;
                let _ = store_b.store(&recapture_b).unwrap();
            }
        }
        let elapsed_rb = t_rb.elapsed();

        assert_eq!(r_calls_a, TICKS);
        assert_eq!(r_calls_b, 0);

        eprintln!(
            "COMPONENT_STORE_API_BENCH_PHASE1_DEFERRED ticks={TICKS} deferred={} | ungated_polling: calls={calls_a} store_skipped={skipped_a} elapsed_ms={:.3} | gated_polling: probes={probes_b} calls={calls_b} store_skipped={skipped_b} elapsed_ms={:.3} speedup={:.2}x",
            deferred_a.len(),
            elapsed_a.as_secs_f64() * 1e3,
            elapsed_b.as_secs_f64() * 1e3,
            elapsed_a.as_secs_f64() / elapsed_b.as_secs_f64().max(1e-9),
        );
        eprintln!(
            "COMPONENT_STORE_API_BENCH_PHASE2_RECAPTURE ticks={TICKS} | ungated_polling: calls={r_calls_a} elapsed_ms={:.3} | gated_polling: probes={r_probes_b} calls={r_calls_b} elapsed_ms={:.3} speedup={:.2}x",
            elapsed_ra.as_secs_f64() * 1e3,
            elapsed_rb.as_secs_f64() * 1e3,
            elapsed_ra.as_secs_f64() / elapsed_rb.as_secs_f64().max(1e-9),
        );

        store_a.disk.unpin_record(&committed_a).unwrap();
        store_a.close().unwrap();
        drop(store_a);
        fs::remove_dir_all(directory_a).unwrap();

        store_b.disk.unpin_record(&committed_b).unwrap();
        store_b.close().unwrap();
        drop(store_b);
        fs::remove_dir_all(directory_b).unwrap();
    }

    #[test]
    fn enospc_backoff_defers_streamed_captures_without_blocking_dram_or_sliding_timer() {
        let Some(directory) = test_directory("composite", "enospc-streamed-vs-dram") else {
            return;
        };
        let flag = directory.join("full");
        let faults = crate::disk::Faults {
            disk_full: Some(flag.clone()),
            ..Default::default()
        };
        let mut store = composite_with_intake(&directory, 12, 4, 1 << 30, faults, 0, None);
        let t0 = Instant::now();
        store.disk.test_now = Some(t0);
        fs::write(&flag, []).unwrap();
        let mut ids = Ids::new();
        let root = parked_root(&mut store, &mut ids, 1, 4 * PAGE_TOKENS);
        assert_eq!(store.stats().memory_records, 1);

        // Trigger ENOSPC on the parked spill so self.disk.retry_after is armed.
        assert!(matches!(store.try_spill(root.key), SpillAttempt::Started(_)));
        poll_until(&mut store, &mut Vec::new(), |s| s.disk.retry_after.is_some());
        let retry_at = store.disk.retry_after.expect("ENOSPC must arm retry_after");
        assert_eq!(store.stats().memory_records, 1);

        // Advance partway through the 50 ms backoff window.
        store.disk.test_now = Some(t0 + Duration::from_millis(25));

        // 1. An oversized capture that cannot fit in DRAM routes directly to disk and must
        //    defer with Budget without issuing disk writes, evicting dram_only, or sliding retry_after.
        let mut big_pages = 1usize;
        while store.memory.fits(store.memory.layout().record_slots(big_pages, true)) {
            big_pages += 1;
        }
        let mut big_hist = PrefixHistory::new(IDENTITY);
        let big_tokens: Vec<u32> = (0..(big_pages as u64 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(11))
            .collect();
        big_hist.append(&big_tokens, &[]).unwrap();
        let oversized = checkpoint(
            &mut ids,
            &big_hist,
            big_pages as u64 * PAGE_TOKENS,
            None,
            pages(0..big_pages as u32),
            big_pages,
            StateSlotId(11),
        );
        assert_eq!(
            store.store(&oversized).unwrap(),
            StoreOutcome::Retry(StoreReason::Budget)
        );
        assert_eq!(store.disk.retry_after, Some(retry_at));
        assert_eq!(store.stats().memory_records, 1);
        assert_eq!(store.writing_spills().0, 0);

        // 2. A small capture that fits in DRAM must still queue into DRAM during disk backoff.
        let mut small_hist = PrefixHistory::new(IDENTITY);
        let small_tokens: Vec<u32> = (0..(2 * PAGE_TOKENS) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(29))
            .collect();
        small_hist.append(&small_tokens, &[]).unwrap();
        let small = checkpoint(
            &mut ids,
            &small_hist,
            2 * PAGE_TOKENS,
            None,
            pages(0..2),
            2,
            StateSlotId(29),
        );
        assert_eq!(store.store(&small).unwrap(), StoreOutcome::Queued);
        assert_eq!(store.disk.retry_after, Some(retry_at));

        // 3. Clear disk fault and expire the 50 ms backoff: parked spill resumes without starvation.
        fs::remove_file(&flag).unwrap();
        store.disk.test_now = Some(t0 + Duration::from_millis(50));
        store.poll(&mut Vec::new()).unwrap();
        assert_eq!(store.disk.retry_after, None);
        poll_until(&mut store, &mut Vec::new(), |s| s.stats().disk_records >= 1);
        store.close().unwrap();
        drop(store);
        let _ = fs::remove_dir_all(&directory);
    }
}
